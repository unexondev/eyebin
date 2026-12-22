from pathlib import Path
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from ..routers import metrics as metrics_router
from ..util.metrics.gpu import jetson
from ..util.metrics.thermal import CPU_THERMAL_PATTERNS, read_thermal_zone_temp


def _write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def _build_fake_orin_nano_fs(root: Path) -> tuple[Path, Path, Path]:
    sys_root = root / "sys"
    proc_root = root / "proc"
    etc_root = root / "etc"

    _write(etc_root / "nv_tegra_release", "# R36 (release), REVISION: 4.0\n")
    _write(
        proc_root / "device-tree" / "compatible",
        "nvidia,p3768-0000+p3767-0005\x00nvidia,p3767\x00nvidia,tegra234\x00",
    )
    _write(
        proc_root / "device-tree" / "model",
        "NVIDIA Jetson Orin Nano Developer Kit\x00",
    )

    # GPU load (0..1000 -> 0..100%)
    _write(sys_root / "devices/platform/17000000.ga10b/load", "425\n")

    # GPU devfreq clock (Hz -> MHz)
    _write(
        sys_root / "devices/platform/17000000.ga10b/devfreq/17000000.ga10b/cur_freq",
        "306000000\n",
    )
    _write(
        sys_root / "devices/platform/17000000.ga10b/devfreq/17000000.ga10b/max_freq",
        "624750000\n",
    )

    # Thermal zones (millidegrees Celsius)
    _write(sys_root / "class/thermal/thermal_zone0/type", "cpu-therm\n")
    _write(sys_root / "class/thermal/thermal_zone0/temp", "48500\n")
    _write(sys_root / "class/thermal/thermal_zone1/type", "gpu-therm\n")
    _write(sys_root / "class/thermal/thermal_zone1/temp", "46200\n")

    # INA3221 power monitor rails (mV & mA)
    hwmon_pwr = sys_root / "class/hwmon/hwmon1"
    _write(hwmon_pwr / "name", "ina3221\n")
    _write(hwmon_pwr / "in1_label", "VDD_IN\n")
    _write(hwmon_pwr / "in1_input", "19000\n")
    _write(hwmon_pwr / "curr1_input", "420\n")
    _write(hwmon_pwr / "in2_label", "VDD_CPU_GPU_CV\n")
    _write(hwmon_pwr / "in2_input", "19000\n")
    _write(hwmon_pwr / "curr2_input", "250\n")

    # PWM fan tachometer (RPM)
    hwmon_fan = sys_root / "class/hwmon/hwmon2"
    _write(hwmon_fan / "name", "pwmfan\n")
    _write(hwmon_fan / "fan1_input", "2150\n")

    return sys_root, proc_root, etc_root


def test_jetson_orin_nano_metrics_collection(tmp_path: Path):
    sys_root, proc_root, etc_root = _build_fake_orin_nano_fs(tmp_path)

    assert jetson.is_jetson(sys_root=sys_root, proc_root=proc_root, etc_root=etc_root)

    cpu_temp = read_thermal_zone_temp(CPU_THERMAL_PATTERNS, sys_root=sys_root)
    assert cpu_temp == 48.5

    gpus = jetson.get_gpu_metrics(sys_root=sys_root, proc_root=proc_root, etc_root=etc_root)
    assert gpus is not None
    assert len(gpus) == 1

    gpu = gpus[0]
    assert gpu.name == "NVIDIA Jetson Orin Nano Developer Kit"
    assert gpu.usage is not None
    assert gpu.usage.current == 42.5
    assert gpu.usage.max == 100.0
    assert gpu.temperature is not None
    assert gpu.temperature.current == 46.2
    assert gpu.vram_usage is not None
    assert gpu.vram_usage.max > 0
    assert gpu.power_usage is not None
    # Prefers VDD_CPU_GPU_CV: 19000 mV * 250 mA = 4.75 W
    assert gpu.power_usage.current == 4.75
    assert gpu.clock is not None
    assert gpu.clock.current == 306.0
    assert gpu.clock.max == 624.8
    assert gpu.fan_speed is not None
    assert gpu.fan_speed.current == 2150.0


def test_jetson_returns_none_on_non_jetson_host(tmp_path: Path):
    sys_root = tmp_path / "sys"
    proc_root = tmp_path / "proc"
    etc_root = tmp_path / "etc"
    sys_root.mkdir()
    proc_root.mkdir()
    etc_root.mkdir()

    assert not jetson.is_jetson(sys_root=sys_root, proc_root=proc_root, etc_root=etc_root)
    assert jetson.get_gpu_metrics(sys_root=sys_root, proc_root=proc_root, etc_root=etc_root) is None


def test_metrics_router_uses_jetson_and_skips_nvml(tmp_path: Path):
    sys_root, proc_root, etc_root = _build_fake_orin_nano_fs(tmp_path)

    app = FastAPI()
    app.include_router(metrics_router.router, prefix="/api")

    with (
        patch.object(metrics_router, "is_jetson", lambda: True),
        patch.object(metrics_router, "_get_cpu_temperature", lambda: metrics_router.MetricModel(current=48.5)),
        patch.object(
            metrics_router,
            "get_gpu_metrics_jetson",
            lambda: jetson.get_gpu_metrics(sys_root=sys_root, proc_root=proc_root, etc_root=etc_root),
        ),
        patch.object(metrics_router, "get_gpu_metrics_nvidia", side_effect=AssertionError("NVML should be skipped on Jetson")),
        patch.object(metrics_router, "get_gpu_metrics_amd", return_value=None),
    ):
        with TestClient(app) as tc:
            res = tc.get("/api/metrics/all")

    assert res.status_code == 200
    payload = res.json()
    assert payload["cpu"]["temperature"]["current"] == 48.5
    assert len(payload["gpus"]) == 1
    assert payload["gpus"][0]["name"] == "NVIDIA Jetson Orin Nano Developer Kit"
    assert payload["gpus"][0]["usage"]["current"] == 42.5
    assert payload["gpus"][0]["power_usage"]["current"] == 4.75
    assert payload["gpus"][0]["fan_speed"]["current"] == 2150.0
