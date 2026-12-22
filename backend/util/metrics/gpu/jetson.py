from __future__ import annotations

from pathlib import Path
import logging

import psutil

from ....models.metrics import GPUMetricsModel, MetricModel
from ..thermal import (
    GPU_THERMAL_PATTERNS,
    read_float_safe,
    read_text_safe,
    read_thermal_zone_temp,
)

logger = logging.getLogger(__name__)

_JETSON_GPU_LOAD_CANDIDATES: tuple[str, ...] = (
    "devices/platform/17000000.ga10b/load",
    "devices/gpu.0/load",
)
_JETSON_GPU_LOAD_GLOBS: tuple[str, ...] = (
    "devices/platform/*.ga10b/load",
    "devices/platform/*.gv11b/load",
    "devices/platform/*.gp10b/load",
    "devices/platform/*.gm20b/load",
    "devices/platform/host1x/*.*/load",
)

_JETSON_DEVFREQ_CANDIDATES: tuple[str, ...] = (
    "devices/platform/17000000.ga10b/devfreq/17000000.ga10b",
    "class/devfreq/17000000.ga10b",
)
_JETSON_DEVFREQ_GLOBS: tuple[str, ...] = (
    "class/devfreq/*.ga10b",
    "class/devfreq/*.gv11b",
    "class/devfreq/*.gp10b",
    "class/devfreq/*.gm20b",
    "class/devfreq/*gpu*",
)

_POWER_HWMON_NAMES = frozenset({"ina3221", "ina3221x", "ina219", "ina226", "ina230"})


def _first_existing_path(
    sys_root: Path,
    candidates: tuple[str, ...],
    globs: tuple[str, ...],
    expect_dir: bool = False,
) -> Path | None:
    for rel in candidates:
        path = sys_root / rel
        if (path.is_dir() if expect_dir else path.is_file()):
            return path
    for pattern in globs:
        for path in sorted(sys_root.glob(pattern)):
            if (path.is_dir() if expect_dir else path.is_file()):
                return path
    return None


def is_jetson(
    sys_root: Path = Path("/sys"),
    proc_root: Path = Path("/proc"),
    etc_root: Path = Path("/etc"),
) -> bool:
    """Detect whether the host is an NVIDIA Jetson (Tegra) platform."""
    if (etc_root / "nv_tegra_release").is_file():
        return True

    compatible = read_text_safe(proc_root / "device-tree" / "compatible")
    if compatible:
        compat_lower = compatible.lower()
        if any(tok in compat_lower for tok in ("nvidia,tegra", "nvidia,jetson", "nvidia,p376")):
            return True

    model = read_text_safe(proc_root / "device-tree" / "model")
    if model and "jetson" in model.lower():
        return True

    return (
        _first_existing_path(
            sys_root,
            _JETSON_GPU_LOAD_CANDIDATES,
            _JETSON_GPU_LOAD_GLOBS,
            expect_dir=False,
        )
        is not None
    )


def _read_gpu_name(proc_root: Path) -> str:
    model = read_text_safe(proc_root / "device-tree" / "model")
    if model:
        return model
    return "NVIDIA Jetson GPU"


def _read_gpu_usage(sys_root: Path) -> MetricModel | None:
    load_path = _first_existing_path(
        sys_root,
        _JETSON_GPU_LOAD_CANDIDATES,
        _JETSON_GPU_LOAD_GLOBS,
        expect_dir=False,
    )
    if load_path is None:
        return None

    raw = read_float_safe(load_path)
    if raw is None:
        return None

    # Tegra nvgpu sysfs reports load in 0.1% units (0..1000)
    pct = max(0.0, min(100.0, raw / 10.0))
    return MetricModel(current=round(pct, 1), max=100.0)


def _read_gpu_temperature(sys_root: Path) -> MetricModel | None:
    temp_c = read_thermal_zone_temp(GPU_THERMAL_PATTERNS, sys_root=sys_root)
    if temp_c is None:
        return None
    return MetricModel(current=temp_c)


def _read_unified_vram_usage() -> MetricModel | None:
    # Jetson SoCs use unified system RAM shared between CPU and GPU.
    try:
        vm = psutil.virtual_memory()
    except Exception:
        return None
    return MetricModel(
        current=vm.used / 1_000_000,
        max=vm.total / 1_000_000,
    )


def _read_gpu_clock(sys_root: Path) -> MetricModel | None:
    devfreq_dir = _first_existing_path(
        sys_root,
        _JETSON_DEVFREQ_CANDIDATES,
        _JETSON_DEVFREQ_GLOBS,
        expect_dir=True,
    )
    if devfreq_dir is None:
        return None

    cur_hz = read_float_safe(devfreq_dir / "cur_freq")
    if cur_hz is None:
        return None

    max_hz = read_float_safe(devfreq_dir / "max_freq")
    if max_hz is None or max_hz <= 0:
        avail = read_text_safe(devfreq_dir / "available_frequencies")
        if avail:
            try:
                freqs = [float(tok) for tok in avail.split()]
                if freqs:
                    max_hz = max(freqs)
            except ValueError:
                max_hz = None

    max_mhz = (max_hz / 1_000_000.0) if (max_hz is not None and max_hz > 0) else None
    return MetricModel(
        current=round(cur_hz / 1_000_000.0, 1),
        max=round(max_mhz, 1) if max_mhz is not None else None,
    )


def _iter_hwmon_dirs(sys_root: Path, extra_globs: tuple[str, ...] = ()) -> list[Path]:
    dirs: list[Path] = []
    seen: set[Path] = set()
    patterns = ("class/hwmon/hwmon*", *extra_globs)
    for pattern in patterns:
        for path in sorted(sys_root.glob(pattern)):
            if not path.is_dir():
                continue
            try:
                resolved = path.resolve()
            except OSError:
                resolved = path
            if resolved not in seen:
                seen.add(resolved)
                dirs.append(path)
    return dirs


def _read_gpu_power(sys_root: Path) -> MetricModel | None:
    hwmon_dirs = _iter_hwmon_dirs(
        sys_root,
        extra_globs=("bus/i2c/drivers/ina3221/*/hwmon/hwmon*",),
    )

    rails: list[tuple[str, float]] = []
    for hwmon in hwmon_dirs:
        name = (read_text_safe(hwmon / "name") or "").lower()
        is_power_monitor = name in _POWER_HWMON_NAMES

        for ch in range(1, 7):
            label = (
                read_text_safe(hwmon / f"in{ch}_label")
                or read_text_safe(hwmon / f"curr{ch}_label")
                or read_text_safe(hwmon / f"power{ch}_label")
                or ""
            )
            if not is_power_monitor and "vdd" not in label.lower() and "pom" not in label.lower():
                continue

            power_uw = read_float_safe(hwmon / f"power{ch}_input")
            watts: float | None = None
            if power_uw is not None and power_uw >= 0:
                watts = power_uw / 1_000_000.0
            else:
                mv = read_float_safe(hwmon / f"in{ch}_input")
                ma = read_float_safe(hwmon / f"curr{ch}_input")
                if mv is not None and ma is not None and mv >= 0 and ma >= 0:
                    watts = (mv * ma) / 1_000_000.0

            if watts is not None:
                rails.append((label.upper(), watts))

    if not rails:
        return None

    # Prefer dedicated GPU/CPU+GPU+CV rail (e.g. VDD_CPU_GPU_CV on Orin Nano),
    # then module input rail (VDD_IN / POM_5V_IN), then any valid rail.
    for label, watts in rails:
        if "GPU" in label:
            return MetricModel(current=round(watts, 2))
    for label, watts in rails:
        if label in ("VDD_IN", "POM_5V_IN", "VIN"):
            return MetricModel(current=round(watts, 2))
    return MetricModel(current=round(rails[0][1], 2))


def _read_fan_speed(sys_root: Path) -> MetricModel | None:
    hwmon_dirs = _iter_hwmon_dirs(
        sys_root,
        extra_globs=(
            "devices/platform/pwm-fan/hwmon/hwmon*",
            "devices/platform/*tach*/hwmon/hwmon*",
        ),
    )

    for hwmon in hwmon_dirs:
        for filename in ("fan1_input", "rpm", "cur_rpm"):
            rpm = read_float_safe(hwmon / filename)
            if rpm is not None and rpm >= 0:
                return MetricModel(current=round(rpm, 0))

    for path in sorted(sys_root.glob("devices/platform/*tach*/rpm")):
        rpm = read_float_safe(path)
        if rpm is not None and rpm >= 0:
            return MetricModel(current=round(rpm, 0))

    return None


def get_gpu_metrics(
    sys_root: Path = Path("/sys"),
    proc_root: Path = Path("/proc"),
    etc_root: Path = Path("/etc"),
) -> list[GPUMetricsModel] | None:
    """
    Collect GPU and SoC telemetry on NVIDIA Jetson devices via sysfs/procfs
    without requiring root privileges or an external jtop daemon.
    """
    if not is_jetson(sys_root=sys_root, proc_root=proc_root, etc_root=etc_root):
        return None

    try:
        gpu_metrics = GPUMetricsModel(
            name=_read_gpu_name(proc_root),
            usage=_read_gpu_usage(sys_root),
            temperature=_read_gpu_temperature(sys_root),
            vram_usage=_read_unified_vram_usage(),
            power_usage=_read_gpu_power(sys_root),
            clock=_read_gpu_clock(sys_root),
            fan_speed=_read_fan_speed(sys_root),
        )
        return [gpu_metrics]
    except Exception:
        logger.exception("JETSON: Unexpected error while collecting GPU metrics.")
        return None
