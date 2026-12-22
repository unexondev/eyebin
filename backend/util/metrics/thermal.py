from __future__ import annotations

from pathlib import Path
from typing import Iterable


CPU_THERMAL_PATTERNS: tuple[str, ...] = (
    "cpu-therm",
    "cpu-thermal",
    "cpu_thermal",
    "x86_pkg_temp",
    "k10temp",
    "coretemp",
    "cpu",
    "soc0-therm",
    "tj-therm",
)

GPU_THERMAL_PATTERNS: tuple[str, ...] = (
    "gpu-therm",
    "gpu-thermal",
    "gpu_thermal",
    "gpu",
)


def read_text_safe(path: Path) -> str | None:
    """Read and strip a sysfs/procfs text file, returning None on OS/decode errors."""
    try:
        return path.read_text(encoding="utf-8", errors="ignore").replace("\x00", "").strip()
    except OSError:
        return None


def read_float_safe(path: Path) -> float | None:
    """Read a numeric sysfs file as float, returning None if missing or unparseable."""
    raw = read_text_safe(path)
    if not raw:
        return None
    try:
        return float(raw)
    except ValueError:
        return None


def read_thermal_zone_temp(
    preferred_patterns: Iterable[str],
    sys_root: Path = Path("/sys"),
) -> float | None:
    """
    Read temperature in degrees Celsius from `/sys/class/thermal/thermal_zone*`
    matching `preferred_patterns` in priority order.
    """
    thermal_dir = sys_root / "class" / "thermal"
    if not thermal_dir.is_dir():
        return None

    zones: list[tuple[str, float]] = []
    for zone in sorted(thermal_dir.glob("thermal_zone*")):
        zone_type = read_text_safe(zone / "type")
        raw_temp = read_float_safe(zone / "temp")
        if not zone_type or raw_temp is None:
            continue

        # Linux thermal sysfs reports millidegrees Celsius; filter sentinel values (e.g. -256000)
        temp_c = raw_temp / 1000.0 if abs(raw_temp) > 200.0 else raw_temp
        if -50.0 <= temp_c <= 150.0:
            zones.append((zone_type.lower(), temp_c))

    if not zones:
        return None

    for pattern in preferred_patterns:
        pat = pattern.lower()
        for zone_type, temp_c in zones:
            if zone_type == pat:
                return round(temp_c, 1)
        for zone_type, temp_c in zones:
            if pat in zone_type:
                return round(temp_c, 1)

    return None
