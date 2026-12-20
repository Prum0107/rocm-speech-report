"""AMD ROCm GPU telemetry monitor using Linux sysfs or rocm-smi.

Sampling runs off the asyncio event loop via asyncio.to_thread so synchronous
subprocess calls (rocm-smi) never block benchmark HTTP scheduling.
Missing or unreadable metrics are recorded explicitly as "unavailable", never 0.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import subprocess
import time
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

UNAVAILABLE = "unavailable"
_PCI_BDF_RE = re.compile(r"^[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-9a-f]$")
_TRACKED_METRICS = (
    "vram_used_mib",
    "vram_total_mib",
    "gpu_util_pct",
    "power_w",
    "temp_edge_c",
)


def _read_int(path: Path) -> int | None:
    if not path.is_file():
        return None
    try:
        return int(path.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return None


def _normalize_pci_bus(raw: str | None) -> str | None:
    if not raw:
        return None
    cleaned = raw.strip().lower()
    if _PCI_BDF_RE.match(cleaned):
        return cleaned
    # Handle short domainless form like "e3:00.0" -> "0000:e3:00.0"
    if re.match(r"^[0-9a-f]{2}:[0-9a-f]{2}\.[0-9a-f]$", cleaned):
        return f"0000:{cleaned}"
    return None


def _read_sysfs_pci_bus(dev_dir: Path) -> str | None:
    uevent = dev_dir / "uevent"
    if uevent.is_file():
        try:
            for line in uevent.read_text(encoding="utf-8", errors="replace").splitlines():
                if line.startswith("PCI_SLOT_NAME="):
                    norm = _normalize_pci_bus(line.split("=", 1)[1])
                    if norm:
                        return norm
        except OSError:
            pass
    try:
        return _normalize_pci_bus(dev_dir.resolve().name)
    except OSError:
        return None


def _default_drm_root() -> Path:
    return Path(os.environ.get("ROCM_BENCH_DRM_ROOT", "/sys/class/drm"))


def list_amd_sysfs_cards(drm_root: Path | None = None) -> list[dict[str, Any]]:
    """Enumerate AMD GPU sysfs entries (vendor 0x1002) with their PCI bus addresses."""
    root = drm_root if drm_root is not None else _default_drm_root()
    if not root.is_dir():
        return []
    cards: list[dict[str, Any]] = []
    for card_dir in sorted(root.glob("card[0-9]*")):
        if "-" in card_dir.name:
            continue
        dev_dir = card_dir / "device"
        vendor_file = dev_dir / "vendor"
        if not vendor_file.is_file():
            continue
        try:
            vendor = vendor_file.read_text(encoding="utf-8").strip().lower()
        except OSError:
            continue
        if vendor != "0x1002":
            continue
        cards.append(
            {
                "sysfs_index": len(cards),
                "card_name": card_dir.name,
                "device_dir": dev_dir,
                "pci_bus_id": _read_sysfs_pci_bus(dev_dir),
            }
        )
    return cards


def query_rocm_pci_bus(logical_gpu_index: int = 0) -> str | None:
    """Resolve the PCI bus address of ROCm logical GPU N via rocm-smi --showbus --json."""
    exe = shutil.which("rocm-smi")
    if not exe:
        return None
    proc = subprocess.run(
        [exe, "-d", str(logical_gpu_index), "--showbus", "--json"],
        capture_output=True,
        text=True,
        timeout=5,
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        return None
    try:
        payload = json.loads(proc.stdout)
    except json.JSONDecodeError:
        return None
    if not isinstance(payload, dict):
        return None
    card_data = payload.get(f"card{logical_gpu_index}")
    if not isinstance(card_data, dict):
        return None
    return _normalize_pci_bus(str(card_data.get("PCI Bus") or ""))


def parse_gpu_index_arg(raw: int | str) -> int | str:
    """Parse CLI --gpu-index value: either 'auto' or a non-negative integer."""
    if isinstance(raw, int):
        if raw < 0:
            raise ValueError(f"gpu_index must be >= 0 or 'auto', got {raw}")
        return raw
    cleaned = str(raw).strip().lower()
    if cleaned == "auto":
        return "auto"
    try:
        val = int(cleaned)
    except ValueError as exc:
        raise ValueError(
            f"Invalid --gpu-index {raw!r}: expected non-negative int or 'auto'"
        ) from exc
    if val < 0:
        raise ValueError(f"gpu_index must be >= 0 or 'auto', got {val}")
    return val


def resolve_gpu_sysfs_target(
    gpu_index: int | str = "auto",
    *,
    logical_gpu_index: int = 0,
    drm_root: Path | None = None,
    pci_bus_id: str | None = None,
) -> dict[str, Any]:
    """Resolve the target AMD GPU sysfs device, raising RuntimeError if ownership is ambiguous."""
    root = drm_root if drm_root is not None else _default_drm_root()
    parsed = parse_gpu_index_arg(gpu_index)
    cards = list_amd_sysfs_cards(drm_root=root)

    if isinstance(parsed, int):
        if parsed >= len(cards):
            raise RuntimeError(
                f"Requested AMD sysfs gpu_index={parsed}, but only {len(cards)} AMD card(s) "
                f"found under {root}"
            )
        card = cards[parsed]
        return {**card, "resolution": "explicit"}

    if not cards:
        raise RuntimeError(f"No AMD GPU sysfs devices found under {root}")

    target_pci = (
        _normalize_pci_bus(pci_bus_id)
        if pci_bus_id
        else query_rocm_pci_bus(logical_gpu_index)
    )
    if target_pci is not None:
        matches = [c for c in cards if c["pci_bus_id"] == target_pci]
        if len(matches) == 1:
            return {**matches[0], "resolution": "pci_match"}
        raise RuntimeError(
            f"Ambiguous or unmatched ROCm GPU[{logical_gpu_index}] PCI bus {target_pci!r} "
            f"across {len(cards)} AMD sysfs card(s): "
            f"{[(c['sysfs_index'], c['card_name'], c['pci_bus_id']) for c in cards]}"
        )

    if len(cards) == 1:
        return {**cards[0], "resolution": "single_card"}

    raise RuntimeError(
        f"Ambiguous GPU ownership: found {len(cards)} AMD sysfs cards under {root} "
        f"({[c['card_name'] for c in cards]}), and could not resolve ROCm logical GPU "
        f"{logical_gpu_index} PCI bus ID via rocm-smi. Refusing to guess GPU index."
    )


def _find_amd_sysfs_device(
    gpu_index: int = 0,
    drm_root: Path = Path("/sys/class/drm"),
) -> Path | None:
    """Locate the Nth AMD GPU sysfs device directory (vendor 0x1002)."""
    cards = list_amd_sysfs_cards(drm_root=drm_root)
    if 0 <= gpu_index < len(cards):
        return cards[gpu_index]["device_dir"]
    return None


def sample_sysfs_gpu(
    gpu_index: int | str = 0,
    *,
    device_dir: Path | None = None,
    drm_root: Path | None = None,
) -> dict[str, Any] | None:
    """Sample VRAM, utilization, power, and temperature from AMD Linux sysfs."""
    resolved_index: int | str = gpu_index
    card_name: str | None = None
    pci_bus_id: str | None = None
    resolution: str | None = None

    if device_dir is not None:
        dev: Path | None = device_dir
        pci_bus_id = _read_sysfs_pci_bus(device_dir)
    elif gpu_index == "auto":
        target = resolve_gpu_sysfs_target("auto", drm_root=drm_root)
        dev = target["device_dir"]
        resolved_index = target["sysfs_index"]
        card_name = target["card_name"]
        pci_bus_id = target["pci_bus_id"]
        resolution = target["resolution"]
    else:
        idx = int(gpu_index)
        cards = list_amd_sysfs_cards(drm_root=drm_root)
        if 0 <= idx < len(cards):
            dev = cards[idx]["device_dir"]
            card_name = cards[idx]["card_name"]
            pci_bus_id = cards[idx]["pci_bus_id"]
            resolution = "explicit"
        else:
            dev = None

    if dev is None or not dev.is_dir():
        return None

    vram_used_b = _read_int(dev / "mem_info_vram_used")
    vram_total_b = _read_int(dev / "mem_info_vram_total")
    gpu_busy = _read_int(dev / "gpu_busy_percent")

    power_uw: int | None = None
    temp_mc: int | None = None
    hwmon_root = dev / "hwmon"
    if hwmon_root.is_dir():
        hwmon_dirs = sorted(hwmon_root.glob("hwmon*"))
        if hwmon_dirs:
            hw = hwmon_dirs[0]
            power_uw = _read_int(hw / "power1_average")
            if power_uw is None:
                power_uw = _read_int(hw / "power1_input")
            temp_mc = _read_int(hw / "temp1_input")

    out: dict[str, Any] = {
        "source": "sysfs",
        "gpu_index": resolved_index,
        "vram_used_mib": (
            round(vram_used_b / (1024 * 1024), 2) if vram_used_b is not None else UNAVAILABLE
        ),
        "vram_total_mib": (
            round(vram_total_b / (1024 * 1024), 2) if vram_total_b is not None else UNAVAILABLE
        ),
        "gpu_util_pct": float(gpu_busy) if gpu_busy is not None else UNAVAILABLE,
        "power_w": round(power_uw / 1_000_000.0, 2) if power_uw is not None else UNAVAILABLE,
        "temp_edge_c": round(temp_mc / 1000.0, 2) if temp_mc is not None else UNAVAILABLE,
    }
    if card_name is not None:
        out["card_name"] = card_name
    if pci_bus_id is not None:
        out["pci_bus_id"] = pci_bus_id
    if resolution is not None:
        out["gpu_resolution"] = resolution
    return out


def _parse_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(str(value).strip())
    except ValueError:
        return None


def sample_rocm_smi(gpu_index: int = 0) -> dict[str, Any] | None:
    """Fallback telemetry sample using rocm-smi --json."""
    exe = shutil.which("rocm-smi")
    if not exe:
        return None
    proc = subprocess.run(
        [
            exe,
            "-d",
            str(gpu_index),
            "--showmeminfo",
            "vram",
            "--showuse",
            "--showpower",
            "--showtemp",
            "--json",
        ],
        capture_output=True,
        text=True,
        timeout=5,
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        return None
    try:
        payload = json.loads(proc.stdout)
    except json.JSONDecodeError:
        return None
    card_data = payload.get(f"card{gpu_index}")
    if not isinstance(card_data, dict):
        return None

    vram_used_b = _parse_float(card_data.get("VRAM Total Used Memory (B)"))
    vram_total_b = _parse_float(card_data.get("VRAM Total Memory (B)"))
    util = _parse_float(card_data.get("GPU use (%)"))
    power = _parse_float(
        card_data.get("Average Graphics Package Power (W)")
        or card_data.get("Current Socket Graphics Package Power (W)")
    )
    temp = _parse_float(
        card_data.get("Temperature (Sensor edge) (C)")
        or card_data.get("Temperature (Sensor junction) (C)")
    )
    return {
        "source": "rocm-smi",
        "gpu_index": gpu_index,
        "vram_used_mib": (
            round(vram_used_b / (1024 * 1024), 2) if vram_used_b is not None else UNAVAILABLE
        ),
        "vram_total_mib": (
            round(vram_total_b / (1024 * 1024), 2) if vram_total_b is not None else UNAVAILABLE
        ),
        "gpu_util_pct": util if util is not None else UNAVAILABLE,
        "power_w": round(power, 2) if power is not None else UNAVAILABLE,
        "temp_edge_c": round(temp, 2) if temp is not None else UNAVAILABLE,
    }


def sample_gpu_once(
    gpu_index: int | str = 0,
    *,
    experiment_id: str | None = None,
    phase: str = "measure",
    elapsed_s: float = 0.0,
    device_dir: Path | None = None,
    drm_root: Path | None = None,
) -> dict[str, Any]:
    """Capture one timestamped GPU telemetry record, marking unavailable metrics explicitly."""
    parsed_index = parse_gpu_index_arg(gpu_index)
    sample = sample_sysfs_gpu(gpu_index=parsed_index, device_dir=device_dir, drm_root=drm_root)
    if sample is None and device_dir is None and isinstance(parsed_index, int):
        sample = sample_rocm_smi(gpu_index=parsed_index)
    if sample is None:
        sample = {
            "source": UNAVAILABLE,
            "gpu_index": parsed_index,
            "vram_used_mib": UNAVAILABLE,
            "vram_total_mib": UNAVAILABLE,
            "gpu_util_pct": UNAVAILABLE,
            "power_w": UNAVAILABLE,
            "temp_edge_c": UNAVAILABLE,
        }
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_s": round(elapsed_s, 4),
        "experiment_id": experiment_id,
        "phase": phase,
        **sample,
    }


def summarize_gpu_samples(
    samples: Sequence[dict[str, Any]],
    *,
    configured_interval_s: float | None = None,
    phase: str = "measure",
) -> dict[str, Any]:
    """Aggregate GPU telemetry readings with explicit source, timing, and unavailable lists."""

    def _nums(key: str) -> list[float]:
        out: list[float] = []
        for s in samples:
            val = s.get(key)
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                out.append(float(val))
        return out

    sources = sorted({str(s.get("source", UNAVAILABLE)) for s in samples})
    elapsed_vals = _nums("elapsed_s")
    intervals = [
        round(elapsed_vals[i] - elapsed_vals[i - 1], 4)
        for i in range(1, len(elapsed_vals))
        if elapsed_vals[i] >= elapsed_vals[i - 1]
    ]

    vram_used = _nums("vram_used_mib")
    vram_total = _nums("vram_total_mib")
    util = _nums("gpu_util_pct")
    power = _nums("power_w")
    temp = _nums("temp_edge_c")

    unavailable_metrics = [
        metric for metric in _TRACKED_METRICS if not _nums(metric)
    ]

    return {
        "phase": phase,
        "sources": sources,
        "sample_count": len(samples),
        "started_utc": samples[0].get("timestamp_utc") if samples else None,
        "ended_utc": samples[-1].get("timestamp_utc") if samples else None,
        "configured_interval_s": configured_interval_s,
        "actual_interval_mean_s": (
            round(sum(intervals) / len(intervals), 4) if intervals else None
        ),
        "actual_interval_min_s": min(intervals) if intervals else None,
        "actual_interval_max_s": max(intervals) if intervals else None,
        "unavailable_metrics": unavailable_metrics,
        "vram_used_peak_mib": round(max(vram_used), 2) if vram_used else UNAVAILABLE,
        "vram_used_mean_mib": (
            round(sum(vram_used) / len(vram_used), 2) if vram_used else UNAVAILABLE
        ),
        "vram_total_mib": round(max(vram_total), 2) if vram_total else UNAVAILABLE,
        "gpu_util_mean_pct": round(sum(util) / len(util), 2) if util else UNAVAILABLE,
        "gpu_util_max_pct": round(max(util), 2) if util else UNAVAILABLE,
        "power_mean_w": round(sum(power) / len(power), 2) if power else UNAVAILABLE,
        "power_max_w": round(max(power), 2) if power else UNAVAILABLE,
        "temp_edge_max_c": round(max(temp), 2) if temp else UNAVAILABLE,
    }


class AsyncGpuMonitor:
    """Non-blocking background sampler attached strictly to the timed inference window."""

    def __init__(
        self,
        output_path: Path,
        *,
        experiment_id: str,
        phase: str = "measure",
        gpu_index: int | str = 0,
        interval_s: float = 1.0,
        device_dir: Path | None = None,
    ) -> None:
        self.output_path = output_path
        self.experiment_id = experiment_id
        self.phase = phase
        self.gpu_index = parse_gpu_index_arg(gpu_index)
        self.interval_s = interval_s
        self.device_dir = device_dir
        self.samples: list[dict[str, Any]] = []
        self._stop = asyncio.Event()
        self._task: asyncio.Task[None] | None = None
        self._start = 0.0

    async def _loop(self) -> None:
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        with self.output_path.open("w", encoding="utf-8") as fh:
            while True:
                elapsed = time.perf_counter() - self._start
                rec = await asyncio.to_thread(
                    sample_gpu_once,
                    self.gpu_index,
                    experiment_id=self.experiment_id,
                    phase=self.phase,
                    elapsed_s=elapsed,
                    device_dir=self.device_dir,
                )
                self.samples.append(rec)
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fh.flush()
                if self._stop.is_set():
                    break
                try:
                    await asyncio.wait_for(self._stop.wait(), timeout=self.interval_s)
                except asyncio.TimeoutError:
                    continue

    async def __aenter__(self) -> AsyncGpuMonitor:
        self._start = time.perf_counter()
        self._task = asyncio.create_task(self._loop())
        return self

    async def __aexit__(self, *_: object) -> None:
        self._stop.set()
        if self._task is not None:
            await self._task

    def summary(self) -> dict[str, Any]:
        return summarize_gpu_samples(
            self.samples,
            configured_interval_s=self.interval_s,
            phase=self.phase,
        )
