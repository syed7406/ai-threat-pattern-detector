from __future__ import annotations

from dataclasses import dataclass
from shutil import which
import subprocess
import time
from typing import Dict, Tuple


@dataclass
class TrafficSnapshot:
    ipkts: int
    opkts: int
    ibytes: int
    obytes: int


def _parse_int(token: str) -> int:
    try:
        return int(token)
    except ValueError:
        return 0


def _read_netstat_snapshot() -> TrafficSnapshot:
    process = subprocess.run(
        ["netstat", "-ib"],
        capture_output=True,
        text=True,
        check=True,
    )

    interface_totals: Dict[str, Dict[str, int]] = {}

    for raw_line in process.stdout.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("Name"):
            continue

        parts = line.split()
        if len(parts) < 11:
            continue

        name = parts[0]
        ipkts = _parse_int(parts[4])
        opkts = _parse_int(parts[6])
        ibytes = _parse_int(parts[-2])
        obytes = _parse_int(parts[-1])

        if name not in interface_totals:
            interface_totals[name] = {"ipkts": ipkts, "opkts": opkts, "ibytes": ibytes, "obytes": obytes}
        else:
            interface_totals[name]["ipkts"] = max(interface_totals[name]["ipkts"], ipkts)
            interface_totals[name]["opkts"] = max(interface_totals[name]["opkts"], opkts)
            interface_totals[name]["ibytes"] = max(interface_totals[name]["ibytes"], ibytes)
            interface_totals[name]["obytes"] = max(interface_totals[name]["obytes"], obytes)

    total_ipkts = sum(item["ipkts"] for item in interface_totals.values())
    total_opkts = sum(item["opkts"] for item in interface_totals.values())
    total_ibytes = sum(item["ibytes"] for item in interface_totals.values())
    total_obytes = sum(item["obytes"] for item in interface_totals.values())

    return TrafficSnapshot(
        ipkts=total_ipkts,
        opkts=total_opkts,
        ibytes=total_ibytes,
        obytes=total_obytes,
    )


def live_capture_supported() -> bool:
    return which("netstat") is not None


def capture_live_network_log(capture_seconds: float = 2.0) -> Tuple[Dict[str, float | str], Dict[str, float | str | bool]]:
    if not live_capture_supported():
        raise RuntimeError("Live capture is unavailable because netstat is not installed.")

    safe_window = min(max(float(capture_seconds), 1.0), 8.0)

    start = _read_netstat_snapshot()
    time.sleep(safe_window)
    end = _read_netstat_snapshot()

    delta_ipkts = max(end.ipkts - start.ipkts, 0)
    delta_opkts = max(end.opkts - start.opkts, 0)
    delta_ibytes = max(end.ibytes - start.ibytes, 0)
    delta_obytes = max(end.obytes - start.obytes, 0)

    total_packets = max(delta_ipkts + delta_opkts, 1)
    packet_rate = total_packets / safe_window

    if packet_rate > 800:
        protocol_type = "udp"
        service = "http"
        flag = "S0"
        serror_rate = 0.65
        rerror_rate = 0.2
    elif packet_rate > 300:
        protocol_type = "tcp"
        service = "https"
        flag = "SF"
        serror_rate = 0.2
        rerror_rate = 0.1
    else:
        protocol_type = "tcp"
        service = "dns"
        flag = "SF"
        serror_rate = 0.05
        rerror_rate = 0.03

    log = {
        "duration": safe_window,
        "protocol_type": protocol_type,
        "service": service,
        "flag": flag,
        "src_bytes": float(max(delta_obytes, 1)),
        "dst_bytes": float(max(delta_ibytes, 1)),
        "count": float(total_packets),
        "srv_count": float(max(int(total_packets * 0.7), 1)),
        "serror_rate": serror_rate,
        "rerror_rate": rerror_rate,
    }

    metadata: Dict[str, float | str | bool] = {
        "source": "connected_network_counters",
        "capture_seconds": safe_window,
        "in_packets": float(delta_ipkts),
        "out_packets": float(delta_opkts),
        "in_bytes": float(delta_ibytes),
        "out_bytes": float(delta_obytes),
        "packet_rate_per_sec": float(round(packet_rate, 2)),
        "supported": True,
    }

    return log, metadata
