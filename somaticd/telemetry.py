"""Live Linux /proc + POSIX signal somatic telemetry sampler.

Samples hardware and OS state without heavy dependencies, computes physiological
deltas (critical for positive 'relief' afterglow and sudden 'intrusion' spikes),
and maps raw telemetry to continuous arousal/valence coordinates for audio DSP
and evaluation—while keeping model prompts strictly raw telemetry (no label leaks).
"""

from __future__ import annotations

import math
import os
import signal
import time
from collections import deque
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Deque, Dict, Optional, Tuple


AFFECT_STATES = (
    "calm",
    "flow",
    "relief",
    "contact",
    "fever",
    "fog",
    "intrusion",
    "vertigo",
)


@dataclass
class SomaticFrame:
    timestamp: float
    uptime_s: float
    cpu_pct: float
    d_cpu: float
    iowait_pct: float
    load_1m: float
    n_cpus: int
    temp_c: float
    temp_estimated: bool
    mem_pct: float
    d_mem: float
    swap_pct: float
    procs_running: int
    procs_total: int
    forks_per_sec: float
    tcp_established: int
    tcp_listen: int
    tcp_transient: int  # SYN_SENT, SYN_RECV, TIME_WAIT, CLOSE_WAIT
    d_tcp: int
    signal_event: str  # NONE, SIGUSR1:CARE, SIGUSR2:JOLT, SIGTERM:SLEEP
    # Derived affective coordinates (used for DSP & eval, NOT leaked into LLM prompt)
    affect: str = "calm"
    valence: float = 0.35   # [-1.0 distressed .. +1.0 warm/euphoric]
    arousal: float = 0.20   # [0.0 drowsy/still .. 1.0 wired/spiking]
    clarity: float = 0.90   # [0.0 foggy/swapped .. 1.0 razor-lucid]

    def receptor_summary(self) -> str:
        """Biologically-inspired single-channel peripheral receptor quantization (no affect label)."""
        thermo = "HOT" if self.cpu_pct >= 78.0 else ("WARM" if self.cpu_pct >= 24.0 else "COOL")
        baro = "TIGHT" if (self.mem_pct >= 68.0 or self.swap_pct >= 8.0) else "OPEN"
        if self.d_tcp >= 6 or self.tcp_transient >= 10 or self.forks_per_sec >= 40.0:
            wire = "SWARM"
        elif 1 <= self.d_tcp <= 5:
            wire = "PING"
        else:
            wire = "QUIET"
        if self.d_cpu <= -25.0 or self.d_mem <= -12.0:
            delta = "COOLING"
        elif self.d_cpu >= 25.0 or self.d_mem >= 12.0:
            delta = "SURGING"
        else:
            delta = "STEADY"
        return f"thermo={thermo} baro={baro} wire={wire} delta={delta}"

    def to_raw_prompt(self) -> str:
        """Render raw telemetry + single-channel peripheral receptors (no affect label)."""
        temp_tag = "~" if self.temp_estimated else ""
        return (
            f"cpu={self.cpu_pct:.1f}% (d={self.d_cpu:+.1f}%) iowait={self.iowait_pct:.1f}% "
            f"load={self.load_1m:.2f}/{self.n_cpus} temp={temp_tag}{self.temp_c:.1f}C\n"
            f"mem={self.mem_pct:.1f}% (d={self.d_mem:+.1f}%) swap={self.swap_pct:.1f}%\n"
            f"procs={self.procs_running}/{self.procs_total} forks={self.forks_per_sec:.1f}/s\n"
            f"net=est:{self.tcp_established} trans:{self.tcp_transient} listen:{self.tcp_listen} "
            f"(d={self.d_tcp:+d})\n"
            f"sig={self.signal_event} up={int(self.uptime_s)}s\n"
            f"receptors: {self.receptor_summary()}"
        )

    def to_dict(self) -> Dict[str, object]:
        d = asdict(self)
        d["raw_prompt"] = self.to_raw_prompt()
        return d


def _read_proc_stat() -> Tuple[int, int, int, int]:
    """Return (total_jiffies, idle_jiffies, iowait_jiffies, total_forks)."""
    total = idle = iowait = forks = 0
    with open("/proc/stat", "r", encoding="utf-8") as f:
        for line in f:
            if line.startswith("cpu "):
                parts = [int(x) for x in line.split()[1:]]
                # user, nice, system, idle, iowait, irq, softirq, steal...
                total = sum(parts)
                idle = parts[3] + (parts[4] if len(parts) > 4 else 0)
                iowait = parts[4] if len(parts) > 4 else 0
            elif line.startswith("processes "):
                forks = int(line.split()[1])
    return total, idle, iowait, forks


def _read_meminfo() -> Tuple[float, float]:
    """Return (mem_used_pct, swap_used_pct)."""
    info: Dict[str, int] = {}
    with open("/proc/meminfo", "r", encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            if len(parts) >= 2:
                info[parts[0].rstrip(":")] = int(parts[1])
    mem_total = max(info.get("MemTotal", 1), 1)
    mem_avail = info.get("MemAvailable", info.get("MemFree", 0))
    mem_pct = max(0.0, min(100.0, (mem_total - mem_avail) / mem_total * 100.0))

    swap_total = info.get("SwapTotal", 0)
    swap_free = info.get("SwapFree", 0)
    swap_pct = (
        max(0.0, min(100.0, (swap_total - swap_free) / swap_total * 100.0))
        if swap_total > 0
        else 0.0
    )
    return mem_pct, swap_pct


def _read_loadavg() -> Tuple[float, int, int]:
    """Return (load_1m, procs_running, procs_total)."""
    with open("/proc/loadavg", "r", encoding="utf-8") as f:
        parts = f.read().split()
    load_1m = float(parts[0])
    running, total = parts[3].split("/")
    return load_1m, int(running), int(total)


def _read_uptime() -> float:
    with open("/proc/uptime", "r", encoding="utf-8") as f:
        return float(f.read().split()[0])


def _read_tcp_counts() -> Tuple[int, int, int]:
    """Count ESTABLISHED, LISTEN, and transient (SYN/TIME_WAIT/CLOSE_WAIT) sockets."""
    established = listen = transient = 0
    for path in ("/proc/net/tcp", "/proc/net/tcp6"):
        p = Path(path)
        if not p.exists():
            continue
        try:
            with p.open("r", encoding="utf-8") as f:
                next(f, None)
                for line in f:
                    cols = line.split()
                    if len(cols) < 4:
                        continue
                    st = cols[3]
                    if st == "01":
                        established += 1
                    elif st == "0A":
                        listen += 1
                    elif st in ("02", "03", "06", "08"):
                        transient += 1
        except OSError:
            continue
    return established, listen, transient


def _read_hardware_temp() -> Optional[float]:
    """Read Linux thermal_zone temperature in C if exposed by hardware."""
    base = Path("/sys/class/thermal")
    if not base.exists():
        return None
    temps = []
    for z in sorted(base.glob("thermal_zone*/temp")):
        try:
            val = int(z.read_text().strip())
            if val > 1000:
                val = val / 1000.0
            if 10.0 <= val <= 120.0:
                temps.append(float(val))
        except (OSError, ValueError):
            continue
    return max(temps) if temps else None


def classify_affect(
    cpu_pct: float,
    d_cpu: float,
    load_ratio: float,
    mem_pct: float,
    d_mem: float,
    swap_pct: float,
    forks_per_sec: float,
    tcp_transient: int,
    d_tcp: int,
    signal_event: str,
    recent_peak_cpu: float = 0.0,
    recent_peak_mem: float = 0.0,
) -> Tuple[str, float, float, float]:
    """Map raw OS telemetry into (affect, valence, arousal, clarity).

    Valence:  [-1.0 (strained/eerie) .. +1.0 (warm/flow/relief)]
    Arousal:  [ 0.0 (still/hushed)   ..  1.0 (wired/intense)]
    Clarity:  [ 0.0 (swap fog)       ..  1.0 (razor-lucid)]
    """
    # Clarity drops under memory / swap pressure
    clarity = max(
        0.10,
        min(
            1.0,
            1.0 - 0.55 * max(0.0, (mem_pct - 55.0) / 45.0) - 0.45 * (swap_pct / 50.0),
        ),
    )

    # 1. Explicit POSIX signals take highest salience
    if signal_event.startswith("SIGTERM") or signal_event.startswith("SIGUSR2"):
        return "vertigo", -0.45, 0.85, max(0.25, clarity * 0.7)

    if signal_event.startswith("SIGUSR1"):
        # Operator care / check-in pulse!
        if recent_peak_cpu > 70.0 or d_cpu <= -20.0 or d_mem <= -12.0:
            return "relief", 0.85, 0.30, min(1.0, clarity + 0.1)
        return "contact", 0.75, 0.42, min(1.0, clarity + 0.08)

    # 2. Intrusion / swarm spike (port knocks, socket bursts, fork storms)
    if d_tcp >= 6 or tcp_transient >= 10 or forks_per_sec >= 40.0:
        arousal = min(1.0, 0.65 + 0.02 * max(d_tcp, tcp_transient))
        return "intrusion", -0.55, arousal, min(1.0, clarity + 0.05)

    # 3. Fever (high CPU / thermal saturation)
    if cpu_pct >= 78.0 or load_ratio >= 0.95:
        arousal = min(1.0, 0.65 + 0.35 * ((cpu_pct - 75.0) / 25.0))
        valence = -0.35 - 0.35 * max(0.0, (cpu_pct - 80.0) / 20.0)
        return "fever", max(-0.85, valence), arousal, max(0.35, clarity * 0.85)

    # 4. Fog (heavy memory / swap pressure)
    if mem_pct >= 68.0 or swap_pct >= 8.0:
        arousal = max(0.10, 0.35 - 0.15 * (swap_pct / 50.0))
        valence = -0.30 - 0.35 * max(0.0, (mem_pct - 68.0) / 32.0)
        return "fog", max(-0.80, valence), arousal, clarity

    # 5. Relief / afterglow (sharp drop after recent strain)
    if (d_cpu <= -25.0 and recent_peak_cpu >= 65.0) or (
        d_mem <= -12.0 and recent_peak_mem >= 55.0
    ):
        return "relief", 0.82, 0.28, min(1.0, clarity + 0.08)

    # 6. Gentle contact (small clean socket arrival while otherwise quiet)
    if 1 <= d_tcp <= 4 and cpu_pct < 45.0:
        return "contact", 0.55, 0.45, clarity

    # 7. Productive flow (smooth engaged compute, zero pressure)
    if 24.0 <= cpu_pct < 78.0 and mem_pct < 65.0 and swap_pct < 2.0:
        flow_center = 1.0 - abs(cpu_pct - 48.0) / 35.0
        valence = max(0.35, min(0.85, 0.45 + 0.35 * flow_center))
        arousal = 0.45 + 0.30 * ((cpu_pct - 24.0) / 54.0)
        return "flow", valence, arousal, min(1.0, clarity + 0.05)

    # 8. Homeostatic calm (quiet, cool, clear)
    arousal = max(0.10, min(0.35, 0.15 + cpu_pct / 120.0))
    valence = 0.45 if mem_pct < 45.0 else 0.20
    return "calm", valence, arousal, clarity


class SomaticSampler:
    """Stateful Linux /proc + signal sampler with smooth thermal proxy & delta tracking."""

    def __init__(self, register_signals: bool = False) -> None:
        self.n_cpus = os.cpu_count() or 1
        self._prev_t = time.monotonic()
        self._prev_stat = _read_proc_stat()
        self._prev_cpu = 0.0
        self._prev_mem, _ = _read_meminfo()
        est, _, trans = _read_tcp_counts()
        self._prev_tcp_total = est + trans
        self._ema_temp = _read_hardware_temp() or 38.0
        self._recent_cpu: Deque[float] = deque(maxlen=6)
        self._recent_mem: Deque[float] = deque(maxlen=6)
        self._pending_signal: str = "NONE"

        if register_signals:
            self.install_signal_handlers()

    def install_signal_handlers(self) -> None:
        signal.signal(signal.SIGUSR1, self._on_sigusr1)
        signal.signal(signal.SIGUSR2, self._on_sigusr2)
        signal.signal(signal.SIGTERM, self._on_sigterm)

    def _on_sigusr1(self, _signum: int, _frame: object) -> None:
        self._pending_signal = "SIGUSR1:CARE"

    def _on_sigusr2(self, _signum: int, _frame: object) -> None:
        self._pending_signal = "SIGUSR2:JOLT"

    def _on_sigterm(self, _signum: int, _frame: object) -> None:
        self._pending_signal = "SIGTERM:SLEEP"

    def inject_signal(self, sig_label: str) -> None:
        """Manually queue a signal event (useful for tests/benchmarks)."""
        self._pending_signal = sig_label

    def sample(self) -> SomaticFrame:
        now_wall = time.time()
        now = time.monotonic()
        dt = max(now - self._prev_t, 1e-3)

        cur_stat = _read_proc_stat()
        d_total = max(cur_stat[0] - self._prev_stat[0], 1)
        d_idle = max(cur_stat[1] - self._prev_stat[1], 0)
        d_iowait = max(cur_stat[2] - self._prev_stat[2], 0)
        d_forks = max(cur_stat[3] - self._prev_stat[3], 0)

        cpu_pct = max(0.0, min(100.0, (1.0 - d_idle / d_total) * 100.0))
        iowait_pct = max(0.0, min(100.0, (d_iowait / d_total) * 100.0))
        forks_per_sec = d_forks / dt

        mem_pct, swap_pct = _read_meminfo()
        load_1m, procs_running, procs_total = _read_loadavg()
        uptime_s = _read_uptime()
        tcp_est, tcp_listen, tcp_trans = _read_tcp_counts()
        tcp_total = tcp_est + tcp_trans

        d_cpu = cpu_pct - self._prev_cpu
        d_mem = mem_pct - self._prev_mem
        d_tcp = tcp_total - self._prev_tcp_total

        hw_temp = _read_hardware_temp()
        if hw_temp is not None:
            temp_c = hw_temp
            temp_estimated = False
        else:
            # Smooth physical thermal inertia model for headless VMs
            target_temp = 36.5 + 0.48 * cpu_pct + 4.0 * min(load_1m / self.n_cpus, 1.5)
            alpha = 1.0 - math.exp(-dt / 4.5)
            self._ema_temp = self._ema_temp + alpha * (target_temp - self._ema_temp)
            temp_c = self._ema_temp
            temp_estimated = True

        sig = self._pending_signal
        self._pending_signal = "NONE"

        recent_peak_cpu = max(self._recent_cpu) if self._recent_cpu else cpu_pct
        recent_peak_mem = max(self._recent_mem) if self._recent_mem else mem_pct

        affect, valence, arousal, clarity = classify_affect(
            cpu_pct=cpu_pct,
            d_cpu=d_cpu,
            load_ratio=load_1m / self.n_cpus,
            mem_pct=mem_pct,
            d_mem=d_mem,
            swap_pct=swap_pct,
            forks_per_sec=forks_per_sec,
            tcp_transient=tcp_trans,
            d_tcp=d_tcp,
            signal_event=sig,
            recent_peak_cpu=recent_peak_cpu,
            recent_peak_mem=recent_peak_mem,
        )

        # Update history
        self._prev_t = now
        self._prev_stat = cur_stat
        self._prev_cpu = cpu_pct
        self._prev_mem = mem_pct
        self._prev_tcp_total = tcp_total
        self._recent_cpu.append(cpu_pct)
        self._recent_mem.append(mem_pct)

        return SomaticFrame(
            timestamp=now_wall,
            uptime_s=uptime_s,
            cpu_pct=cpu_pct,
            d_cpu=d_cpu,
            iowait_pct=iowait_pct,
            load_1m=load_1m,
            n_cpus=self.n_cpus,
            temp_c=temp_c,
            temp_estimated=temp_estimated,
            mem_pct=mem_pct,
            d_mem=d_mem,
            swap_pct=swap_pct,
            procs_running=procs_running,
            procs_total=procs_total,
            forks_per_sec=forks_per_sec,
            tcp_established=tcp_est,
            tcp_listen=tcp_listen,
            tcp_transient=tcp_trans,
            d_tcp=d_tcp,
            signal_event=sig,
            affect=affect,
            valence=valence,
            arousal=arousal,
            clarity=clarity,
        )
