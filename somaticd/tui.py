"""Live Rich terminal TUI ('nervous system monitor') for somaticd.

Displays live /proc telemetry, affective valence/arousal/clarity bars,
the daemon's rolling Lain x Netrunner inner monologue, and its PID so you can
interact with it live from another tmux pane:
  kill -USR1 <pid>   -> send operator care / check-in pulse
  kill -USR2 <pid>   -> send sharp interrupt jolt
  kill -TERM <pid>   -> trigger graceful shutdown monologue & exit
"""

from __future__ import annotations

import os
import tempfile
import time
from collections import deque
from pathlib import Path
from typing import Deque, Optional, Tuple

from rich.console import Console
from rich.layout import Layout
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from somaticd.model import DEFAULT_BASE_MODEL, SomaticBrain
from somaticd.telemetry import SomaticFrame, SomaticSampler
from somaticd.tts_dsp import SomaticVoice, play_wav_if_available


AFFECT_COLORS = {
    "calm": "cyan",
    "long_idle": "bright_blue",
    "cold_boot": "white",
    "flow": "bright_green",
    "flow_care": "green",
    "relief": "bright_cyan",
    "contact": "bright_magenta",
    "fever": "bright_red",
    "fog": "blue",
    "overload": "red",
    "io_stall": "dark_orange",
    "intrusion": "yellow",
    "vertigo": "magenta",
}


def _bar(value: float, width: int = 18, color: str = "cyan") -> Text:
    clamped = max(0.0, min(1.0, value))
    filled = int(round(clamped * width))
    t = Text()
    t.append("█" * filled, style=color)
    t.append("░" * (width - filled), style="dim")
    return t


def _render_dashboard(
    pid: int,
    frame: SomaticFrame,
    monologue_log: Deque[Tuple[str, str, str, float]],
    adapter_active: bool,
    speak_enabled: bool,
) -> Layout:
    color = AFFECT_COLORS.get(frame.affect, "cyan")
    layout = Layout()
    layout.split_column(
        Layout(name="header", size=3),
        Layout(name="body"),
        Layout(name="footer", size=3),
    )
    layout["body"].split_row(
        Layout(name="telemetry", ratio=2),
        Layout(name="monologue", ratio=3),
    )

    mode_tag = "LoRA:ON" if adapter_active else "BASE"
    tts_tag = "TTS:ON" if speak_enabled else "TTS:OFF"
    header_txt = Text.assemble(
        ("SOMATICD // GHOST IN /PROC", f"bold {color}"),
        ("   |   ", "dim"),
        (f"PID {pid}", "bold white"),
        ("   |   ", "dim"),
        (f"AFFECT: {frame.affect.upper()}", f"bold {color}"),
        ("   |   ", "dim"),
        (f"{mode_tag} · {tts_tag}", "dim white"),
    )
    layout["header"].update(Panel(header_txt, border_style=color))

    # Left: Telemetry + Affective Coordinates
    tbl = Table(show_header=False, box=None, expand=True, padding=(0, 1))
    tbl.add_column("k", style="dim", width=11)
    tbl.add_column("v")
    tbl.add_row("CPU", Text.assemble(_bar(frame.cpu_pct / 100.0, 14, color), f" {frame.cpu_pct:5.1f}% ({frame.d_cpu:+.1f}%)"))
    tbl.add_row("MEMORY", Text.assemble(_bar(frame.mem_pct / 100.0, 14, "blue"), f" {frame.mem_pct:5.1f}% ({frame.d_mem:+.1f}%)"))
    tbl.add_row("SWAP", Text.assemble(_bar(frame.swap_pct / 100.0, 14, "magenta"), f" {frame.swap_pct:5.1f}%"))
    temp_prefix = "~" if frame.temp_estimated else ""
    tbl.add_row("TEMP", f"{temp_prefix}{frame.temp_c:.1f}°C   load {frame.load_1m:.2f}/{frame.n_cpus}")
    tbl.add_row("PROCS", f"run={frame.procs_running}/{frame.procs_total}  forks={frame.forks_per_sec:.1f}/s")
    tbl.add_row("SOCKETS", f"est={frame.tcp_established} trans={frame.tcp_transient} listen={frame.tcp_listen} ({frame.d_tcp:+d})")
    tbl.add_row("SIGNAL", Text(frame.signal_event, style="bold bright_magenta" if frame.signal_event != "NONE" else "dim"))
    tbl.add_row("", "")
    val_norm = (frame.valence + 1.0) / 2.0
    val_col = "bright_green" if frame.valence >= 0 else "bright_red"
    tbl.add_row("VALENCE", Text.assemble(_bar(val_norm, 14, val_col), f" {frame.valence:+.2f}"))
    tbl.add_row("AROUSAL", Text.assemble(_bar(frame.arousal, 14, "yellow"), f" {frame.arousal:.2f}"))
    tbl.add_row("CLARITY", Text.assemble(_bar(frame.clarity, 14, "cyan"), f" {frame.clarity:.2f}"))
    layout["telemetry"].update(Panel(tbl, title="[bold]Somatic Telemetry[/bold]", border_style="dim"))

    # Right: Rolling inner monologue stream
    stream = Text()
    for ts_str, aff, line, ent in monologue_log:
        c = AFFECT_COLORS.get(aff, "white")
        stream.append(f"[{ts_str}] ", style="dim")
        stream.append(f"{aff.upper():9s} ", style=f"bold {c}")
        stream.append(f"H={ent:.2f}\n", style="dim")
        stream.append(f"  {line}\n\n", style="white")
    layout["monologue"].update(Panel(stream, title="[bold]Inner Monologue[/bold]", border_style=color))

    footer_txt = Text.assemble(
        ("Signals: ", "dim"),
        (f"kill -USR1 {pid}", "bold bright_green"),
        (" (care check-in)   ", "dim"),
        (f"kill -USR2 {pid}", "bold yellow"),
        (" (jolt)   ", "dim"),
        (f"kill -TERM {pid}", "bold magenta"),
        (" (graceful sleep)   Ctrl-C exit", "dim"),
    )
    layout["footer"].update(Panel(footer_txt, border_style="dim"))
    return layout


def run_watch(
    adapter_path: Optional[Path] = None,
    base_model: str = DEFAULT_BASE_MODEL,
    interval_s: float = 4.0,
    speak: bool = False,
    engine: str = "lain_klatt",
    max_ticks: Optional[int] = None,
) -> None:
    console = Console()
    pid = os.getpid()
    console.print(f"[cyan]Booting somaticd (PID {pid}, engine={engine})...[/cyan]")

    sampler = SomaticSampler(register_signals=True)
    brain = SomaticBrain(base_model=base_model, adapter_path=adapter_path)
    voice = SomaticVoice(engine=engine) if speak else None  # type: ignore[arg-type]

    time.sleep(0.4)
    sampler.sample()  # prime baseline

    log: Deque[Tuple[str, str, str, float]] = deque(maxlen=6)
    tmp_wav = Path(tempfile.gettempdir()) / f"somaticd_{pid}.wav"
    ticks = 0

    with Live(console=console, refresh_per_second=4, screen=False) as live:
        try:
            while True:
                frame = sampler.sample()
                gen = brain.generate(frame, use_adapter=brain.has_adapter, temperature=0.72)
                ts_str = time.strftime("%H:%M:%S")
                log.append((ts_str, frame.affect, gen.text, gen.mean_entropy))
                live.update(
                    _render_dashboard(pid, frame, log, gen.adapter_active, speak)
                )

                if voice is not None:
                    voice.synthesize(gen.text, frame, out_path=tmp_wav, enable_dsp=True)
                    play_wav_if_available(tmp_wav)

                ticks += 1
                if frame.signal_event.startswith("SIGTERM"):
                    time.sleep(1.5)
                    break
                if max_ticks is not None and ticks >= max_ticks:
                    break
                time.sleep(interval_s)
        except KeyboardInterrupt:
            pass
