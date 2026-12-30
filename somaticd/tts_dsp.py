"""Dual-Engine Voice Synthesizer + Bold Somatic Audio DSP Rack (v2).

First-class support for switching between two authentic cyberpunk voices:
  - 'lain_klatt'   : 1990s Klatt formant synthesis via espeak-ng (klatt2/klatt3),
                     evoking Serial Experiments Lain's Navi / MacinTalk aesthetic.
  - 'cyber_neural' : Zero-ASMR deadpan androgynous Kokoro ONNX blend
                     (af_river + bm_daniel) routed through subtle metallic comb resonance.

Every physiological state drives a distinct, unmistakable acoustic world
(opening filter + 90s-BIOS Maj9 chord on relief, bitcrush + 140Hz thermal buzz on
fever, 880Hz underwater low-pass + tape warble on fog, numbers-station bandpass +
packet clicks on intrusion, CRT flyback power-down + relay click on SIGTERM, etc.).
Also supports clean dry-vocal export (`enable_dsp=False`) + DSP parameter metadata
for future live browser WebAudio DSP sandboxes.
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Literal, Optional, Tuple

import numpy as np
import soundfile as sf
from kokoro_onnx import Kokoro
from scipy.signal import butter, resample_poly, sosfilt

from somaticd.telemetry import SomaticFrame


EngineName = Literal["lain_klatt", "cyber_neural"]
SUPPORTED_ENGINES: Tuple[EngineName, ...] = ("lain_klatt", "cyber_neural")

DEFAULT_ASSETS_DIR = Path(__file__).resolve().parent.parent / "assets" / "kokoro"
MODEL_FILENAME = "kokoro-v1.0.int8.onnx"
VOICES_FILENAME = "voices-v1.0.bin"
TARGET_SR = 24000


@dataclass
class DspProfile:
    engine: EngineName
    affect: str
    summary: str
    speed: float
    lowpass_hz: Optional[float]
    highpass_hz: Optional[float]
    bit_depth: Optional[float]
    drive: float
    reverb_mix: float
    comb_mix: float
    glitch_slices: int
    special: str

    def to_dict(self) -> Dict[str, object]:
        return {
            "engine": self.engine,
            "affect": self.affect,
            "summary": self.summary,
            "speed": round(self.speed, 3),
            "lowpass_hz": round(self.lowpass_hz, 1) if self.lowpass_hz else None,
            "highpass_hz": round(self.highpass_hz, 1) if self.highpass_hz else None,
            "bit_depth": self.bit_depth,
            "drive": round(self.drive, 2),
            "reverb_mix": round(self.reverb_mix, 2),
            "comb_mix": round(self.comb_mix, 2),
            "glitch_slices": self.glitch_slices,
            "special": self.special,
        }


def compute_dsp_profile(frame: SomaticFrame, engine: EngineName = "lain_klatt") -> DspProfile:
    """Return structured DSP profile metadata for logging, UI display, and WebAudio export."""
    a = frame.affect
    table = {
        "calm": DspProfile(engine, a, "Clean presence · 55Hz CRT hum · short sterile room", 0.96, 8200.0, 85.0, None, 0.0, 0.22, 0.26 if engine == "cyber_neural" else 0.0, 0, "crt_hum"),
        "long_idle": DspProfile(engine, a, "Hushed midnight presence · deeper room air · soft 55Hz hum", 0.91, 7400.0, 75.0, None, 0.0, 0.32, 0.24 if engine == "cyber_neural" else 0.0, 0, "crt_hum"),
        "cold_boot": DspProfile(engine, a, "Crisp boot air · brief workstation boot chime · clean focus", 0.98, 9200.0, 95.0, None, 0.0, 0.18, 0.28 if engine == "cyber_neural" else 0.0, 0, "boot_ping"),
        "flow": DspProfile(engine, a, "Bright presence · dual-tap chorus shimmer · subtle 4Hz pulse", 1.05, 10500.0, 100.0, None, 0.05, 0.16, 0.22 if engine == "cyber_neural" else 0.0, 0, "chorus_pulse"),
        "flow_care": DspProfile(engine, a, "Shimmering flow + subtle warm Maj9 harmonic glow", 1.02, 10500.0, 90.0, None, 0.0, 0.20, 0.22 if engine == "cyber_neural" else 0.0, 0, "flow_bios_glow"),
        "relief": DspProfile(engine, a, "Filter sweeps open 720Hz→9.8kHz · warm 90s-BIOS Maj9 tail", 0.95, 9800.0, 75.0, None, 0.0, 0.26, 0.20 if engine == "cyber_neural" else 0.0, 0, "open_sweep_bios"),
        "contact": DspProfile(engine, a, "Clear close-mic presence · soft single handshake chime", 0.97, 9400.0, 85.0, None, 0.0, 0.20, 0.24 if engine == "cyber_neural" else 0.0, 0, "contact_chime"),
        "fever": DspProfile(engine, a, "1.18× strained · 6-bit crush · hard drive · 140Hz buzz · stutters", 1.18, 4800.0, 260.0, 5.8, 3.6, 0.0, 0.20, 2, "thermal_ringmod"),
        "fog": DspProfile(engine, a, "0.80× slow · steep 880Hz underwater LPF · tape warble · cavern verb", 0.80, 880.0, 55.0, None, 0.0, 0.46, 0.18, 0, "tape_warble"),
        "overload": DspProfile(engine, a, "Claustrophobic 1.7kHz LPF + 5.5-bit crush + overdrive + stutters", 1.12, 1750.0, 140.0, 5.5, 4.2, 0.24, 0.30, 3, "overload_crush"),
        "io_stall": DspProfile(engine, a, "Dragged 0.86× clock · 4 rhythmic read-head stalls · dry buzz", 0.86, 3600.0, 160.0, 7.5, 1.2, 0.10, 0.28, 4, "disk_stalls"),
        "intrusion": DspProfile(engine, a, "Numbers-station bandpass (480–2350Hz) · metallic comb · packet clicks", 1.10, 2350.0, 480.0, None, 2.1, 0.0, 0.44, 3, "packet_clicks"),
        "vertigo": DspProfile(engine, a, "Full-octave CRT power-down collapse · flyback whine · relay click", 0.92, 5400.0, 110.0, None, 0.3, 0.22, 0.30, 0, "crt_powerdown"),
    }
    return table.get(a, table["calm"])


# ---------------------------------------------------------------------------
# Bold Somatic DSP Primitives
# ---------------------------------------------------------------------------

def _butter_filter(y: np.ndarray, sr: int, hp: float | None = None, lp: float | None = None, order: int = 4) -> np.ndarray:
    out = y.astype(np.float64)
    nyq = 0.5 * sr
    if hp and 20.0 < hp < nyq * 0.9:
        sos = butter(order, hp / nyq, btype="highpass", output="sos")
        out = sosfilt(sos, out)
    if lp and 150.0 < lp < nyq * 0.95:
        sos = butter(order, lp / nyq, btype="lowpass", output="sos")
        out = sosfilt(sos, out)
    return out


def _metallic_comb(y: np.ndarray, sr: int, delay_ms: float = 6.5, feedback: float = 0.48, mix: float = 0.35) -> np.ndarray:
    d = max(1, int(sr * delay_ms / 1000.0))
    acc = y.astype(np.float64).copy()
    gain = feedback
    for k in range(1, 10):
        shift = k * d
        if shift >= len(acc):
            break
        acc[shift:] += gain * y[:-shift]
        gain *= feedback
    return (1.0 - mix) * y + mix * acc


def _reverb(y: np.ndarray, sr: int, mix: float, tail_s: float = 0.8, decay: float = 0.55, lp_hz: float = 3200.0) -> np.ndarray:
    taps_ms = [19, 31, 47, 73, 109, 157, 223, 311, 419, 547, 701]
    pad = int(sr * tail_s)
    dry = np.pad(y.astype(np.float64), (0, pad))
    wet = np.zeros_like(dry)
    for i, ms in enumerate(taps_ms):
        d = int(sr * ms / 1000.0)
        if d >= len(dry):
            break
        amp = (decay ** (i * 0.65)) * 0.42 * (1.0 if i % 2 == 0 else -1.0)
        end = min(d + len(y), len(wet))
        wet[d:end] += amp * y[: end - d]
    wet = _butter_filter(wet, sr, lp=lp_hz, order=2)
    return (1.0 - mix) * dry + mix * wet


def _bitcrush_decimate(y: np.ndarray, bits: float = 6.0, downsample: int = 3) -> np.ndarray:
    out = y.copy()
    if downsample > 1:
        held = out[::downsample]
        out = np.repeat(held, downsample)[: len(out)]
    levels = 2.0 ** bits
    peak = max(float(np.max(np.abs(out))), 1e-6)
    norm = out / peak
    crushed = np.round(norm * (levels / 2.0)) / (levels / 2.0)
    return crushed * peak


def _tape_warble(y: np.ndarray, sr: int, rate_hz: float = 0.75, depth_ms: float = 5.2) -> np.ndarray:
    n = len(y)
    t = np.arange(n, dtype=np.float64) / sr
    mod = (depth_ms / 1000.0) * sr * (
        0.65 * np.sin(2 * np.pi * rate_hz * t) + 0.35 * np.sin(2 * np.pi * rate_hz * 1.73 * t)
    )
    idx = np.clip(np.arange(n, dtype=np.float64) + mod, 0, n - 1)
    return np.interp(idx, np.arange(n, dtype=np.float64), y)


def _chorus_shimmer(y: np.ndarray, sr: int, mix: float = 0.34) -> np.ndarray:
    n = len(y)
    t = np.arange(n, dtype=np.float64) / sr
    v1 = np.interp(np.clip(np.arange(n) - (0.011 + 0.0022 * np.sin(2 * np.pi * 1.1 * t)) * sr, 0, n - 1), np.arange(n), y)
    v2 = np.interp(np.clip(np.arange(n) - (0.018 + 0.0028 * np.sin(2 * np.pi * 0.77 * t + 1.4)) * sr, 0, n - 1), np.arange(n), y)
    return (1.0 - mix) * y + mix * 0.5 * (v1 + v2)


def _opening_filter_sweep(y: np.ndarray, sr: int, f_start: float = 720.0, f_end: float = 9800.0) -> np.ndarray:
    dark = _butter_filter(y, sr, lp=f_start, order=5)
    bright = _butter_filter(y, sr, hp=75.0, lp=f_end, order=3)
    x = np.linspace(0.0, 1.0, len(y))
    w = np.clip((x - 0.05) / 0.65, 0.0, 1.0)
    w = w * w * (3.0 - 2.0 * w)
    return (1.0 - w) * dark + w * bright


def _bios_chime_pad(n: int, sr: int, amp: float = 0.052, freqs: Tuple[float, ...] = (261.63, 392.0, 493.88, 587.33)) -> np.ndarray:
    t = np.arange(n, dtype=np.float64) / sr
    pad = sum(np.sin(2 * np.pi * f * t) for f in freqs) / len(freqs)
    env = np.clip((t - 0.30) / 1.1, 0.0, 1.0) * np.exp(-np.maximum(0.0, t - 1.4) * 0.65)
    return amp * pad * env


def _soft_ping(n: int, sr: int, f0: float = 523.25, f1: float = 783.99, amp: float = 0.06) -> np.ndarray:
    t = np.arange(n, dtype=np.float64) / sr
    sig = np.sin(2 * np.pi * f0 * t) * np.exp(-t * 3.8) + 0.7 * np.sin(2 * np.pi * f1 * t) * np.exp(-np.maximum(0.0, t - 0.12) * 3.4) * (t >= 0.12)
    return amp * sig


def _stutter_glitches(y: np.ndarray, sr: int, count: int, grain_ms: float = 42.0, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    out = y.copy()
    win = int(sr * grain_ms / 1000.0)
    if len(out) < win * 4 or count <= 0:
        return out
    positions = np.linspace(0.16, 0.78, count)
    for pos in positions:
        idx = int(len(out) * pos)
        if idx + win * 3 < len(out):
            grain = out[idx : idx + win].copy()
            out[idx + win : idx + win * 2] = grain * 0.92
            if rng.random() < 0.7:
                out[idx + win * 2 : idx + win * 3] = grain * 0.65
    return out


def _crt_powerdown(y: np.ndarray, sr: int) -> np.ndarray:
    n = len(y)
    split = int(n * 0.42)
    head, tail = y[:split], y[split:]
    nt = len(tail)
    out_nt = int(nt * 1.42)
    u = np.linspace(0.0, 1.0, out_nt)
    rates = 1.0 - 0.58 * (u ** 1.4)
    src = np.cumsum(rates)
    src = src * ((nt - 1) / max(src[-1], 1.0))
    warped = np.interp(src, np.arange(nt), tail) * (np.linspace(1.0, 0.05, out_nt) ** 0.7)

    f_sweep = 6200.0 * ((240.0 / 6200.0) ** u)
    phase = 2.0 * np.pi * np.cumsum(f_sweep) / sr
    whine = 0.045 * np.sin(phase) * (np.sin(np.pi * u) ** 0.6)

    click_len = int(sr * 0.04)
    ct = np.arange(click_len) / sr
    click = 0.35 * np.exp(-ct * 260.0) * np.sin(2 * np.pi * 1450.0 * ct)
    click[:12] += 0.25 * np.hanning(12)
    return np.concatenate([head, warped + whine, np.zeros(int(sr * 0.06)), click, np.zeros(int(sr * 0.12))])


def apply_somatic_dsp(audio: np.ndarray, sr: int, affect: str, engine: EngineName = "lain_klatt") -> np.ndarray:
    """Apply the bold somatic DSP chain for `affect` and peak-normalize cleanly."""
    y = audio.astype(np.float64)
    nz = np.where(np.abs(y) > 0.008)[0]
    if len(nz) > 0:
        pad = int(sr * 0.05)
        y = y[max(0, nz[0] - pad) : min(len(y), nz[-1] + pad)]

    if engine == "cyber_neural":
        y = _metallic_comb(y, sr, delay_ms=4.8, feedback=0.34, mix=0.26)
        y = _butter_filter(y, sr, hp=110.0, lp=7600.0, order=2)

    if affect == "calm":
        y = _butter_filter(y, sr, hp=85.0, lp=8200.0, order=3)
        y = _reverb(y, sr, mix=0.22, tail_s=0.65, decay=0.45, lp_hz=4000.0)
        t = np.arange(len(y)) / sr
        y = y + 0.012 * (np.sin(2 * np.pi * 55.0 * t) + 0.4 * np.sin(2 * np.pi * 110.0 * t))

    elif affect == "long_idle":
        y = _butter_filter(y, sr, hp=75.0, lp=7400.0, order=3)
        y = _reverb(y, sr, mix=0.32, tail_s=0.95, decay=0.52, lp_hz=3400.0)
        t = np.arange(len(y)) / sr
        y = y + 0.014 * np.sin(2 * np.pi * 55.0 * t)

    elif affect == "cold_boot":
        y = _butter_filter(y, sr, hp=95.0, lp=9200.0, order=2)
        y = _reverb(y, sr, mix=0.18, tail_s=0.55, decay=0.40, lp_hz=4800.0)
        y = y + _soft_ping(len(y), sr, f0=440.0, f1=659.25, amp=0.055)

    elif affect == "flow":
        y = _butter_filter(y, sr, hp=100.0, lp=10500.0, order=2)
        y = _chorus_shimmer(y, sr, mix=0.34)
        y = _reverb(y, sr, mix=0.16, tail_s=0.45, decay=0.38, lp_hz=5500.0)
        t = np.arange(len(y)) / sr
        y = y + 0.014 * (0.5 + 0.5 * np.sin(2 * np.pi * 4.0 * t)) * (
            np.sin(2 * np.pi * 110.0 * t) + 0.5 * np.sin(2 * np.pi * 165.0 * t)
        )

    elif affect == "flow_care":
        y = _butter_filter(y, sr, hp=90.0, lp=10500.0, order=2)
        y = _chorus_shimmer(y, sr, mix=0.30)
        y = _reverb(y, sr, mix=0.22, tail_s=0.80, decay=0.46, lp_hz=5200.0)
        y = y + _bios_chime_pad(len(y), sr, amp=0.042)

    elif affect == "relief":
        y = _opening_filter_sweep(y, sr, f_start=720.0, f_end=9800.0)
        y = _reverb(y, sr, mix=0.26, tail_s=1.05, decay=0.52, lp_hz=4800.0)
        y = y + _bios_chime_pad(len(y), sr, amp=0.055)

    elif affect == "contact":
        y = _butter_filter(y, sr, hp=85.0, lp=9400.0, order=2)
        y = _reverb(y, sr, mix=0.20, tail_s=0.65, decay=0.42, lp_hz=4600.0)
        y = y + _soft_ping(len(y), sr, f0=523.25, f1=783.99, amp=0.048)

    elif affect == "fever":
        y = _butter_filter(y, sr, hp=260.0, lp=4800.0, order=3)
        y = _bitcrush_decimate(y, bits=5.8, downsample=3)
        y = np.tanh(y * 3.6) / np.tanh(3.6)
        t = np.arange(len(y)) / sr
        ring = 1.0 + 0.24 * np.sin(2 * np.pi * 140.0 * t)
        rng = np.random.default_rng(42)
        hiss = _butter_filter(rng.normal(0, 0.018, len(y)), sr, hp=1800.0, lp=5200.0, order=2)
        y = y * ring + hiss
        y = _stutter_glitches(y, sr, count=2, grain_ms=44.0, seed=11)

    elif affect == "fog":
        y = _tape_warble(y, sr, rate_hz=0.75, depth_ms=5.2)
        y = _butter_filter(y, sr, hp=55.0, lp=880.0, order=5)
        y = _reverb(y, sr, mix=0.46, tail_s=1.35, decay=0.66, lp_hz=1100.0)
        t = np.arange(len(y)) / sr
        y = y + 0.014 * np.sin(2 * np.pi * 42.0 * t)

    elif affect == "overload":
        y = _tape_warble(y, sr, rate_hz=1.4, depth_ms=3.5)
        y = _butter_filter(y, sr, hp=140.0, lp=1750.0, order=4)
        y = _bitcrush_decimate(y, bits=5.5, downsample=3)
        y = np.tanh(y * 4.2) / np.tanh(4.2)
        y = _stutter_glitches(y, sr, count=3, grain_ms=48.0, seed=19)
        y = _reverb(y, sr, mix=0.24, tail_s=0.75, decay=0.55, lp_hz=1600.0)

    elif affect == "io_stall":
        y = _butter_filter(y, sr, hp=160.0, lp=3600.0, order=3)
        y = _bitcrush_decimate(y, bits=7.5, downsample=2)
        y = _stutter_glitches(y, sr, count=4, grain_ms=56.0, seed=31)

    elif affect == "intrusion":
        y = _butter_filter(y, sr, hp=480.0, lp=2350.0, order=4)
        y = _metallic_comb(y, sr, delay_ms=6.8, feedback=0.58, mix=0.44)
        y = np.tanh(y * 2.1) / np.tanh(2.1)
        y = _stutter_glitches(y, sr, count=3, grain_ms=34.0, seed=29)
        rng = np.random.default_rng(99)
        for pos in np.linspace(0.08, 0.92, 9):
            idx = int(len(y) * pos)
            if idx + 24 < len(y):
                y[idx : idx + 24] += 0.14 * np.hanning(24) * rng.choice([-1.0, 1.0])

    elif affect == "vertigo":
        y = _metallic_comb(y, sr, delay_ms=5.5, feedback=0.42, mix=0.30)
        y = _reverb(y, sr, mix=0.22, tail_s=0.45, decay=0.45, lp_hz=3500.0)
        y = _crt_powerdown(y, sr)

    fi = min(int(sr * 0.015), len(y))
    fo = min(int(sr * 0.03), len(y))
    if fi > 1:
        y[:fi] *= np.linspace(0.0, 1.0, fi)
    if fo > 1:
        y[-fo:] *= np.linspace(1.0, 0.0, fo)
    peak = float(np.max(np.abs(y))) if len(y) else 1.0
    if peak > 1e-6:
        y = y / peak * 0.86
    return y.astype(np.float32)


def _clean_spoken_text(text: str) -> str:
    return (
        text.replace("`", "")
        .replace("/proc/net/tcp", "proc net T C P")
        .replace("/proc", "proc")
        .replace("SIGUSR1", "user-one")
        .replace("SIGUSR2", "user-two")
        .replace("SIGTERM", "signal fifteen")
    )


class SomaticVoice:
    """Dual-engine voice synthesizer supporting both 'lain_klatt' and 'cyber_neural'."""

    def __init__(
        self,
        engine: EngineName = "lain_klatt",
        assets_dir: Path = DEFAULT_ASSETS_DIR,
    ) -> None:
        self.default_engine: EngineName = engine
        self.assets_dir = assets_dir
        self._kokoro: Optional[Kokoro] = None
        self._river = None
        self._daniel = None

    def _ensure_kokoro(self) -> None:
        if self._kokoro is not None:
            return
        model_path = self.assets_dir / MODEL_FILENAME
        voices_path = self.assets_dir / VOICES_FILENAME
        if not model_path.exists() or not voices_path.exists():
            raise FileNotFoundError(
                f"Kokoro ONNX assets missing in {self.assets_dir}. "
                f"Expected {MODEL_FILENAME} and {VOICES_FILENAME}."
            )
        self._kokoro = Kokoro(str(model_path), str(voices_path))
        self._river = self._kokoro.get_voice_style("af_river")
        self._daniel = self._kokoro.get_voice_style("bm_daniel")

    def _synth_klatt_dry(self, text: str, affect: str) -> Tuple[np.ndarray, int]:
        if not shutil.which("espeak-ng"):
            raise RuntimeError("espeak-ng not installed; required for engine='lain_klatt'")
        params = {
            "calm":      (138, 44, "en-us+klatt2"),
            "long_idle": (128, 42, "en-us+klatt2"),
            "cold_boot": (142, 46, "en-us+klatt2"),
            "flow":      (152, 50, "en-us+klatt2"),
            "flow_care": (146, 48, "en-us+klatt2"),
            "relief":    (134, 46, "en-us+klatt2"),
            "contact":   (140, 47, "en-us+klatt2"),
            "fever":     (178, 62, "en-us+klatt3"),
            "fog":       (112, 36, "en-us+klatt2"),
            "overload":  (168, 58, "en-us+klatt3"),
            "io_stall":  (124, 40, "en-us+klatt2"),
            "intrusion": (162, 48, "en-us+klatt3"),
            "vertigo":   (132, 42, "en-us+klatt2"),
        }
        speed, pitch, voice = params.get(affect, (140, 45, "en-us+klatt2"))
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as tmp:
            subprocess.run(
                [
                    "espeak-ng",
                    "-v", voice,
                    "-s", str(speed),
                    "-p", str(pitch),
                    "-a", "150",
                    "-g", "5",
                    "-w", tmp.name,
                    text,
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            data, sr = sf.read(tmp.name, dtype="float32")
        if data.ndim > 1:
            data = data.mean(axis=1)
        if sr != TARGET_SR:
            data = resample_poly(data, TARGET_SR, sr).astype(np.float32)
        return data, TARGET_SR

    def _synth_neural_dry(self, text: str, affect: str) -> Tuple[np.ndarray, int]:
        self._ensure_kokoro()
        cfg = {
            "calm":      (0.55, 0.45, 0.96),
            "long_idle": (0.58, 0.42, 0.91),
            "cold_boot": (0.50, 0.50, 0.98),
            "flow":      (0.45, 0.55, 1.05),
            "flow_care": (0.52, 0.48, 1.02),
            "relief":    (0.60, 0.40, 0.95),
            "contact":   (0.55, 0.45, 0.97),
            "fever":     (0.30, 0.70, 1.18),
            "fog":       (0.65, 0.35, 0.80),
            "overload":  (0.32, 0.68, 1.12),
            "io_stall":  (0.55, 0.45, 0.86),
            "intrusion": (0.25, 0.75, 1.10),
            "vertigo":   (0.50, 0.50, 0.92),
        }
        w_r, w_d, speed = cfg.get(affect, (0.5, 0.5, 1.0))
        voice_vec = (w_r * self._river + w_d * self._daniel).astype(np.float32)
        wav, sr = self._kokoro.create(
            text, voice=voice_vec, speed=speed, lang="en-us", sentence_pause=0.14
        )
        return wav.astype(np.float32), sr

    def synthesize(
        self,
        text: str,
        frame: SomaticFrame,
        out_path: Optional[Path] = None,
        enable_dsp: bool = True,
        engine: Optional[EngineName] = None,
    ) -> Tuple[np.ndarray, int, DspProfile]:
        eng: EngineName = engine or self.default_engine
        profile = compute_dsp_profile(frame, engine=eng)
        spoken = _clean_spoken_text(text)

        if eng == "lain_klatt":
            dry, sr = self._synth_klatt_dry(spoken, frame.affect)
        elif eng == "cyber_neural":
            dry, sr = self._synth_neural_dry(spoken, frame.affect)
        else:
            raise ValueError(f"Unsupported engine: {eng!r}. Use one of {SUPPORTED_ENGINES}")

        audio = apply_somatic_dsp(dry, sr, frame.affect, engine=eng) if enable_dsp else dry
        if out_path is not None:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            sf.write(str(out_path), audio, sr, subtype="PCM_16")
        return audio, sr, profile


def play_wav_if_available(wav_path: Path) -> bool:
    for cmd in (
        ["paplay", str(wav_path)],
        ["aplay", "-q", str(wav_path)],
        ["afplay", str(wav_path)],
        ["ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet", str(wav_path)],
    ):
        if shutil.which(cmd[0]):
            try:
                subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                return True
            except OSError:
                continue
    return False
