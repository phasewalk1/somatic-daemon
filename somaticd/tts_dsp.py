"""Neural TTS (Kokoro ONNX) + live somatic audio DSP modulation.

Maps raw Linux /proc telemetry (affect, valence, arousal, clarity, CPU, RAM,
signals) continuously into:
  1. Kokoro voice-embedding interpolation & speaking speed
  2. Tasteful, evocative DSP processing:
     - calm / relief / contact: intimate high-clarity presence + gentle warm air/reverb
     - flow: crisp articulate harmonic warmth, slightly brisk cadence
     - fever: subtle overdrive saturation + bright upper-mid edge + micro-flutter
     - fog: smooth low-pass "underwater/concrete" filter + soft distant echo
     - intrusion: dry, taut netrunner comms bandpass + subtle onset glitch-tick
     - vertigo: brief digital slice + gentle tape-slowdown tail
"""

from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import soundfile as sf
from kokoro_onnx import Kokoro
from scipy.signal import butter, sosfilt

from somaticd.telemetry import SomaticFrame


DEFAULT_ASSETS_DIR = Path(__file__).resolve().parent.parent / "assets" / "kokoro"
MODEL_FILENAME = "kokoro-v1.0.int8.onnx"
VOICES_FILENAME = "voices-v1.0.bin"


@dataclass
class DspProfile:
    affect: str
    speed: float
    lowpass_hz: Optional[float]
    highpass_hz: Optional[float]
    drive: float            # 0.0 = clean, >0 = subtle soft clipping
    reverb_mix: float       # 0.0 .. 0.35
    reverb_decay: float     # 0.2 .. 0.65
    glitch_slices: int      # 0 .. 3 tasteful micro-repeats
    tape_droop: float       # 0.0 .. 0.22 slowdown at tail (vertigo)
    nicole_weight: float    # blend between af_nicole (intimate Lain) and af_sky (crisp netrunner)

    def to_dict(self) -> Dict[str, object]:
        return {
            "affect": self.affect,
            "speed": round(self.speed, 3),
            "lowpass_hz": round(self.lowpass_hz, 1) if self.lowpass_hz else None,
            "highpass_hz": round(self.highpass_hz, 1) if self.highpass_hz else None,
            "drive": round(self.drive, 3),
            "reverb_mix": round(self.reverb_mix, 3),
            "glitch_slices": self.glitch_slices,
            "tape_droop": round(self.tape_droop, 3),
            "voice_blend": f"{int(self.nicole_weight*100)}% af_nicole / {int((1-self.nicole_weight)*100)}% af_sky",
        }


def compute_dsp_profile(frame: SomaticFrame) -> DspProfile:
    """Derive continuous voice & DSP parameters directly from live somatic telemetry."""
    a = frame.affect
    arousal = frame.arousal
    clarity = frame.clarity

    if a == "calm":
        return DspProfile(
            affect=a,
            speed=0.94,
            lowpass_hz=9200.0,
            highpass_hz=70.0,
            drive=0.0,
            reverb_mix=0.14,
            reverb_decay=0.38,
            glitch_slices=0,
            tape_droop=0.0,
            nicole_weight=0.72,
        )
    if a == "flow":
        return DspProfile(
            affect=a,
            speed=1.02 + 0.04 * arousal,
            lowpass_hz=10800.0,
            highpass_hz=85.0,
            drive=0.08,
            reverb_mix=0.08,
            reverb_decay=0.28,
            glitch_slices=0,
            tape_droop=0.0,
            nicole_weight=0.35,
        )
    if a == "relief":
        return DspProfile(
            affect=a,
            speed=0.93,
            lowpass_hz=9800.0,
            highpass_hz=65.0,
            drive=0.0,
            reverb_mix=0.18,
            reverb_decay=0.45,
            glitch_slices=0,
            tape_droop=0.0,
            nicole_weight=0.65,
        )
    if a == "contact":
        return DspProfile(
            affect=a,
            speed=0.96,
            lowpass_hz=10200.0,
            highpass_hz=75.0,
            drive=0.0,
            reverb_mix=0.12,
            reverb_decay=0.34,
            glitch_slices=0,
            tape_droop=0.0,
            nicole_weight=0.60,
        )
    if a == "fever":
        strain = max(0.0, min(1.0, (frame.cpu_pct - 75.0) / 25.0))
        return DspProfile(
            affect=a,
            speed=1.08 + 0.08 * strain,
            lowpass_hz=6800.0,
            highpass_hz=210.0,
            drive=0.45 + 0.45 * strain,
            reverb_mix=0.05,
            reverb_decay=0.22,
            glitch_slices=1,
            tape_droop=0.0,
            nicole_weight=0.25,
        )
    if a == "fog":
        cutoff = 1850.0 + 1150.0 * clarity
        return DspProfile(
            affect=a,
            speed=0.86 + 0.04 * clarity,
            lowpass_hz=cutoff,
            highpass_hz=60.0,
            drive=0.05,
            reverb_mix=0.28,
            reverb_decay=0.58,
            glitch_slices=0,
            tape_droop=0.0,
            nicole_weight=0.82,
        )
    if a == "intrusion":
        return DspProfile(
            affect=a,
            speed=1.06,
            lowpass_hz=4400.0,
            highpass_hz=280.0,
            drive=0.35,
            reverb_mix=0.04,
            reverb_decay=0.20,
            glitch_slices=2,
            tape_droop=0.0,
            nicole_weight=0.20,
        )
    # vertigo
    return DspProfile(
        affect=a,
        speed=0.92,
        lowpass_hz=5600.0,
        highpass_hz=120.0,
        drive=0.22,
        reverb_mix=0.22,
        reverb_decay=0.52,
        glitch_slices=1,
        tape_droop=0.16,
        nicole_weight=0.68,
    )


def _apply_filter(audio: np.ndarray, sr: int, hp: Optional[float], lp: Optional[float]) -> np.ndarray:
    y = audio.astype(np.float64)
    nyq = 0.5 * sr
    if hp and 20.0 < hp < nyq * 0.9:
        sos = butter(3, hp / nyq, btype="highpass", output="sos")
        y = sosfilt(sos, y)
    if lp and 200.0 < lp < nyq * 0.95:
        sos = butter(4, lp / nyq, btype="lowpass", output="sos")
        y = sosfilt(sos, y)
    return y


def _apply_soft_drive(audio: np.ndarray, drive: float) -> np.ndarray:
    if drive <= 1e-4:
        return audio
    gain = 1.0 + 3.2 * drive
    sat = np.tanh(audio * gain) / np.tanh(gain)
    return (1.0 - 0.65 * drive) * audio + (0.65 * drive) * sat


def _apply_wired_reverb(audio: np.ndarray, sr: int, mix: float, decay: float) -> np.ndarray:
    """Lightweight multi-tap Schroeder-inspired chamber reverb (pure NumPy)."""
    if mix <= 1e-4:
        return audio
    tap_ms = [23.0, 37.0, 59.0, 89.0, 131.0, 187.0]
    tail_samples = int(sr * 0.45)
    wet = np.zeros(len(audio) + tail_samples, dtype=np.float64)
    dry = np.pad(audio, (0, tail_samples))
    for i, ms in enumerate(tap_ms):
        delay = int(sr * ms / 1000.0)
        amp = (decay ** (i + 1)) * 0.55
        wet[delay : delay + len(audio)] += amp * audio
    # Gentle smoothing on the wet tail so it feels airy, not metallic
    nyq = 0.5 * sr
    sos = butter(2, min(4200.0, nyq * 0.8) / nyq, btype="lowpass", output="sos")
    wet = sosfilt(sos, wet)
    return (1.0 - mix) * dry + mix * wet


def _apply_micro_glitch(audio: np.ndarray, sr: int, slices: int) -> np.ndarray:
    """Subtle cyberpunk buffer-stutter micro-repeats (30-45ms) keeping speech crisp."""
    if slices <= 0 or len(audio) < int(sr * 0.4):
        return audio
    y = audio.copy()
    win = int(sr * 0.038)
    positions = np.linspace(0.18, 0.72, slices)
    for pos in positions:
        idx = int(len(y) * pos)
        if idx + win * 2 < len(y):
            grain = y[idx : idx + win].copy()
            # Short cosine fade to prevent harsh DC pops
            fade = np.hanning(min(64, win))
            half = len(fade) // 2
            grain[:half] *= fade[:half]
            grain[-half:] *= fade[-half:]
            y[idx + win : idx + win * 2] = 0.55 * y[idx + win : idx + win * 2] + 0.65 * grain
    return y


def _apply_tape_droop(audio: np.ndarray, sr: int, droop: float) -> np.ndarray:
    """Gentle pitch/speed power-down droop over the last 28% of the clip (vertigo)."""
    if droop <= 1e-4 or len(audio) < int(sr * 0.5):
        return audio
    split = int(len(audio) * 0.72)
    head = audio[:split]
    tail = audio[split:]
    n_tail = len(tail)
    # Monotonically decreasing playback rate from 1.0 -> (1.0 - droop)
    t_norm = np.linspace(0.0, 1.0, n_tail)
    rates = 1.0 - droop * (t_norm ** 1.6)
    src_idx = np.cumsum(rates)
    src_idx = src_idx * ((n_tail - 1) / max(src_idx[-1], 1.0))
    warped = np.interp(np.arange(n_tail), np.linspace(0, n_tail - 1, n_tail), np.interp(src_idx, np.arange(n_tail), tail))
    # Subtle fade-out at the very end
    fade_len = min(int(sr * 0.12), len(warped))
    warped[-fade_len:] *= np.linspace(1.0, 0.15, fade_len)
    return np.concatenate([head, warped])


def apply_somatic_dsp(audio: np.ndarray, sr: int, profile: DspProfile) -> np.ndarray:
    """Run the full somatic DSP chain and peak-normalize cleanly to -1.5 dBFS."""
    y = _apply_filter(audio, sr, profile.highpass_hz, profile.lowpass_hz)
    y = _apply_soft_drive(y, profile.drive)
    y = _apply_micro_glitch(y, sr, profile.glitch_slices)
    y = _apply_wired_reverb(y, sr, profile.reverb_mix, profile.reverb_decay)
    y = _apply_tape_droop(y, sr, profile.tape_droop)

    peak = float(np.max(np.abs(y))) if len(y) else 1.0
    if peak > 1e-6:
        y = y / peak * 0.84  # -1.5 dBFS headroom
    return y.astype(np.float32)


class SomaticVoice:
    """Kokoro ONNX neural TTS + real-time somatic DSP synthesizer."""

    def __init__(self, assets_dir: Path = DEFAULT_ASSETS_DIR) -> None:
        model_path = assets_dir / MODEL_FILENAME
        voices_path = assets_dir / VOICES_FILENAME
        if not model_path.exists() or not voices_path.exists():
            raise FileNotFoundError(
                f"Kokoro ONNX assets missing in {assets_dir}. "
                f"Expected {MODEL_FILENAME} and {VOICES_FILENAME}."
            )
        self.kokoro = Kokoro(str(model_path), str(voices_path))
        self._voices_available = set(self.kokoro.get_voices())

    def _blended_voice(self, nicole_weight: float):
        v_a = "af_nicole" if "af_nicole" in self._voices_available else next(iter(self._voices_available))
        v_b = "af_sky" if "af_sky" in self._voices_available else v_a
        if v_a == v_b:
            return v_a
        style_a = self.kokoro.get_voice_style(v_a)
        style_b = self.kokoro.get_voice_style(v_b)
        return (nicole_weight * style_a + (1.0 - nicole_weight) * style_b).astype(np.float32)

    def synthesize(
        self,
        text: str,
        frame: SomaticFrame,
        out_path: Optional[Path] = None,
        enable_dsp: bool = True,
    ) -> Tuple[np.ndarray, int, DspProfile]:
        profile = compute_dsp_profile(frame)
        voice_vec = self._blended_voice(profile.nicole_weight)
        # Clean markdown/code symbols that read awkwardly aloud
        spoken = text.replace("`", "").replace("/proc/net/tcp", "proc net T C P").replace("/proc", "proc")
        raw_audio, sr = self.kokoro.create(
            spoken,
            voice=voice_vec,
            speed=profile.speed,
            lang="en-us",
        )
        audio = apply_somatic_dsp(raw_audio, sr, profile) if enable_dsp else raw_audio.astype(np.float32)
        if out_path is not None:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            sf.write(str(out_path), audio, sr, subtype="PCM_16")
        return audio, sr, profile


def play_wav_if_available(wav_path: Path) -> bool:
    """Best-effort non-blocking local speaker playback on Linux/macOS desktops."""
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
