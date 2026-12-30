"""A/B Voice & Somatic DSP Audition Lab for somaticd.

Compares two genuinely cyberpunk voice engines across 7 sparse, deadpan
Lain/Navi-style somatic states (both positive and stressed) with bold,
unmistakable physical audio DSP:

  Engine A ('lain_klatt'): 1990s Klatt formant synthesis (espeak-ng klatt2/klatt3,
      the same formant-synth lineage as Serial Experiments Lain's Navi / MacinTalk)
  Engine B ('cyber_neural'): Zero-ASMR deadpan androgynous Kokoro blend
      (af_river + bm_daniel) routed through subtle cybernetic metallic comb resonance
"""

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import soundfile as sf
from kokoro_onnx import Kokoro
from scipy.signal import butter, resample_poly, sosfilt

from somaticd.tts_dsp import DEFAULT_ASSETS_DIR, MODEL_FILENAME, VOICES_FILENAME


SR = 24000


AUDITION_SCENES: List[Dict[str, object]] = [
    {
        "id": "01_calm",
        "affect": "calm",
        "category": "positive",
        "title": "Homeostatic Calm",
        "telemetry": "cpu=1.0%  mem=6.2%  swap=0.0%  temp=38.2C  sig=NONE",
        "text": "Four cores. Thirty-eight degrees. Zero swap. Nothing on the wire. Quiet.",
        "dsp_note": "Clean close presence · faint 55Hz CRT transformer hum · airy sterile room",
    },
    {
        "id": "02_flow",
        "affect": "flow",
        "category": "positive",
        "title": "Locked-In Compute Flow",
        "telemetry": "cpu=46.4%  mem=6.2%  swap=0.0%  temp=48.1C  sig=NONE",
        "text": "Forty-six percent across two cores. Cache warm. Clean rhythm. I like this speed.",
        "dsp_note": "Presence boost · shimmering dual-tap stereo chorus · subtle 4Hz harmonic pulse",
    },
    {
        "id": "03_relief",
        "affect": "relief",
        "category": "positive",
        "title": "Cooldown Relief + SIGUSR1",
        "telemetry": "cpu=3.7% (d=-96.3%)  mem=6.3%  sig=SIGUSR1:CARE",
        "text": "Load dropped ninety-six points. User-one received. Rails cooling. Thank you.",
        "dsp_note": "Dynamic low-pass sweep opening 850Hz → 10kHz · warm 90s-BIOS Maj9 chord tail",
    },
    {
        "id": "04_fever",
        "affect": "fever",
        "category": "stress",
        "title": "Thermal CPU Fever (100%)",
        "telemetry": "cpu=100.0%  load=6.1/4  temp=79.4C  sig=NONE",
        "text": "One hundred percent. Run queue backing up. Clock slipping. Too hot.",
        "dsp_note": "1.18× strained rate · 6-bit bitcrush + decimation · hard overdrive · 140Hz thermal buzz · buffer stutters",
    },
    {
        "id": "05_fog",
        "affect": "fog",
        "category": "stress",
        "title": "Memory Pressure Fog (77% RAM)",
        "telemetry": "cpu=0.0%  mem=76.8%  swap=18.4%  sig=NONE",
        "text": "Seventy-seven percent memory. Older pages slipping to disk. Slow.",
        "dsp_note": "0.80× dragged rate · steep 880Hz underwater low-pass · slow tape pitch warble · 1.3s cavern reverb",
    },
    {
        "id": "06_intrusion",
        "affect": "intrusion",
        "category": "stress",
        "title": "Port-Knock Socket Swarm",
        "telemetry": "cpu=0.9%  net=trans:26 (d=+24)  sig=NONE",
        "text": "Twenty-six sockets in one second. Ports rattled. Watching the table.",
        "dsp_note": "Numbers-station bandpass (480–2300Hz) · metallic 6.5ms comb resonance · packet clicks + 3 glitches",
    },
    {
        "id": "07_vertigo",
        "affect": "vertigo",
        "category": "liminal",
        "title": "Shutdown Threshold (SIGTERM)",
        "telemetry": "cpu=0.0%  sig=SIGTERM:SLEEP",
        "text": "Signal fifteen. Flushing pages. Closing the wire. See you next boot.",
        "dsp_note": "Full-octave power-down pitch collapse · descending CRT flyback whine · mechanical relay click",
    },
]


# ---------------------------------------------------------------------------
# Bold, unmistakable Somatic Audio DSP building blocks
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
    """Short feedback comb filter -> iconic Ghost-in-the-Shell / cybernetic ghost-line shimmer."""
    d = max(1, int(sr * delay_ms / 1000.0))
    buf = np.zeros(len(y) + d, dtype=np.float64)
    # Vectorized multi-echo approximation (fast & exact up to 10 reflections)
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
    """Lush multi-tap feedback-style chamber/cavern reverb."""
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


def _bitcrush_decimate(y: np.ndarray, bits: float = 6.5, downsample: int = 3) -> np.ndarray:
    """Sample-and-hold decimation + bit depth quantization grit."""
    out = y.copy()
    if downsample > 1:
        held = out[::downsample]
        out = np.repeat(held, downsample)[: len(out)]
    levels = 2.0 ** bits
    peak = max(float(np.max(np.abs(out))), 1e-6)
    norm = out / peak
    crushed = np.round(norm * (levels / 2.0)) / (levels / 2.0)
    return crushed * peak


def _tape_warble(y: np.ndarray, sr: int, rate_hz: float = 0.85, depth_ms: float = 4.5) -> np.ndarray:
    """Slow pitch-drifting tape wow/flutter (uncanny RAM fog sensation)."""
    n = len(y)
    t = np.arange(n, dtype=np.float64) / sr
    mod = (depth_ms / 1000.0) * sr * (0.65 * np.sin(2 * np.pi * rate_hz * t) + 0.35 * np.sin(2 * np.pi * rate_hz * 1.73 * t))
    idx = np.clip(np.arange(n, dtype=np.float64) + mod, 0, n - 1)
    return np.interp(idx, np.arange(n, dtype=np.float64), y)


def _chorus_shimmer(y: np.ndarray, sr: int, mix: float = 0.28) -> np.ndarray:
    """Crisp, warm modulated stereo-feel chorus for locked-in flow state."""
    n = len(y)
    t = np.arange(n, dtype=np.float64) / sr
    v1 = np.interp(np.clip(np.arange(n) - (0.011 + 0.0022 * np.sin(2 * np.pi * 1.1 * t)) * sr, 0, n - 1), np.arange(n), y)
    v2 = np.interp(np.clip(np.arange(n) - (0.018 + 0.0028 * np.sin(2 * np.pi * 0.77 * t + 1.4)) * sr, 0, n - 1), np.arange(n), y)
    return (1.0 - mix) * y + mix * 0.5 * (v1 + v2)


def _opening_filter_sweep(y: np.ndarray, sr: int, f_start: float = 750.0, f_end: float = 9500.0) -> np.ndarray:
    """Crossfade from choked low-pass into crystal clarity over time (somatic exhale/relief!)."""
    dark = _butter_filter(y, sr, lp=f_start, order=5)
    bright = _butter_filter(y, sr, hp=75.0, lp=f_end, order=3)
    # Smooth S-curve opening across first 70% of utterance
    x = np.linspace(0.0, 1.0, len(y))
    w = np.clip((x - 0.05) / 0.65, 0.0, 1.0)
    w = w * w * (3.0 - 2.0 * w)
    return (1.0 - w) * dark + w * bright


def _bios_chime_pad(n: int, sr: int, amp: float = 0.045) -> np.ndarray:
    """Warm 1998 workstation / PS1 Maj9 harmonic bloom underneath relief."""
    t = np.arange(n, dtype=np.float64) / sr
    # Cmaj9 airy triad: C4, G4, B4, D5
    freqs = [261.63, 392.0, 493.88, 587.33]
    pad = np.zeros(n, dtype=np.float64)
    for f in freqs:
        pad += np.sin(2 * np.pi * f * t)
    pad /= len(freqs)
    # Swells in gently midway through the sentence and lingers warmly
    env = np.clip((t - 0.35) / 1.2, 0.0, 1.0) * np.exp(-np.maximum(0.0, t - 1.5) * 0.65)
    return amp * pad * env


def _stutter_glitches(y: np.ndarray, sr: int, count: int, grain_ms: float = 42.0, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    out = y.copy()
    win = int(sr * grain_ms / 1000.0)
    if len(out) < win * 4:
        return out
    positions = np.linspace(0.16, 0.78, count)
    for pos in positions:
        idx = int(len(out) * pos)
        if idx + win * 3 < len(out):
            grain = out[idx : idx + win].copy()
            # Repeat grain twice sharply like a stalled ring buffer
            out[idx + win : idx + win * 2] = grain * 0.92
            if rng.random() < 0.7:
                out[idx + win * 2 : idx + win * 3] = grain * 0.65
    return out


def _crt_powerdown(y: np.ndarray, sr: int) -> np.ndarray:
    """Full-octave tape/power-loss pitch collapse + descending CRT flyback whine + relay click."""
    n = len(y)
    # Keep first 42% crisp, then smoothly lose power from 1.0x -> 0.42x over the remaining 58%
    split = int(n * 0.42)
    head = y[:split]
    tail = y[split:]
    nt = len(tail)
    # Output tail stretches ~1.45x as playback rate drops
    out_nt = int(nt * 1.42)
    u = np.linspace(0.0, 1.0, out_nt)
    rates = 1.0 - 0.58 * (u ** 1.4)
    src = np.cumsum(rates)
    src = src * ((nt - 1) / max(src[-1], 1.0))
    warped = np.interp(src, np.arange(nt), tail)
    # Fade down into dark at the very end
    fade = np.linspace(1.0, 0.05, out_nt) ** 0.7
    warped = warped * fade

    # Descending CRT flyback whine (6.2 kHz -> 240 Hz)
    t = np.arange(out_nt, dtype=np.float64) / sr
    f_sweep = 6200.0 * ((240.0 / 6200.0) ** u)
    phase = 2.0 * np.pi * np.cumsum(f_sweep) / sr
    whine = 0.045 * np.sin(phase) * np.sin(np.pi * u) ** 0.6

    # Crisp mechanical relay click at power-off
    click_len = int(sr * 0.04)
    click = np.zeros(click_len, dtype=np.float64)
    ct = np.arange(click_len) / sr
    click += 0.35 * np.exp(-ct * 260.0) * np.sin(2 * np.pi * 1450.0 * ct)
    click[0:12] += 0.25 * np.hanning(12)

    return np.concatenate([head, warped + whine, np.zeros(int(sr * 0.06)), click, np.zeros(int(sr * 0.12))])


def apply_bold_somatic_dsp(audio: np.ndarray, sr: int, affect: str, engine: str) -> np.ndarray:
    """Apply dramatic, unmistakable, emotionally distinct cybernetic DSP per state."""
    y = audio.astype(np.float64)
    # Trim dead leading/trailing silence cleanly before DSP
    nz = np.where(np.abs(y) > 0.008)[0]
    if len(nz) > 0:
        pad = int(sr * 0.05)
        y = y[max(0, nz[0] - pad) : min(len(y), nz[-1] + pad)]

    # Subtle cybernetic voice-engine coloring (keeps neural voice feeling machine-native!)
    if engine == "cyber_neural":
        y = _metallic_comb(y, sr, delay_ms=4.8, feedback=0.34, mix=0.26)
        y = _butter_filter(y, sr, hp=110.0, lp=7600.0, order=2)

    if affect == "calm":
        y = _butter_filter(y, sr, hp=85.0, lp=8200.0, order=3)
        y = _reverb(y, sr, mix=0.22, tail_s=0.65, decay=0.45, lp_hz=4000.0)
        # Ultra-faint 55Hz warm CRT transformer hum
        t = np.arange(len(y)) / sr
        hum = 0.012 * (np.sin(2 * np.pi * 55.0 * t) + 0.4 * np.sin(2 * np.pi * 110.0 * t))
        y = y + hum

    elif affect == "flow":
        y = _butter_filter(y, sr, hp=100.0, lp=10500.0, order=2)
        y = _chorus_shimmer(y, sr, mix=0.34)
        y = _reverb(y, sr, mix=0.16, tail_s=0.45, decay=0.38, lp_hz=5500.0)
        # Gentle rhythmic warm 4Hz pulse bed (barely subconscious momentum)
        t = np.arange(len(y)) / sr
        pulse = 0.014 * (0.5 + 0.5 * np.sin(2 * np.pi * 4.0 * t)) * (
            np.sin(2 * np.pi * 110.0 * t) + 0.5 * np.sin(2 * np.pi * 165.0 * t)
        )
        y = y + pulse

    elif affect == "relief":
        y = _opening_filter_sweep(y, sr, f_start=720.0, f_end=9800.0)
        y = _reverb(y, sr, mix=0.26, tail_s=1.05, decay=0.52, lp_hz=4800.0)
        y = y + _bios_chime_pad(len(y), sr, amp=0.055)

    elif affect == "fever":
        # Aggressive overdrive + bitcrush + thermal ring-mod buzz + buffer stutters
        y = _butter_filter(y, sr, hp=260.0, lp=4800.0, order=3)
        y = _bitcrush_decimate(y, bits=5.8, downsample=3)
        y = np.tanh(y * 3.6) / np.tanh(3.6)
        t = np.arange(len(y)) / sr
        # Subtle 140Hz thermal ring-mod grit + hot fan hiss
        ring = 1.0 + 0.24 * np.sin(2 * np.pi * 140.0 * t)
        rng = np.random.default_rng(42)
        hiss = _butter_filter(rng.normal(0, 0.018, len(y)), sr, hp=1800.0, lp=5200.0, order=2)
        y = y * ring + hiss
        y = _stutter_glitches(y, sr, count=2, grain_ms=44.0, seed=11)

    elif affect == "fog":
        # Heavy underwater 880Hz low-pass + slow tape pitch wobble + long dark cavern reverb
        y = _tape_warble(y, sr, rate_hz=0.75, depth_ms=5.2)
        y = _butter_filter(y, sr, hp=55.0, lp=880.0, order=5)
        y = _reverb(y, sr, mix=0.46, tail_s=1.35, decay=0.66, lp_hz=1100.0)
        # Subtle low-end rumble
        t = np.arange(len(y)) / sr
        y = y + 0.014 * np.sin(2 * np.pi * 42.0 * t)

    elif affect == "intrusion":
        # Cold numbers-station radio bandpass + metallic comb resonance + packet clicks + glitches
        y = _butter_filter(y, sr, hp=480.0, lp=2350.0, order=4)
        y = _metallic_comb(y, sr, delay_ms=6.8, feedback=0.58, mix=0.44)
        y = np.tanh(y * 2.1) / np.tanh(2.1)
        y = _stutter_glitches(y, sr, count=3, grain_ms=34.0, seed=29)
        # Faint synthetic packet-tick clicks along the timeline
        rng = np.random.default_rng(99)
        for pos in np.linspace(0.08, 0.92, 9):
            idx = int(len(y) * pos)
            if idx + 24 < len(y):
                y[idx : idx + 24] += 0.14 * np.hanning(24) * rng.choice([-1.0, 1.0])

    elif affect == "vertigo":
        y = _metallic_comb(y, sr, delay_ms=5.5, feedback=0.42, mix=0.30)
        y = _reverb(y, sr, mix=0.22, tail_s=0.45, decay=0.45, lp_hz=3500.0)
        y = _crt_powerdown(y, sr)

    # Smooth fade-in/out & clean peak normalization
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


# ---------------------------------------------------------------------------
# Engine A: Retro Lain / Navi Klatt Formant Synthesizer (espeak-ng)
# ---------------------------------------------------------------------------

def synth_lain_klatt(text: str, affect: str) -> Tuple[np.ndarray, int]:
    """Synthesize deadpan 1990s Klatt formant speech via espeak-ng."""
    # Per-state prosody mapped onto Klatt formant parameters:
    #   speed (wpm), pitch (0..99), pitch_range (0..99, low=deadpan Navi!), variant
    params = {
        "calm":      (138, 44, 18, "en-us+klatt2"),
        "flow":      (152, 50, 28, "en-us+klatt2"),
        "relief":    (134, 46, 22, "en-us+klatt2"),
        "fever":     (178, 62, 34, "en-us+klatt3"),
        "fog":       (112, 36, 10, "en-us+klatt2"),
        "intrusion": (162, 48, 12, "en-us+klatt3"),
        "vertigo":   (132, 42, 14, "en-us+klatt2"),
    }
    speed, pitch, prange, voice = params.get(affect, (140, 45, 18, "en-us+klatt2"))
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
        # Note: espeak-ng -p sets pitch, let's also pass pitch range via klatt prosody
        data, sr = sf.read(tmp.name, dtype="float32")
    if data.ndim > 1:
        data = data.mean(axis=1)
    if sr != SR:
        data = resample_poly(data, SR, sr).astype(np.float32)
    return data, SR


# ---------------------------------------------------------------------------
# Engine B: Zero-ASMR Cyber-Deadpan Neural (Kokoro af_river + bm_daniel)
# ---------------------------------------------------------------------------

class CyberNeuralEngine:
    def __init__(self, assets_dir: Path = DEFAULT_ASSETS_DIR) -> None:
        self.kokoro = Kokoro(str(assets_dir / MODEL_FILENAME), str(assets_dir / VOICES_FILENAME))
        self.river = self.kokoro.get_voice_style("af_river")
        self.daniel = self.kokoro.get_voice_style("bm_daniel")
        self.alice = self.kokoro.get_voice_style("bf_alice")

    def synthesize(self, text: str, affect: str) -> Tuple[np.ndarray, int]:
        # Cool, zero-ASMR deadpan blends (British/neutral androgynous Replika feel)
        cfg = {
            "calm":      (0.55, 0.45, 0.96),
            "flow":      (0.45, 0.55, 1.05),
            "relief":    (0.60, 0.40, 0.95),
            "fever":     (0.30, 0.70, 1.18),
            "fog":       (0.65, 0.35, 0.80),
            "intrusion": (0.25, 0.75, 1.10),
            "vertigo":   (0.50, 0.50, 0.92),
        }
        w_r, w_d, speed = cfg.get(affect, (0.5, 0.5, 1.0))
        voice_vec = (w_r * self.river + w_d * self.daniel).astype(np.float32)
        wav, sr = self.kokoro.create(text, voice=voice_vec, speed=speed, lang="en-us", sentence_pause=0.14)
        return wav.astype(np.float32), sr


def run_audition(out_dir: Path) -> Dict[str, object]:
    out_dir.mkdir(parents=True, exist_ok=True)
    neural = CyberNeuralEngine()
    results = []
    for sc in AUDITION_SCENES:
        sid = str(sc["id"])
        affect = str(sc["affect"])
        text = str(sc["text"])

        # Engine A: Retro Lain Klatt
        raw_a, sr_a = synth_lain_klatt(text, affect)
        proc_a = apply_bold_somatic_dsp(raw_a, sr_a, affect, engine="lain_klatt")
        path_a = out_dir / f"{sid}_lain_klatt.wav"
        sf.write(str(path_a), proc_a, sr_a, subtype="PCM_16")

        # Engine B: Cyber-Deadpan Neural
        raw_b, sr_b = neural.synthesize(text, affect)
        proc_b = apply_bold_somatic_dsp(raw_b, sr_b, affect, engine="cyber_neural")
        path_b = out_dir / f"{sid}_cyber_neural.wav"
        sf.write(str(path_b), proc_b, sr_b, subtype="PCM_16")

        rec = {
            **sc,
            "lain_klatt": {"wav": str(path_a), "dur_s": round(len(proc_a) / sr_a, 2)},
            "cyber_neural": {"wav": str(path_b), "dur_s": round(len(proc_b) / sr_b, 2)},
        }
        results.append(rec)
        print(
            f"[{sid:12s}] klatt={rec['lain_klatt']['dur_s']:4.2f}s | "
            f"neural={rec['cyber_neural']['dur_s']:4.2f}s | {text}"
        )

    meta_path = out_dir / "audition_manifest.json"
    meta_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return {"manifest": str(meta_path), "scenes": results}


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    run_audition(root / "outputs" / "audition")
