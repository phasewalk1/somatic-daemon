"""Builds a self-contained interactive HTML 'Somatic Nervous System Console'.

Encodes recorded Kokoro ONNX + Somatic DSP clips into universal MP3 (audio/mpeg)
base64 payloads + precomputed PCM waveform envelopes so playback works reliably
across iOS Safari/WKWebView, Android, macOS, and desktop browsers with zero
external CDN dependencies.
"""

from __future__ import annotations

import base64
import io
import json
import shutil
import subprocess
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import soundfile as sf


def _compute_waveform_peaks(wav_path: Path, n_bars: int = 120) -> List[float]:
    """Compute normalized RMS/peak envelope bars (0..1) from the actual WAV signal."""
    data, _sr = sf.read(str(wav_path), dtype="float32")
    if data.ndim > 1:
        data = data.mean(axis=1)
    if len(data) == 0:
        return [0.05] * n_bars
    chunks = np.array_split(np.abs(data), n_bars)
    peaks = [float(np.percentile(c, 92)) if len(c) else 0.0 for c in chunks]
    m = max(peaks) if peaks else 1.0
    if m < 1e-6:
        m = 1.0
    return [round(min(1.0, p / m), 3) for p in peaks]


def encode_wav_to_mp3_base64(wav_path: Path, bitrate: str = "48k") -> Tuple[str, str]:
    """Return (mime_type, raw_base64) using universal MP3 via ffmpeg (WAV fallback)."""
    if shutil.which("ffmpeg"):
        proc = subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-i",
                str(wav_path),
                "-ac",
                "1",
                "-ar",
                "24000",
                "-b:a",
                bitrate,
                "-f",
                "mp3",
                "pipe:1",
            ],
            capture_output=True,
            check=True,
        )
        return "audio/mpeg", base64.b64encode(proc.stdout).decode("ascii")

    # Fallback: universal 16kHz PCM16 WAV
    data, sr = sf.read(str(wav_path), dtype="float32")
    buf = io.BytesIO()
    sf.write(buf, data, sr, format="WAV", subtype="PCM_16")
    return "audio/wav", base64.b64encode(buf.getvalue()).decode("ascii")


def build_payload(outputs_dir: Path) -> Dict[str, object]:
    bench_path = outputs_dir / "bench_results.json"
    metrics_path = outputs_dir / "lora_adapter" / "training_metrics.json"
    bench = json.loads(bench_path.read_text(encoding="utf-8"))
    training = (
        json.loads(metrics_path.read_text(encoding="utf-8"))
        if metrics_path.exists()
        else None
    )

    audio_map: Dict[str, Dict[str, object]] = {}
    for sc in bench.get("scenarios", []):
        rel = sc.get("audio_file")
        if rel:
            wav_path = outputs_dir / rel
            if wav_path.exists():
                mime, b64 = encode_wav_to_mp3_base64(wav_path)
                audio_map[sc["id"]] = {
                    "mime": mime,
                    "b64": b64,
                    "peaks": _compute_waveform_peaks(wav_path, n_bars=120),
                }

    return {
        "training": training,
        "bench": bench,
        "audio": audio_map,
    }


def inject_payload_into_html(template_html_path: Path, outputs_dir: Path, out_html_path: Path) -> int:
    """Replace the __SOMATIC_PAYLOAD__ JSON block in an HTML file with real run data + audio."""
    html = template_html_path.read_text(encoding="utf-8")
    payload = build_payload(outputs_dir)
    serialized = json.dumps(payload, ensure_ascii=False).replace("</script>", "<\\/script>")
    marker = "/*__SOMATIC_PAYLOAD__*/{}"
    if marker not in html:
        raise ValueError(f"Marker {marker!r} not found in {template_html_path}")
    rendered = html.replace(marker, serialized, 1)
    out_html_path.write_text(rendered, encoding="utf-8")
    return len(rendered)


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    p = build_payload(root / "outputs")
    print("Prepared payload with", len(p["audio"]), "universal MP3 audio clips.")
