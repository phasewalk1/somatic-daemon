"""Builds a self-contained interactive HTML 'Somatic Nervous System Console'.

Encodes recorded Kokoro ONNX + Somatic DSP clips into compact OGG/Opus data URIs
(zero external CDN audio fetches; works offline & inside sandboxed HTML viewers)
and injects them alongside real /proc telemetry, Base vs. LoRA comparisons,
token-entropy metrics, and training loss curves.
"""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path
from typing import Dict

import soundfile as sf


def encode_wav_to_ogg_opus_data_uri(wav_path: Path) -> str:
    """Read a 24kHz WAV file and encode to compact OGG/Opus base64 data URI."""
    data, sr = sf.read(str(wav_path), dtype="float32")
    buf = io.BytesIO()
    sf.write(buf, data, sr, format="OGG", subtype="OPUS")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:audio/ogg;codecs=opus;base64,{b64}"


def build_payload(outputs_dir: Path) -> Dict[str, object]:
    bench_path = outputs_dir / "bench_results.json"
    metrics_path = outputs_dir / "lora_adapter" / "training_metrics.json"
    bench = json.loads(bench_path.read_text(encoding="utf-8"))
    training = (
        json.loads(metrics_path.read_text(encoding="utf-8"))
        if metrics_path.exists()
        else None
    )

    audio_map: Dict[str, str] = {}
    for sc in bench.get("scenarios", []):
        rel = sc.get("audio_file")
        if rel:
            wav_path = outputs_dir / rel
            if wav_path.exists():
                audio_map[sc["id"]] = encode_wav_to_ogg_opus_data_uri(wav_path)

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
    print("Prepared payload with", len(p["audio"]), "OGG/Opus audio clips.")
