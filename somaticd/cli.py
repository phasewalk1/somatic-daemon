"""Unified CLI for somaticd — train, bench, watch, speak."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from somaticd.console import inject_payload_into_html
from somaticd.dataset import build_datasets
from somaticd.model import DEFAULT_BASE_MODEL, SomaticBrain
from somaticd.perturb import run_benchmark
from somaticd.telemetry import SomaticSampler
from somaticd.train_lora import train_lora
from somaticd.tts_dsp import SomaticVoice
from somaticd.tui import run_watch


ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="somaticd",
        description="Somatic OS Daemon ('Ghost in /proc') — telemetry-wired small LM + DSP TTS",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ds = sub.add_parser("dataset", help="Generate raw-telemetry train/eval JSONL datasets")
    p_ds.add_argument("--out-dir", type=Path, default=ROOT / "data")
    p_ds.add_argument("--train-per-state", type=int, default=24)

    p_tr = sub.add_parser("train", help="Fine-tune somatic LoRA adapter (CPU or GPU)")
    p_tr.add_argument("--config", type=Path, default=None)
    p_tr.add_argument("--base-model", type=str, default=DEFAULT_BASE_MODEL)
    p_tr.add_argument("--data-dir", type=Path, default=ROOT / "data")
    p_tr.add_argument("--out-dir", type=Path, default=ROOT / "outputs" / "lora_adapter")
    p_tr.add_argument("--epochs", type=int, default=3)
    p_tr.add_argument("--batch-size", type=int, default=4)
    p_tr.add_argument("--grad-accum", type=int, default=2)
    p_tr.add_argument("--lr", type=float, default=4e-4)
    p_tr.add_argument("--lora-r", type=int, default=12)
    p_tr.add_argument("--lora-alpha", type=int, default=24)
    p_tr.add_argument("--train-per-state", type=int, default=20)

    p_be = sub.add_parser("bench", help="Run 8 live Linux perturbations + Base vs. LoRA + TTS")
    p_be.add_argument("--base-model", type=str, default=DEFAULT_BASE_MODEL)
    p_be.add_argument("--adapter", type=Path, default=ROOT / "outputs" / "lora_adapter")
    p_be.add_argument("--out-dir", type=Path, default=ROOT / "outputs")
    p_be.add_argument("--no-audio", action="store_true")

    p_wa = sub.add_parser("watch", help="Launch live cyberpunk nervous-system terminal TUI")
    p_wa.add_argument("--base-model", type=str, default=DEFAULT_BASE_MODEL)
    p_wa.add_argument("--adapter", type=Path, default=ROOT / "outputs" / "lora_adapter")
    p_wa.add_argument("--interval", type=float, default=4.0)
    p_wa.add_argument("--speak", action="store_true")
    p_wa.add_argument("--max-ticks", type=int, default=None)

    p_sp = sub.add_parser("speak", help="Sample live /proc once, speak monologue to a WAV file")
    p_sp.add_argument("--base-model", type=str, default=DEFAULT_BASE_MODEL)
    p_sp.add_argument("--adapter", type=Path, default=ROOT / "outputs" / "lora_adapter")
    p_sp.add_argument("--out", type=Path, default=ROOT / "outputs" / "live_once.wav")
    p_sp.add_argument("--signal", type=str, default="NONE", help="Optional simulated signal (SIGUSR1:CARE, SIGTERM:SLEEP)")

    p_co = sub.add_parser("console", help="Build standalone interactive HTML audio playback console")
    p_co.add_argument("--outputs-dir", type=Path, default=ROOT / "outputs")
    p_co.add_argument("--out-html", type=Path, default=ROOT / "outputs" / "somatic_console.html")

    args = parser.parse_args()

    if args.cmd == "dataset":
        tp, ep = build_datasets(args.out_dir, train_per_state=args.train_per_state)
        print(f"Generated {tp} and {ep}")
    elif args.cmd == "train":
        kwargs = dict(
            base_model=args.base_model,
            data_dir=args.data_dir,
            out_dir=args.out_dir,
            epochs=args.epochs,
            batch_size=args.batch_size,
            grad_accum=args.grad_accum,
            lr=args.lr,
            lora_r=args.lora_r,
            lora_alpha=args.lora_alpha,
            train_per_state=args.train_per_state,
        )
        if args.config is not None:
            cfg = json.loads(args.config.read_text(encoding="utf-8"))
            for k, v in cfg.items():
                if k in ("data_dir", "out_dir"):
                    kwargs[k] = Path(v)
                elif k in kwargs:
                    kwargs[k] = v
        train_lora(**kwargs)
    elif args.cmd == "bench":
        run_benchmark(
            adapter_path=args.adapter,
            out_dir=args.out_dir,
            base_model=args.base_model,
            synthesize_audio=not args.no_audio,
        )
    elif args.cmd == "watch":
        run_watch(
            adapter_path=args.adapter if args.adapter.exists() else None,
            base_model=args.base_model,
            interval_s=args.interval,
            speak=args.speak,
            max_ticks=args.max_ticks,
        )
    elif args.cmd == "speak":
        s = SomaticSampler()
        time.sleep(0.3)
        s.sample()
        time.sleep(0.4)
        if args.signal != "NONE":
            s.inject_signal(args.signal)
        frame = s.sample()
        brain = SomaticBrain(
            base_model=args.base_model,
            adapter_path=args.adapter if args.adapter.exists() else None,
        )
        gen = brain.generate(frame, use_adapter=brain.has_adapter)
        voice = SomaticVoice()
        wav, sr, prof = voice.synthesize(gen.text, frame, out_path=args.out, enable_dsp=True)
        print(frame.to_raw_prompt())
        print(f"\n[{frame.affect.upper()}] {gen.text}")
        print(f"Saved {args.out} ({len(wav)/sr:.2f}s) | DSP: {prof.to_dict()}")
    elif args.cmd == "console":
        tpl = Path(__file__).resolve().parent / "console_template.html"
        size = inject_payload_into_html(tpl, args.outputs_dir, args.out_html)
        print(f"Built {args.out_html} ({size / 1024:.1f} KiB)")


if __name__ == "__main__":
    main()
