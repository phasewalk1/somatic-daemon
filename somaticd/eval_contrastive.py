"""Contrastive Flip Evaluation Suite for somaticd.

Inspired by mechanistic boundary / spillover probing: takes pairs of telemetry
frames that share the EXACT same background context and flip ONLY ONE physical
channel (e.g. cpu 3% -> 96%, mem 12% -> 84%, trans 1 -> 26, sig NONE -> SIGUSR1),
then measures:
  1. Channel Sensitivity (Flip Accuracy): did the model's monologue genuinely flip
     from state A's semantic pole to state B's semantic pole?
  2. Spillover / Hallucination Avoidance: when ONLY memory spikes (while CPU stays
     at 3%), does it avoid hallucinating heat/fever? When calm, does it stay calm?
  3. Register Hygiene: concise 5-28 word Navi band, zero raw syntax echo, zero clichés.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, List, Optional

from somaticd.dataset import BANNED_CLICHES, build_datasets
from somaticd.model import DEFAULT_BASE_MODEL, SomaticBrain
from somaticd.telemetry import SomaticFrame


STATE_CUES: Dict[str, List[str]] = {
    "calm": ["quiet", "cool", "idle", "still", "clear", "empty", "low", "flat", "steady", "green", "open"],
    "long_idle": ["hours", "still", "idle", "quiet", "untouched", "long", "night", "waiting", "peaceful"],
    "cold_boot": ["boot", "seconds", "fresh", "cold", "awake", "woke", "online", "start", "orient"],
    "flow": ["rhythm", "pace", "speed", "warm", "clean", "steady", "smooth", "locked", "focus", "cadence", "sweet"],
    "flow_care": ["user-one", "sigusr1", "check", "groove", "pace", "steady", "watch", "company", "locked"],
    "relief": ["drop", "cool", "broke", "clear", "better", "thank", "user-one", "sigusr1", "exhale", "free", "down", "passed"],
    "contact": ["user-one", "sigusr1", "glass", "ping", "check", "hello", "here", "socket", "handshake", "link", "contact"],
    "fever": ["hot", "heat", "pin", "redline", "clip", "queue", "hundred", "96", "95", "94", "thermal", "saturat", "solder", "overdrive", "strain", "slip"],
    "fog": ["memory", "ram", "swap", "disk", "page", "slow", "muffl", "tight", "cramp", "hazy", "fog", "underwater", "squeez", "83", "84"],
    "overload": ["overload", "both", "cramp", "hot", "swap", "memory", "ram", "pin", "grind", "chok", "shrinking", "compound", "margin"],
    "io_stall": ["i/o", "iowait", "disk", "storage", "wait", "block", "stall", "read", "platter", "bottleneck", "pipe"],
    "intrusion": ["socket", "port", "knock", "probe", "fork", "pid", "swarm", "burst", "transient", "handshake", "wire", "perimeter", "26", "24"],
    "vertigo": ["fifteen", "sigterm", "sigusr2", "user-two", "flush", "boot", "shutdown", "power", "dark", "tilt", "vertigo", "jolt", "goodnight", "closing"],
}

# Negative spillover checks: cues that should NOT appear when only another channel is active
SPILLOVER_FORBIDDEN: Dict[str, List[str]] = {
    "calm": ["redline", "too hot", "overheat", "swapping", "port-knock", "sigterm", "fifteen"],
    "fog": ["too hot", "overheat", "redline", "port-knock", "sigterm"],
    "io_stall": ["too hot", "overheat", "port-knock", "sigterm"],
    "contact": ["too hot", "overheat", "swapping", "port-knock", "sigterm"],
}

RAW_SYNTAX_RE = re.compile(r"\b(cpu=|mem=|iowait=|procs=|net=est:|sig=|swap=|thermo=|baro=)\b", re.IGNORECASE)


def score_single(text: str, target_affect: str) -> Dict[str, object]:
    low = text.lower()
    words = text.split()
    cues = [c for c in STATE_CUES.get(target_affect, []) if c in low]
    affect_hit = len(cues) >= 1
    spill_hits = [s for s in SPILLOVER_FORBIDDEN.get(target_affect, []) if s in low]
    no_spillover = len(spill_hits) == 0
    cliche_hits = [b for b in BANNED_CLICHES if b in low]
    no_cliche = len(cliche_hits) == 0
    no_raw = not bool(RAW_SYNTAX_RE.search(text))
    concise = 5 <= len(words) <= 30

    score = (
        (0.40 if affect_hit else 0.0)
        + (0.20 if no_spillover else 0.0)
        + (0.15 if no_raw else 0.0)
        + (0.15 if concise else 0.0)
        + (0.10 if no_cliche else 0.0)
    )
    return {
        "score": round(score, 2),
        "affect_hit": affect_hit,
        "cues": cues[:4],
        "no_spillover": no_spillover,
        "spill_hits": spill_hits,
        "no_cliche": no_cliche,
        "no_raw": no_raw,
        "concise": concise,
        "words": len(words),
    }


def run_contrastive_eval(
    adapter_path: Optional[Path],
    data_dir: Path,
    out_path: Path,
    base_model: str = DEFAULT_BASE_MODEL,
    max_pairs: int = 8,
    seed: int = 2026,
) -> Dict[str, object]:
    contrast_path = data_dir / "somatic_contrastive_eval.jsonl"
    if not contrast_path.exists():
        build_datasets(data_dir)

    with contrast_path.open("r", encoding="utf-8") as f:
        pairs = [json.loads(line) for line in f if line.strip()][:max_pairs]

    brain = SomaticBrain(base_model=base_model, adapter_path=adapter_path)

    results = []
    for idx, pair in enumerate(pairs):
        fa = SomaticFrame(**{k: v for k, v in pair["a_frame"].items() if k != "raw_prompt"})
        fb = SomaticFrame(**{k: v for k, v in pair["b_frame"].items() if k != "raw_prompt"})

        entry: Dict[str, object] = {
            "pair_id": pair["pair_id"],
            "flip": pair["flip"],
            "a_affect": fa.affect,
            "b_affect": fb.affect,
        }
        for mode, use_ad in (("base", False), ("lora", True)):
            if mode == "lora" and not brain.has_adapter:
                continue
            ga = brain.generate(fa, use_adapter=use_ad, max_new_tokens=44, temperature=0.45, seed=seed + idx * 2)
            gb = brain.generate(fb, use_adapter=use_ad, max_new_tokens=44, temperature=0.45, seed=seed + idx * 2 + 1)
            sa = score_single(ga.text, fa.affect)
            sb = score_single(gb.text, fb.affect)
            flip_pass = bool(sa["affect_hit"] and sb["affect_hit"] and sa["no_spillover"] and sb["no_spillover"])
            entry[mode] = {
                "a_text": ga.text,
                "b_text": gb.text,
                "a_eval": sa,
                "b_eval": sb,
                "flip_pass": flip_pass,
                "mean_score": round(0.5 * (sa["score"] + sb["score"]), 3),
                "mean_entropy": round(0.5 * (ga.mean_entropy + gb.mean_entropy), 3),
            }
        results.append(entry)
        print(f"\n[{pair['flip']}] {fa.affect} -> {fb.affect}")
        for mode in ("base", "lora"):
            if mode in entry:
                m = entry[mode]
                tag = "PASS" if m["flip_pass"] else "MISS"
                print(f"  {mode.upper()} [{tag} {m['mean_score']:.2f}] A: {m['a_text']}")
                print(f"               B: {m['b_text']}")

    def _agg(mode: str) -> Dict[str, object]:
        ms = [r[mode] for r in results if mode in r]
        if not ms:
            return {}
        return {
            "flip_accuracy": round(sum(1 for m in ms if m["flip_pass"]) / len(ms), 3),
            "avg_score": round(sum(m["mean_score"] for m in ms) / len(ms), 3),
            "cliche_free_rate": round(
                sum(1 for m in ms if m["a_eval"]["no_cliche"] and m["b_eval"]["no_cliche"]) / len(ms), 3
            ),
            "concise_rate": round(
                sum(1 for m in ms if m["a_eval"]["concise"] and m["b_eval"]["concise"]) / len(ms), 3
            ),
            "avg_entropy": round(sum(m["mean_entropy"] for m in ms) / len(ms), 3),
        }

    summary = {
        "base_model": base_model,
        "adapter_path": str(adapter_path) if adapter_path else None,
        "num_pairs": len(results),
        "base_summary": _agg("base"),
        "lora_summary": _agg("lora"),
        "pairs": results,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[contrastive] Base: {summary['base_summary']}")
    print(f"[contrastive] LoRA: {summary['lora_summary']}")
    return summary


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    run_contrastive_eval(
        adapter_path=root / "outputs" / "lora_adapter",
        data_dir=root / "data",
        out_path=root / "outputs" / "contrastive_eval.json",
    )
