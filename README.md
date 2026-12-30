# `somaticd` — Somatic OS Daemon ("Ghost in `/proc`")

A tiny Linux daemon wired directly into live `/proc` telemetry, temporal regime history, and POSIX signals—fine-tuned with LoRA to translate raw kernel physiology into terse **1990s Navi / Ghost-in-the-Shell** inner monologue, voiced through **dual switchable audio engines** with bold somatic audio DSP.

## Dual First-Class Voice Engines + Bold Somatic DSP
Switch freely between two zero-ASMR cybernetic voices (`--engine lain_klatt` or `--engine cyber_neural`), both sharing the same unmistakable per-state DSP rack:

- **`lain_klatt`** — 1990s Klatt formant synthesis via `espeak-ng` (`klatt2`/`klatt3`), evoking *Serial Experiments Lain*'s Navi / MacinTalk aesthetic.
- **`cyber_neural`** — Deadpan, androgynous Kokoro ONNX blend (`af_river` + `bm_daniel`) routed through metallic comb resonance.

### Affective & Compound State Spectrum (13 States)
`somaticd` models **positive digital well-being**, **stress**, **compound overload**, and **liminal thresholds** with rolling temporal context (`prev_regime(dur) -> streak`):

| State | Category | Physical / Temporal Trigger | Somatic Audio DSP |
| :--- | :--- | :--- | :--- |
| **`calm`** | Positive | Low CPU, open RAM, zero swap, quiet sockets | Clean presence · 55 Hz CRT transformer hum · sterile room |
| **`long_idle`** | Positive | Hours of uninterrupted stillness | Hushed midnight presence · deeper room air |
| **`cold_boot`** | Positive | Freshly booted (`uptime < 90s`), cold cache | Crisp air · brief workstation boot chime |
| **`flow`** | Positive | Smooth 24–78% compute rhythm, zero pressure | Presence boost · dual-tap chorus shimmer · subtle 4 Hz pulse |
| **`flow_care`** | Positive | `SIGUSR1` operator check-in while locked in `flow` | Shimmering flow + subtle warm Maj9 glow |
| **`relief`** | Positive | Sharp negative CPU/RAM delta after strain (alone or + `SIGUSR1`) | Filter sweeps open `720 Hz → 9.8 kHz` · warm 90s-BIOS Maj9 tail |
| **`contact`** | Positive | `SIGUSR1` care pulse during calm, or a single polite socket | Close-mic clarity · soft handshake chime |
| **`fever`** | Stress | CPU pinned ≥ 78%, load > cores, thermal climb | `1.18×` rate · 6-bit crush · hard drive · 140 Hz ring-mod · stutters |
| **`fog`** | Stress | RAM ≥ 68% or active swap paging | `0.80×` slow · steep `880 Hz` underwater LPF · tape warble · cavern verb |
| **`overload`** | Stress | Compound `fever + fog` simultaneously | Claustrophobic `1.7 kHz` LPF + 5.5-bit crush + heavy drive + stutters |
| **`io_stall`** | Stress | `iowait ≥ 18%` (cores ready, blocked on disk) | Dragged `0.86×` clock · 4 rhythmic read-head stalls |
| **`intrusion`** | Stress | Burst of transient TCP states or fork storm (`≥ 40/s`) | Numbers-station bandpass (`480–2350 Hz`) · metallic comb · packet clicks |
| **`vertigo`** | Liminal | Caught `SIGTERM` shutdown or `SIGUSR2` voltage drop | Full-octave CRT power-down collapse · flyback whine · relay click |

## Design Principles
- **Zero label leaks:** During training and inference, the model sees raw `/proc` metrics, a non-affect temporal history tag (`hist=hot(42s)->streak(2s)`), and single-channel peripheral receptors (`thermo`, `baro`, `io`, `wire`, `delta`)—never an emotion/affect label.
- **Zero-cringe corpus discipline:** Automated anti-cliché linting enforces terse 5–28 word Navi/netrunner registers grounded in concrete telemetry numbers, plus single-channel **contrastive minimal pairs**.
- **Web-ready audio hooks:** `somaticd speak --dry` exports clean unprocessed vocals alongside structured DSP profiles (`DspProfile.to_dict()`) for future live in-browser WebAudio DSP interfaces.

## Quickstart

```bash
# 1. Generate v2 corpus (376 train + 26 held-out eval + 24 contrastive flip pairs)
python -m somaticd.cli dataset

# 2. Fast CPU sanity LoRA (Qwen2.5-0.5B-Instruct, 96-example slice)
python -m somaticd.cli train --max-train-examples 88 --epochs 2

# 3. Full GPU LoRA run (Qwen2.5-3B-Instruct over full v2 corpus)
python -m somaticd.cli train --config configs/train_gpu_3b.json

# 4. Run single-channel Contrastive Flip Evaluation (Base vs. LoRA)
python -m somaticd.cli eval-contrastive

# 5. Run live Linux perturbations + dual-engine audio export
python -m somaticd.cli bench

# 6. Launch live nervous-system TUI with chosen voice engine
python -m somaticd.cli watch --speak --engine lain_klatt
python -m somaticd.cli watch --speak --engine cyber_neural
```

### Interacting Live via POSIX Signals
`somaticd watch` displays its PID in the header. From another tmux pane:
```bash
kill -USR1 <pid>   # Operator check-in / care pulse (contact, flow_care, or relief)
kill -USR2 <pid>   # Voltage-drop interrupt jolt (vertigo)
kill -TERM <pid>   # Graceful shutdown monologue + clean exit
```

## v2 CPU Baseline (Contrastive Flip Eval)
Sanity check on 4 CPUs (`Qwen/Qwen2.5-0.5B-Instruct`, rank-12 LoRA, 88-example slice of the 376-example v2 corpus, 2 epochs, 492s):
- **Held-out eval perplexity (13 states):** `112.18 → 32.59 → 29.18` (vs. `40.28` on v1).
- **8-axis Single-Channel Contrastive Flip Eval (`Base` → `v2 LoRA`):**
  - Overall score: **`0.625 → 0.875`**
  - Single-channel flip accuracy: **`12.5% → 37.5%`** (exact hits on `io_stall`, `SIGTERM`, `SIGUSR1`, `overload`)
  - Conciseness (5–30w): **`37.5% → 100.0%`** · Cliché-free rate: **`100.0%`**
- **Next step on GPU:** With only ~6 examples per state on 0.5B CPU, continuous spikes (`cpu_spike`, `mem_squeeze`) still fall back to the calm prior—running `python -m somaticd.cli train --config configs/train_gpu_3b.json` across the full 376+ example v2 corpus on GPU is the clean next step to push flip accuracy near 100%.

## Project Layout
- `somaticd/telemetry.py` — `/proc` + POSIX signal sampler with temporal regime history and 13 core/compound states.
- `somaticd/dataset.py` — Versatile zero-cringe v2 SFT corpus generator with automated cliché linting and single-channel contrastive minimal pairs.
- `somaticd/train_lora.py` — Assistant-only causal LM LoRA trainer with exact masked-`lm_head` CPU optimization (`~2×` speedup) + GPU scaling config.
- `somaticd/eval_contrastive.py` — Single-channel Contrastive Flip & Spillover evaluation suite.
- `somaticd/tts_dsp.py` — Dual-engine voice synth (`lain_klatt` & `cyber_neural`) + bold somatic audio DSP rack + dry/wet export.
- `somaticd/audition.py` — Standalone A/B voice & DSP audition generator.
- `somaticd/perturb.py` — Live Linux perturbation & operator-care benchmark.
- `somaticd/tui.py` — Live Rich terminal nervous-system monitor.
- `configs/train_gpu_3b.json` — Ready-to-run GPU LoRA config for `Qwen/Qwen2.5-3B-Instruct`.
