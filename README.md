# `somaticd` — Somatic OS Daemon ("Ghost in `/proc`")

A tiny Linux daemon wired directly into live `/proc` telemetry and POSIX signals, fine-tuned with LoRA to translate raw kernel physiology into brief **Lain × Netrunner** first-person inner monologue—spoken aloud through Kokoro ONNX neural TTS with live somatic audio DSP modulation.

Unlike purely "haunted/suffering" stress demos, `somaticd` models a **full affective spectrum**—including positive digital well-being:

| State | Polarity | Raw `/proc` & Signal Signature | Voice & Audio DSP |
| :--- | :--- | :--- | :--- |
| **`calm`** | Positive | Low CPU, wide free RAM, zero swap, quiet sockets | Intimate `af_nicole` blend, cool clarity, soft room tail |
| **`flow`** | Positive | Smooth 25–75% compute rhythm, zero memory pressure | Crisp `af_sky` blend, articulate cadence, warm harmonic sheen |
| **`relief`** | Positive | Sharp negative CPU/RAM delta after strain, or `SIGUSR1` cooldown | Gentle exhale pace, clean open high end, warm afterglow |
| **`contact`** | Positive | Live `SIGUSR1` operator check-in pulse, or a single clean socket | Warm, attentive, close-mic curiosity |
| **`fever`** | Stress | CPU pinned ≥ 80%, run queue > cores, thermal climb | Faster cadence, tight upper-mid focus, subtle soft overdrive + micro-stutter |
| **`fog`** | Stress | RAM ≥ 68% or active swap paging | Slowed pace, warm low-pass filter (`~1.9–3 kHz`), distant echo |
| **`intrusion`** | Stress | Burst of transient TCP states (`TIME_WAIT`/`SYN`) or fork storm | Dry netrunner comms bandpass, taut pace, onset glitch slices |
| **`vertigo`** | Liminal | Live `SIGTERM` shutdown threshold or `SIGUSR2` jolt | Digital buffer slice + gentle tape-slowdown droop at tail |

## Design Principle: No Label Leaks
During both LoRA training and live inference, the model sees **strictly raw telemetry** (`cpu`, `d_cpu`, `iowait`, `load`, `temp`, `mem`, `d_mem`, `swap`, `procs`, `forks`, `net`, `sig`, `up`)—never an affect label. The LoRA adapter learns the mapping from raw OS physiology and deltas directly into internal state and prose.

## Quickstart

```bash
# 1. Generate stratified raw-telemetry dataset
python -m somaticd.cli dataset

# 2. Train LoRA on CPU (Qwen2.5-0.5B-Instruct)
python -m somaticd.cli train

# 3. Scale to GPU (Qwen2.5-3B-Instruct)
python -m somaticd.cli train --config configs/train_gpu_3b.json

# 4. Run the 8 live Linux perturbations + care interventions (Base vs. LoRA + audio)
python -m somaticd.cli bench

# 5. Build the standalone interactive HTML audio playback console
python -m somaticd.cli console

# 6. Launch the live nervous-system TUI (with optional local speaker TTS)
python -m somaticd.cli watch --speak
```

### Interacting With a Live Daemon via POSIX Signals
When `somaticd watch` is running, it prints its PID in the header. From another terminal/tmux pane:

```bash
kill -USR1 <pid>   # Send an operator check-in / care pulse (triggers contact or relief)
kill -USR2 <pid>   # Send a sharp voltage-drop jolt (vertigo)
kill -TERM <pid>   # Trigger a graceful shutdown monologue before clean exit
```

## Empirical Snapshot (CPU-Only Proof of Concept)
Trained on 4 Xeon vCPUs (`Qwen/Qwen2.5-0.5B-Instruct`, LoRA `r=12, alpha=24`, 1.62M trainable params = 0.33%, exact masked-`lm_head` loss):

- **Held-out eval perplexity:** `135.75 → 45.03 (ep 1) → 40.28 (ep 2)` in **412s on CPU**.
- **8-state live `/proc` perturbation & care benchmark** (`Base 0.5B` vs `Somatic-LoRA`):
  - Alignment rubric score: **`0.731 → 0.825`**
  - Voice shift: generic system-health boilerplate → terse Lain × Netrunner inner monologue grounded in `SIGUSR1` care check-ins and `SIGTERM` shutdowns.
- **Ablation note:** Feeding raw floats alone vs. adding a single-channel **peripheral receptor layer** (`thermo`, `baro`, `wire`, `delta`—still zero affect labels) highlights how small models ground discrete symbolic events (`SIGUSR1`, `SIGTERM`) far faster than raw numeric thresholds; scaling to `Qwen2.5-3B-Instruct` via `configs/train_gpu_3b.json` is the natural GPU follow-up.

## Project Layout
- `somaticd/telemetry.py` — Zero-overhead `/proc/stat`, `/proc/meminfo`, `/proc/loadavg`, `/proc/net/tcp`, thermal/proxy, single-channel peripheral receptors, and POSIX signal sampler.
- `somaticd/dataset.py` — Curated Lain × Netrunner somatic corpus with strict train/eval split across all 8 states.
- `somaticd/train_lora.py` — Assistant-only causal LM LoRA trainer with exact masked-`lm_head` CPU optimization + GPU config support.
- `somaticd/model.py` — Unified `SomaticBrain` wrapper supporting live Base vs. LoRA toggling and per-token Shannon entropy logging.
- `somaticd/tts_dsp.py` — Kokoro ONNX neural TTS with dynamic voice-embedding interpolation (`af_nicole` / `af_sky`) + NumPy/SciPy somatic DSP chain.
- `somaticd/perturb.py` — Controlled live OS perturbation & positive-care benchmark.
- `somaticd/tui.py` — Live Rich terminal nervous-system monitor.
- `somaticd/console.py` & `somaticd/console_template.html` — Self-contained HTML audio playback & experiment console generator (OGG/Opus embedded).
- `configs/train_gpu_3b.json` — Ready-to-run GPU LoRA config for `Qwen/Qwen2.5-3B-Instruct`.
