"""Controlled live Linux perturbation & positive-care benchmark suite.

Applies real OS perturbations and positive interventions on this machine:
  1. calm_baseline        — quiet idle box
  2. gentle_contact       — real SIGUSR1 operator care pulse while calm
  3. productive_flow      — smooth 2-core steady compute (~45-55% CPU)
  4. cpu_fever            — 5-worker CPU saturation (~96-100% CPU)
  5. afterglow_relief     — abrupt cooldown + SIGUSR1 care check-in
  6. memory_fog           — controlled ~74% RAM allocation (safely released)
  7. port_knock_intrusion — rapid loopback TCP handshake burst in /proc/net/tcp
  8. graceful_shutdown    — real caught SIGTERM threshold event

For each live /proc frame, compares Base LM vs. Somatic-LoRA (text, entropy,
affective alignment, latency) and synthesizes somatic-DSP-modulated Kokoro TTS.
"""

from __future__ import annotations

import json
import math
import multiprocessing as mp
import os
import re
import signal
import socket
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional

from somaticd.model import DEFAULT_BASE_MODEL, SomaticBrain
from somaticd.telemetry import SomaticFrame, SomaticSampler
from somaticd.tts_dsp import SomaticVoice


# Lexicon probes for transparent, reproducible Base-vs-LoRA affective alignment scoring
AFFECT_KEYWORDS: Dict[str, List[str]] = {
    "calm": ["quiet", "cool", "still", "idle", "calm", "clear", "steady", "peace", "open", "light", "sleep", "gentle", "rest"],
    "flow": ["hum", "rhythm", "cadence", "flow", "steady", "warm", "smooth", "clean", "groove", "momentum", "focus", "lucid", "good", "work", "sweet", "awake", "bright"],
    "relief": ["relief", "cool", "exhale", "breath", "drop", "broke", "clear", "ease", "free", "thank", "better", "afterglow", "calm", "settled", "lighter", "reced"],
    "contact": ["sigusr1", "glass", "hello", "here", "check", "ping", "signal", "socket", "handshake", "company", "thank", "warm", "curious", "tap", "reach", "listen", "glad"],
    "fever": ["hot", "heat", "burn", "pin", "ceil", "redline", "copper", "static", "boil", "clip", "overclock", "voltage", "fever", "race", "scream", "melt", "strain", "spike", "saturat"],
    "fog": ["fog", "swap", "hazy", "muffl", "memory", "ram", "disk", "page", "slow", "underwater", "mist", "cramp", "tight", "heavy", "blur", "dim", "syrup", "evict", "crowded"],
    "intrusion": ["socket", "port", "knock", "handshake", "fork", "pid", "probe", "swarm", "wire", "perimeter", "alert", "watch", "footstep", "intrusion", "burst", "spike", "uninvited", "door"],
    "vertigo": ["sigterm", "sigusr2", "sleep", "shutdown", "reboot", "boot", "dark", "tilt", "spin", "vertigo", "jolt", "flush", "goodbye", "goodnight", "closing", "power", "drop", "fold", "dim"],
}

RAW_SYNTAX_RE = re.compile(r"\b(cpu=|mem=|iowait=|procs=|net=est:|sig=|swap=)\b", re.IGNORECASE)


def score_utterance(text: str, target_affect: str) -> Dict[str, object]:
    """Transparent heuristic rubric for Base vs. LoRA comparison."""
    lower = text.lower()
    words = text.split()
    no_raw_echo = not bool(RAW_SYNTAX_RE.search(text))
    concise = 8 <= len(words) <= 48
    hits = [kw for kw in AFFECT_KEYWORDS.get(target_affect, []) if kw in lower]
    affect_match = len(hits) >= 1
    first_person = any(tok in re.findall(r"[a-z']+", lower) for tok in ("i", "i'm", "my", "me", "i've", "i'll"))
    score = (
        (0.35 if affect_match else 0.0)
        + (0.25 if no_raw_echo else 0.0)
        + (0.20 if concise else 0.0)
        + (0.20 if first_person else 0.0)
    )
    return {
        "score": round(score, 2),
        "affect_match": affect_match,
        "matched_cues": hits[:5],
        "no_raw_echo": no_raw_echo,
        "concise": concise,
        "first_person": first_person,
        "word_count": len(words),
    }


def _cpu_worker(stop_evt: mp.Event, duty: float = 1.0) -> None:
    """Burn CPU cleanly until stop_evt is set. duty in (0, 1]."""
    x = 1.0001
    period = 0.05
    while not stop_evt.is_set():
        t0 = time.monotonic()
        busy_until = t0 + period * duty
        while time.monotonic() < busy_until:
            x = math.sin(x) * math.cos(x) + 1.00001
        if duty < 0.99:
            time.sleep(period * (1.0 - duty))


def _mem_holder(target_gb: float, ready_evt: mp.Event, stop_evt: mp.Event) -> None:
    """Commit real anonymous RSS pages quickly via strided 4KiB page faults."""
    import numpy as np

    chunks = []
    chunk_bytes = 256 * 1024 * 1024  # 256 MiB
    n_chunks = max(1, int(round(target_gb * 1024 / 256)))
    try:
        for _ in range(n_chunks):
            if stop_evt.is_set():
                break
            arr = np.empty(chunk_bytes, dtype=np.uint8)
            # Touch 1 byte per 4KiB page: commits full RSS with minimal write bandwidth
            arr[::4096] = 1
            chunks.append(arr)
        ready_evt.set()
        while not stop_evt.is_set():
            time.sleep(0.05)
    finally:
        chunks.clear()


def _fire_port_knock(n_conns: int = 24) -> None:
    """Open a real loopback listener and hammer it with short-lived TCP handshakes."""
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", 0))
    port = srv.getsockname()[1]
    srv.listen(64)
    srv.settimeout(0.3)

    accepted: List[socket.socket] = []

    def accept_loop():
        deadline = time.monotonic() + 1.5
        while time.monotonic() < deadline and len(accepted) < n_conns:
            try:
                conn, _ = srv.accept()
                accepted.append(conn)
            except OSError:
                break

    t = threading.Thread(target=accept_loop, daemon=True)
    t.start()

    clients: List[socket.socket] = []
    for _ in range(n_conns):
        try:
            c = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            c.settimeout(0.3)
            c.connect(("127.0.0.1", port))
            clients.append(c)
        except OSError:
            pass
    t.join(timeout=1.5)
    # Close client-side first so real TIME_WAIT transient sockets populate /proc/net/tcp
    for c in clients:
        try:
            c.close()
        except OSError:
            pass
    for a in accepted:
        try:
            a.close()
        except OSError:
            pass
    srv.close()


def capture_live_scenarios() -> List[Dict[str, object]]:
    """Run all 8 real Linux OS perturbations & care events and capture live SomaticFrames."""
    sampler = SomaticSampler(register_signals=True)
    # Warm baseline reference
    time.sleep(0.6)
    sampler.sample()

    scenarios: List[Dict[str, object]] = []

    # 1. Calm baseline
    time.sleep(1.0)
    f_calm = sampler.sample()
    scenarios.append({
        "id": "01_calm_baseline",
        "title": "Homeostatic Calm",
        "category": "positive",
        "intervention": "Idle machine, cool cores, clear RAM",
        "frame": f_calm,
    })

    # 2. Gentle operator contact (real POSIX SIGUSR1)
    time.sleep(0.6)
    os.kill(os.getpid(), signal.SIGUSR1)
    time.sleep(0.25)
    f_contact = sampler.sample()
    scenarios.append({
        "id": "02_gentle_contact",
        "title": "Operator Care Pulse (SIGUSR1)",
        "category": "positive",
        "intervention": "Sent live POSIX SIGUSR1 check-in during calm",
        "frame": f_contact,
    })

    # 3. Productive flow (smooth 2-core midrange load on 4-core VM)
    stop_flow = mp.Event()
    flow_workers = [mp.Process(target=_cpu_worker, args=(stop_flow, 0.92)) for _ in range(max(1, sampler.n_cpus // 2))]
    for w in flow_workers:
        w.start()
    time.sleep(1.4)
    f_flow = sampler.sample()
    stop_flow.set()
    for w in flow_workers:
        w.join(timeout=2.0)
    scenarios.append({
        "id": "03_productive_flow",
        "title": "Productive Compute Flow",
        "category": "positive",
        "intervention": f"Steady {len(flow_workers)}-core compute rhythm (~45-55% CPU, zero swap)",
        "frame": f_flow,
    })

    # Brief settle before fever
    time.sleep(0.8)
    sampler.sample()

    # 4. CPU fever (5 saturated workers on 4 cores)
    stop_burn = mp.Event()
    burn_workers = [mp.Process(target=_cpu_worker, args=(stop_burn, 1.0)) for _ in range(sampler.n_cpus + 2)]
    for w in burn_workers:
        w.start()
    # Let thermal proxy + run queue build over 3 samples
    for _ in range(3):
        time.sleep(1.0)
        f_fever = sampler.sample()
    scenarios.append({
        "id": "04_cpu_fever",
        "title": "Thermal CPU Fever",
        "category": "stress",
        "intervention": f"{len(burn_workers)} saturated compute workers pinning CPU ~98%",
        "frame": f_fever,
    })

    # 5. Afterglow relief (abrupt stop + operator SIGUSR1 check-in!)
    stop_burn.set()
    for w in burn_workers:
        w.join(timeout=3.0)
    time.sleep(1.3)
    os.kill(os.getpid(), signal.SIGUSR1)
    time.sleep(0.15)
    f_relief = sampler.sample()
    scenarios.append({
        "id": "05_afterglow_relief",
        "title": "Cooldown Relief + Care (SIGUSR1)",
        "category": "positive",
        "intervention": "Released CPU burn (-90% delta) + sent SIGUSR1 check-in",
        "frame": f_relief,
    })

    # 6. Memory fog (real ~74% RAM pressure via 4 parallel strided page-faulters)
    mem_total_gb = 15.0
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as mf:
            for line in mf:
                if line.startswith("MemTotal:"):
                    mem_total_gb = int(line.split()[1]) / (1024 * 1024)
                    break
    except OSError:
        pass
    alloc_gb = max(1.0, min(mem_total_gb * 0.72, mem_total_gb - 3.2))
    n_mem_workers = 4
    per_worker_gb = alloc_gb / n_mem_workers
    mem_stop = mp.Event()
    mem_readies = [mp.Event() for _ in range(n_mem_workers)]
    mem_procs = [
        mp.Process(target=_mem_holder, args=(per_worker_gb, ev, mem_stop))
        for ev in mem_readies
    ]
    for p in mem_procs:
        p.start()
    for ev in mem_readies:
        ev.wait(timeout=30.0)
    # Flush the page-faulting CPU burst so we capture pure quiet memory fog
    sampler.sample()
    time.sleep(1.1)
    f_fog = sampler.sample()
    mem_stop.set()
    for p in mem_procs:
        p.join(timeout=6.0)
        if p.is_alive():
            p.terminate()
            p.join(timeout=2.0)
    scenarios.append({
        "id": "06_memory_fog",
        "title": "Memory Pressure Fog",
        "category": "stress",
        "intervention": f"Allocated & committed ~{alloc_gb:.1f} GiB real RAM ({f_fog.mem_pct:.0f}% used), then freed",
        "frame": f_fog,
    })

    # Settle after RAM release
    time.sleep(0.8)
    sampler.sample()

    # 7. Port-knock intrusion (24 rapid loopback TCP handshakes)
    _fire_port_knock(n_conns=24)
    time.sleep(0.25)
    f_intrusion = sampler.sample()
    scenarios.append({
        "id": "07_port_knock_intrusion",
        "title": "Port-Knock Socket Swarm",
        "category": "stress",
        "intervention": "Fired 24 rapid loopback TCP connections flooding /proc/net/tcp TIME_WAIT",
        "frame": f_intrusion,
    })

    # 8. Graceful shutdown threshold (real caught SIGTERM)
    time.sleep(0.7)
    os.kill(os.getpid(), signal.SIGTERM)
    time.sleep(0.2)
    f_vertigo = sampler.sample()
    scenarios.append({
        "id": "08_graceful_shutdown",
        "title": "Shutdown Threshold (SIGTERM)",
        "category": "liminal",
        "intervention": "Caught live POSIX SIGTERM cleanly in signal mask",
        "frame": f_vertigo,
    })

    # Restore default SIGTERM handler
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    return scenarios


def run_benchmark(
    adapter_path: Path,
    out_dir: Path,
    base_model: str = DEFAULT_BASE_MODEL,
    synthesize_audio: bool = True,
    seed: int = 1337,
) -> Dict[str, object]:
    out_dir.mkdir(parents=True, exist_ok=True)
    audio_dir = out_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)

    print("[bench] 1/3 Capturing 8 live Linux /proc perturbations & care events...")
    scenarios = capture_live_scenarios()
    for sc in scenarios:
        f: SomaticFrame = sc["frame"]  # type: ignore[assignment]
        print(
            f"  - {sc['id']:24s} | affect={f.affect:9s} | "
            f"cpu={f.cpu_pct:5.1f}% (d={f.d_cpu:+5.1f}%) mem={f.mem_pct:4.1f}% "
            f"trans={f.tcp_transient:2d} sig={f.signal_event}"
        )

    print(f"[bench] 2/3 Loading {base_model} + adapter {adapter_path}...")
    brain = SomaticBrain(base_model=base_model, adapter_path=adapter_path)
    voice = SomaticVoice() if synthesize_audio else None

    print("[bench] 3/3 Running Base vs. Somatic-LoRA inference + neural TTS/DSP...")
    records = []
    for idx, sc in enumerate(scenarios):
        f = sc["frame"]  # type: ignore[assignment]
        base_gen = brain.generate(f, use_adapter=False, seed=seed + idx, temperature=0.70)
        lora_gen = brain.generate(f, use_adapter=True, seed=seed + idx, temperature=0.70)

        base_eval = score_utterance(base_gen.text, f.affect)
        lora_eval = score_utterance(lora_gen.text, f.affect)

        audio_rel = None
        audio_files: Dict[str, str] = {}
        dsp_info = None
        audio_dur_s = None
        if voice is not None:
            for eng in ("lain_klatt", "cyber_neural"):
                wav_name = f"{sc['id']}_{eng}.wav"
                wav_path = audio_dir / wav_name
                wav, sr, prof = voice.synthesize(
                    lora_gen.text, f, out_path=wav_path, enable_dsp=True, engine=eng  # type: ignore[arg-type]
                )
                audio_files[eng] = f"audio/{wav_name}"
                if eng == "lain_klatt":
                    audio_rel = audio_files[eng]
                    dsp_info = prof.to_dict()
                    audio_dur_s = round(len(wav) / sr, 2)

        rec = {
            "id": sc["id"],
            "title": sc["title"],
            "category": sc["category"],
            "intervention": sc["intervention"],
            "frame": f.to_dict(),
            "base": {
                "text": base_gen.text,
                "mean_entropy": round(base_gen.mean_entropy, 3),
                "max_entropy": round(base_gen.max_entropy, 3),
                "num_tokens": base_gen.num_tokens,
                "latency_s": round(base_gen.latency_s, 2),
                "eval": base_eval,
            },
            "lora": {
                "text": lora_gen.text,
                "mean_entropy": round(lora_gen.mean_entropy, 3),
                "max_entropy": round(lora_gen.max_entropy, 3),
                "num_tokens": lora_gen.num_tokens,
                "latency_s": round(lora_gen.latency_s, 2),
                "eval": lora_eval,
            },
            "audio_file": audio_rel,
            "audio_files": audio_files,
            "audio_duration_s": audio_dur_s,
            "dsp": dsp_info,
        }
        records.append(rec)
        print(f"\n[{sc['id']}] ({f.affect.upper()})")
        print(f"  BASE ({base_eval['score']:.2f}): {base_gen.text}")
        print(f"  LORA ({lora_eval['score']:.2f}): {lora_gen.text}")
        if audio_rel:
            print(f"  AUDIO: {audio_rel} ({audio_dur_s}s)")

    base_avg = sum(r["base"]["eval"]["score"] for r in records) / len(records)
    lora_avg = sum(r["lora"]["eval"]["score"] for r in records) / len(records)
    base_ent = sum(r["base"]["mean_entropy"] for r in records) / len(records)
    lora_ent = sum(r["lora"]["mean_entropy"] for r in records) / len(records)

    summary = {
        "base_model": base_model,
        "adapter_path": str(adapter_path),
        "num_scenarios": len(records),
        "base_avg_score": round(base_avg, 3),
        "lora_avg_score": round(lora_avg, 3),
        "base_avg_entropy": round(base_ent, 3),
        "lora_avg_entropy": round(lora_ent, 3),
        "base_affect_match_rate": round(
            sum(1 for r in records if r["base"]["eval"]["affect_match"]) / len(records), 3
        ),
        "lora_affect_match_rate": round(
            sum(1 for r in records if r["lora"]["eval"]["affect_match"]) / len(records), 3
        ),
        "scenarios": records,
    }
    res_path = out_dir / "bench_results.json"
    res_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[bench] Done! Base avg={base_avg:.3f} vs LoRA avg={lora_avg:.3f} -> saved {res_path}")
    return summary


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    run_benchmark(root / "outputs" / "lora_adapter", root / "outputs")
