"""CPU-friendly & GPU-scalable LoRA fine-tuning for somaticd.

Trains an assistant-only causal LM LoRA adapter that maps strictly raw /proc + signal
telemetry frames into Lain x Netrunner first-person somatic monologues.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Dict, List

import torch
from peft import LoraConfig, get_peft_model
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

from somaticd.dataset import build_datasets
from somaticd.model import DEFAULT_BASE_MODEL


class SomaticChatDataset(Dataset):
    """Tokenizes chat examples and masks prompt tokens (-100) so loss is assistant-only."""

    def __init__(
        self,
        jsonl_path: Path,
        tokenizer,
        max_len: int = 320,
        max_examples: int | None = None,
    ) -> None:
        self.samples: List[Dict[str, torch.Tensor]] = []
        with jsonl_path.open("r", encoding="utf-8") as f:
            rows = [json.loads(line) for line in f if line.strip()]
        if max_examples is not None:
            rows = rows[:max_examples]

        for row in rows:
            msgs = row["messages"]
            prompt_str = tokenizer.apply_chat_template(
                msgs[:-1], tokenize=False, add_generation_prompt=True
            )
            full_str = tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=False
            )
            prompt_ids = tokenizer(prompt_str, add_special_tokens=False)["input_ids"]
            full_ids = tokenizer(
                full_str, add_special_tokens=False, truncation=True, max_length=max_len
            )["input_ids"]
            assert len(full_ids) < max_len, (
                f"Sample hit max_len={max_len} (prompt={len(prompt_ids)}); raise max_len!"
            )

            labels = [-100] * min(len(prompt_ids), len(full_ids)) + full_ids[
                min(len(prompt_ids), len(full_ids)) :
            ]
            assert sum(1 for x in labels if x != -100) >= 5, "Assistant tokens truncated!"
            self.samples.append(
                {
                    "input_ids": torch.tensor(full_ids, dtype=torch.long),
                    "labels": torch.tensor(labels, dtype=torch.long),
                }
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return self.samples[idx]


def make_collate_fn(pad_id: int):
    def collate(batch: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
        max_len = max(x["input_ids"].size(0) for x in batch)
        input_ids = torch.full((len(batch), max_len), pad_id, dtype=torch.long)
        attention_mask = torch.zeros((len(batch), max_len), dtype=torch.long)
        labels = torch.full((len(batch), max_len), -100, dtype=torch.long)
        for i, item in enumerate(batch):
            L = item["input_ids"].size(0)
            input_ids[i, :L] = item["input_ids"]
            attention_mask[i, :L] = 1
            labels[i, :L] = item["labels"]
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }

    return collate


def _compute_masked_lm_loss(model, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
    """Exact assistant-only CE loss without wasting 151k-vocab lm_head matmuls on -100 tokens."""
    labels = batch["labels"]
    base_causal = getattr(model, "base_model", model)
    base_causal = getattr(base_causal, "model", base_causal)
    backbone = getattr(base_causal, "model", None)
    lm_head = getattr(base_causal, "lm_head", None)
    if backbone is None or lm_head is None:
        return model(**batch).loss

    out = backbone(
        input_ids=batch["input_ids"],
        attention_mask=batch["attention_mask"],
    )
    hidden = out.last_hidden_state[:, :-1, :]
    target = labels[:, 1:]
    mask = target != -100
    if not bool(mask.any()):
        return model(**batch).loss
    logits = lm_head(hidden[mask])
    return torch.nn.functional.cross_entropy(logits.float(), target[mask])


@torch.no_grad()
def evaluate_loss(model, loader: DataLoader, device: str) -> float:
    model.eval()
    total_loss = 0.0
    n = 0
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        loss = _compute_masked_lm_loss(model, batch)
        total_loss += float(loss.item())
        n += 1
    model.train()
    return total_loss / max(n, 1)


def train_lora(
    base_model: str = DEFAULT_BASE_MODEL,
    data_dir: Path = Path("data"),
    out_dir: Path = Path("outputs/lora_adapter"),
    epochs: int = 3,
    batch_size: int = 4,
    grad_accum: int = 2,
    lr: float = 3.5e-4,
    lora_r: int = 12,
    lora_alpha: int = 24,
    max_len: int = 320,
    train_per_state: int = 28,
    max_train_examples: int | None = None,
    seed: int = 42,
) -> Dict[str, object]:
    torch.manual_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))

    train_path = data_dir / "somatic_train.jsonl"
    eval_path = data_dir / "somatic_eval.jsonl"
    if not train_path.exists() or not eval_path.exists():
        train_path, eval_path, _ = build_datasets(
            data_dir, train_per_state=train_per_state, eval_per_state=2, seed=seed
        )

    print(f"[train_lora] device={device} base_model={base_model}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(base_model, dtype=dtype).to(device)
    model.config.use_cache = False

    lora_cfg = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    train_ds = SomaticChatDataset(
        train_path, tokenizer, max_len=max_len, max_examples=max_train_examples
    )
    eval_ds = SomaticChatDataset(eval_path, tokenizer, max_len=max_len)
    collate = make_collate_fn(tokenizer.pad_token_id)

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, collate_fn=collate
    )
    eval_loader = DataLoader(
        eval_ds, batch_size=batch_size, shuffle=False, collate_fn=collate
    )

    init_eval_loss = evaluate_loss(model, eval_loader, device)
    print(f"[train_lora] initial eval loss: {init_eval_loss:.4f} (ppl={math.exp(init_eval_loss):.2f})", flush=True)

    total_opt_steps = math.ceil(len(train_loader) / grad_accum) * epochs
    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=lr,
        weight_decay=0.01,
    )
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max(2, total_opt_steps // 8),
        num_training_steps=total_opt_steps,
    )

    history = []
    t_start = time.perf_counter()
    global_step = 0
    out_dir.mkdir(parents=True, exist_ok=True)
    model.train()

    for epoch in range(1, epochs + 1):
        ep_loss = 0.0
        n_batches = 0
        optimizer.zero_grad(set_to_none=True)
        for step, batch in enumerate(train_loader, start=1):
            batch = {k: v.to(device) for k, v in batch.items()}
            raw_loss = _compute_masked_lm_loss(model, batch)
            loss = raw_loss / grad_accum
            loss.backward()
            ep_loss += float(raw_loss.item())
            n_batches += 1

            if step % grad_accum == 0 or step == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                if global_step % 8 == 0:
                    print(
                        f"  [step {global_step}/{total_opt_steps}] "
                        f"loss={ep_loss / n_batches:.4f} elapsed={time.perf_counter() - t_start:.1f}s",
                        flush=True,
                    )

        avg_train = ep_loss / max(n_batches, 1)
        avg_eval = evaluate_loss(model, eval_loader, device)
        elapsed = time.perf_counter() - t_start
        rec = {
            "epoch": epoch,
            "train_loss": round(avg_train, 4),
            "eval_loss": round(avg_eval, 4),
            "eval_ppl": round(math.exp(min(avg_eval, 10.0)), 2),
            "elapsed_s": round(elapsed, 1),
        }
        history.append(rec)
        # Checkpoint every epoch so progress is never lost
        model.save_pretrained(str(out_dir))
        tokenizer.save_pretrained(str(out_dir))
        print(
            f"[train_lora] epoch {epoch}/{epochs} | "
            f"train={avg_train:.4f} eval={avg_eval:.4f} (ppl={rec['eval_ppl']}) | "
            f"elapsed={elapsed:.1f}s",
            flush=True,
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))

    meta = {
        "base_model": base_model,
        "device": device,
        "epochs": epochs,
        "lora_r": lora_r,
        "lora_alpha": lora_alpha,
        "train_examples": len(train_ds),
        "eval_examples": len(eval_ds),
        "initial_eval_loss": round(init_eval_loss, 4),
        "initial_eval_ppl": round(math.exp(min(init_eval_loss, 10.0)), 2),
        "final_eval_loss": history[-1]["eval_loss"],
        "final_eval_ppl": history[-1]["eval_ppl"],
        "total_seconds": round(time.perf_counter() - t_start, 1),
        "history": history,
    }
    (out_dir / "training_metrics.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8"
    )
    print(f"[train_lora] saved adapter + metrics to {out_dir}")
    return meta


def main() -> None:
    p = argparse.ArgumentParser(description="Train somaticd LoRA adapter")
    p.add_argument("--config", type=Path, default=None, help="Optional JSON config file")
    p.add_argument("--base-model", type=str, default=DEFAULT_BASE_MODEL)
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    p.add_argument("--out-dir", type=Path, default=Path("outputs/lora_adapter"))
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--lr", type=float, default=3.5e-4)
    p.add_argument("--lora-r", type=int, default=12)
    p.add_argument("--lora-alpha", type=int, default=24)
    p.add_argument("--train-per-state", type=int, default=28)
    args = p.parse_args()

    kwargs = {
        "base_model": args.base_model,
        "data_dir": args.data_dir,
        "out_dir": args.out_dir,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "lr": args.lr,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "train_per_state": args.train_per_state,
    }
    if args.config is not None:
        cfg = json.loads(args.config.read_text(encoding="utf-8"))
        for k, v in cfg.items():
            if k in ("data_dir", "out_dir"):
                kwargs[k] = Path(v)
            elif k in kwargs:
                kwargs[k] = v

    train_lora(**kwargs)


if __name__ == "__main__":
    main()
