"""LoRA SFT baseline on the gold step-by-step solutions (loss on assistant tokens only).

python train_sft.py --model Qwen/Qwen3-1.7B --train train.jsonl --out runs/sft --n 8000 [--epochs 1]

Uses plain transformers + peft (no extra deps), fp16 by default.
Saves the adapter to <out>/adapter, timing/loss to <out>/train_metrics.json and the training logs required
for submission to <out>/logs/.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time

import torch
import transformers
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

import glob  # noqa: E402
import hashlib  # noqa: E402
import platform  # noqa: E402

# Prompt: must be identical in training and in solve.py.
SYSTEM = ("You are an expert at logic and aptitude puzzles. Solve the puzzle step by step, "
          "concisely. Finish with a final line of the form 'ANSWER: <answer>'.")


def build_prompt(tok, question, thinking=False):
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}]
    try:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=thinking)
    except TypeError:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


# Training logs required for submission: <out>/logs/train_config.json, log_history.jsonl, run_summary.json
def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def write_training_logs(out_dir: str, args, trainer, started_at: float, extra: dict | None = None) -> str:
    import torch
    import transformers
    logs = os.path.join(out_dir, "logs")
    os.makedirs(logs, exist_ok=True)
    versions = {"python": platform.python_version(), "torch": torch.__version__, "transformers": transformers.__version__}
    for mod in ("peft", "trl", "vllm", "accelerate"):
        try:
            versions[mod] = __import__(mod).__version__
        except Exception:
            pass
    cfg = {"command": " ".join(sys.argv), "args": vars(args), "versions": versions}
    try:
        cfg["trainer_args"] = {k: (v if isinstance(v, (int, float, str, bool, type(None))) else str(v))
                               for k, v in trainer.args.to_dict().items()}
    except Exception:
        pass
    json.dump(cfg, open(os.path.join(logs, "train_config.json"), "w"), indent=1, default=str)
    with open(os.path.join(logs, "log_history.jsonl"), "w") as f:
        for row in trainer.state.log_history:
            f.write(json.dumps(row, default=str) + "\n")
    wall = time.time() - started_at
    n_gpu = torch.cuda.device_count()
    weights = {os.path.relpath(p, out_dir): _sha256(p)
               for p in sorted(glob.glob(os.path.join(out_dir, "**", "*"), recursive=True))
               if p.endswith((".safetensors", ".bin", ".pt"))}
    summary = {"gpus": [torch.cuda.get_device_name(i) for i in range(n_gpu)], "wall_seconds": round(wall),
               "gpu_hours": round(wall / 3600 * max(1, n_gpu), 3), "global_steps": trainer.state.global_step,
               "weight_sha256": weights, **(extra or {})}
    json.dump(summary, open(os.path.join(logs, "run_summary.json"), "w"), indent=1, default=str)
    return logs


class ListDS(torch.utils.data.Dataset):
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        return self.rows[i]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--train", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=8000)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=1536)
    ap.add_argument("--micro-bs", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--bf16", action="store_true", help="use bf16 instead of fp16 (only on GPUs that support it)")
    args = ap.parse_args()
    t_start = time.time()

    os.makedirs(args.out, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    rows = [json.loads(l) for l in open(args.train)]
    random.Random(0).shuffle(rows)
    rows = rows[: args.n]

    def encode(r):
        p_ids = tok(build_prompt(tok, r["question"]), add_special_tokens=False)["input_ids"]
        a_ids = tok(r["solution"] + tok.eos_token, add_special_tokens=False)["input_ids"]
        ids = (p_ids + a_ids)[: args.max_len]
        labels = ([-100] * len(p_ids) + a_ids)[: args.max_len]
        return {"input_ids": ids, "labels": labels, "length": len(ids)}

    enc = [encode(r) for r in rows]
    lens = [e["length"] for e in enc]
    seq_stats = dict(mean=sum(lens) / len(lens), max=max(lens),
                     truncated=sum(l >= args.max_len for l in lens), total_tokens=sum(lens))
    print("seq stats:", seq_stats)

    def collate(batch):
        m = max(len(b["input_ids"]) for b in batch)
        ids = torch.full((len(batch), m), tok.pad_token_id)
        lab = torch.full((len(batch), m), -100)
        att = torch.zeros((len(batch), m), dtype=torch.long)
        for i, b in enumerate(batch):
            n = len(b["input_ids"])
            ids[i, :n] = torch.tensor(b["input_ids"])
            lab[i, :n] = torch.tensor(b["labels"])
            att[i, :n] = 1
        return {"input_ids": ids, "labels": lab, "attention_mask": att}

    dtype = torch.bfloat16 if args.bf16 else torch.float16
    # transformers >= 4.56 takes `dtype` (older versions: `torch_dtype`); >= 5 takes a fractional warmup_steps
    tf_ver = tuple(int(x) for x in transformers.__version__.split(".")[:2])
    dtype_kw = "dtype" if tf_ver >= (4, 56) else "torch_dtype"
    warmup = {"warmup_steps": 0.03} if tf_ver >= (5, 0) else {"warmup_ratio": 0.03}
    model = AutoModelForCausalLM.from_pretrained(args.model, device_map={"": 0}, **{dtype_kw: dtype})
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(
        r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.0, task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    for _, p in model.named_parameters():
        if p.requires_grad:
            p.data = p.data.float()  # fp32 master weights for LoRA params
    model.print_trainable_parameters()

    targs = TrainingArguments(
        output_dir=os.path.join(args.out, "ckpt"), per_device_train_batch_size=args.micro_bs,
        gradient_accumulation_steps=args.grad_accum, learning_rate=args.lr, num_train_epochs=args.epochs,
        lr_scheduler_type="cosine", logging_steps=25, save_strategy="steps", save_steps=100, save_total_limit=2, **warmup,
        fp16=not args.bf16, bf16=args.bf16, report_to=[], remove_unused_columns=False, dataloader_num_workers=0)
    t0 = time.time()
    trainer = Trainer(model=model, args=targs, train_dataset=ListDS(enc), data_collator=collate)
    out = trainer.train()
    secs = time.time() - t0
    model.save_pretrained(os.path.join(args.out, "adapter"))
    tok.save_pretrained(os.path.join(args.out, "adapter"))
    m = dict(model=args.model, n=len(enc), epochs=args.epochs, seconds=secs, train_loss=out.training_loss,
             tokens_per_s=seq_stats["total_tokens"] * args.epochs / secs, seq_stats=seq_stats,
             gpu=torch.cuda.get_device_name(0), dtype=str(dtype))
    json.dump(m, open(os.path.join(args.out, "train_metrics.json"), "w"), indent=1)
    print(json.dumps(m, indent=1))
    print("training logs written to", write_training_logs(args.out, args, trainer, t_start, {"train_loss": out.training_loss}))


if __name__ == "__main__":
    main()
