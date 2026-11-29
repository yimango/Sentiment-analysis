"""Track 3: Pretrained Transformer Fine-Tuning for Sentiment140 (binary).

Explicit PyTorch training loop supporting RoBERTa (e.g. cardiffnlp/twitter-roberta-base-2022-154m),
DistilRoBERTa, and DeBERTa-v3 backbones with differential learning rates, cosine warmup schedule,
label smoothing, bf16 mixed precision, periodic mid-epoch validation, temperature calibration,
and full benchmark reporting.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_cosine_schedule_with_warmup,
)

from src.sentiment.artifacts import save_run_outputs
from src.sentiment.config import DEFAULT_SEED, LABEL_MAP, seed_everything
from src.sentiment.data import load_sentiment140_splits
from src.sentiment.metrics import (
    evaluate_predictions,
    fit_temperature,
    update_benchmark_table,
)
from src.sentiment.preprocess import preprocess_batch

# Allow Rust fast tokenizers to parallelize safely with num_workers=0 on Windows
os.environ.setdefault("TOKENIZERS_PARALLELISM", "true")

HEAD_PARAM_PREFIXES = ("classifier", "pre_classifier", "score", "pooler", "head")
NO_DECAY_SUBSTRINGS = (
    "bias",
    "LayerNorm.weight",
    "LayerNorm.bias",
    "layer_norm.weight",
    "layer_norm.bias",
)


class TextLabelDataset(Dataset):
    """Lightweight dataset holding preprocessed strings and integer binary labels."""

    def __init__(self, texts: Sequence[str], labels: np.ndarray) -> None:
        self.texts = texts
        self.labels = np.asarray(labels, dtype=np.int64)

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> tuple[str, int]:
        return self.texts[idx], int(self.labels[idx])


def make_collate_fn(tokenizer: Any, max_len: int):
    """Build a dynamic-padding collate_fn padded to a multiple of 8 for Tensor Cores."""

    def collate(batch: list[tuple[str, int]]) -> dict[str, torch.Tensor]:
        texts, labels = zip(*batch)
        enc = tokenizer(
            list(texts),
            padding=True,
            truncation=True,
            max_length=max_len,
            pad_to_multiple_of=8,
            return_tensors="pt",
        )
        enc["labels"] = torch.tensor(labels, dtype=torch.long)
        return enc

    return collate


def load_tokenizer(model_name: str, local_files_only: bool = False) -> Any:
    """Load fast tokenizer with graceful fallback to slow tokenizer if required."""
    try:
        return AutoTokenizer.from_pretrained(
            model_name,
            use_fast=True,
            local_files_only=local_files_only,
        )
    except Exception:
        return AutoTokenizer.from_pretrained(
            model_name,
            use_fast=False,
            local_files_only=local_files_only,
        )


def build_optimizer_param_groups(
    model: nn.Module,
    backbone_lr: float,
    head_lr: float,
    weight_decay: float,
) -> list[dict[str, Any]]:
    """Create 4 parameter groups: {backbone, head} x {decay, no_decay}."""
    groups: dict[tuple[str, bool], list[nn.Parameter]] = {
        ("backbone", True): [],
        ("backbone", False): [],
        ("head", True): [],
        ("head", False): [],
    }
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        is_head = any(
            name == p or name.startswith(f"{p}.")
            for p in HEAD_PARAM_PREFIXES
        )
        no_decay = param.ndim <= 1 or any(nd in name for nd in NO_DECAY_SUBSTRINGS)
        role = "head" if is_head else "backbone"
        groups[(role, not no_decay)].append(param)

    param_groups: list[dict[str, Any]] = []
    for (role, use_decay), params in groups.items():
        if not params:
            continue
        param_groups.append(
            {
                "params": params,
                "lr": head_lr if role == "head" else backbone_lr,
                "weight_decay": weight_decay if use_decay else 0.0,
            }
        )
    return param_groups


def _get_autocast_context(device: torch.device):
    """Use bf16 autocast on RTX 4080 / Ampere+, fallback gracefully otherwise."""
    if device.type == "cuda" and torch.cuda.is_bf16_supported():
        return torch.amp.autocast("cuda", dtype=torch.bfloat16)
    if device.type == "cuda":
        return torch.amp.autocast("cuda", dtype=torch.float16)
    return torch.amp.autocast("cpu", enabled=False)


@torch.inference_mode()
def predict_logits_batched(
    model: nn.Module,
    tokenizer: Any,
    texts: Sequence[str],
    max_len: int,
    batch_size: int,
    device: torch.device,
    desc: str = "Evaluating",
    show_progress: bool = True,
) -> np.ndarray:
    """Length-sorted batched inference returning float32 logits in original order."""
    n = len(texts)
    if n == 0:
        return np.empty((0, 2), dtype=np.float32)

    model.eval()
    # Sort by character length so dynamic padding minimizes wasted tokens
    order = np.argsort([len(t) for t in texts], kind="mergesort")
    logits_sorted = np.empty((n, 2), dtype=np.float32)

    num_batches = math.ceil(n / batch_size)
    iterator = range(0, n, batch_size)
    if show_progress:
        iterator = tqdm(iterator, total=num_batches, desc=desc, leave=False)

    autocast_ctx = _get_autocast_context(device)
    for start in iterator:
        end = min(start + batch_size, n)
        batch_texts = [texts[int(i)] for i in order[start:end]]
        enc = tokenizer(
            batch_texts,
            padding=True,
            truncation=True,
            max_length=max_len,
            pad_to_multiple_of=8,
            return_tensors="pt",
        )
        enc = {k: v.to(device, non_blocking=True) for k, v in enc.items()}
        with autocast_ctx:
            out = model(**enc)
        logits_sorted[start:end] = out.logits.float().cpu().numpy()

    logits = np.empty((n, 2), dtype=np.float32)
    logits[order] = logits_sorted
    return logits


def _dir_size_mb(path: Path) -> float:
    if not path.exists():
        return 0.0
    total = sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
    return round(total / (1024.0 * 1024.0), 3)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Track 3: Fine-tune a pretrained Transformer on Sentiment140."
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default="cardiffnlp/twitter-roberta-base-2022-154m",
        help="HuggingFace model ID or local path.",
    )
    parser.add_argument(
        "--run-dir",
        type=str,
        default="artifacts/track3a_twitter_roberta",
        help="Output artifact directory.",
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default=None,
        help="Run name recorded in meta.json (defaults to basename of run-dir).",
    )
    parser.add_argument(
        "--track",
        type=str,
        default="Track 3a",
        help="Track label for benchmark table.",
    )
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--eval-batch-size", type=int, default=512)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--max-len", type=int, default=96)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--head-lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.06)
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--eval-every-fraction", type=float, default=0.5)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument(
        "--max-eval-samples",
        type=int,
        default=None,
        help="Smoke-test only: truncate val/test sets to the first N rows.",
    )
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--train-path", type=str, default="train.jsonl")
    parser.add_argument("--test-path", type=str, default="test.jsonl")
    parser.add_argument("--cache-dir", type=str, default="artifacts/splits")
    parser.add_argument(
        "--local-files-only",
        action="store_true",
        help="Load HF model/tokenizer strictly from local cache.",
    )
    parser.add_argument(
        "--skip-benchmark-update",
        action="store_true",
        help="Skip updating results/benchmarks.md (useful for Stage A speed checks).",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    seed_everything(args.seed)

    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    hf_model_dir = run_dir / "hf_model"
    run_name = args.run_name or run_dir.name

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    use_fp16 = device.type == "cuda" and not use_bf16
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.cuda.reset_peak_memory_stats(device)

    print(
        f"[Track 3] model={args.model_name} | run_dir={run_dir} | device={device} "
        f"| precision={'bf16' if use_bf16 else ('fp16' if use_fp16 else 'fp32')}"
    )

    t_start = time.perf_counter()

    # 1. Load canonical splits
    splits = load_sentiment140_splits(
        train_path=args.train_path,
        test_path=args.test_path,
        cache_dir=args.cache_dir,
        seed=args.seed,
    )

    train_texts_raw = splits.train_texts
    train_labels = splits.train_labels
    if args.max_train_samples is not None and args.max_train_samples < len(train_texts_raw):
        rng = np.random.default_rng(args.seed)
        idx = rng.choice(len(train_texts_raw), size=args.max_train_samples, replace=False)
        idx.sort()
        train_texts_raw = [train_texts_raw[int(i)] for i in idx]
        train_labels = train_labels[idx]
        print(f"[Track 3] Subsampled train set to {len(train_texts_raw):,} rows.")

    if args.max_eval_samples is not None:
        n_ev = args.max_eval_samples
        splits.val_texts = splits.val_texts[:n_ev]
        splits.val_labels = splits.val_labels[:n_ev]
        splits.test_texts = splits.test_texts[:n_ev]
        splits.test_labels = splits.test_labels[:n_ev]
        splits.test_clean_mask = splits.test_clean_mask[:n_ev]
        print(f"[Track 3] SMOKE MODE: truncated val/test to {n_ev} rows.")

    # 2. Preprocess with transformer_tweet profile
    print("[Track 3] Preprocessing texts (profile='transformer_tweet')...")
    t_prep = time.perf_counter()
    train_texts = preprocess_batch(train_texts_raw, profile="transformer_tweet")
    val_texts = preprocess_batch(splits.val_texts, profile="transformer_tweet")
    test_texts = preprocess_batch(splits.test_texts, profile="transformer_tweet")
    print(
        f"[Track 3] Preprocessed train={len(train_texts):,}, val={len(val_texts):,}, "
        f"test={len(test_texts):,} in {time.perf_counter() - t_prep:.1f}s"
    )

    # 3. Load tokenizer & model (prefer local cache if offline, fallback cleanly)
    local_only = args.local_files_only
    try:
        tokenizer = load_tokenizer(args.model_name, local_files_only=local_only)
        model = AutoModelForSequenceClassification.from_pretrained(
            args.model_name,
            num_labels=2,
            id2label={int(k): v for k, v in LABEL_MAP.items()},
            label2id={v: int(k) for k, v in LABEL_MAP.items()},
            ignore_mismatched_sizes=True,
            local_files_only=local_only,
        )
    except Exception as exc:
        if not local_only:
            print(
                f"[Track 3] Online load failed ({exc}); retrying with local_files_only=True..."
            )
            tokenizer = load_tokenizer(args.model_name, local_files_only=True)
            model = AutoModelForSequenceClassification.from_pretrained(
                args.model_name,
                num_labels=2,
                id2label={int(k): v for k, v in LABEL_MAP.items()},
                label2id={v: int(k) for k, v in LABEL_MAP.items()},
                ignore_mismatched_sizes=True,
                local_files_only=True,
            )
        else:
            raise

    model.to(device)

    # 4. DataLoader (num_workers=0 on Windows; Rust tokenizer batches quickly in collate_fn)
    train_dataset = TextLabelDataset(train_texts, train_labels)
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
        collate_fn=make_collate_fn(tokenizer, args.max_len),
        drop_last=False,
    )

    # 5. Optimizer, scheduler, loss
    param_groups = build_optimizer_param_groups(
        model,
        backbone_lr=args.lr,
        head_lr=args.head_lr,
        weight_decay=args.weight_decay,
    )
    adamw_kwargs: dict[str, Any] = {}
    if device.type == "cuda":
        adamw_kwargs["fused"] = True
    try:
        optimizer = torch.optim.AdamW(param_groups, **adamw_kwargs)
    except Exception:
        optimizer = torch.optim.AdamW(param_groups)

    steps_per_epoch = math.ceil(len(train_loader) / args.grad_accum)
    total_opt_steps = max(1, steps_per_epoch * args.epochs)
    warmup_steps = int(total_opt_steps * args.warmup_ratio)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_opt_steps,
    )
    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)

    eval_every_batches = max(
        1, int(round(len(train_loader) * args.eval_every_fraction))
    )

    print(
        f"[Track 3] Starting training: epochs={args.epochs}, batches/epoch={len(train_loader):,}, "
        f"opt_steps={total_opt_steps:,}, warmup_steps={warmup_steps:,}, "
        f"eval_every_batches={eval_every_batches:,}"
    )

    best_val_loss = float("inf")
    best_val_macro_f1 = -1.0
    best_step = 0
    history: list[dict[str, Any]] = []

    global_opt_step = 0
    total_samples_seen = 0
    t_train_loop = time.perf_counter()
    autocast_ctx = _get_autocast_context(device)

    def run_validation(epoch_idx: int, batch_idx: int) -> None:
        nonlocal best_val_loss, best_val_macro_f1, best_step
        t_ev = time.perf_counter()
        val_logits = predict_logits_batched(
            model=model,
            tokenizer=tokenizer,
            texts=val_texts,
            max_len=args.max_len,
            batch_size=args.eval_batch_size,
            device=device,
            desc=f"Val ep {epoch_idx + 1}",
            show_progress=True,
        )
        val_metrics = evaluate_predictions(
            val_logits,
            splits.val_labels,
            temperature=1.0,
        )
        ev_sec = time.perf_counter() - t_ev
        val_loss = float(val_metrics["log_loss"])
        val_acc = float(val_metrics["accuracy"])
        val_f1 = float(val_metrics["macro_f1"])
        val_auc = float(val_metrics["roc_auc"])

        record = {
            "epoch": round(epoch_idx + (batch_idx / max(1, len(train_loader))), 3),
            "opt_step": global_opt_step,
            "val_loss": val_loss,
            "val_accuracy": val_acc,
            "val_macro_f1": val_f1,
            "val_roc_auc": val_auc,
            "eval_sec": round(ev_sec, 2),
        }
        history.append(record)
        improved = val_loss < best_val_loss
        marker = " *BEST*" if improved else ""
        print(
            f"[Val ep={record['epoch']:.2f} step={global_opt_step}] "
            f"loss={val_loss:.4f} acc={val_acc:.4f} f1={val_f1:.4f} "
            f"auc={val_auc:.4f} ({ev_sec:.1f}s){marker}"
        )
        if improved:
            best_val_loss = val_loss
            best_val_macro_f1 = val_f1
            best_step = global_opt_step
            hf_model_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(hf_model_dir, safe_serialization=True)
            tokenizer.save_pretrained(hf_model_dir)
        model.train()

    for epoch in range(args.epochs):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        running_batches = 0
        t_ep = time.perf_counter()

        pbar = tqdm(
            enumerate(train_loader, start=1),
            total=len(train_loader),
            desc=f"Epoch {epoch + 1}/{args.epochs}",
        )
        for batch_idx, batch in pbar:
            labels = batch.pop("labels").to(device, non_blocking=True)
            inputs = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            bsz = labels.size(0)

            with autocast_ctx:
                outputs = model(**inputs)
                loss = criterion(outputs.logits, labels) / args.grad_accum

            if use_fp16:
                scaler.scale(loss).backward()
            else:
                loss.backward()

            running_loss += float(loss.item()) * args.grad_accum
            running_batches += 1
            total_samples_seen += bsz

            if (batch_idx % args.grad_accum == 0) or (batch_idx == len(train_loader)):
                if use_fp16:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                    optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_opt_step += 1

            if batch_idx % 100 == 0 or batch_idx == len(train_loader):
                elapsed_ep = max(1e-6, time.perf_counter() - t_ep)
                sps = (batch_idx * args.batch_size) / elapsed_ep
                pbar.set_postfix(
                    loss=f"{running_loss / running_batches:.4f}",
                    lr=f"{scheduler.get_last_lr()[0]:.2e}",
                    sps=f"{sps:.0f}",
                )

            is_mid_eval = (
                batch_idx % eval_every_batches == 0
                and batch_idx < len(train_loader)
            )
            if is_mid_eval:
                run_validation(epoch, batch_idx)

        # Always evaluate at the end of every epoch
        run_validation(epoch, len(train_loader))

    train_loop_sec = time.perf_counter() - t_train_loop
    samples_per_sec = total_samples_seen / max(1e-6, train_loop_sec)
    peak_vram_gb = (
        torch.cuda.max_memory_allocated(device) / (1024.0**3)
        if device.type == "cuda"
        else 0.0
    )

    # 6. Reload best checkpoint and run final calibrated val + test evaluation
    print(f"[Track 3] Reloading best checkpoint from {hf_model_dir} (step={best_step})...")
    best_model = AutoModelForSequenceClassification.from_pretrained(
        hf_model_dir,
        local_files_only=True,
    ).to(device)
    best_model.eval()
    best_tokenizer = load_tokenizer(str(hf_model_dir), local_files_only=True)

    val_logits = predict_logits_batched(
        model=best_model,
        tokenizer=best_tokenizer,
        texts=val_texts,
        max_len=args.max_len,
        batch_size=args.eval_batch_size,
        device=device,
        desc="Final Val",
        show_progress=True,
    )
    test_logits = predict_logits_batched(
        model=best_model,
        tokenizer=best_tokenizer,
        texts=test_texts,
        max_len=args.max_len,
        batch_size=args.eval_batch_size,
        device=device,
        desc="Final Test",
        show_progress=True,
    )

    temperature = float(fit_temperature(val_logits, splits.val_labels))
    val_uncal = evaluate_predictions(
        val_logits,
        splits.val_labels,
        texts=splits.val_texts,
        temperature=1.0,
    )
    val_cal = evaluate_predictions(
        val_logits,
        splits.val_labels,
        texts=splits.val_texts,
        temperature=temperature,
    )
    test_uncal = evaluate_predictions(
        test_logits,
        splits.test_labels,
        texts=splits.test_texts,
        clean_mask=splits.test_clean_mask,
        temperature=1.0,
    )
    test_cal = evaluate_predictions(
        test_logits,
        splits.test_labels,
        texts=splits.test_texts,
        clean_mask=splits.test_clean_mask,
        temperature=temperature,
    )

    total_time_sec = time.perf_counter() - t_start
    ckpt_size_mb = _dir_size_mb(hf_model_dir)

    meta: dict[str, Any] = {
        "run_name": run_name,
        "track": args.track,
        "model_type": "hf_transformer",
        "model_name": args.model_name,
        "hf_model_dir": "hf_model",
        "preprocess_profile": "transformer_tweet",
        "max_len": args.max_len,
        "label_map": {str(k): v for k, v in LABEL_MAP.items()},
        "temperature": temperature,
        "checkpoint_size_mb": ckpt_size_mb,
        "train_samples": len(train_texts),
        "val_samples": len(val_texts),
        "test_samples": len(test_texts),
        "best_opt_step": best_step,
        "best_val_loss": best_val_loss,
        "best_val_macro_f1": best_val_macro_f1,
        "train_time_sec": round(total_time_sec, 2),
        "train_loop_sec": round(train_loop_sec, 2),
        "samples_per_sec": round(samples_per_sec, 1),
        "peak_vram_gb": round(peak_vram_gb, 3),
        "hyperparameters": {
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "eval_batch_size": args.eval_batch_size,
            "grad_accum": args.grad_accum,
            "max_len": args.max_len,
            "lr": args.lr,
            "head_lr": args.head_lr,
            "weight_decay": args.weight_decay,
            "warmup_ratio": args.warmup_ratio,
            "label_smoothing": args.label_smoothing,
            "max_grad_norm": args.max_grad_norm,
            "eval_every_fraction": args.eval_every_fraction,
            "max_train_samples": args.max_train_samples,
            "seed": args.seed,
        },
        "history": history,
    }

    metrics: dict[str, Any] = {
        "run_name": run_name,
        "track": args.track,
        "model_type": "hf_transformer",
        "model_name": args.model_name,
        "temperature": temperature,
        "checkpoint_size_mb": ckpt_size_mb,
        "train_time_sec": round(total_time_sec, 2),
        "val_uncalibrated": val_uncal,
        "val": val_cal,
        "test_uncalibrated": test_uncal,
        "test": test_cal,
    }

    save_run_outputs(str(run_dir), meta, val_logits, test_logits, metrics)

    if not args.skip_benchmark_update:
        update_benchmark_table()

    print("\n" + "=" * 72)
    print(f"[Track 3 DONE] {run_name} ({args.model_name})")
    print(
        f"  Speed: {samples_per_sec:.1f} samples/s | Peak VRAM: {peak_vram_gb:.2f} GB | "
        f"Total time: {total_time_sec / 60:.2f} min | Ckpt: {ckpt_size_mb:.1f} MB"
    )
    def _f(x: Any) -> str:
        return f"{x:.4f}" if isinstance(x, (int, float)) else str(x)

    print(
        f"  Val  (T={temperature:.4f}): acc={_f(val_cal['accuracy'])} "
        f"f1={_f(val_cal['macro_f1'])} auc={_f(val_cal['roc_auc'])} "
        f"nll={_f(val_cal['log_loss'])} (uncal {_f(val_uncal['log_loss'])}) "
        f"ece={_f(val_cal['ece'])}"
    )
    print(
        f"  Test (T={temperature:.4f}): acc={_f(test_cal['accuracy'])} "
        f"clean_acc={_f(test_cal.get('clean_accuracy'))} "
        f"f1={_f(test_cal['macro_f1'])} auc={_f(test_cal['roc_auc'])} "
        f"nll={_f(test_cal['log_loss'])} ece={_f(test_cal['ece'])}"
    )
    neg_slice = (test_cal.get("slices") or {}).get("negation") or {}
    if neg_slice:
        print(
            f"  Test Negation Slice: acc={_f(neg_slice.get('accuracy'))} "
            f"f1={_f(neg_slice.get('macro_f1'))}"
        )
    print("=" * 72)


if __name__ == "__main__":
    main()
