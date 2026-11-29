"""Track 2 training CLI for from-scratch neural models (TextCNN & AttentionBiLSTM)."""

from __future__ import annotations

import argparse
import os
import time
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from src.sentiment.artifacts import save_run_outputs
from src.sentiment.config import DEFAULT_SEED, LABEL_MAP, seed_everything
from src.sentiment.data import load_sentiment140_splits
from src.sentiment.metrics import (
    evaluate_predictions,
    fit_temperature,
    update_benchmark_table,
)
from src.sentiment.models import AttentionBiLSTM, TextCNN
from src.sentiment.preprocess import preprocess_batch
from src.sentiment.tokenizer import TweetBPETokenizer


class TokenizedTweetDataset(Dataset):
    """In-memory pre-tokenized tweet dataset for zero-worker fast dynamic padding."""

    def __init__(self, sequences: list[list[int]], labels: np.ndarray) -> None:
        self.sequences = sequences
        self.labels = np.asarray(labels, dtype=np.int64)

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, idx: int) -> tuple[list[int], int]:
        return self.sequences[idx], int(self.labels[idx])


def dynamic_pad_collate(
    batch: list[tuple[list[int], int]],
    pad_id: int = 0,
    min_len: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pad a batch dynamically to its maximum sequence length (at least min_len)."""
    max_len = max(min_len, max(len(seq) for seq, _ in batch))
    padded = [
        seq if len(seq) == max_len else seq + [pad_id] * (max_len - len(seq))
        for seq, _ in batch
    ]
    labels = [label for _, label in batch]
    return (
        torch.tensor(padded, dtype=torch.long),
        torch.tensor(labels, dtype=torch.long),
    )


def build_model(model_type: str, model_config: dict[str, Any]) -> nn.Module:
    """Instantiate a Track 2 neural model from its saved model_type and config."""
    if model_type == "text_cnn":
        return TextCNN(**model_config)
    if model_type == "attn_bilstm":
        return AttentionBiLSTM(**model_config)
    raise ValueError(f"Unsupported model_type: {model_type!r}")


def build_optimizer(
    model: nn.Module,
    lr: float,
    weight_decay: float,
) -> torch.optim.AdamW:
    """Build AdamW excluding biases and normalization weights from weight decay."""
    decay_params: list[nn.Parameter] = []
    no_decay_params: list[nn.Parameter] = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim < 2 or "bias" in name or "norm" in name or "bn" in name:
            no_decay_params.append(param)
        else:
            decay_params.append(param)
    param_groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(param_groups, lr=lr)


@torch.inference_mode()
def predict_logits(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
) -> np.ndarray:
    """Run batched inference and return (N, 2) float32 logits."""
    model.eval()
    chunks: list[np.ndarray] = []
    for input_ids, _ in loader:
        input_ids = input_ids.to(device, non_blocking=True)
        with torch.amp.autocast(
            device_type=device.type,
            dtype=amp_dtype,
            enabled=use_amp,
        ):
            logits = model(input_ids)
        chunks.append(logits.float().cpu().numpy())
    return np.concatenate(chunks, axis=0).astype(np.float32)


def compute_fast_val_metrics(
    logits: np.ndarray,
    labels: np.ndarray,
) -> dict[str, float]:
    """Compute unsmoothed val NLL, accuracy, and binary Macro-F1 quickly."""
    logits_t = torch.from_numpy(logits).float()
    labels_t = torch.from_numpy(labels).long()
    val_loss = float(nn.functional.cross_entropy(logits_t, labels_t).item())

    preds = logits.argmax(axis=1)
    acc = float((preds == labels).mean())

    f1s: list[float] = []
    for cls in (0, 1):
        tp = int(((preds == cls) & (labels == cls)).sum())
        fp = int(((preds == cls) & (labels != cls)).sum())
        fn = int(((preds != cls) & (labels == cls)).sum())
        denom = 2 * tp + fp + fn
        f1s.append((2.0 * tp / denom) if denom > 0 else 0.0)
    macro_f1 = 0.5 * (f1s[0] + f1s[1])
    return {
        "val_loss": val_loss,
        "val_accuracy": acc,
        "val_macro_f1": macro_f1,
    }


def save_bundle(
    bundle_path: Path,
    model: nn.Module,
    model_type: str,
    model_config: dict[str, Any],
    tokenizer_path: str,
    temperature: float,
    max_len: int,
) -> None:
    """Save self-contained checkpoint bundle.pt."""
    bundle_path.parent.mkdir(parents=True, exist_ok=True)
    state_dict = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    payload = {
        "state_dict": state_dict,
        "model_type": model_type,
        "model_config": model_config,
        "preprocess_profile": "neural_tweet",
        "label_map": LABEL_MAP,
        "temperature": float(temperature),
        "tokenizer_path": str(tokenizer_path),
        "max_len": int(max_len),
    }
    torch.save(payload, bundle_path)


def train_and_evaluate(args: argparse.Namespace) -> dict[str, Any]:
    """Train, calibrate, evaluate, and persist a Track 2 neural sentiment model."""
    t_start = time.perf_counter()
    seed_everything(args.seed)

    if torch.cuda.is_available():
        device = torch.device("cuda")
        torch.backends.cudnn.benchmark = True
        use_bf16 = torch.cuda.is_bf16_supported()
        amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
        use_amp = True
        use_scaler = not use_bf16
        gpu_name = torch.cuda.get_device_name(0)
        print(
            f"[Track 2/{args.model}] Using CUDA device: {gpu_name} "
            f"(amp={amp_dtype})"
        )
    else:
        device = torch.device("cpu")
        amp_dtype = torch.float32
        use_amp = False
        use_scaler = False
        print(f"[Track 2/{args.model}] Using CPU (no CUDA available)")

    print(f"[Track 2/{args.model}] Loading Sentiment140 splits (seed={args.seed})...")
    splits = load_sentiment140_splits(
        train_path=args.train_path,
        test_path=args.test_path,
        cache_dir=args.cache_dir,
        seed=args.seed,
    )

    train_texts = splits.train_texts
    train_labels = np.asarray(splits.train_labels, dtype=np.int64)
    val_texts = splits.val_texts
    val_labels = np.asarray(splits.val_labels, dtype=np.int64)
    test_texts = splits.test_texts
    test_labels = np.asarray(splits.test_labels, dtype=np.int64)
    test_clean_mask = np.asarray(splits.test_clean_mask, dtype=bool)

    if args.max_train_samples is not None and args.max_train_samples < len(train_texts):
        rng = np.random.default_rng(args.seed)
        idx = rng.choice(len(train_texts), size=args.max_train_samples, replace=False)
        idx.sort()
        train_texts = [train_texts[i] for i in idx]
        train_labels = train_labels[idx]
        print(
            f"[Track 2/{args.model}] Subsampled training set to "
            f"{len(train_texts):,} examples."
        )

    print(
        f"[Track 2/{args.model}] Splits -> train={len(train_texts):,}, "
        f"val={len(val_texts):,}, test={len(test_texts):,} "
        f"(clean={int(test_clean_mask.sum()):,})"
    )

    t0 = time.perf_counter()
    print(f"[Track 2/{args.model}] Preprocessing with profile='neural_tweet'...")
    train_proc = preprocess_batch(train_texts, profile="neural_tweet")
    val_proc = preprocess_batch(val_texts, profile="neural_tweet")
    test_proc = preprocess_batch(test_texts, profile="neural_tweet")
    print(f"[Track 2/{args.model}] Preprocessing done in {time.perf_counter() - t0:.1f}s.")

    tokenizer_path = Path(args.tokenizer_path)
    if tokenizer_path.is_file() and not args.retrain_tokenizer:
        print(f"[Track 2/{args.model}] Loading existing BPE tokenizer: {tokenizer_path}")
        tokenizer = TweetBPETokenizer.load(tokenizer_path)
    else:
        t_tok = time.perf_counter()
        print(
            f"[Track 2/{args.model}] Training {args.vocab_size:,} BPE tokenizer "
            f"strictly on {len(train_proc):,} training tweets..."
        )
        tokenizer = TweetBPETokenizer(
            vocab_size=args.vocab_size,
            min_frequency=args.min_frequency,
        )
        tokenizer.train(train_proc)
        tokenizer.save(tokenizer_path)
        print(
            f"[Track 2/{args.model}] Tokenizer trained (vocab={tokenizer.vocab_size:,}) "
            f"and saved to {tokenizer_path} in {time.perf_counter() - t_tok:.1f}s."
        )

    t_enc = time.perf_counter()
    print(f"[Track 2/{args.model}] Pre-tokenizing train/val/test in RAM (max_len={args.max_len})...")
    train_ids = tokenizer.encode_batch(train_proc, max_length=args.max_len)
    val_ids = tokenizer.encode_batch(val_proc, max_length=args.max_len)
    test_ids = tokenizer.encode_batch(test_proc, max_length=args.max_len)
    print(f"[Track 2/{args.model}] Tokenization done in {time.perf_counter() - t_enc:.1f}s.")

    if args.model == "text_cnn":
        dropout = 0.4 if args.dropout is None else args.dropout
        model_config: dict[str, Any] = {
            "vocab_size": tokenizer.vocab_size,
            "embed_dim": args.embed_dim,
            "num_filters": args.num_filters,
            "kernel_sizes": [2, 3, 4, 5],
            "dropout": dropout,
            "embed_dropout": args.embed_dropout,
            "num_classes": 2,
            "pad_idx": tokenizer.pad_id,
        }
        min_pad_len = max(model_config["kernel_sizes"])
        track_label = "Track 2a"
    elif args.model == "attn_bilstm":
        dropout = 0.35 if args.dropout is None else args.dropout
        model_config = {
            "vocab_size": tokenizer.vocab_size,
            "embed_dim": args.embed_dim,
            "hidden_dim": args.hidden_dim,
            "num_layers": args.num_layers,
            "dropout": dropout,
            "embed_dropout": args.embed_dropout,
            "num_classes": 2,
            "pad_idx": tokenizer.pad_id,
        }
        min_pad_len = 1
        track_label = "Track 2b"
    else:
        raise ValueError(f"Unsupported --model: {args.model}")

    collate_fn = partial(
        dynamic_pad_collate,
        pad_id=tokenizer.pad_id,
        min_len=min_pad_len,
    )
    pin_memory = device.type == "cuda"

    train_loader = DataLoader(
        TokenizedTweetDataset(train_ids, train_labels),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=pin_memory,
        collate_fn=collate_fn,
    )
    val_loader = DataLoader(
        TokenizedTweetDataset(val_ids, val_labels),
        batch_size=args.eval_batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=pin_memory,
        collate_fn=collate_fn,
    )
    test_loader = DataLoader(
        TokenizedTweetDataset(test_ids, test_labels),
        batch_size=args.eval_batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=pin_memory,
        collate_fn=collate_fn,
    )

    model = build_model(args.model, model_config).to(device)
    num_params = sum(p.numel() for p in model.parameters())
    print(
        f"[Track 2/{args.model}] Model initialized with {num_params:,} parameters "
        f"(~{num_params * 4 / (1024 * 1024):.1f} MB fp32)."
    )

    optimizer = build_optimizer(model, lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=args.lr,
        epochs=args.epochs,
        steps_per_epoch=max(1, len(train_loader)),
        pct_start=0.1,
        anneal_strategy="cos",
    )
    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    run_path = Path(args.run_dir)
    run_path.mkdir(parents=True, exist_ok=True)
    bundle_path = run_path / "bundle.pt"

    best_val_f1 = -1.0
    best_val_loss = float("inf")
    best_epoch = 0
    epochs_no_improve = 0
    history: list[dict[str, float | int]] = []

    for epoch in range(1, args.epochs + 1):
        t_ep = time.perf_counter()
        model.train()
        running_loss = 0.0
        seen = 0

        for input_ids, targets in train_loader:
            input_ids = input_ids.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(
                device_type=device.type,
                dtype=amp_dtype,
                enabled=use_amp,
            ):
                logits = model(input_ids)
                loss = criterion(logits, targets)

            if use_scaler:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

            scheduler.step()

            bs = targets.size(0)
            running_loss += float(loss.item()) * bs
            seen += bs

        train_loss = running_loss / max(1, seen)
        val_logits_ep = predict_logits(
            model, val_loader, device, use_amp=use_amp, amp_dtype=amp_dtype
        )
        val_stats = compute_fast_val_metrics(val_logits_ep, val_labels)
        ep_sec = time.perf_counter() - t_ep

        val_loss = val_stats["val_loss"]
        val_acc = val_stats["val_accuracy"]
        val_f1 = val_stats["val_macro_f1"]

        improved_f1 = val_f1 > best_val_f1 + 1e-5
        tied_f1_better_loss = (
            abs(val_f1 - best_val_f1) <= 1e-5 and val_loss < best_val_loss
        )
        improved_loss = val_loss < best_val_loss - 1e-4

        is_best = improved_f1 or tied_f1_better_loss
        if is_best:
            best_val_f1 = val_f1
            best_epoch = epoch
            save_bundle(
                bundle_path=bundle_path,
                model=model,
                model_type=args.model,
                model_config=model_config,
                tokenizer_path=str(tokenizer_path),
                temperature=1.0,
                max_len=args.max_len,
            )

        if improved_loss:
            best_val_loss = val_loss

        if is_best or improved_loss:
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        history.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 6),
                "val_loss": round(val_loss, 6),
                "val_accuracy": round(val_acc, 6),
                "val_macro_f1": round(val_f1, 6),
                "lr": float(optimizer.param_groups[0]["lr"]),
                "epoch_seconds": round(ep_sec, 2),
                "is_best": int(is_best),
            }
        )
        marker = " *BEST*" if is_best else ""
        print(
            f"[Track 2/{args.model}] Epoch {epoch:02d}/{args.epochs:02d} | "
            f"train_loss={train_loss:.5f} | val_loss={val_loss:.5f} | "
            f"val_acc={val_acc:.5f} | val_f1={val_f1:.5f} | {ep_sec:.1f}s{marker}"
        )

        if epochs_no_improve >= args.patience:
            print(
                f"[Track 2/{args.model}] Early stopping triggered at epoch {epoch} "
                f"(patience={args.patience}, best_epoch={best_epoch})."
            )
            break

    # Reload best checkpoint, calibrate temperature on val, evaluate val + test
    print(
        f"[Track 2/{args.model}] Reloading best checkpoint from epoch {best_epoch}: {bundle_path}"
    )
    checkpoint = torch.load(bundle_path, map_location=device, weights_only=False)
    model = build_model(checkpoint["model_type"], checkpoint["model_config"]).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    val_logits = predict_logits(
        model, val_loader, device, use_amp=use_amp, amp_dtype=amp_dtype
    )
    test_logits = predict_logits(
        model, test_loader, device, use_amp=use_amp, amp_dtype=amp_dtype
    )

    temperature = float(fit_temperature(val_logits, val_labels))
    save_bundle(
        bundle_path=bundle_path,
        model=model,
        model_type=args.model,
        model_config=model_config,
        tokenizer_path=str(tokenizer_path),
        temperature=temperature,
        max_len=args.max_len,
    )
    checkpoint_size_mb = round(os.path.getsize(bundle_path) / (1024 * 1024), 3)

    val_metrics_uncal = evaluate_predictions(
        val_logits,
        val_labels,
        texts=val_texts,
        clean_mask=None,
        temperature=1.0,
    )
    val_metrics_cal = evaluate_predictions(
        val_logits,
        val_labels,
        texts=val_texts,
        clean_mask=None,
        temperature=temperature,
    )
    test_metrics_uncal = evaluate_predictions(
        test_logits,
        test_labels,
        texts=test_texts,
        clean_mask=test_clean_mask,
        temperature=1.0,
    )
    test_metrics_cal = evaluate_predictions(
        test_logits,
        test_labels,
        texts=test_texts,
        clean_mask=test_clean_mask,
        temperature=temperature,
    )

    total_runtime_sec = round(time.perf_counter() - t_start, 2)
    run_name = run_path.name

    meta: dict[str, Any] = {
        "run_name": run_name,
        "track": track_label,
        "model_type": args.model,
        "model_config": model_config,
        "preprocess_profile": "neural_tweet",
        "label_map": LABEL_MAP,
        "temperature": temperature,
        "tokenizer_path": str(tokenizer_path),
        "bundle_file": "bundle.pt",
        "checkpoint_size_mb": checkpoint_size_mb,
        "num_parameters": int(num_params),
        "max_len": int(args.max_len),
        "epochs_requested": int(args.epochs),
        "epochs_trained": int(len(history)),
        "best_epoch": int(best_epoch),
        "batch_size": int(args.batch_size),
        "lr": float(args.lr),
        "weight_decay": float(args.weight_decay),
        "label_smoothing": float(args.label_smoothing),
        "train_samples": int(len(train_texts)),
        "val_samples": int(len(val_texts)),
        "test_samples": int(len(test_texts)),
        "seed": int(args.seed),
        "device": str(device),
        "amp_dtype": str(amp_dtype),
        "runtime_seconds": total_runtime_sec,
    }

    metrics: dict[str, Any] = {
        "run_name": run_name,
        "track": track_label,
        "model_type": args.model,
        "temperature": temperature,
        "checkpoint_size_mb": checkpoint_size_mb,
        "num_parameters": int(num_params),
        "best_epoch": int(best_epoch),
        "epochs_trained": int(len(history)),
        "runtime_seconds": total_runtime_sec,
        "val_uncalibrated": val_metrics_uncal,
        "val": val_metrics_cal,
        "test_uncalibrated": test_metrics_uncal,
        "test": test_metrics_cal,
        "history": history,
    }

    save_run_outputs(
        run_dir=str(run_path),
        meta=meta,
        val_logits=val_logits,
        test_logits=test_logits,
        metrics=metrics,
    )
    update_benchmark_table()

    print(
        f"\n[Track 2/{args.model}] Finished in {total_runtime_sec:.1f}s | "
        f"Best Epoch: {best_epoch} | Bundle: {checkpoint_size_mb:.2f} MB | T={temperature:.4f}"
    )
    print(
        f"  Val  (cal): acc={val_metrics_cal['accuracy']:.5f}, "
        f"f1={val_metrics_cal['macro_f1']:.5f}, auc={val_metrics_cal['roc_auc']:.5f}, "
        f"nll={val_metrics_cal['log_loss']:.5f}, ece={val_metrics_cal['ece']:.5f}"
    )
    print(
        f"  Test (cal): acc={test_metrics_cal['accuracy']:.5f}, "
        f"clean_acc={test_metrics_cal.get('clean_accuracy', float('nan')):.5f}, "
        f"f1={test_metrics_cal['macro_f1']:.5f}, auc={test_metrics_cal['roc_auc']:.5f}, "
        f"nll={test_metrics_cal['log_loss']:.5f}, ece={test_metrics_cal['ece']:.5f}"
    )
    neg_slice = test_metrics_cal.get("slices", {}).get("negation")
    if neg_slice:
        print(
            f"  Test negation slice: acc={neg_slice.get('accuracy', float('nan')):.5f}, "
            f"f1={neg_slice.get('macro_f1', float('nan')):.5f}, n={neg_slice.get('count', 0)}"
        )
    return metrics


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Track 2: From-scratch neural sentiment models (TextCNN / AttentionBiLSTM)"
    )
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        choices=["text_cnn", "attn_bilstm"],
        help="Neural model architecture to train",
    )
    parser.add_argument(
        "--run-dir",
        type=str,
        required=True,
        help="Output artifact directory (e.g. artifacts/track2a_textcnn)",
    )
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--eval-batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--label-smoothing", type=float, default=0.03)
    parser.add_argument("--max-len", type=int, default=96)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--max-train-samples", type=int, default=None)

    parser.add_argument(
        "--tokenizer-path",
        type=str,
        default="artifacts/tokenizer_bpe_32k.json",
    )
    parser.add_argument("--vocab-size", type=int, default=32_000)
    parser.add_argument("--min-frequency", type=int, default=3)
    parser.add_argument("--retrain-tokenizer", action="store_true")

    parser.add_argument("--embed-dim", type=int, default=192)
    parser.add_argument("--num-filters", type=int, default=128)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=None)
    parser.add_argument("--embed-dropout", type=float, default=0.3)

    parser.add_argument("--train-path", type=str, default="train.jsonl")
    parser.add_argument("--test-path", type=str, default="test.jsonl")
    parser.add_argument("--cache-dir", type=str, default="artifacts/splits")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    train_and_evaluate(args)


if __name__ == "__main__":
    main()
