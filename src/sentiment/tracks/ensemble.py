"""Track 4: Calibrated Multi-Track Ensemble & Confident-Learning Label-Noise Audit.

Combines calibrated logits from heterogeneous sentiment tracks (TF-IDF + Linear,
TextCNN, Attention BiLSTM, Pretrained Transformer) via simplex-constrained SLSQP
minimization of validation NLL, fits a post-ensemble temperature scalar, evaluates
on validation and test (full, clean, and slices), updates results/benchmarks.md,
and writes a label-noise audit report to results/noise_audit.md.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from scipy.optimize import minimize

from src.sentiment.artifacts import save_run_outputs
from src.sentiment.config import DEFAULT_SEED, LABEL_MAP, seed_everything
from src.sentiment.data import load_sentiment140_splits
from src.sentiment.metrics import (
    evaluate_predictions,
    fit_temperature,
    softmax_np,
    update_benchmark_table,
)


def blend_calibrated_logits(
    logits_list: Sequence[np.ndarray],
    weights: Sequence[float],
    temperatures: Sequence[float],
) -> np.ndarray:
    """Linearly blend temperature-calibrated logits across models -> float32 (N, 2)."""
    if not logits_list:
        raise ValueError("logits_list must be non-empty.")
    blended = np.zeros_like(logits_list[0], dtype=np.float64)
    for logits, w, temp in zip(logits_list, weights, temperatures):
        if w == 0.0:
            continue
        blended += float(w) * (np.asarray(logits, dtype=np.float64) / float(temp))
    return blended.astype(np.float32)


def _nll_and_grad(
    weights: np.ndarray,
    cal_logits: np.ndarray,
    labels: np.ndarray,
) -> tuple[float, np.ndarray]:
    """Compute cross-entropy NLL and exact analytical gradient w.r.t. simplex weights.

    cal_logits: shape (K, N, 2) float64
    labels: shape (N,) int64 in {0, 1}
    """
    # Blended logits: (N, 2)
    z = np.tensordot(weights, cal_logits, axes=(0, 0))
    z_shift = z - np.max(z, axis=1, keepdims=True)
    exp_z = np.exp(z_shift)
    probs = exp_z / np.sum(exp_z, axis=1, keepdims=True)

    n = labels.shape[0]
    p_true = np.clip(probs[np.arange(n), labels], 1e-15, 1.0)
    nll = -float(np.mean(np.log(p_true)))

    # dL/dz = (probs - one_hot(labels)) / n
    diff = probs
    diff[np.arange(n), labels] -= 1.0
    diff /= float(n)

    # dL/dw_k = sum_{i,c} diff[i,c] * cal_logits[k,i,c]
    grad = np.einsum("knc,nc->k", cal_logits, diff)
    return nll, grad


def optimize_ensemble_weights(
    val_logits_list: Sequence[np.ndarray],
    temperatures: Sequence[float],
    val_labels: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Find non-negative simplex weights minimizing validation NLL via SLSQP."""
    k = len(val_logits_list)
    if k == 1:
        w = np.array([1.0], dtype=np.float64)
        cal = np.stack(
            [np.asarray(val_logits_list[0], dtype=np.float64) / float(temperatures[0])],
            axis=0,
        )
        nll, _ = _nll_and_grad(w, cal, val_labels)
        return w, nll

    cal_logits = np.stack(
        [
            np.asarray(logits, dtype=np.float64) / float(t)
            for logits, t in zip(val_logits_list, temperatures)
        ],
        axis=0,
    )
    labels = np.asarray(val_labels, dtype=np.int64)

    bounds = [(0.0, 1.0)] * k
    constraints = [{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0), "jac": lambda w: np.ones(k)}]

    # Multi-start: uniform + every single-model corner so ensemble is guaranteed <= best single NLL
    starts: list[np.ndarray] = [np.full(k, 1.0 / k, dtype=np.float64)]
    for i in range(k):
        corner = np.full(k, 0.01 / max(1, k - 1), dtype=np.float64)
        corner[i] = 0.99
        starts.append(corner)

    best_w = starts[0]
    best_nll = float("inf")

    # Also evaluate exact corners directly as baseline fallback
    for i in range(k):
        e_i = np.zeros(k, dtype=np.float64)
        e_i[i] = 1.0
        nll_i, _ = _nll_and_grad(e_i, cal_logits, labels)
        if nll_i < best_nll:
            best_nll = nll_i
            best_w = e_i

    for w0 in starts:
        res = minimize(
            _nll_and_grad,
            w0,
            args=(cal_logits, labels),
            method="SLSQP",
            jac=True,
            bounds=bounds,
            constraints=constraints,
            options={"ftol": 1e-10, "maxiter": 500},
        )
        w_cand = np.clip(res.x, 0.0, 1.0)
        s = float(np.sum(w_cand))
        if s <= 0.0:
            continue
        w_cand /= s
        nll_cand, _ = _nll_and_grad(w_cand, cal_logits, labels)
        if nll_cand < best_nll:
            best_nll = nll_cand
            best_w = w_cand

    return best_w, best_nll


def _escape_md_cell(text: str, max_chars: int = 160) -> str:
    cleaned = text.replace("\r", " ").replace("\n", " ").replace("|", "\\|").strip()
    if len(cleaned) > max_chars:
        cleaned = cleaned[: max_chars - 3] + "..."
    return cleaned


def run_noise_audit(
    val_texts: Sequence[str],
    val_labels: np.ndarray,
    val_probs_pos: np.ndarray,
    component_names: Sequence[str],
    component_probs_pos: Sequence[np.ndarray],
    output_path: Path,
    threshold: float = 0.90,
    top_k: int = 20,
) -> dict[str, Any]:
    """Confident-learning style label-noise audit on validation split."""
    y = np.asarray(val_labels, dtype=np.int64)
    p = np.asarray(val_probs_pos, dtype=np.float64)
    disagreement = np.abs(p - y)

    high_conf_mask = disagreement > threshold
    high_conf_indices = np.flatnonzero(high_conf_mask)

    false_pos_like = np.flatnonzero((y == 0) & (p > threshold))
    false_neg_like = np.flatnonzero((y == 1) & (p < (1.0 - threshold)))

    # Sort all validation samples by descending disagreement
    sorted_idx = np.argsort(-disagreement)
    top_indices = sorted_idx[:top_k]

    # Check unanimous agreement among components on high-confidence disagreements
    if len(high_conf_indices) > 0 and component_probs_pos:
        comp_preds = np.stack([(cp[high_conf_indices] >= 0.5).astype(np.int64) for cp in component_probs_pos], axis=0)
        ens_preds = (p[high_conf_indices] >= 0.5).astype(np.int64)
        unanimous_against_label = int(np.sum(np.all(comp_preds == ens_preds[None, :], axis=0)))
    else:
        unanimous_against_label = 0

    n_val = len(y)
    n_flagged = int(len(high_conf_indices))
    pct_flagged = 100.0 * n_flagged / max(1, n_val)

    # Also compute moderate (>0.80) and extreme (>0.95) thresholds for context
    n_gt_80 = int(np.sum(disagreement > 0.80))
    n_gt_95 = int(np.sum(disagreement > 0.95))

    lines: list[str] = [
        "# Sentiment140 Validation Label-Noise Audit",
        "",
        "Sentiment140 labels are generated via **distant supervision** (presence of positive/negative emoticons),",
        "which introduces systematic label noise (sarcasm, irony, quoted text, and mixed-sentiment tweets).",
        "This audit flags validation examples where the calibrated Track 4 ensemble strongly disagrees with the",
        f"recorded Sentiment140 label (`abs(p_ens - y) > {threshold:.2f}`).",
        "",
        "## Summary Statistics",
        "",
        "| Metric | Value |",
        "| --- | ---: |",
        f"| Validation examples audited | {n_val:,} |",
        f"| High-confidence disagreements (`abs(p_ens - y) > {threshold:.2f}`) | {n_flagged:,} ({pct_flagged:.2f}%) |",
        f"| Labeled Negative (`0`), predicted Strongly Positive (`p > {threshold:.2f}`) | {len(false_pos_like):,} ({100.0 * len(false_pos_like) / max(1, n_val):.2f}%) |",
        f"| Labeled Positive (`1`), predicted Strongly Negative (`p < {1.0 - threshold:.2f}`) | {len(false_neg_like):,} ({100.0 * len(false_neg_like) / max(1, n_val):.2f}%) |",
        f"| Unanimous component disagreement with recorded label (among `>{threshold:.2f}`) | {unanimous_against_label:,} ({100.0 * unanimous_against_label / max(1, n_flagged):.1f}% of flagged) |",
        f"| Disagreements at `> 0.80` | {n_gt_80:,} ({100.0 * n_gt_80 / max(1, n_val):.2f}%) |",
        f"| Disagreements at `> 0.95` | {n_gt_95:,} ({100.0 * n_gt_95 / max(1, n_val):.2f}%) |",
        "",
        f"## Top {top_k} Highest-Confidence Label Disagreements",
        "",
        "| Rank | Val Idx | Recorded Label | Ensemble Pred | `p_ens(Pos)` | `abs(p_ens - y)` | Component `p(Pos)` | Tweet Text |",
        "| ---: | ---: | --- | --- | ---: | ---: | --- | --- |",
    ]

    for rank, idx in enumerate(top_indices, start=1):
        i = int(idx)
        rec_lbl = LABEL_MAP[int(y[i])]
        pred_lbl = LABEL_MAP[int(p[i] >= 0.5)]
        comp_str = ", ".join(
            f"{name}={cp[i]:.3f}" for name, cp in zip(component_names, component_probs_pos)
        )
        tweet = _escape_md_cell(val_texts[i])
        lines.append(
            f"| {rank} | {i} | {rec_lbl} ({int(y[i])}) | {pred_lbl} | {p[i]:.4f} | {disagreement[i]:.4f} | {comp_str} | {tweet} |"
        )

    lines.append("")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines), encoding="utf-8")

    return {
        "threshold": threshold,
        "val_total": n_val,
        "flagged_count": n_flagged,
        "flagged_pct": round(pct_flagged, 4),
        "labeled_neg_pred_pos": int(len(false_pos_like)),
        "labeled_pos_pred_neg": int(len(false_neg_like)),
        "unanimous_against_label": unanimous_against_label,
        "disagreements_gt_80": n_gt_80,
        "disagreements_gt_95": n_gt_95,
        "report_path": str(output_path),
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Track 4: Calibrated multi-track ensemble + label-noise audit."
    )
    parser.add_argument(
        "--runs",
        nargs="+",
        required=True,
        help="List of component artifact run directories.",
    )
    parser.add_argument(
        "--run-dir",
        type=str,
        default="artifacts/track4_ensemble",
        help="Output artifact directory for the ensemble.",
    )
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument("--track", type=str, default="Track 4")
    parser.add_argument("--train-path", type=str, default="train.jsonl")
    parser.add_argument("--test-path", type=str, default="test.jsonl")
    parser.add_argument("--cache-dir", type=str, default="artifacts/splits")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--noise-audit-path",
        type=str,
        default="results/noise_audit.md",
        help="Output path for the confident-learning noise audit markdown report.",
    )
    parser.add_argument("--noise-threshold", type=float, default=0.90)
    parser.add_argument("--top-k", type=int, default=20)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    seed_everything(args.seed)
    t_start = time.perf_counter()

    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    run_name = args.run_name or run_dir.name

    splits = load_sentiment140_splits(
        train_path=args.train_path,
        test_path=args.test_path,
        cache_dir=args.cache_dir,
        seed=args.seed,
    )

    val_logits_list: list[np.ndarray] = []
    test_logits_list: list[np.ndarray] = []
    temperatures: list[float] = []
    component_metas: list[dict[str, Any]] = []
    component_paths: list[str] = []

    for r in args.runs:
        cdir = Path(r)
        meta_path = cdir / "meta.json"
        val_path = cdir / "val_logits.npy"
        test_path = cdir / "test_logits.npy"
        for required_file in (meta_path, val_path, test_path):
            if not required_file.exists():
                raise FileNotFoundError(f"Missing required artifact: {required_file}")

        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        v_logits = np.load(val_path)
        t_logits = np.load(test_path)

        if v_logits.shape != (len(splits.val_labels), 2):
            raise ValueError(
                f"{val_path} shape {v_logits.shape} != expected {(len(splits.val_labels), 2)}"
            )
        if t_logits.shape != (len(splits.test_labels), 2):
            raise ValueError(
                f"{test_path} shape {t_logits.shape} != expected {(len(splits.test_labels), 2)}"
            )
        if not (np.isfinite(v_logits).all() and np.isfinite(t_logits).all()):
            raise ValueError(f"Non-finite logits found in {cdir}")

        temp = float(meta.get("temperature", 1.0))
        if temp <= 0.0:
            raise ValueError(f"Invalid temperature {temp} in {meta_path}")

        val_logits_list.append(v_logits)
        test_logits_list.append(t_logits)
        temperatures.append(temp)
        component_metas.append(meta)
        # Store posix-style relative path when inside cwd for portability
        try:
            rel = cdir.resolve().relative_to(Path.cwd().resolve()).as_posix()
        except ValueError:
            rel = str(cdir)
        component_paths.append(rel)

    print(f"[Track 4] Optimizing simplex weights across {len(args.runs)} models...")
    weights, opt_val_nll = optimize_ensemble_weights(
        val_logits_list, temperatures, splits.val_labels
    )

    val_logits_ens = blend_calibrated_logits(val_logits_list, weights, temperatures)
    test_logits_ens = blend_calibrated_logits(test_logits_list, weights, temperatures)

    temp_ens = float(fit_temperature(val_logits_ens, splits.val_labels))

    val_uncal = evaluate_predictions(
        val_logits_ens,
        splits.val_labels,
        texts=splits.val_texts,
        temperature=1.0,
    )
    val_cal = evaluate_predictions(
        val_logits_ens,
        splits.val_labels,
        texts=splits.val_texts,
        temperature=temp_ens,
    )
    test_uncal = evaluate_predictions(
        test_logits_ens,
        splits.test_labels,
        texts=splits.test_texts,
        clean_mask=splits.test_clean_mask,
        temperature=1.0,
    )
    test_cal = evaluate_predictions(
        test_logits_ens,
        splits.test_labels,
        texts=splits.test_texts,
        clean_mask=splits.test_clean_mask,
        temperature=temp_ens,
    )

    # Label-noise audit on validation split
    val_probs_ens = softmax_np(val_logits_ens / temp_ens)[:, 1]
    comp_names = [m.get("run_name", Path(p).name) for m, p in zip(component_metas, component_paths)]
    comp_probs_pos = [
        softmax_np(v_l / t)[:, 1] for v_l, t in zip(val_logits_list, temperatures)
    ]
    noise_audit_summary = run_noise_audit(
        val_texts=splits.val_texts,
        val_labels=splits.val_labels,
        val_probs_pos=val_probs_ens,
        component_names=comp_names,
        component_probs_pos=comp_probs_pos,
        output_path=Path(args.noise_audit_path),
        threshold=args.noise_threshold,
        top_k=args.top_k,
    )

    components_info: list[dict[str, Any]] = []
    total_ckpt_mb = 0.0
    for cpath, cmeta, w, t in zip(component_paths, component_metas, weights, temperatures):
        ckpt_mb = float(cmeta.get("checkpoint_size_mb", 0.0))
        total_ckpt_mb += ckpt_mb
        components_info.append(
            {
                "run_dir": cpath,
                "run_name": cmeta.get("run_name", Path(cpath).name),
                "track": cmeta.get("track", ""),
                "model_type": cmeta.get("model_type", ""),
                "weight": float(w),
                "temperature": float(t),
                "checkpoint_size_mb": ckpt_mb,
            }
        )

    elapsed = time.perf_counter() - t_start

    meta_out: dict[str, Any] = {
        "run_name": run_name,
        "track": args.track,
        "model_type": "ensemble",
        "blend_method": "calibrated_logit_simplex_slsqp",
        "label_map": {str(k): v for k, v in LABEL_MAP.items()},
        "temperature": temp_ens,
        "weights": [float(w) for w in weights],
        "component_temperatures": [float(t) for t in temperatures],
        "components": components_info,
        "opt_val_nll_pre_temp": float(opt_val_nll),
        "checkpoint_size_mb": round(total_ckpt_mb, 3),
        "train_time_sec": round(elapsed, 2),
        "noise_audit": noise_audit_summary,
    }

    metrics_out: dict[str, Any] = {
        "run_name": run_name,
        "track": args.track,
        "model_type": "ensemble",
        "temperature": temp_ens,
        "weights": {c["run_name"]: round(c["weight"], 6) for c in components_info},
        "checkpoint_size_mb": round(total_ckpt_mb, 3),
        "train_time_sec": round(elapsed, 2),
        "val_uncalibrated": val_uncal,
        "val": val_cal,
        "test_uncalibrated": test_uncal,
        "test": test_cal,
        "noise_audit": noise_audit_summary,
    }

    save_run_outputs(str(run_dir), meta_out, val_logits_ens, test_logits_ens, metrics_out)
    update_benchmark_table()

    print("\n" + "=" * 72)
    print(f"[Track 4 DONE] {run_name}")
    print("  Optimal Simplex Weights:")
    for c in components_info:
        print(
            f"    - {c['run_name']:<26s} w={c['weight']:.4f}  (T_i={c['temperature']:.4f})"
        )
    print(
        f"  Val  (T_ens={temp_ens:.4f}): acc={val_cal['accuracy']:.4f} "
        f"f1={val_cal['macro_f1']:.4f} auc={val_cal['roc_auc']:.4f} "
        f"nll={val_cal['log_loss']:.4f} ece={val_cal['ece']:.4f}"
    )
    print(
        f"  Test (T_ens={temp_ens:.4f}): acc={test_cal['accuracy']:.4f} "
        f"clean_acc={test_cal.get('clean_accuracy', float('nan')):.4f} "
        f"f1={test_cal['macro_f1']:.4f} auc={test_cal['roc_auc']:.4f} "
        f"nll={test_cal['log_loss']:.4f} ece={test_cal['ece']:.4f}"
    )
    print(
        f"  Noise Audit (|p_ens - y| > {args.noise_threshold:.2f}): "
        f"{noise_audit_summary['flagged_count']:,} / {noise_audit_summary['val_total']:,} "
        f"({noise_audit_summary['flagged_pct']:.2f}%) -> {args.noise_audit_path}"
    )
    print("=" * 72)


if __name__ == "__main__":
    main()
