"""Unified inference CLI and reusable SentimentPredictor for all 4 tracks.

Supports:
  - tfidf_linear    (Track 1: sparse TF-IDF + LogisticRegression / LinearSVC joblib pipeline)
  - text_cnn        (Track 2a: Multi-Scale TextCNN bundle.pt + 32k BPE tokenizer)
  - attn_bilstm     (Track 2b: Attention BiLSTM bundle.pt + 32k BPE tokenizer)
  - hf_transformer  (Track 3: HuggingFace AutoModelForSequenceClassification in hf_model/)
  - ensemble        (Track 4: Calibrated multi-track logit ensemble)

Examples:
  python predict.py --run-dir artifacts/track3a_twitter_roberta --text "Not bad at all"
  python predict.py --run-dir artifacts/track4_ensemble --file prompts.txt
  python predict.py --run-dir artifacts/track1_tfidf   # interactive REPL
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from src.sentiment.config import LABEL_MAP
from src.sentiment.metrics import softmax_np
from src.sentiment.preprocess import preprocess_batch


def _normalize_label_map(raw_map: dict[Any, Any] | None) -> dict[int, str]:
    if not raw_map:
        return dict(LABEL_MAP)
    return {int(k): str(v) for k, v in raw_map.items()}


def _resolve_device(device: str | None) -> str:
    import torch

    if device is None or device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device


def _resolve_existing_path(candidate: str | Path | None, base_dir: Path) -> Path | None:
    if candidate is None:
        return None
    p = Path(candidate)
    if p.exists():
        return p
    rel = base_dir / p
    if rel.exists():
        return rel
    return None


class SentimentPredictor:
    """Unified sentiment predictor supporting all 4 tracks and ensembles."""

    def __init__(
        self,
        model_type: str,
        run_dir: Path,
        temperature: float = 1.0,
        label_map: dict[int, str] | None = None,
        preprocess_profile: str = "neural_tweet",
        max_len: int = 96,
        device: str = "cpu",
        backend: dict[str, Any] | None = None,
    ) -> None:
        self.model_type = model_type
        self.run_dir = Path(run_dir)
        self.temperature = float(temperature)
        if self.temperature <= 0.0:
            raise ValueError(f"Temperature must be positive, got {self.temperature}")
        self.label_map = _normalize_label_map(label_map)
        self.preprocess_profile = preprocess_profile
        self.max_len = int(max_len)
        self.device = device
        self._backend = backend or {}

    @classmethod
    def from_run_dir(
        cls,
        run_dir: str | Path,
        device: str | None = None,
    ) -> "SentimentPredictor":
        """Load any supported track artifact directory into a SentimentPredictor."""
        rdir = Path(run_dir)
        if not rdir.exists():
            raise FileNotFoundError(f"Run directory does not exist: {rdir}")

        meta_path = rdir / "meta.json"
        meta: dict[str, Any] = {}
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))

        model_type = meta.get("model_type")

        # Fallback detection if a minimal neural bundle directory has only bundle.pt
        if model_type is None:
            if (rdir / "bundle.pt").exists():
                import torch

                probe = torch.load(rdir / "bundle.pt", map_location="cpu", weights_only=False)
                model_type = probe.get("model_type")
                for k in ("preprocess_profile", "label_map", "temperature", "max_len", "tokenizer_path"):
                    if k in probe and k not in meta:
                        meta[k] = probe[k]
            elif (rdir / "model.joblib").exists():
                model_type = "tfidf_linear"
            elif (rdir / "hf_model").exists() or (rdir / "config.json").exists():
                model_type = "hf_transformer"
            else:
                raise ValueError(
                    f"Cannot determine model_type in {rdir}: missing meta.json and recognized bundle files."
                )

        if model_type == "tfidf_linear":
            return cls._load_tfidf(rdir, meta)
        if model_type in {"text_cnn", "attn_bilstm"}:
            return cls._load_neural(rdir, meta, model_type, _resolve_device(device))
        if model_type == "hf_transformer":
            return cls._load_hf_transformer(rdir, meta, _resolve_device(device))
        if model_type == "ensemble":
            return cls._load_ensemble(rdir, meta, device)

        raise ValueError(f"Unsupported model_type '{model_type}' in {rdir}")

    @classmethod
    def _load_tfidf(cls, rdir: Path, meta: dict[str, Any]) -> "SentimentPredictor":
        import joblib

        model_file = meta.get("model_file", "model.joblib")
        model_path = _resolve_existing_path(model_file, rdir)
        if model_path is None:
            raise FileNotFoundError(f"TF-IDF model file not found in {rdir} (expected {model_file})")
        pipeline = joblib.load(model_path)
        return cls(
            model_type="tfidf_linear",
            run_dir=rdir,
            temperature=float(meta.get("temperature", 1.0)),
            label_map=meta.get("label_map"),
            preprocess_profile=meta.get("preprocess_profile", "neural_tweet"),
            device="cpu",
            backend={"pipeline": pipeline},
        )

    @classmethod
    def _load_neural(
        cls,
        rdir: Path,
        meta: dict[str, Any],
        model_type: str,
        device: str,
    ) -> "SentimentPredictor":
        import torch

        from src.sentiment.models.attn_rnn import AttentionBiLSTM
        from src.sentiment.models.text_cnn import TextCNN
        from src.sentiment.tokenizer import TweetBPETokenizer

        bundle_candidates = [
            meta.get("bundle_file"),
            meta.get("checkpoint_file"),
            meta.get("model_file"),
            "bundle.pt",
        ]
        bundle_path: Path | None = None
        for cand in bundle_candidates:
            bundle_path = _resolve_existing_path(cand, rdir)
            if bundle_path is not None:
                break
        if bundle_path is None:
            raise FileNotFoundError(f"Neural checkpoint bundle.pt not found in {rdir}")

        bundle = torch.load(bundle_path, map_location=device, weights_only=False)
        model_config = dict(bundle.get("model_config") or meta.get("model_config") or {})
        if not model_config:
            raise ValueError(f"Missing model_config in {bundle_path}")

        if model_type == "text_cnn":
            model = TextCNN(**model_config)
            kernel_sizes = model_config.get("kernel_sizes", (2, 3, 4, 5))
            min_len = int(max(kernel_sizes)) if kernel_sizes else 1
        elif model_type == "attn_bilstm":
            model = AttentionBiLSTM(**model_config)
            min_len = 1
        else:
            raise ValueError(f"Unknown neural model_type: {model_type}")

        model.load_state_dict(bundle["state_dict"])
        model.to(device)
        model.eval()

        # Resolve tokenizer (path in bundle/meta, local file, or default shared tokenizer)
        tok_candidates = [
            bundle.get("tokenizer_path"),
            meta.get("tokenizer_path"),
            rdir / "tokenizer.json",
            rdir / "tokenizer_bpe_32k.json",
            Path("artifacts/tokenizer_bpe_32k.json"),
        ]
        tok_path: Path | None = None
        for cand in tok_candidates:
            tok_path = _resolve_existing_path(cand, rdir)
            if tok_path is not None:
                break
        if tok_path is None:
            raise FileNotFoundError(
                f"Tokenizer file not found for neural bundle in {rdir} "
                f"(checked {bundle.get('tokenizer_path')}, {meta.get('tokenizer_path')}, artifacts/tokenizer_bpe_32k.json)"
            )
        tokenizer = TweetBPETokenizer.load(str(tok_path))

        pad_idx = int(model_config.get("pad_idx", getattr(tokenizer, "pad_id", 0)))
        max_len = int(bundle.get("max_len") or meta.get("max_len") or 96)
        temperature = float(meta.get("temperature", bundle.get("temperature", 1.0)))
        preprocess_profile = (
            bundle.get("preprocess_profile")
            or meta.get("preprocess_profile")
            or "neural_tweet"
        )
        label_map = meta.get("label_map") or bundle.get("label_map")

        return cls(
            model_type=model_type,
            run_dir=rdir,
            temperature=temperature,
            label_map=label_map,
            preprocess_profile=preprocess_profile,
            max_len=max_len,
            device=device,
            backend={
                "model": model,
                "tokenizer": tokenizer,
                "pad_idx": pad_idx,
                "min_len": min_len,
            },
        )

    @classmethod
    def _load_hf_transformer(
        cls,
        rdir: Path,
        meta: dict[str, Any],
        device: str,
    ) -> "SentimentPredictor":
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        hf_subdir = meta.get("hf_model_dir", "hf_model")
        model_dir = _resolve_existing_path(hf_subdir, rdir)
        if model_dir is None and (rdir / "config.json").exists():
            model_dir = rdir
        if model_dir is None:
            raise FileNotFoundError(f"HF model directory not found in {rdir} (expected {hf_subdir})")

        try:
            tokenizer = AutoTokenizer.from_pretrained(
                str(model_dir), use_fast=True, local_files_only=True
            )
        except Exception:
            tokenizer = AutoTokenizer.from_pretrained(
                str(model_dir), use_fast=False, local_files_only=True
            )
        model = AutoModelForSequenceClassification.from_pretrained(
            str(model_dir), local_files_only=True
        )
        model.to(device)
        model.eval()

        return cls(
            model_type="hf_transformer",
            run_dir=rdir,
            temperature=float(meta.get("temperature", 1.0)),
            label_map=meta.get("label_map"),
            preprocess_profile=meta.get("preprocess_profile", "transformer_tweet"),
            max_len=int(meta.get("max_len", 96)),
            device=device,
            backend={"model": model, "tokenizer": tokenizer},
        )

    @classmethod
    def _load_ensemble(
        cls,
        rdir: Path,
        meta: dict[str, Any],
        device: str | None,
    ) -> "SentimentPredictor":
        components = meta.get("components")
        if not components:
            raise ValueError(f"Ensemble meta.json in {rdir} has no 'components' list.")

        loaded_components: list[dict[str, Any]] = []
        for comp in components:
            weight = float(comp["weight"])
            comp_temp = float(comp.get("temperature", 1.0))
            if weight <= 0.0:
                continue
            comp_dir = _resolve_existing_path(comp["run_dir"], rdir.parent)
            if comp_dir is None:
                comp_dir = _resolve_existing_path(comp["run_dir"], rdir)
            if comp_dir is None:
                raise FileNotFoundError(
                    f"Ensemble component run_dir not found: {comp['run_dir']}"
                )
            sub_predictor = cls.from_run_dir(comp_dir, device=device)
            loaded_components.append(
                {
                    "predictor": sub_predictor,
                    "weight": weight,
                    "temperature": comp_temp,
                    "run_name": comp.get("run_name", comp_dir.name),
                }
            )

        if not loaded_components:
            raise ValueError(f"No positive-weight components found in ensemble {rdir}.")

        return cls(
            model_type="ensemble",
            run_dir=rdir,
            temperature=float(meta.get("temperature", 1.0)),
            label_map=meta.get("label_map"),
            device=device or "auto",
            backend={"components": loaded_components},
        )

    def predict_logits(
        self,
        texts: Sequence[str],
        batch_size: int = 128,
    ) -> np.ndarray:
        """Return uncalibrated float32 logits of shape (len(texts), 2)."""
        text_list = list(texts)
        n = len(text_list)
        if n == 0:
            return np.empty((0, 2), dtype=np.float32)

        if self.model_type == "tfidf_linear":
            proc = preprocess_batch(text_list, profile=self.preprocess_profile)
            pipe = self._backend["pipeline"]
            if hasattr(pipe, "decision_function"):
                scores = np.asarray(pipe.decision_function(proc), dtype=np.float64).ravel()
                return np.stack([-0.5 * scores, 0.5 * scores], axis=1).astype(np.float32)
            probs = np.clip(pipe.predict_proba(proc), 1e-7, 1.0 - 1e-7)
            return np.log(probs).astype(np.float32)

        if self.model_type in {"text_cnn", "attn_bilstm"}:
            import torch

            proc = preprocess_batch(text_list, profile=self.preprocess_profile)
            tokenizer = self._backend["tokenizer"]
            model = self._backend["model"]
            pad_idx = self._backend["pad_idx"]
            min_len = self._backend["min_len"]

            encoded = tokenizer.encode_batch(proc, max_length=self.max_len)
            outputs: list[np.ndarray] = []
            model.eval()
            with torch.inference_mode():
                for start in range(0, n, batch_size):
                    batch_seqs = encoded[start : start + batch_size]
                    max_l = max(min_len, max((len(s) for s in batch_seqs), default=1))
                    tensor = torch.full(
                        (len(batch_seqs), max_l),
                        pad_idx,
                        dtype=torch.long,
                        device=self.device,
                    )
                    for i, seq in enumerate(batch_seqs):
                        if seq:
                            tensor[i, : len(seq)] = torch.tensor(
                                seq, dtype=torch.long, device=self.device
                            )
                    logits = model(tensor)
                    outputs.append(logits.float().cpu().numpy())
            return np.concatenate(outputs, axis=0).astype(np.float32)

        if self.model_type == "hf_transformer":
            import torch

            proc = preprocess_batch(text_list, profile=self.preprocess_profile)
            tokenizer = self._backend["tokenizer"]
            model = self._backend["model"]
            outputs = []
            model.eval()
            with torch.inference_mode():
                for start in range(0, n, batch_size):
                    batch_texts = proc[start : start + batch_size]
                    enc = tokenizer(
                        batch_texts,
                        padding=True,
                        truncation=True,
                        max_length=self.max_len,
                        return_tensors="pt",
                    )
                    enc = {k: v.to(self.device) for k, v in enc.items()}
                    logits = model(**enc).logits
                    outputs.append(logits.float().cpu().numpy())
            return np.concatenate(outputs, axis=0).astype(np.float32)

        if self.model_type == "ensemble":
            blended = np.zeros((n, 2), dtype=np.float64)
            for comp in self._backend["components"]:
                sub_logits = comp["predictor"].predict_logits(
                    text_list, batch_size=batch_size
                )
                blended += comp["weight"] * (
                    sub_logits.astype(np.float64) / comp["temperature"]
                )
            return blended.astype(np.float32)

        raise RuntimeError(f"Unhandled model_type: {self.model_type}")

    def predict_proba(
        self,
        texts: Sequence[str],
        batch_size: int = 128,
    ) -> np.ndarray:
        """Return calibrated float32 class probabilities of shape (len(texts), 2)."""
        logits = self.predict_logits(texts, batch_size=batch_size)
        if logits.shape[0] == 0:
            return np.empty((0, 2), dtype=np.float32)
        return softmax_np(logits / self.temperature).astype(np.float32)

    def predict(
        self,
        texts: Sequence[str],
        batch_size: int = 128,
    ) -> list[dict[str, Any]]:
        """Return structured calibrated predictions for each input text."""
        text_list = list(texts)
        if not text_list:
            return []
        logits = self.predict_logits(text_list, batch_size=batch_size)
        probs = softmax_np(logits / self.temperature)
        results: list[dict[str, Any]] = []
        for text, logit_row, prob_row in zip(text_list, logits, probs):
            label_id = int(np.argmax(prob_row))
            results.append(
                {
                    "text": text,
                    "label_id": label_id,
                    "label": self.label_map.get(label_id, str(label_id)),
                    "confidence": float(prob_row[label_id]),
                    "prob_negative": float(prob_row[0]),
                    "prob_positive": float(prob_row[1]),
                    "logits": [float(logit_row[0]), float(logit_row[1])],
                }
            )
        return results


def _format_prediction(pred: dict[str, Any]) -> str:
    return (
        f"[{pred['label']:<8s} | conf={pred['confidence']:.4f} | "
        f"p_pos={pred['prob_positive']:.4f}] {pred['text']}"
    )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Unified sentiment inference CLI across all 4 tracks."
    )
    parser.add_argument(
        "--run-dir",
        type=str,
        required=True,
        help="Path to a trained run artifact directory (e.g. artifacts/track3a_twitter_roberta).",
    )
    parser.add_argument(
        "--text",
        action="append",
        default=None,
        help="Input text to classify (may be passed multiple times).",
    )
    parser.add_argument(
        "--file",
        type=str,
        default=None,
        help="Path to a UTF-8 text file (one input per non-empty line).",
    )
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cpu", "cuda"],
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print predictions as JSON.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    predictor = SentimentPredictor.from_run_dir(args.run_dir, device=args.device)

    texts: list[str] = []
    if args.text:
        texts.extend(args.text)
    if args.file:
        file_path = Path(args.file)
        if not file_path.exists():
            raise FileNotFoundError(f"Input file not found: {file_path}")
        for line in file_path.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if stripped:
                texts.append(stripped)

    if texts:
        preds = predictor.predict(texts, batch_size=args.batch_size)
        if args.json:
            print(json.dumps(preds, indent=2, ensure_ascii=False))
        else:
            for pred in preds:
                print(_format_prediction(pred))
        return

    # Interactive REPL mode
    print(
        f"Loaded {predictor.model_type} from {predictor.run_dir} "
        f"(T={predictor.temperature:.4f}, device={predictor.device})."
    )
    print("Enter text to analyze (type 'quit' or Ctrl+C to exit):")
    while True:
        try:
            line = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not line:
            continue
        if line.lower() in {"quit", "exit"}:
            break
        pred = predictor.predict([line], batch_size=1)[0]
        if args.json:
            print(json.dumps(pred, ensure_ascii=False))
        else:
            print(_format_prediction(pred))


if __name__ == "__main__":
    main()
