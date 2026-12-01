#!/usr/bin/env python3
"""Score aligned Wiki/Vikidia pairs with classifier probabilities and MC-dropout uncertainty."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from uncertainty_benchmark.models.dropout import activate_mc_dropout, convert_dropouts
from uncertainty_benchmark.models.hf_loader import load_model_and_tokenizer


DEFAULT_MODEL_ID = "hannah-khallaf/fr-Sent-GMM-sbert-latest"
DEFAULT_RUN_ID = "2026-02-28_fullCorpus_v1"
DEFAULT_LANGS = ["en", "es", "fr", "it", "ca"]
TEXT_SIDES = (("wiki", "wiki_text"), ("viki", "viki_text"))


def parse_args() -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parents[3]

    parser = argparse.ArgumentParser(
        description=(
            "Generate one uncertainty-scored Wiki/Vikidia aligned-pair CSV per "
            "language. Class probabilities come from a normal deterministic pass; "
            "SMP_max_mean_uncertainty = 1 - max(mean MC-dropout probabilities)."
        )
    )
    parser.add_argument("--align-root", type=Path, default=repo_root)
    parser.add_argument("--run-id", default=DEFAULT_RUN_ID)
    parser.add_argument("--langs", nargs="+", default=DEFAULT_LANGS)
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--committee-size", type=int, default=20)
    parser.add_argument("--dropout-p", type=float, default=0.10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--limit-per-lang", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--label0", default="simple")
    parser.add_argument("--label1", default="complex")
    parser.add_argument(
        "--fp16",
        action="store_true",
        help="Use CUDA autocast fp16 during inference. Faster, but not bit-identical to fp32.",
    )
    args = parser.parse_args()

    if args.output_dir is None:
        args.output_dir = repo_root / "reports" / "uncertainty_filtering" / args.run_id
    if args.committee_size < 1:
        raise ValueError("--committee-size must be at least 1.")
    return args


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def read_language_pairs(align_root: Path, lang: str, limit: int | None) -> pd.DataFrame:
    path = align_root / "data" / lang / "aligned" / f"final_filtered_pairs_{lang}.csv"
    df = pd.read_csv(path, encoding="utf-8-sig")
    required = {"num_doc", "wiki_text", "viki_text"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"{path} is missing required columns: {sorted(missing)}")

    df = df[["num_doc", "wiki_text", "viki_text"]].copy()
    if limit is not None:
        df = df.head(limit).copy()
    df.insert(0, "language", lang)
    df.insert(1, "source_row_id", np.arange(len(df), dtype=int))
    return df


def tokenize_texts_once(texts: pd.Series, tokenizer, max_length: int) -> dict[str, torch.Tensor]:
    """Tokenize once and reuse the encoded tensors across MC-dropout passes."""
    encoded = tokenizer(
        texts.fillna("").astype(str).tolist(),
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    return {key: value.cpu() for key, value in encoded.items()}


def predict_probs_from_encoded(
    encoded: dict[str, torch.Tensor],
    model,
    device: torch.device,
    batch_size: int,
    use_fp16: bool,
) -> np.ndarray:
    probs = []
    total = int(next(iter(encoded.values())).shape[0])
    autocast_enabled = bool(use_fp16 and device.type == "cuda")
    model.eval()
    with torch.inference_mode():
        for start in range(0, total, batch_size):
            end = min(start + batch_size, total)
            batch = {
                key: value[start:end].to(device, non_blocking=True)
                for key, value in encoded.items()
            }
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=autocast_enabled,
            ):
                logits = model(**batch).logits
            probs.append(torch.softmax(logits.float(), dim=-1).cpu().numpy())
    return np.concatenate(probs, axis=0)


def predict_base_probs_and_smp_uncertainty(
    texts: pd.Series,
    model,
    tokenizer,
    committee_size: int,
    batch_size: int,
    max_length: int,
    seed: int,
    device: torch.device,
    use_fp16: bool,
    progress_label: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    encoded = tokenize_texts_once(texts, tokenizer=tokenizer, max_length=max_length)

    set_seed(seed)
    activate_mc_dropout(model, activate=False)
    base_probs = predict_probs_from_encoded(
        encoded=encoded,
        model=model,
        device=device,
        batch_size=batch_size,
        use_fp16=use_fp16,
    )
    base_predicted_label_ids = base_probs.argmax(axis=-1).astype(int)

    sampled_probs = []
    activate_mc_dropout(model, activate=True)
    try:
        for sample_idx in range(committee_size):
            set_seed(seed + sample_idx + 1)
            sampled_probs.append(
                predict_probs_from_encoded(
                    encoded=encoded,
                    model=model,
                    device=device,
                    batch_size=batch_size,
                    use_fp16=use_fp16,
                )
            )
            print(
                f"{progress_label}: MC sample {sample_idx + 1}/{committee_size}",
                flush=True,
            )
    finally:
        activate_mc_dropout(model, activate=False)

    sampled_probs_array = np.stack(sampled_probs, axis=1)
    mc_mean_probs = sampled_probs_array.mean(axis=1)
    mc_mean_predicted_label_ids = mc_mean_probs.argmax(axis=1).astype(int)
    max_mean_uncertainty = 1.0 - mc_mean_probs.max(axis=1)
    return (
        base_probs,
        base_predicted_label_ids,
        mc_mean_probs,
        mc_mean_predicted_label_ids,
        max_mean_uncertainty,
    )


def score_language(
    df: pd.DataFrame,
    lang_index: int,
    model,
    tokenizer,
    args: argparse.Namespace,
    id_to_label: dict[int, str],
    complex_idx: int,
    simple_idx: int,
    device: torch.device,
) -> pd.DataFrame:
    scored = df.copy()

    for side_index, (side_name, text_column) in enumerate(TEXT_SIDES):
        seed = args.seed + (lang_index * 10_000) + (side_index * 1_000)
        (
            base_probs,
            base_predicted_label_ids,
            mc_mean_probs,
            mc_mean_predicted_label_ids,
            uncertainty,
        ) = predict_base_probs_and_smp_uncertainty(
            texts=scored[text_column],
            model=model,
            tokenizer=tokenizer,
            committee_size=args.committee_size,
            batch_size=args.batch_size,
            max_length=args.max_length,
            seed=seed,
            device=device,
            use_fp16=args.fp16,
            progress_label=f"{scored['language'].iat[0]}:{side_name}",
        )
        scored[f"{side_name}_predicted_label_id"] = base_predicted_label_ids
        scored[f"{side_name}_predicted_label"] = [
            id_to_label[int(label_id)] for label_id in base_predicted_label_ids
        ]
        scored[f"{side_name}_prob_complex"] = base_probs[:, complex_idx]
        scored[f"{side_name}_prob_simple"] = base_probs[:, simple_idx]
        scored[f"{side_name}_mc_mean_predicted_label_id"] = mc_mean_predicted_label_ids
        scored[f"{side_name}_mc_mean_predicted_label"] = [
            id_to_label[int(label_id)] for label_id in mc_mean_predicted_label_ids
        ]
        scored[f"{side_name}_mc_mean_prob_complex"] = mc_mean_probs[:, complex_idx]
        scored[f"{side_name}_mc_mean_prob_simple"] = mc_mean_probs[:, simple_idx]
        scored[f"{side_name}_SMP_max_mean_uncertainty"] = uncertainty

    return scored


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    id_to_label = {0: args.label0, 1: args.label1}
    label_to_id = {label: idx for idx, label in id_to_label.items()}
    if {"complex", "simple"}.difference(label_to_id):
        raise ValueError("--label0/--label1 must include both 'complex' and 'simple'.")
    complex_idx = label_to_id["complex"]
    simple_idx = label_to_id["simple"]

    model, tokenizer, resolved_device = load_model_and_tokenizer(args.model_id, device=args.device)
    convert_dropouts(model, inference_prob=args.dropout_p)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for lang_index, lang in enumerate(args.langs):
        print(f"Scoring {lang}...", flush=True)
        df = read_language_pairs(args.align_root, lang, args.limit_per_lang)
        scored = score_language(
            df=df,
            lang_index=lang_index,
            model=model,
            tokenizer=tokenizer,
            args=args,
            id_to_label=id_to_label,
            complex_idx=complex_idx,
            simple_idx=simple_idx,
            device=resolved_device,
        )
        scored_path = args.output_dir / f"uncertainty_scores_{lang}.csv"
        scored.to_csv(scored_path, index=False)
        print(f"Saved {len(scored):,} rows: {scored_path}", flush=True)


if __name__ == "__main__":
    main()
