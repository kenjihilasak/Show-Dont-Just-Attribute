#!/usr/bin/env python3
"""Audit candidate Integrated Gradients baselines on the frozen IG cohort.

This module does not compute token attributions. It measures the classifier
outputs induced by several same-shape embedding references before a more
expensive baseline-sensitivity IG run is attempted.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr, spearmanr

from .common import (
    DEFAULT_MODEL_ID,
    DEFAULT_RUN_ID,
    get_device,
    load_classifier,
    model_id2label,
    target_label_name,
)
from .ig import package_versions


DEFAULT_LANGS = ["en", "es", "fr", "it", "ca"]
DEFAULT_OUTPUT_RELATIVE = (
    Path("observed_edit_plausibility")
    / "diagnostics"
    / "ig_baseline_audit_5lang"
)
TARGET_LABEL_ID = 1
EXPECTED_FULL_MANIFEST_SHA256 = (
    "9cb5bf2907e705e90e860f5441dd8c92df9bb81a3b2199f2458d1562f4a41064"
)
EXPECTED_FULL_CONTENT_SHA256 = (
    "5c9a4ab89651ff0c54debc2de3113e48d249e310e3b01ccdf1d5521a9ff533da"
)

VARIANT_SPECS = {
    "input_actual": {
        "role": "input",
        "eligible_ig_baseline": 0,
        "description": "Original word embeddings and original attention mask.",
    },
    "pad_attended": {
        "role": "candidate",
        "eligible_ig_baseline": 1,
        "description": (
            "PAD word embedding at every attended non-special position; "
            "special embeddings and the original attention mask are preserved."
        ),
    },
    "mask_attended": {
        "role": "candidate",
        "eligible_ig_baseline": 1,
        "description": (
            "MASK word embedding at every attended non-special position; "
            "special embeddings and the original attention mask are preserved."
        ),
    },
    "zero_word_attended": {
        "role": "candidate",
        "eligible_ig_baseline": 1,
        "description": (
            "Exact zero word embedding at every attended non-special position; "
            "special embeddings and the original attention mask are preserved. "
            "BERT still adds position and token-type embeddings."
        ),
    },
    "pad_masked_control": {
        "role": "diagnostic_control",
        "eligible_ig_baseline": 0,
        "description": (
            "PAD word embeddings with attended non-special positions changed "
            "to attention-mask zero. This changes attention structure and is "
            "not a candidate for the current embedding-only IG path."
        ),
    },
}


@dataclass(frozen=True)
class VariantBatch:
    """One word-embedding reference and its attention mask."""

    inputs_embeds: torch.Tensor
    attention_mask: torch.Tensor
    role: str
    eligible_ig_baseline: int


def parse_args() -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parents[3]
    parser = argparse.ArgumentParser(
        description=(
            "Audit PAD, MASK, and zero-word IG reference outputs over the exact "
            "five-language uncertainty<0.1 IG evaluation cohort."
        )
    )
    parser.add_argument("--project-root", type=Path, default=repo_root)
    parser.add_argument("--run-id", default=DEFAULT_RUN_ID)
    parser.add_argument("--langs", nargs="+", default=DEFAULT_LANGS)
    parser.add_argument("--pair-metrics-dir", type=Path, default=None)
    parser.add_argument("--confident-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--allow-model-download", action="store_true")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--target-label-id", type=int, default=TARGET_LABEL_ID)
    parser.add_argument("--uncertainty-threshold", type=float, default=0.1)
    parser.add_argument("--max-rows-per-lang", type=int, default=0)
    parser.add_argument("--progress-every", type=int, default=500)
    parser.add_argument("--forward-match-tolerance", type=float, default=1e-4)
    return parser.parse_args()


def validate_cohort_frame(
    frame: pd.DataFrame,
    *,
    language: str,
    uncertainty_threshold: float,
) -> dict[str, object]:
    """Validate the paper selection rules on one frozen language cohort."""

    required = {
        "source_row_id",
        "wiki_text",
        "wiki_predicted_label",
        "viki_predicted_label",
        "wiki_SMP_max_mean_uncertainty",
        "viki_SMP_max_mean_uncertainty",
    }
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"{language}: cohort is missing required columns: {missing}")
    if frame.empty:
        raise ValueError(f"{language}: cohort is empty.")
    if frame["source_row_id"].duplicated().any():
        duplicates = (
            frame.loc[frame["source_row_id"].duplicated(keep=False), "source_row_id"]
            .head(5)
            .tolist()
        )
        raise ValueError(f"{language}: duplicate source_row_id values: {duplicates}")

    wiki_labels = frame["wiki_predicted_label"].astype(str).str.lower()
    viki_labels = frame["viki_predicted_label"].astype(str).str.lower()
    if not wiki_labels.eq("complex").all():
        raise ValueError(f"{language}: every Wiki label must be complex.")
    if not viki_labels.eq("simple").all():
        raise ValueError(f"{language}: every Viki label must be simple.")

    wiki_uncertainty = pd.to_numeric(
        frame["wiki_SMP_max_mean_uncertainty"], errors="raise"
    )
    viki_uncertainty = pd.to_numeric(
        frame["viki_SMP_max_mean_uncertainty"], errors="raise"
    )
    if not wiki_uncertainty.lt(uncertainty_threshold).all():
        raise ValueError(
            f"{language}: Wiki uncertainty must be strictly < {uncertainty_threshold}."
        )
    if not viki_uncertainty.lt(uncertainty_threshold).all():
        raise ValueError(
            f"{language}: Viki uncertainty must be strictly < {uncertainty_threshold}."
        )

    return {
        "language": language,
        "evaluated_pairs": int(len(frame)),
        "wiki_uncertainty_max": float(wiki_uncertainty.max()),
        "viki_uncertainty_max": float(viki_uncertainty.max()),
        "wiki_label": "complex",
        "viki_label": "simple",
        "strict_uncertainty_threshold": float(uncertainty_threshold),
    }


def load_exact_ig_cohort(
    *,
    run_root: Path,
    pair_metrics_dir: Path,
    confident_dir: Path,
    language: str,
    uncertainty_threshold: float,
    max_rows: int,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Load and validate the exact post-exclusion cohort reported for IG."""

    pair_path = pair_metrics_dir / f"pair_metrics_ig_{language}.csv"
    confident_path = confident_dir / f"confident_wiki_complex_viki_simple_{language}.csv"
    if not pair_path.exists():
        raise FileNotFoundError(f"IG pair metrics not found: {pair_path}")
    if not confident_path.exists():
        raise FileNotFoundError(f"Confident-pair file not found: {confident_path}")

    pair_frame = pd.read_csv(pair_path, encoding="utf-8-sig")
    confident_frame = pd.read_csv(confident_path, encoding="utf-8-sig")
    pair_required = {
        "language",
        "source_row_id",
        "wiki_text",
        "viki_text",
        "wiki_prob_complex_filter",
        "wiki_prob_complex_model",
        "input_logit_complex",
        "baseline_logit_complex",
        "n_model_tokens",
    }
    missing_pair = sorted(pair_required - set(pair_frame.columns))
    if missing_pair:
        raise ValueError(f"{language}: pair metrics missing columns: {missing_pair}")
    if pair_frame["source_row_id"].duplicated().any():
        raise ValueError(f"{language}: pair metrics contain duplicate source_row_id values.")

    confident_columns = [
        "language",
        "source_row_id",
        "wiki_text",
        "viki_text",
        "wiki_predicted_label",
        "viki_predicted_label",
        "wiki_SMP_max_mean_uncertainty",
        "viki_SMP_max_mean_uncertainty",
    ]
    confident_subset = confident_frame[confident_columns].rename(
        columns={
            "language": "language_confident",
            "wiki_text": "wiki_text_confident",
            "viki_text": "viki_text_confident",
        }
    )
    frame = pair_frame.merge(
        confident_subset,
        on="source_row_id",
        how="left",
        validate="one_to_one",
    )
    if frame["wiki_text_confident"].isna().any():
        missing_ids = (
            frame.loc[frame["wiki_text_confident"].isna(), "source_row_id"]
            .head(5)
            .tolist()
        )
        raise ValueError(
            f"{language}: evaluated IDs missing from confident file: {missing_ids}"
        )
    language_mismatch = (
        frame["language"].astype(str).str.lower().ne(language.lower())
        | frame["language_confident"].astype(str).str.lower().ne(language.lower())
    )
    if language_mismatch.any():
        examples = (
            frame.loc[
                language_mismatch,
                ["source_row_id", "language", "language_confident"],
            ]
            .head(3)
            .to_dict("records")
        )
        raise ValueError(f"{language}: internal language mismatch: {examples}")
    text_mismatch = frame["wiki_text"].astype(str) != frame["wiki_text_confident"].astype(str)
    if text_mismatch.any():
        examples = (
            frame.loc[text_mismatch, ["source_row_id", "wiki_text", "wiki_text_confident"]]
            .head(3)
            .to_dict("records")
        )
        raise ValueError(f"{language}: confident/pair text mismatch: {examples}")
    viki_text_mismatch = (
        frame["viki_text"].astype(str) != frame["viki_text_confident"].astype(str)
    )
    if viki_text_mismatch.any():
        examples = (
            frame.loc[
                viki_text_mismatch,
                ["source_row_id", "viki_text", "viki_text_confident"],
            ]
            .head(3)
            .to_dict("records")
        )
        raise ValueError(f"{language}: confident/pair Viki text mismatch: {examples}")
    frame = frame.drop(
        columns=[
            "language_confident",
            "wiki_text_confident",
            "viki_text_confident",
        ]
    )

    validation = validate_cohort_frame(
        frame,
        language=language,
        uncertainty_threshold=uncertainty_threshold,
    )
    validation.update(
        {
            "pair_metrics_path": str(pair_path.resolve()),
            "confident_path": str(confident_path.resolve()),
            "run_root": str(run_root.resolve()),
        }
    )
    if max_rows > 0:
        frame = frame.head(max_rows).copy()
        validation["audited_pairs"] = int(len(frame))
        validation["max_rows_applied"] = int(max_rows)
    else:
        validation["audited_pairs"] = int(len(frame))
        validation["max_rows_applied"] = 0
    frame.insert(0, "audit_language", language)
    return frame.reset_index(drop=True), validation


def cohort_manifest_sha256(
    language_frames: Iterable[tuple[str, pd.DataFrame]],
) -> str:
    """Hash the ordered composite keys used by the audit."""

    digest = hashlib.sha256()
    for language, frame in language_frames:
        for source_row_id in frame["source_row_id"].tolist():
            digest.update(f"{language}:{int(source_row_id)}\n".encode("utf-8"))
    return digest.hexdigest()


def cohort_content_sha256(
    language_frames: Iterable[tuple[str, pd.DataFrame]],
) -> str:
    """Hash ordered keys and both sentence texts for content integrity."""

    digest = hashlib.sha256()
    for language, frame in language_frames:
        for row in frame.itertuples(index=False):
            record = [
                language,
                int(row.source_row_id),
                str(row.wiki_text),
                str(row.viki_text),
            ]
            digest.update(
                (
                    json.dumps(
                        record,
                        ensure_ascii=False,
                        separators=(",", ":"),
                    )
                    + "\n"
                ).encode("utf-8")
            )
    return digest.hexdigest()


def build_baseline_variants(
    *,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    special_tokens_mask: torch.Tensor,
    embedding_layer: torch.nn.Module,
    pad_token_id: int,
    mask_token_id: int,
) -> tuple[dict[str, VariantBatch], torch.Tensor]:
    """Construct same-shape word-embedding references for one padded batch."""

    if input_ids.shape != attention_mask.shape:
        raise ValueError("input_ids and attention_mask must have identical shapes.")
    if input_ids.shape != special_tokens_mask.shape:
        raise ValueError("input_ids and special_tokens_mask must have identical shapes.")

    word_embeddings = embedding_layer(input_ids).detach()
    active_non_special = attention_mask.to(dtype=torch.bool) & ~special_tokens_mask.to(
        dtype=torch.bool
    )

    pad_embeddings = word_embeddings.clone()
    pad_vector = embedding_layer.weight[int(pad_token_id)].detach().to(
        device=word_embeddings.device,
        dtype=word_embeddings.dtype,
    )
    pad_embeddings[active_non_special] = pad_vector

    mask_embeddings = word_embeddings.clone()
    mask_vector = embedding_layer.weight[int(mask_token_id)].detach().to(
        device=word_embeddings.device,
        dtype=word_embeddings.dtype,
    )
    mask_embeddings[active_non_special] = mask_vector

    zero_embeddings = word_embeddings.clone()
    zero_embeddings[active_non_special] = 0.0

    pad_masked_attention = attention_mask.clone()
    pad_masked_attention[active_non_special] = 0

    variants = {
        "input_actual": VariantBatch(
            inputs_embeds=word_embeddings,
            attention_mask=attention_mask.clone(),
            role=str(VARIANT_SPECS["input_actual"]["role"]),
            eligible_ig_baseline=int(
                VARIANT_SPECS["input_actual"]["eligible_ig_baseline"]
            ),
        ),
        "pad_attended": VariantBatch(
            inputs_embeds=pad_embeddings,
            attention_mask=attention_mask.clone(),
            role=str(VARIANT_SPECS["pad_attended"]["role"]),
            eligible_ig_baseline=int(
                VARIANT_SPECS["pad_attended"]["eligible_ig_baseline"]
            ),
        ),
        "mask_attended": VariantBatch(
            inputs_embeds=mask_embeddings,
            attention_mask=attention_mask.clone(),
            role=str(VARIANT_SPECS["mask_attended"]["role"]),
            eligible_ig_baseline=int(
                VARIANT_SPECS["mask_attended"]["eligible_ig_baseline"]
            ),
        ),
        "zero_word_attended": VariantBatch(
            inputs_embeds=zero_embeddings,
            attention_mask=attention_mask.clone(),
            role=str(VARIANT_SPECS["zero_word_attended"]["role"]),
            eligible_ig_baseline=int(
                VARIANT_SPECS["zero_word_attended"]["eligible_ig_baseline"]
            ),
        ),
        "pad_masked_control": VariantBatch(
            inputs_embeds=pad_embeddings.clone(),
            attention_mask=pad_masked_attention,
            role=str(VARIANT_SPECS["pad_masked_control"]["role"]),
            eligible_ig_baseline=int(
                VARIANT_SPECS["pad_masked_control"]["eligible_ig_baseline"]
            ),
        ),
    }
    return variants, active_non_special


def original_ig_special_tokens_mask(
    tokenizer,
    input_ids: torch.Tensor,
) -> torch.Tensor:
    """Mirror the original IG special-ID mask for every sequence in a batch."""

    masks = [
        tokenizer.get_special_tokens_mask(
            row,
            already_has_special_tokens=True,
        )
        for row in input_ids.detach().cpu().tolist()
    ]
    return torch.tensor(
        masks,
        dtype=torch.long,
        device=input_ids.device,
    )


def predict_variant(
    *,
    model,
    variant: VariantBatch,
    token_type_ids: torch.Tensor | None,
    target_label_id: int,
) -> dict[str, torch.Tensor]:
    """Return logits and diagnostic scalar outputs for one variant batch."""

    kwargs = {
        "inputs_embeds": variant.inputs_embeds,
        "attention_mask": variant.attention_mask,
    }
    if token_type_ids is not None:
        kwargs["token_type_ids"] = token_type_ids
    with torch.inference_mode():
        logits = model(**kwargs).logits.float()
        probabilities = torch.softmax(logits, dim=-1)
    if target_label_id < 0 or target_label_id >= logits.shape[1]:
        raise ValueError(
            f"target_label_id={target_label_id} outside {logits.shape[1]} outputs."
        )

    other_logits = logits.clone()
    other_logits[:, target_label_id] = -torch.inf
    target_logits = logits[:, target_label_id]
    target_probabilities = probabilities[:, target_label_id]
    entropy = -(probabilities * torch.log(probabilities.clamp_min(1e-12))).sum(dim=-1)
    return {
        "target_logit": target_logits.detach().cpu(),
        "target_probability": target_probabilities.detach().cpu(),
        "target_margin": (
            target_logits - other_logits.max(dim=-1).values
        ).detach().cpu(),
        "predicted_label_id": logits.argmax(dim=-1).detach().cpu(),
        "prediction_entropy": entropy.detach().cpu(),
    }


def audit_language(
    *,
    language: str,
    frame: pd.DataFrame,
    model,
    tokenizer,
    device: torch.device,
    target_label_id: int,
    max_length: int,
    batch_size: int,
    progress_every: int,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Score all baseline variants for one language."""

    if not tokenizer.is_fast:
        raise RuntimeError("A fast tokenizer is required for truncation auditing.")
    if tokenizer.pad_token_id is None:
        raise RuntimeError("The tokenizer has no PAD token ID.")
    if tokenizer.mask_token_id is None:
        raise RuntimeError("The tokenizer has no MASK token ID.")

    embedding_layer = model.get_input_embeddings()
    rows: list[dict[str, object]] = []
    n_truncated = 0
    n_model_token_count_mismatches = 0
    maximum_model_token_count_abs_difference = 0
    maximum_actual_probability_error = 0.0
    maximum_input_logit_error = 0.0
    maximum_pad_baseline_logit_error = 0.0
    started = time.time()
    total = len(frame)

    for start in range(0, total, batch_size):
        stop = min(start + batch_size, total)
        batch = frame.iloc[start:stop]
        texts = [str(value) for value in batch["wiki_text"].tolist()]
        encoded = tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_offsets_mapping=True,
            return_tensors="pt",
        )
        offsets = encoded.pop("offset_mapping").cpu()
        encoded = {key: value.to(device) for key, value in encoded.items()}
        input_ids = encoded["input_ids"]
        attention_mask = encoded["attention_mask"]
        token_type_ids = encoded.get("token_type_ids")
        special_tokens_mask = original_ig_special_tokens_mask(
            tokenizer,
            input_ids,
        )

        variants, active_non_special = build_baseline_variants(
            input_ids=input_ids,
            attention_mask=attention_mask,
            special_tokens_mask=special_tokens_mask,
            embedding_layer=embedding_layer,
            pad_token_id=int(tokenizer.pad_token_id),
            mask_token_id=int(tokenizer.mask_token_id),
        )
        predictions = {
            name: predict_variant(
                model=model,
                variant=variant,
                token_type_ids=token_type_ids,
                target_label_id=target_label_id,
            )
            for name, variant in variants.items()
        }
        actual_logits = predictions["input_actual"]["target_logit"]
        actual_probabilities = predictions["input_actual"]["target_probability"]
        pad_baseline_logits = predictions["pad_attended"]["target_logit"]

        n_model_tokens = attention_mask.sum(dim=1).detach().cpu()
        n_content_tokens = active_non_special.sum(dim=1).detach().cpu()
        n_special_tokens = (
            attention_mask.to(dtype=torch.bool)
            & special_tokens_mask.to(dtype=torch.bool)
        ).sum(dim=1).detach().cpu()

        for local_index, (_, source_row) in enumerate(batch.iterrows()):
            max_offset_end = int(offsets[local_index, :, 1].max().item())
            source_length = len(str(source_row["wiki_text"]).rstrip())
            is_truncated = int(max_offset_end < source_length)
            n_truncated += is_truncated
            computed_n_model_tokens = int(n_model_tokens[local_index])
            stored_n_model_tokens = int(source_row["n_model_tokens"])
            model_token_count_difference = (
                computed_n_model_tokens - stored_n_model_tokens
            )
            n_model_token_count_mismatches += int(
                model_token_count_difference != 0
            )
            maximum_model_token_count_abs_difference = max(
                maximum_model_token_count_abs_difference,
                abs(model_token_count_difference),
            )
            stored_probability = float(source_row["wiki_prob_complex_model"])
            actual_probability_error = abs(
                float(actual_probabilities[local_index]) - stored_probability
            )
            maximum_actual_probability_error = max(
                maximum_actual_probability_error,
                actual_probability_error,
            )
            stored_input_logit = float(source_row["input_logit_complex"])
            input_logit_error = abs(
                float(actual_logits[local_index]) - stored_input_logit
            )
            maximum_input_logit_error = max(
                maximum_input_logit_error,
                input_logit_error,
            )
            stored_pad_baseline_logit = float(
                source_row["baseline_logit_complex"]
            )
            pad_baseline_logit_error = abs(
                float(pad_baseline_logits[local_index])
                - stored_pad_baseline_logit
            )
            maximum_pad_baseline_logit_error = max(
                maximum_pad_baseline_logit_error,
                pad_baseline_logit_error,
            )

            for variant_name, variant in variants.items():
                prediction = predictions[variant_name]
                target_logit_value = float(prediction["target_logit"][local_index])
                target_probability_value = float(
                    prediction["target_probability"][local_index]
                )
                rows.append(
                    {
                        "language": language,
                        "source_row_id": int(source_row["source_row_id"]),
                        "num_doc": source_row.get("num_doc", ""),
                        "variant": variant_name,
                        "role": variant.role,
                        "eligible_ig_baseline": int(variant.eligible_ig_baseline),
                        "target_label_id": int(target_label_id),
                        "target_logit": target_logit_value,
                        "target_probability": target_probability_value,
                        "target_margin": float(
                            prediction["target_margin"][local_index]
                        ),
                        "predicted_label_id": int(
                            prediction["predicted_label_id"][local_index]
                        ),
                        "prediction_entropy": float(
                            prediction["prediction_entropy"][local_index]
                        ),
                        "input_minus_variant_target_logit": float(
                            actual_logits[local_index]
                        )
                        - target_logit_value,
                        "input_minus_variant_target_probability": float(
                            actual_probabilities[local_index]
                        )
                        - target_probability_value,
                        "n_attended_model_tokens": computed_n_model_tokens,
                        "n_replaced_non_special_id_tokens": int(
                            n_content_tokens[local_index]
                        ),
                        "n_preserved_special_id_tokens": int(
                            n_special_tokens[local_index]
                        ),
                        "stored_n_model_tokens": stored_n_model_tokens,
                        "model_token_count_difference": (
                            model_token_count_difference
                        ),
                        "n_attended_tokens_variant": int(
                            variant.attention_mask[local_index].sum().item()
                        ),
                        "is_truncated": is_truncated,
                        "wiki_prob_complex_filter": float(
                            source_row["wiki_prob_complex_filter"]
                        ),
                        "wiki_prob_complex_stored_model": stored_probability,
                        "input_probability_abs_error_vs_stored": (
                            actual_probability_error
                        ),
                        "input_logit_abs_error_vs_stored": input_logit_error,
                        "pad_attended_logit_abs_error_vs_stored": (
                            pad_baseline_logit_error
                        ),
                        "wiki_SMP_max_mean_uncertainty": float(
                            source_row["wiki_SMP_max_mean_uncertainty"]
                        ),
                        "viki_SMP_max_mean_uncertainty": float(
                            source_row["viki_SMP_max_mean_uncertainty"]
                        ),
                    }
                )

        completed = stop
        if (
            progress_every > 0
            and (
                start == 0
                or completed == total
                or completed // progress_every
                > max(0, start) // progress_every
            )
        ):
            elapsed = time.time() - started
            print(
                f"[{language}] baseline audit {completed:,}/{total:,} "
                f"pairs ({elapsed:.1f}s)",
                flush=True,
            )

    diagnostics = {
        "language": language,
        "audited_pairs": int(total),
        "truncated_pairs": int(n_truncated),
        "model_token_count_mismatches": int(
            n_model_token_count_mismatches
        ),
        "max_model_token_count_abs_difference": int(
            maximum_model_token_count_abs_difference
        ),
        "max_actual_probability_abs_error_vs_stored": float(
            maximum_actual_probability_error
        ),
        "max_input_logit_abs_error_vs_stored": float(
            maximum_input_logit_error
        ),
        "max_pad_attended_logit_abs_error_vs_stored": float(
            maximum_pad_baseline_logit_error
        ),
    }
    return pd.DataFrame(rows), diagnostics


def safe_correlation(
    x: Iterable[float],
    y: Iterable[float],
    *,
    method: str,
) -> tuple[float, float, int]:
    """Compute a correlation without warnings for small or constant samples."""

    x_values = np.asarray(list(x), dtype=float)
    y_values = np.asarray(list(y), dtype=float)
    finite = np.isfinite(x_values) & np.isfinite(y_values)
    x_values = x_values[finite]
    y_values = y_values[finite]
    n = int(len(x_values))
    if n < 3 or np.unique(x_values).size < 2 or np.unique(y_values).size < 2:
        return math.nan, math.nan, n
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if method == "pearson":
            result = pearsonr(x_values, y_values)
        elif method == "spearman":
            result = spearmanr(x_values, y_values)
        else:
            raise ValueError(f"Unknown correlation method: {method}")
    return float(result.statistic), float(result.pvalue), n


def summarize_outputs(
    outputs: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build saturation summaries and length-correlation diagnostics."""

    summary_rows: list[dict[str, object]] = []
    correlation_rows: list[dict[str, object]] = []
    language_groups: list[tuple[str, pd.DataFrame]] = [
        (str(language), group.copy())
        for language, group in outputs.groupby("language", sort=False)
    ]
    language_groups.append(("all_pooled_descriptive", outputs.copy()))

    for language, language_frame in language_groups:
        for variant, group in language_frame.groupby("variant", sort=False):
            probabilities = group["target_probability"].to_numpy(dtype=float)
            logits = group["target_logit"].to_numpy(dtype=float)
            margins = group["target_margin"].to_numpy(dtype=float)
            entropy = group["prediction_entropy"].to_numpy(dtype=float)
            lengths = group[
                "n_replaced_non_special_id_tokens"
            ].to_numpy(dtype=float)
            nontruncated = group[group["is_truncated"].astype(int) == 0]
            summary_rows.append(
                {
                    "language": language,
                    "variant": variant,
                    "role": str(group["role"].iloc[0]),
                    "eligible_ig_baseline": int(
                        group["eligible_ig_baseline"].iloc[0]
                    ),
                    "pairs": int(len(group)),
                    "nontruncated_pairs": int(len(nontruncated)),
                    "mean_replaced_non_special_id_tokens": float(
                        np.mean(lengths)
                    ),
                    "median_replaced_non_special_id_tokens": float(
                        np.median(lengths)
                    ),
                    "target_logit_mean": float(np.mean(logits)),
                    "target_logit_std": float(np.std(logits)),
                    "target_logit_min": float(np.min(logits)),
                    "target_logit_p05": float(np.percentile(logits, 5)),
                    "target_logit_median": float(np.median(logits)),
                    "target_logit_p95": float(np.percentile(logits, 95)),
                    "target_logit_max": float(np.max(logits)),
                    "target_probability_mean": float(np.mean(probabilities)),
                    "target_probability_p05": float(
                        np.percentile(probabilities, 5)
                    ),
                    "target_probability_median": float(np.median(probabilities)),
                    "target_probability_p95": float(
                        np.percentile(probabilities, 95)
                    ),
                    "target_margin_mean": float(np.mean(margins)),
                    "prediction_entropy_mean": float(np.mean(entropy)),
                    "probability_ge_0_99_n": int(np.sum(probabilities >= 0.99)),
                    "probability_ge_0_99_share": float(
                        np.mean(probabilities >= 0.99)
                    ),
                    "probability_ge_0_999_n": int(np.sum(probabilities >= 0.999)),
                    "probability_ge_0_999_share": float(
                        np.mean(probabilities >= 0.999)
                    ),
                    "predicted_target_n": int(
                        np.sum(
                            group["predicted_label_id"].to_numpy(dtype=int)
                            == group["target_label_id"].to_numpy(dtype=int)
                        )
                    ),
                    "predicted_target_share": float(
                        np.mean(
                            group["predicted_label_id"].to_numpy(dtype=int)
                            == group["target_label_id"].to_numpy(dtype=int)
                        )
                    ),
                    "input_minus_variant_logit_mean": float(
                        group["input_minus_variant_target_logit"].mean()
                    ),
                    "input_minus_variant_logit_median": float(
                        group["input_minus_variant_target_logit"].median()
                    ),
                }
            )

            for output_measure in [
                "target_logit",
                "target_probability",
                "target_margin",
            ]:
                for method in ["pearson", "spearman"]:
                    coefficient, p_value, n = safe_correlation(
                        nontruncated[
                            "n_replaced_non_special_id_tokens"
                        ],
                        nontruncated[output_measure],
                        method=method,
                    )
                    correlation_rows.append(
                        {
                            "language": language,
                            "variant": variant,
                            "role": str(group["role"].iloc[0]),
                            "eligible_ig_baseline": int(
                                group["eligible_ig_baseline"].iloc[0]
                            ),
                            "subset": "nontruncated",
                            "length_measure": (
                                "n_replaced_non_special_id_tokens"
                            ),
                            "output_measure": output_measure,
                            "method": method,
                            "n": n,
                            "coefficient": coefficient,
                            "p_value": p_value,
                        }
                    )
    return pd.DataFrame(summary_rows), pd.DataFrame(correlation_rows)


def summarize_outputs_by_length(outputs: pd.DataFrame) -> pd.DataFrame:
    """Describe each endpoint at each observed content-token length."""

    rows: list[dict[str, object]] = []
    for (language, variant, length), group in outputs.groupby(
        [
            "language",
            "variant",
            "n_replaced_non_special_id_tokens",
        ],
        sort=True,
    ):
        rows.append(
            {
                "language": str(language),
                "variant": str(variant),
                "role": str(group["role"].iloc[0]),
                "eligible_ig_baseline": int(
                    group["eligible_ig_baseline"].iloc[0]
                ),
                "n_replaced_non_special_id_tokens": int(length),
                "pairs": int(len(group)),
                "target_logit_mean": float(group["target_logit"].mean()),
                "target_logit_std": float(group["target_logit"].std(ddof=0)),
                "target_logit_min": float(group["target_logit"].min()),
                "target_logit_max": float(group["target_logit"].max()),
                "target_probability_mean": float(
                    group["target_probability"].mean()
                ),
                "target_probability_min": float(
                    group["target_probability"].min()
                ),
                "target_probability_max": float(
                    group["target_probability"].max()
                ),
                "target_margin_mean": float(group["target_margin"].mean()),
            }
        )
    return pd.DataFrame(rows)


def write_json(path: Path, value: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    args = parse_args()
    args.project_root = args.project_root.resolve()
    run_root = (
        args.project_root
        / "reports"
        / "uncertainty_filtering"
        / args.run_id
    )
    pair_metrics_dir = (
        args.pair_metrics_dir.resolve()
        if args.pair_metrics_dir is not None
        else run_root / "observed_edit_plausibility" / "methods" / "ig"
    )
    confident_dir = (
        args.confident_dir.resolve()
        if args.confident_dir is not None
        else run_root
    )
    output_dir = (
        args.output_dir.resolve()
        if args.output_dir is not None
        else run_root / DEFAULT_OUTPUT_RELATIVE
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    language_frames: list[tuple[str, pd.DataFrame]] = []
    cohort_diagnostics: list[dict[str, object]] = []
    for language in args.langs:
        frame, diagnostics = load_exact_ig_cohort(
            run_root=run_root,
            pair_metrics_dir=pair_metrics_dir,
            confident_dir=confident_dir,
            language=language,
            uncertainty_threshold=args.uncertainty_threshold,
            max_rows=args.max_rows_per_lang,
        )
        language_frames.append((language, frame))
        cohort_diagnostics.append(diagnostics)
        print(
            f"[{language}] frozen IG cohort: {len(frame):,} pairs; "
            f"max uncertainties=({diagnostics['wiki_uncertainty_max']:.8f}, "
            f"{diagnostics['viki_uncertainty_max']:.8f})",
            flush=True,
        )

    manifest_sha256 = cohort_manifest_sha256(language_frames)
    content_sha256 = cohort_content_sha256(language_frames)
    canonical_run_root = (
        args.project_root
        / "reports"
        / "uncertainty_filtering"
        / DEFAULT_RUN_ID
    )
    canonical_pair_metrics_dir = (
        canonical_run_root / "observed_edit_plausibility" / "methods" / "ig"
    )
    canonical_full_run = (
        args.run_id == DEFAULT_RUN_ID
        and args.langs == DEFAULT_LANGS
        and args.max_rows_per_lang == 0
        and args.uncertainty_threshold == 0.1
        and pair_metrics_dir.resolve() == canonical_pair_metrics_dir.resolve()
        and confident_dir.resolve() == canonical_run_root.resolve()
    )
    if (
        canonical_full_run
        and manifest_sha256 != EXPECTED_FULL_MANIFEST_SHA256
    ):
        raise RuntimeError(
            "The frozen five-language IG cohort changed: "
            f"expected SHA256 {EXPECTED_FULL_MANIFEST_SHA256}, "
            f"observed {manifest_sha256}."
        )
    if canonical_full_run and content_sha256 != EXPECTED_FULL_CONTENT_SHA256:
        raise RuntimeError(
            "The frozen five-language IG cohort content changed: "
            f"expected SHA256 {EXPECTED_FULL_CONTENT_SHA256}, "
            f"observed {content_sha256}."
        )

    original_config_path = pair_metrics_dir / "run_config_ig.json"
    original_config: dict[str, object] = {}
    if original_config_path.exists():
        original_config = json.loads(
            original_config_path.read_text(encoding="utf-8")
        )
    if canonical_full_run:
        expected_protocol = {
            "model_id": args.model_id,
            "target_label_id": int(args.target_label_id),
            "languages": args.langs,
        }
        observed_protocol = {
            key: original_config.get(key)
            for key in expected_protocol
        }
        if observed_protocol != expected_protocol:
            raise RuntimeError(
                "Requested audit protocol does not match the frozen IG run: "
                f"expected {observed_protocol}, requested {expected_protocol}."
            )

    device = get_device(args.device)
    model, tokenizer = load_classifier(
        args.model_id,
        device=device,
        local_files_only=not args.allow_model_download,
    )
    print(
        f"IG baseline audit | model={args.model_id} device={device} "
        f"pairs={sum(len(frame) for _, frame in language_frames):,}",
        flush=True,
    )

    output_frames: list[pd.DataFrame] = []
    forward_diagnostics: list[dict[str, object]] = []
    for language, frame in language_frames:
        outputs, diagnostics = audit_language(
            language=language,
            frame=frame,
            model=model,
            tokenizer=tokenizer,
            device=device,
            target_label_id=args.target_label_id,
            max_length=args.max_length,
            batch_size=args.batch_size,
            progress_every=args.progress_every,
        )
        output_frames.append(outputs)
        forward_diagnostics.append(diagnostics)
        for metric in [
            "max_actual_probability_abs_error_vs_stored",
            "max_input_logit_abs_error_vs_stored",
            "max_pad_attended_logit_abs_error_vs_stored",
        ]:
            if float(diagnostics[metric]) > args.forward_match_tolerance:
                raise RuntimeError(
                    f"{language}: {metric}={diagnostics[metric]} exceeds "
                    f"tolerance {args.forward_match_tolerance}."
                )
        if int(diagnostics["model_token_count_mismatches"]) > 0:
            raise RuntimeError(
                f"{language}: tokenizer produced "
                f"{diagnostics['model_token_count_mismatches']} model-token "
                "count mismatches against the frozen IG outputs."
            )
        if int(diagnostics["truncated_pairs"]) > 0:
            raise RuntimeError(
                f"{language}: audit unexpectedly truncated "
                f"{diagnostics['truncated_pairs']} frozen IG pairs."
            )

    all_outputs = pd.concat(output_frames, ignore_index=True)
    summary, correlations = summarize_outputs(all_outputs)
    by_length = summarize_outputs_by_length(all_outputs)
    outputs_path = output_dir / "ig_baseline_outputs.csv"
    summary_path = output_dir / "ig_baseline_summary.csv"
    correlations_path = output_dir / "ig_baseline_length_correlations.csv"
    by_length_path = output_dir / "ig_baseline_by_length.csv"
    all_outputs.to_csv(outputs_path, index=False)
    summary.to_csv(summary_path, index=False)
    correlations.to_csv(correlations_path, index=False)
    by_length.to_csv(by_length_path, index=False)

    original_environment: dict[str, object] = dict(
        original_config.get("environment", {})
    )

    current_environment = package_versions()
    config = {
        "run_id": args.run_id,
        "project_root": str(args.project_root),
        "output_dir": str(output_dir),
        "languages": args.langs,
        "model_id": args.model_id,
        "target_label_id": int(args.target_label_id),
        "target_label_name": target_label_name(model, args.target_label_id),
        "model_id2label": model_id2label(model),
        "tokenizer_class": type(tokenizer).__name__,
        "tokenizer_is_fast": bool(tokenizer.is_fast),
        "vocab_size": int(tokenizer.vocab_size),
        "embedding_width": int(model.get_input_embeddings().weight.shape[1]),
        "max_length": int(args.max_length),
        "batch_size": int(args.batch_size),
        "forward_match_tolerance": float(args.forward_match_tolerance),
        "uncertainty_filter": {
            "wiki_label": "complex",
            "viki_label": "simple",
            "wiki_uncertainty": (
                f"strictly < {float(args.uncertainty_threshold)}"
            ),
            "viki_uncertainty": (
                f"strictly < {float(args.uncertainty_threshold)}"
            ),
            "cohort": (
                "exact post-exclusion pair_metrics_ig_<lang>.csv evaluation "
                "universe used by the reported IG analysis"
            ),
        },
        "cohort_manifest_sha256": manifest_sha256,
        "expected_full_manifest_sha256": EXPECTED_FULL_MANIFEST_SHA256,
        "cohort_manifest_matches_expected": bool(
            manifest_sha256 == EXPECTED_FULL_MANIFEST_SHA256
        ),
        "cohort_content_sha256": content_sha256,
        "expected_full_content_sha256": EXPECTED_FULL_CONTENT_SHA256,
        "cohort_content_matches_expected": bool(
            content_sha256 == EXPECTED_FULL_CONTENT_SHA256
        ),
        "canonical_frozen_run": bool(canonical_full_run),
        "cohort_diagnostics": cohort_diagnostics,
        "forward_diagnostics": forward_diagnostics,
        "variants": VARIANT_SPECS,
        "correlation_design": {
            "primary_subset": "nontruncated",
            "length_measure": "n_replaced_non_special_id_tokens",
            "length_measure_definition": (
                "Attended positions replaced by each baseline under the "
                "original IG special-ID mask. The mask preserves CLS, SEP, "
                "UNK, MASK, and PAD IDs; this is not a count of only "
                "structural special tokens."
            ),
            "methods": ["pearson", "spearman"],
            "output_measures": [
                "target_logit",
                "target_probability",
                "target_margin",
            ],
            "pooled_rows": "descriptive; language-stratified rows are primary",
        },
        "outputs": {
            "pair_variant_outputs": str(outputs_path.resolve()),
            "summary": str(summary_path.resolve()),
            "length_correlations": str(correlations_path.resolve()),
            "by_length": str(by_length_path.resolve()),
        },
        "original_ig_run_config": str(original_config_path.resolve()),
        "original_ig_environment": original_environment,
        "current_environment": current_environment,
        "environment_matches_original": {
            key: str(current_environment.get(key, ""))
            == str(original_environment.get(key, ""))
            for key in sorted(set(current_environment) | set(original_environment))
        },
    }
    write_json(output_dir / "run_config_ig_baseline_audit.json", config)
    print(f"Saved IG baseline audit to: {output_dir}", flush=True)


if __name__ == "__main__":
    main()
