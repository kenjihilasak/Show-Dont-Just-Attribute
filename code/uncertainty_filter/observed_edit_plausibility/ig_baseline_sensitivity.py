#!/usr/bin/env python3
"""Paired IG sensitivity study for PAD, MASK, and zero-word baselines.

The frozen PAD attributions are reused. MASK-attended and zero-word-attended
attributions are recomputed over the complete post-exclusion IG cohort.
Candidate results must preserve the exact PAD token universe; the workflow
fails instead of silently dropping mismatched pairs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import tempfile
import time
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import torch
from scipy.stats import kendalltau, spearmanr
from sklearn.metrics import average_precision_score

from .audit_ig_baselines import (
    build_baseline_variants,
    original_ig_special_tokens_mask,
    predict_variant,
)
from .common import (
    DEFAULT_MODEL_ID,
    DEFAULT_RUN_ID,
    get_device,
    load_classifier,
    model_id2label,
    source_text,
    target_label_name,
)
from .ig import (
    COMPLETENESS_MEDIAN_REL_MAX,
    COMPLETENESS_P95_REL_MAX,
    compute_completeness_errors,
    overlap_len,
    package_versions,
)


DEFAULT_LANGS = ["en", "es", "fr", "it", "ca"]
BASELINE_VARIANTS = [
    "pad_attended",
    "mask_attended",
    "zero_word_attended",
]
CANDIDATE_VARIANTS = ["mask_attended", "zero_word_attended"]
RECOMPUTED_VARIANTS = [
    "pad_attended",
    "mask_attended",
    "zero_word_attended",
]
BASELINE_COMPARISONS = [
    ("mask_attended", "pad_attended"),
    ("zero_word_attended", "pad_attended"),
    ("zero_word_attended", "mask_attended"),
]
LANGUAGE_ORDER = {language: index for index, language in enumerate(DEFAULT_LANGS)}
EXPECTED_FULL_MANIFEST_SHA256 = (
    "9cb5bf2907e705e90e860f5441dd8c92df9bb81a3b2199f2458d1562f4a41064"
)
EXPECTED_FULL_CONTENT_SHA256 = (
    "5c9a4ab89651ff0c54debc2de3113e48d249e310e3b01ccdf1d5521a9ff533da"
)
EXPECTED_FULL_TOKEN_KEYS_SHA256 = (
    "d8235882ed5639fc8d7074ee5da54ffc1e5599e6ca200408d7ab55679b60ef3a"
)
EXPECTED_FULL_PAIR_COUNTS = {
    "en": 362,
    "es": 455,
    "fr": 8272,
    "it": 482,
    "ca": 53,
}
EXPECTED_FULL_TOKEN_COUNTS = {
    "en": 7767,
    "es": 11274,
    "fr": 193089,
    "it": 11758,
    "ca": 1569,
}
PAD_CONTROL_MIN_SPEARMAN_P05 = 0.999
PAD_CONTROL_MIN_COSINE_MEDIAN = 0.999
PAD_CONTROL_MAX_SCORE_ABS_ERROR = 1e-3
PAD_CONTROL_MAX_AP_ABS_ERROR = 1e-3
DEFAULT_OUTPUT_RELATIVE = (
    Path("observed_edit_plausibility")
    / "methods"
    / "ig"
    / "baseline_sensitivity"
    / "pad_vs_mask_vs_zero_5lang_full9624"
)

TOKEN_METADATA_COLUMNS = [
    "language",
    "source_row_id",
    "num_doc",
    "doc_name",
    "filtered_line_in_path",
    "wiki_token_idx",
    "wiki_token",
    "wiki_lemma",
    "wiki_pos",
    "wiki_morph",
    "wiki_is_stop",
    "wiki_token_start",
    "wiki_token_end",
    "hf_pieces",
    "token_in_model",
    "edit_label",
    "edit_event_type",
    "edit_strategy",
    "h_i",
]


def parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parents[3]
    parser = argparse.ArgumentParser(
        description=(
            "Recompute MASK-attended and zero-word-attended Integrated "
            "Gradients and compare them with frozen PAD attributions."
        )
    )
    parser.add_argument("--project-root", type=Path, default=project_root)
    parser.add_argument("--run-id", default=DEFAULT_RUN_ID)
    parser.add_argument("--langs", nargs="+", default=DEFAULT_LANGS)
    parser.add_argument("--original-ig-dir", type=Path, default=None)
    parser.add_argument("--baseline-audit-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument(
        "--cohort-scope",
        choices=["canonical", "custom"],
        default="canonical",
        help=(
            "canonical enforces the frozen primary-classifier cohort (five "
            "languages, fixed counts and hashes). custom accepts any language "
            "subset and records the observed cohort, e.g. for robustness "
            "classifiers whose IG run has its own frozen PAD outputs."
        ),
    )
    parser.add_argument("--allow-model-download", action="store_true")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--ig-steps", type=int, default=50)
    parser.add_argument("--rerun-steps", type=int, default=1000)
    parser.add_argument("--ig-alpha-batch-size", type=int, default=50)
    parser.add_argument("--no-auto-rerun-completeness", action="store_true")
    parser.add_argument(
        "--force-rerun-variants",
        nargs="*",
        choices=CANDIDATE_VARIANTS,
        default=[],
        help=(
            "Candidate baselines that must use --rerun-steps even when "
            "their aggregate completeness gate passes at --ig-steps."
        ),
    )
    parser.add_argument("--target-label-id", type=int, default=1)
    parser.add_argument("--bootstrap-samples", type=int, default=1000)
    parser.add_argument("--bootstrap-seed", type=int, default=42)
    parser.add_argument("--forward-match-tolerance", type=float, default=1e-4)
    parser.add_argument("--near-zero-threshold", type=float, default=1e-8)
    parser.add_argument("--progress-every", type=int, default=50)
    return parser.parse_args()


def sha256_lines(lines: Iterable[str]) -> str:
    digest = hashlib.sha256()
    for line in lines:
        digest.update(line.encode("utf-8"))
    return digest.hexdigest()


def should_dense_rerun(
    *,
    passes_completeness: bool,
    automatic_rerun_enabled: bool,
    force_dense_rerun: bool,
    initial_steps: int,
    rerun_steps: int,
) -> bool:
    return (
        rerun_steps > initial_steps
        and (
            force_dense_rerun
            or (
                not passes_completeness
                and automatic_rerun_enabled
            )
        )
    )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ordered_manifest_sha256(manifest: pd.DataFrame) -> str:
    ordered = manifest.assign(
        _language_order=manifest["language"].map(LANGUAGE_ORDER)
    ).sort_values(["_language_order", "source_row_id"])
    return sha256_lines(
        f"{row.language}:{int(row.source_row_id)}\n"
        for row in ordered.itertuples(index=False)
    )


def ordered_content_sha256(manifest: pd.DataFrame) -> str:
    ordered = manifest.assign(
        _language_order=manifest["language"].map(LANGUAGE_ORDER)
    ).sort_values(["_language_order", "source_row_id"])
    records = (
        json.dumps(
            [
                str(row.language),
                int(row.source_row_id),
                str(row.wiki_text),
                str(row.viki_text),
            ],
            ensure_ascii=False,
            separators=(",", ":"),
        )
        + "\n"
        for row in ordered.itertuples(index=False)
    )
    return sha256_lines(records)


def ordered_token_keys_sha256(token_frame: pd.DataFrame) -> str:
    ordered = token_frame.assign(
        _language_order=token_frame["language"].map(LANGUAGE_ORDER)
    ).sort_values(
        ["_language_order", "source_row_id", "wiki_token_idx"]
    )
    unique = ordered[
        ["language", "source_row_id", "wiki_token_idx"]
    ].drop_duplicates()
    return sha256_lines(
        (
            f"{row.language}:{int(row.source_row_id)}:"
            f"{int(row.wiki_token_idx)}\n"
        )
        for row in unique.itertuples(index=False)
    )


def load_full_frozen_manifest(
    *,
    original_ig_dir: Path,
    languages: list[str],
) -> pd.DataFrame:
    language_frames: list[pd.DataFrame] = []
    for language in languages:
        pair_path = original_ig_dir / f"pair_metrics_ig_{language}.csv"
        if not pair_path.exists():
            raise FileNotFoundError(f"Pair metrics not found: {pair_path}")
        frame = pd.read_csv(
            pair_path,
            encoding="utf-8-sig",
            keep_default_na=False,
        )
        required = {
            "language",
            "source_row_id",
            "n_model_tokens",
            "edit_prevalence",
            "wiki_text",
            "viki_text",
        }
        missing = sorted(required - set(frame.columns))
        if missing:
            raise ValueError(
                f"{language}: pair metrics missing columns: {missing}"
            )
        if frame["source_row_id"].duplicated().any():
            raise ValueError(
                f"{language}: duplicate source_row_id values in pair metrics."
            )
        if not frame["language"].astype(str).str.lower().eq(language).all():
            raise ValueError(f"{language}: internal language mismatch.")
        expected_count = EXPECTED_FULL_PAIR_COUNTS.get(language)
        if expected_count is not None and len(frame) != expected_count:
            raise ValueError(
                f"{language}: expected {expected_count} frozen pairs, "
                f"observed {len(frame)}."
            )
        language_frames.append(frame)
    manifest = pd.concat(language_frames, ignore_index=True)
    manifest["_language_order"] = manifest["language"].map(LANGUAGE_ORDER)
    manifest = manifest.sort_values(
        ["_language_order", "source_row_id"]
    ).drop(columns="_language_order")
    return manifest.reset_index(drop=True)


def load_frozen_pad_tokens(
    *,
    original_ig_dir: Path,
    manifest: pd.DataFrame,
    languages: list[str],
) -> pd.DataFrame:
    token_frames: list[pd.DataFrame] = []
    for language in languages:
        token_path = original_ig_dir / f"token_attributions_ig_{language}.csv"
        if not token_path.exists():
            raise FileNotFoundError(f"PAD token attributions not found: {token_path}")
        selected_ids = set(
            manifest.loc[
                manifest["language"].eq(language),
                "source_row_id",
            ].astype(int)
        )
        frame = pd.read_csv(
            token_path,
            encoding="utf-8-sig",
            keep_default_na=False,
        )
        frame["source_row_id"] = pd.to_numeric(
            frame["source_row_id"],
            errors="raise",
        ).astype(int)
        frame["wiki_token_idx"] = pd.to_numeric(
            frame["wiki_token_idx"],
            errors="raise",
        ).astype(int)
        frame = frame[frame["source_row_id"].isin(selected_ids)].copy()
        expected_token_count = EXPECTED_FULL_TOKEN_COUNTS.get(language)
        if (
            expected_token_count is not None
            and len(frame) != expected_token_count
        ):
            raise ValueError(
                f"{language}: expected {expected_token_count} frozen tokens, "
                f"observed {len(frame)}."
            )
        token_frames.append(frame)

    tokens = pd.concat(token_frames, ignore_index=True)
    key_columns = ["language", "source_row_id", "wiki_token_idx"]
    if tokens.duplicated(key_columns).any():
        raise ValueError("Frozen PAD token table has duplicate token keys.")
    expected_pairs = set(
        zip(
            manifest["language"].astype(str),
            manifest["source_row_id"].astype(int),
        )
    )
    observed_pairs = set(
        zip(
            tokens["language"].astype(str),
            tokens["source_row_id"].astype(int),
        )
    )
    if observed_pairs != expected_pairs:
        raise ValueError(
            "Frozen PAD token table does not cover the exact full manifest."
        )

    expected_counts = (
        manifest.set_index(["language", "source_row_id"])[
            "n_evaluable_tokens"
        ]
        .astype(int)
        .sort_index()
    )
    observed_counts = (
        tokens.groupby(["language", "source_row_id"])
        .size()
        .sort_index()
    )
    if not observed_counts.equals(expected_counts):
        difference = pd.concat(
            [
                expected_counts.rename("expected"),
                observed_counts.rename("observed"),
            ],
            axis=1,
        )
        raise ValueError(
            "Frozen PAD token counts differ from pair metrics: "
            f"{difference[difference['expected'] != difference['observed']].head()}"
        )
    return tokens


def integrated_gradients_for_baseline(
    *,
    text: str,
    baseline_variant: str,
    model,
    tokenizer,
    device: torch.device,
    target_label_id: int,
    max_length: int,
    steps: int,
    alpha_batch_size: int = 50,
) -> dict[str, object]:
    """Compute one signed raw-logit IG explanation for a candidate endpoint."""

    if baseline_variant not in RECOMPUTED_VARIANTS:
        raise ValueError(f"Unsupported recomputed baseline: {baseline_variant}")
    if steps < 2:
        raise ValueError("IG trapezoidal integration requires at least two steps.")
    if alpha_batch_size < 1:
        raise ValueError("IG alpha batch size must be positive.")

    encoded = tokenizer(
        text,
        truncation=True,
        max_length=max_length,
        return_offsets_mapping=True,
        return_tensors="pt",
    )
    offsets = encoded.pop("offset_mapping")[0].tolist()
    encoded = {key: value.to(device) for key, value in encoded.items()}
    input_ids = encoded["input_ids"]
    attention_mask = encoded["attention_mask"]
    token_type_ids = encoded.get("token_type_ids")
    special_tokens_mask = original_ig_special_tokens_mask(
        tokenizer,
        input_ids,
    )
    pad_token_id = tokenizer.pad_token_id
    if pad_token_id is None:
        pad_token_id = tokenizer.unk_token_id
    if pad_token_id is None:
        pad_token_id = 0
    if tokenizer.mask_token_id is None:
        raise ValueError(
            "MASK-attended IG requires a tokenizer with a mask token."
        )
    variants, active_non_special = build_baseline_variants(
        input_ids=input_ids,
        attention_mask=attention_mask,
        special_tokens_mask=special_tokens_mask,
        embedding_layer=model.get_input_embeddings(),
        pad_token_id=int(pad_token_id),
        mask_token_id=int(tokenizer.mask_token_id),
    )
    input_variant = variants["input_actual"]
    baseline = variants[baseline_variant]
    input_embeds = input_variant.inputs_embeds
    baseline_embeds = baseline.inputs_embeds
    difference = input_embeds - baseline_embeds

    alphas = torch.linspace(
        0.0,
        1.0,
        steps,
        device=device,
        dtype=input_embeds.dtype,
    )
    weights = torch.ones(
        steps,
        device=device,
        dtype=input_embeds.dtype,
    )
    weights[0] = 0.5
    weights[-1] = 0.5
    gradient_sum = torch.zeros_like(input_embeds[0])
    for start in range(0, steps, alpha_batch_size):
        stop = min(start + alpha_batch_size, steps)
        chunk_size = stop - start
        scaled_embeds = (
            baseline_embeds
            + alphas[start:stop].view(chunk_size, 1, 1) * difference
        ).detach().requires_grad_(True)
        forward_kwargs = {
            "inputs_embeds": scaled_embeds,
            "attention_mask": attention_mask.repeat(chunk_size, 1),
        }
        if token_type_ids is not None:
            forward_kwargs["token_type_ids"] = token_type_ids.repeat(
                chunk_size,
                1,
            )
        target_logits = model(**forward_kwargs).logits[:, target_label_id]
        gradients = torch.autograd.grad(
            target_logits.sum(),
            scaled_embeds,
        )[0]
        gradient_sum += (
            gradients
            * weights[start:stop].view(chunk_size, 1, 1)
        ).sum(dim=0)
    integrated_gradients = gradient_sum / float(steps - 1)
    attributions = (
        difference[0] * integrated_gradients
    ).sum(dim=-1)

    input_prediction = predict_variant(
        model=model,
        variant=input_variant,
        token_type_ids=token_type_ids,
        target_label_id=target_label_id,
    )
    baseline_prediction = predict_variant(
        model=model,
        variant=baseline,
        token_type_ids=token_type_ids,
        target_label_id=target_label_id,
    )
    input_logit = float(input_prediction["target_logit"][0])
    baseline_logit = float(baseline_prediction["target_logit"][0])
    attributions_np = attributions.detach().cpu().numpy()
    absolute_error, relative_error, attribution_sum = (
        compute_completeness_errors(
            attributions_np,
            input_logit=input_logit,
            baseline_logit=baseline_logit,
        )
    )
    max_offset_end = max(
        (int(end) for start, end in offsets if int(end) > int(start)),
        default=0,
    )
    return {
        "hf_tokens": tokenizer.convert_ids_to_tokens(
            input_ids[0].detach().cpu().tolist()
        ),
        "offsets": offsets,
        "attributions": attributions_np,
        "special_mask": special_tokens_mask[0].detach().cpu().tolist(),
        "input_probability": float(
            input_prediction["target_probability"][0]
        ),
        "input_logit": input_logit,
        "baseline_probability": float(
            baseline_prediction["target_probability"][0]
        ),
        "baseline_logit": baseline_logit,
        "baseline_margin": float(baseline_prediction["target_margin"][0]),
        "baseline_predicted_label_id": int(
            baseline_prediction["predicted_label_id"][0]
        ),
        "baseline_entropy": float(
            baseline_prediction["prediction_entropy"][0]
        ),
        "logit_delta": input_logit - baseline_logit,
        "subword_attribution_sum": attribution_sum,
        "completeness_abs_error": absolute_error,
        "completeness_rel_error": relative_error,
        "ig_steps": int(steps),
        "ig_alpha_batch_size": int(alpha_batch_size),
        "n_attended_model_tokens": int(attention_mask.sum().item()),
        "n_replaced_non_special_id_tokens": int(
            active_non_special.sum().item()
        ),
        "is_truncated": int(max_offset_end < len(text.rstrip())),
    }


def map_subword_scores_to_frozen_tokens(
    reference_tokens: pd.DataFrame,
    attribution_result: dict[str, object],
) -> list[float]:
    """Aggregate candidate subwords onto the exact frozen spaCy token spans."""

    offsets = attribution_result["offsets"]
    attributions = attribution_result["attributions"]
    special_mask = attribution_result["special_mask"]
    hf_tokens = attribution_result["hf_tokens"]
    scores: list[float] = []
    for token in reference_tokens.sort_values("wiki_token_idx").itertuples(
        index=False
    ):
        token_start = int(token.wiki_token_start)
        token_end = int(token.wiki_token_end)
        pieces: list[str] = []
        score = 0.0
        for hf_token, span, attribution, is_special in zip(
            hf_tokens,
            offsets,
            attributions,
            special_mask,
            strict=False,
        ):
            start, end = int(span[0]), int(span[1])
            if int(is_special) or end <= start:
                continue
            if overlap_len(token_start, token_end, start, end) <= 0:
                continue
            score += float(attribution)
            pieces.append(str(hf_token))
        observed_pieces = " ".join(pieces)
        expected_pieces = str(token.hf_pieces)
        if observed_pieces != expected_pieces:
            raise RuntimeError(
                "Candidate tokenizer pieces differ from frozen PAD pieces for "
                f"{token.language}:{int(token.source_row_id)}:"
                f"{int(token.wiki_token_idx)}: expected={expected_pieces!r}, "
                f"observed={observed_pieces!r}."
            )
        scores.append(score)
    return scores


def load_baseline_audit_subset(
    *,
    baseline_audit_dir: Path,
    manifest: pd.DataFrame,
) -> pd.DataFrame:
    audit_path = baseline_audit_dir / "ig_baseline_outputs.csv"
    if not audit_path.exists():
        raise FileNotFoundError(f"Baseline audit outputs not found: {audit_path}")
    audit = pd.read_csv(
        audit_path,
        encoding="utf-8-sig",
        keep_default_na=False,
    )
    audit["source_row_id"] = pd.to_numeric(
        audit["source_row_id"],
        errors="raise",
    ).astype(int)
    full_keys = manifest[["language", "source_row_id"]].copy()
    subset = audit.merge(
        full_keys,
        on=["language", "source_row_id"],
        how="inner",
        validate="many_to_one",
    )
    subset = subset[subset["variant"].isin(BASELINE_VARIANTS)].copy()
    expected_rows = len(manifest) * len(BASELINE_VARIANTS)
    if len(subset) != expected_rows:
        raise ValueError(
            f"Baseline audit subset has {len(subset)} rows; "
            f"expected {expected_rows}."
        )
    if subset.duplicated(["language", "source_row_id", "variant"]).any():
        raise ValueError("Baseline audit subset has duplicate pair-variant keys.")
    return subset


def completeness_summary_row(
    pair_frame: pd.DataFrame,
    *,
    language: str,
    baseline_variant: str,
    computation_source: str,
) -> dict[str, object]:
    absolute = pd.to_numeric(
        pair_frame["ig_completeness_abs_error"],
        errors="coerce",
    )
    relative = pd.to_numeric(
        pair_frame["ig_completeness_rel_error"],
        errors="coerce",
    )
    median_relative = float(relative.median())
    p95_relative = float(relative.quantile(0.95))
    passes = (
        math.isfinite(median_relative)
        and math.isfinite(p95_relative)
        and median_relative <= COMPLETENESS_MEDIAN_REL_MAX
        and p95_relative <= COMPLETENESS_P95_REL_MAX
    )
    return {
        "language": language,
        "baseline_variant": baseline_variant,
        "computation_source": computation_source,
        "pairs": int(len(pair_frame)),
        "ig_steps": int(
            pd.to_numeric(pair_frame["ig_steps"], errors="raise").max()
        ),
        "median_abs_error": float(absolute.median()),
        "p95_abs_error": float(absolute.quantile(0.95)),
        "max_abs_error": float(absolute.max()),
        "median_relative_error": median_relative,
        "p95_relative_error": p95_relative,
        "max_relative_error": float(relative.max()),
        "passes_original_acceptance": int(passes),
    }


def frozen_pad_language_frames(
    *,
    language: str,
    manifest_language: pd.DataFrame,
    frozen_tokens: pd.DataFrame,
    audit_subset: pd.DataFrame,
    forward_tolerance: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    pair_frame = manifest_language.copy()
    pad_audit = audit_subset[
        (audit_subset["language"].eq(language))
        & (audit_subset["variant"].eq("pad_attended"))
    ].copy()
    audit_columns = {
        "target_logit": "baseline_logit_audit",
        "target_probability": "baseline_probability",
        "target_margin": "baseline_margin",
        "predicted_label_id": "baseline_predicted_label_id",
        "prediction_entropy": "baseline_entropy",
        "n_replaced_non_special_id_tokens": (
            "n_replaced_non_special_id_tokens"
        ),
    }
    pad_audit = pad_audit[
        ["source_row_id", *audit_columns]
    ].rename(columns=audit_columns)
    pair_frame = pair_frame.merge(
        pad_audit,
        on="source_row_id",
        how="left",
        validate="one_to_one",
    )
    frozen_baseline_logit = pd.to_numeric(
        pair_frame["baseline_logit_complex"],
        errors="raise",
    )
    audit_baseline_logit = pd.to_numeric(
        pair_frame["baseline_logit_audit"],
        errors="raise",
    )
    endpoint_error = (frozen_baseline_logit - audit_baseline_logit).abs()
    if float(endpoint_error.max()) > forward_tolerance:
        raise RuntimeError(
            f"{language}: frozen PAD baseline differs from endpoint audit by "
            f"{float(endpoint_error.max())}, tolerance={forward_tolerance}."
        )

    pad_pairs = pd.DataFrame(
        {
            "language": language,
            "source_row_id": pair_frame["source_row_id"].astype(int),
            "baseline_variant": "pad_attended",
            "computation_source": "reused_frozen",
            "input_probability": pd.to_numeric(
                pair_frame["wiki_prob_complex_model"],
                errors="raise",
            ),
            "input_logit": pd.to_numeric(
                pair_frame["input_logit_complex"],
                errors="raise",
            ),
            "baseline_probability": pd.to_numeric(
                pair_frame["baseline_probability"],
                errors="raise",
            ),
            "baseline_logit": frozen_baseline_logit,
            "baseline_margin": pd.to_numeric(
                pair_frame["baseline_margin"],
                errors="raise",
            ),
            "baseline_predicted_label_id": pd.to_numeric(
                pair_frame["baseline_predicted_label_id"],
                errors="raise",
            ).astype(int),
            "baseline_entropy": pd.to_numeric(
                pair_frame["baseline_entropy"],
                errors="raise",
            ),
            "logit_delta": pd.to_numeric(
                pair_frame["logit_delta_complex"],
                errors="raise",
            ),
            "subword_attribution_sum": pd.to_numeric(
                pair_frame["subword_attribution_sum"],
                errors="raise",
            ),
            "ig_completeness_abs_error": pd.to_numeric(
                pair_frame["ig_completeness_abs_error"],
                errors="raise",
            ),
            "ig_completeness_rel_error": pd.to_numeric(
                pair_frame["ig_completeness_rel_error"],
                errors="raise",
            ),
            "ig_steps": pd.to_numeric(
                pair_frame["ig_steps"],
                errors="raise",
            ).astype(int),
            "ig_alpha_batch_size": pd.to_numeric(
                pair_frame["ig_steps"],
                errors="raise",
            ).astype(int),
            "n_attended_model_tokens": pd.to_numeric(
                pair_frame["n_model_tokens"],
                errors="raise",
            ).astype(int),
            "n_replaced_non_special_id_tokens": pd.to_numeric(
                pair_frame["n_replaced_non_special_id_tokens"],
                errors="raise",
            ).astype(int),
            "is_truncated": 0,
            "input_probability_abs_error_vs_frozen": 0.0,
            "input_logit_abs_error_vs_frozen": 0.0,
            "baseline_logit_abs_error_vs_audit": endpoint_error,
            "baseline_probability_abs_error_vs_audit": math.nan,
            "n_evaluable_tokens": pd.to_numeric(
                pair_frame["n_evaluable_tokens"],
                errors="raise",
            ).astype(int),
            "n_positive_edit_tokens": pd.to_numeric(
                pair_frame["n_positive_edit_tokens"],
                errors="raise",
            ).astype(int),
            "edit_prevalence": pd.to_numeric(
                pair_frame["edit_prevalence"],
                errors="raise",
            ),
            "n_model_tokens_frozen": pd.to_numeric(
                pair_frame["n_model_tokens"],
                errors="raise",
            ).astype(int),
        }
    )

    reference = frozen_tokens[
        (frozen_tokens["language"].eq(language))
        & (
            frozen_tokens["source_row_id"].astype(int).isin(
                set(manifest_language["source_row_id"].astype(int))
            )
        )
    ].copy()
    pad_tokens = reference[TOKEN_METADATA_COLUMNS].copy()
    pad_tokens["baseline_variant"] = "pad_attended"
    pad_tokens["computation_source"] = "reused_frozen"
    pad_tokens["ig_score"] = pd.to_numeric(
        reference["ig_score"],
        errors="raise",
    )
    return pad_tokens, pad_pairs


def recompute_variant_language(
    *,
    language: str,
    baseline_variant: str,
    manifest_language: pd.DataFrame,
    frozen_tokens: pd.DataFrame,
    audit_subset: pd.DataFrame,
    model,
    tokenizer,
    device: torch.device,
    target_label_id: int,
    max_length: int,
    steps: int,
    alpha_batch_size: int,
    forward_tolerance: float,
    progress_every: int,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, float]]:
    reference_language = frozen_tokens[
        frozen_tokens["language"].eq(language)
    ].copy()
    reference_groups = {
        int(source_row_id): group.sort_values("wiki_token_idx").copy()
        for source_row_id, group in reference_language.groupby(
            "source_row_id",
            sort=False,
        )
    }
    audit_language = audit_subset[
        (audit_subset["language"].eq(language))
        & (audit_subset["variant"].eq(baseline_variant))
    ].copy()
    audit_index = audit_language.set_index("source_row_id")
    token_frames: list[pd.DataFrame] = []
    pair_rows: list[dict[str, object]] = []
    maximum_errors = {
        "input_probability_abs_error_vs_frozen": 0.0,
        "input_logit_abs_error_vs_frozen": 0.0,
        "baseline_logit_abs_error_vs_audit": 0.0,
        "baseline_probability_abs_error_vs_audit": 0.0,
    }
    started = time.time()
    total = len(manifest_language)

    for position, pair in enumerate(
        manifest_language.itertuples(index=False),
        start=1,
    ):
        source_row_id = int(pair.source_row_id)
        reference = reference_groups.get(source_row_id)
        if reference is None:
            raise RuntimeError(
                f"{language}:{source_row_id}: frozen token group missing."
            )
        result = integrated_gradients_for_baseline(
            text=source_text(pair.wiki_text),
            baseline_variant=baseline_variant,
            model=model,
            tokenizer=tokenizer,
            device=device,
            target_label_id=target_label_id,
            max_length=max_length,
            steps=steps,
            alpha_batch_size=alpha_batch_size,
        )
        if int(result["is_truncated"]):
            raise RuntimeError(
                f"{language}:{source_row_id}: candidate IG truncated a "
                "frozen evaluated pair."
            )
        frozen_n_model_tokens = int(pair.n_model_tokens)
        if int(result["n_attended_model_tokens"]) != frozen_n_model_tokens:
            raise RuntimeError(
                f"{language}:{source_row_id}: model-token count changed from "
                f"{frozen_n_model_tokens} to "
                f"{result['n_attended_model_tokens']}."
            )

        audit_row = audit_index.loc[source_row_id]
        comparisons = {
            "input_probability_abs_error_vs_frozen": abs(
                float(result["input_probability"])
                - float(pair.wiki_prob_complex_model)
            ),
            "input_logit_abs_error_vs_frozen": abs(
                float(result["input_logit"])
                - float(pair.input_logit_complex)
            ),
            "baseline_logit_abs_error_vs_audit": abs(
                float(result["baseline_logit"])
                - float(audit_row["target_logit"])
            ),
            "baseline_probability_abs_error_vs_audit": abs(
                float(result["baseline_probability"])
                - float(audit_row["target_probability"])
            ),
        }
        for metric, value in comparisons.items():
            maximum_errors[metric] = max(maximum_errors[metric], value)
            if value > forward_tolerance:
                raise RuntimeError(
                    f"{language}:{source_row_id}:{baseline_variant}: "
                    f"{metric}={value} exceeds tolerance "
                    f"{forward_tolerance}."
                )

        scores = map_subword_scores_to_frozen_tokens(reference, result)
        candidate_tokens = reference[TOKEN_METADATA_COLUMNS].copy()
        candidate_tokens["baseline_variant"] = baseline_variant
        candidate_tokens["computation_source"] = "recomputed"
        candidate_tokens["ig_score"] = scores
        token_frames.append(candidate_tokens)
        pair_rows.append(
            {
                "language": language,
                "source_row_id": source_row_id,
                "baseline_variant": baseline_variant,
                "computation_source": "recomputed",
                "input_probability": float(result["input_probability"]),
                "input_logit": float(result["input_logit"]),
                "baseline_probability": float(
                    result["baseline_probability"]
                ),
                "baseline_logit": float(result["baseline_logit"]),
                "baseline_margin": float(result["baseline_margin"]),
                "baseline_predicted_label_id": int(
                    result["baseline_predicted_label_id"]
                ),
                "baseline_entropy": float(result["baseline_entropy"]),
                "logit_delta": float(result["logit_delta"]),
                "subword_attribution_sum": float(
                    result["subword_attribution_sum"]
                ),
                "ig_completeness_abs_error": float(
                    result["completeness_abs_error"]
                ),
                "ig_completeness_rel_error": float(
                    result["completeness_rel_error"]
                ),
                "ig_steps": int(result["ig_steps"]),
                "ig_alpha_batch_size": int(
                    result["ig_alpha_batch_size"]
                ),
                "n_attended_model_tokens": int(
                    result["n_attended_model_tokens"]
                ),
                "n_replaced_non_special_id_tokens": int(
                    result["n_replaced_non_special_id_tokens"]
                ),
                "is_truncated": int(result["is_truncated"]),
                **comparisons,
                "n_evaluable_tokens": int(pair.n_evaluable_tokens),
                "n_positive_edit_tokens": int(
                    pair.n_positive_edit_tokens
                ),
                "edit_prevalence": float(pair.edit_prevalence),
                "n_model_tokens_frozen": frozen_n_model_tokens,
            }
        )
        if (
            progress_every > 0
            and (
                position == 1
                or position == total
                or position % progress_every == 0
            )
        ):
            print(
                f"[{language}:{baseline_variant}] IG "
                f"{position:,}/{total:,} pairs at {steps} steps "
                f"({time.time() - started:.1f}s)",
                flush=True,
            )

    token_frame = pd.concat(token_frames, ignore_index=True)
    pair_frame = pd.DataFrame(pair_rows)
    return token_frame, pair_frame, maximum_errors


def validate_token_universes(token_long: pd.DataFrame) -> str:
    key_columns = ["language", "source_row_id", "wiki_token_idx"]
    expected_keys: set[tuple[str, int, int]] | None = None
    for baseline_variant in BASELINE_VARIANTS:
        frame = token_long[
            token_long["baseline_variant"].eq(baseline_variant)
        ]
        if frame.duplicated(key_columns).any():
            raise ValueError(
                f"{baseline_variant}: duplicate token keys in sensitivity output."
            )
        keys = set(
            zip(
                frame["language"].astype(str),
                frame["source_row_id"].astype(int),
                frame["wiki_token_idx"].astype(int),
            )
        )
        if expected_keys is None:
            expected_keys = keys
        elif keys != expected_keys:
            raise ValueError(
                f"{baseline_variant}: token universe differs from PAD."
            )
    assert expected_keys is not None
    pad_frame = token_long[
        token_long["baseline_variant"].eq("pad_attended")
    ]
    return ordered_token_keys_sha256(pad_frame)


def add_standardized_ranks(token_long: pd.DataFrame) -> pd.DataFrame:
    ranked = token_long.copy()
    ranked["_language_order"] = ranked["language"].map(LANGUAGE_ORDER)
    ranked["_baseline_order"] = ranked["baseline_variant"].map(
        {value: index for index, value in enumerate(BASELINE_VARIANTS)}
    )
    ranked = ranked.sort_values(
        [
            "_language_order",
            "_baseline_order",
            "source_row_id",
            "wiki_token_idx",
        ]
    )
    ranked["pair_rank_desc"] = (
        ranked.groupby(
            ["language", "source_row_id", "baseline_variant"],
            sort=False,
        )["ig_score"]
        .rank(method="first", ascending=False)
        .astype(int)
    )
    ranked["full_language_rank_desc"] = (
        ranked.groupby(
            ["language", "baseline_variant"],
            sort=False,
        )["ig_score"]
        .rank(method="first", ascending=False)
        .astype(int)
    )
    return ranked.drop(
        columns=["_language_order", "_baseline_order"]
    ).reset_index(drop=True)


def token_scores_wide(token_long: pd.DataFrame) -> pd.DataFrame:
    key_columns = ["language", "source_row_id", "wiki_token_idx"]
    metadata = token_long[
        token_long["baseline_variant"].eq("pad_attended")
    ][
        TOKEN_METADATA_COLUMNS
    ].copy()
    scores = token_long.pivot(
        index=key_columns,
        columns="baseline_variant",
        values="ig_score",
    ).reset_index()
    scores = scores.rename(
        columns={
            baseline: f"ig_score_{baseline}"
            for baseline in BASELINE_VARIANTS
        }
    )
    ranks = token_long.pivot(
        index=key_columns,
        columns="baseline_variant",
        values="pair_rank_desc",
    ).reset_index()
    ranks = ranks.rename(
        columns={
            baseline: f"pair_rank_desc_{baseline}"
            for baseline in BASELINE_VARIANTS
        }
    )
    wide = metadata.merge(
        scores,
        on=key_columns,
        how="inner",
        validate="one_to_one",
    ).merge(
        ranks,
        on=key_columns,
        how="inner",
        validate="one_to_one",
    )
    if len(wide) != len(metadata):
        raise RuntimeError("Wide token table lost frozen token rows.")
    wide["_language_order"] = wide["language"].map(LANGUAGE_ORDER)
    return wide.sort_values(
        ["_language_order", "source_row_id", "wiki_token_idx"]
    ).drop(columns="_language_order").reset_index(drop=True)


def safe_rank_correlation(
    left: np.ndarray,
    right: np.ndarray,
    *,
    method: str,
) -> float:
    if (
        len(left) < 2
        or np.unique(left).size < 2
        or np.unique(right).size < 2
    ):
        return math.nan
    if method == "spearman":
        return float(spearmanr(left, right).statistic)
    if method == "kendall":
        return float(kendalltau(left, right, variant="b").statistic)
    raise ValueError(f"Unknown correlation method: {method}")


def signed_top_indices(
    scores: np.ndarray,
    token_indices: np.ndarray,
    k: int,
) -> set[int]:
    ordering = np.lexsort((token_indices, -scores))
    return set(int(value) for value in token_indices[ordering[:k]])


def attribution_stability_by_pair(
    token_wide: pd.DataFrame,
    *,
    comparisons: list[tuple[str, str]],
    near_zero_threshold: float,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for (language, source_row_id), group in token_wide.groupby(
        ["language", "source_row_id"],
        sort=False,
    ):
        ordered = group.sort_values("wiki_token_idx")
        token_indices = ordered["wiki_token_idx"].to_numpy(dtype=int)
        n_tokens = int(len(ordered))
        top_k = min(5, max(1, int(math.ceil(0.10 * n_tokens))))
        for left_baseline, right_baseline in comparisons:
            left = ordered[
                f"ig_score_{left_baseline}"
            ].to_numpy(dtype=float)
            right = ordered[
                f"ig_score_{right_baseline}"
            ].to_numpy(dtype=float)
            left_norm = float(np.linalg.norm(left))
            right_norm = float(np.linalg.norm(right))
            cosine = (
                float(np.dot(left, right) / (left_norm * right_norm))
                if left_norm > 0.0 and right_norm > 0.0
                else math.nan
            )
            left_l1 = float(np.abs(left).sum())
            right_l1 = float(np.abs(right).sum())
            normalized_l1 = (
                float(
                    np.abs(
                        left / left_l1 - right / right_l1
                    ).sum()
                )
                if left_l1 > 0.0 and right_l1 > 0.0
                else math.nan
            )
            sign_eligible = (
                (np.abs(left) > near_zero_threshold)
                & (np.abs(right) > near_zero_threshold)
            )
            sign_eligible_n = int(sign_eligible.sum())
            sign_flip_share = (
                float(
                    np.mean(
                        np.sign(left[sign_eligible])
                        != np.sign(right[sign_eligible])
                    )
                )
                if sign_eligible_n > 0
                else math.nan
            )
            left_top = signed_top_indices(
                left,
                token_indices,
                top_k,
            )
            right_top = signed_top_indices(
                right,
                token_indices,
                top_k,
            )
            intersection_n = len(left_top & right_top)
            union_n = len(left_top | right_top)
            rows.append(
                {
                    "language": str(language),
                    "source_row_id": int(source_row_id),
                    "comparison": (
                        f"{left_baseline}_vs_{right_baseline}"
                    ),
                    "left_baseline": left_baseline,
                    "right_baseline": right_baseline,
                    "n_tokens": n_tokens,
                    "signed_top_k": top_k,
                    "spearman": safe_rank_correlation(
                        left,
                        right,
                        method="spearman",
                    ),
                    "kendall_tau_b": safe_rank_correlation(
                        left,
                        right,
                        method="kendall",
                    ),
                    "cosine_similarity": cosine,
                    "l1_normalized_distance": normalized_l1,
                    "sign_eligible_tokens": sign_eligible_n,
                    "near_zero_excluded_tokens": int(
                        n_tokens - sign_eligible_n
                    ),
                    "sign_flip_share": sign_flip_share,
                    "signed_top_k_intersection_n": intersection_n,
                    "signed_top_k_jaccard": (
                        float(intersection_n / union_n)
                        if union_n
                        else math.nan
                    ),
                    "signed_top_k_overlap_share": float(
                        intersection_n / top_k
                    ),
                }
            )
    return pd.DataFrame(rows)


def summarize_stability(stability: pd.DataFrame) -> pd.DataFrame:
    metrics = [
        "spearman",
        "kendall_tau_b",
        "cosine_similarity",
        "l1_normalized_distance",
        "sign_flip_share",
        "signed_top_k_jaccard",
        "signed_top_k_overlap_share",
    ]
    rows: list[dict[str, object]] = []
    groups: list[tuple[str, pd.DataFrame]] = [
        (str(language), group)
        for language, group in stability.groupby("language", sort=False)
    ]
    groups.append(("all_languages_descriptive", stability))
    for language, language_frame in groups:
        for comparison, group in language_frame.groupby(
            "comparison",
            sort=False,
        ):
            row: dict[str, object] = {
                "language": language,
                "comparison": comparison,
                "left_baseline": str(group["left_baseline"].iloc[0]),
                "right_baseline": str(group["right_baseline"].iloc[0]),
                "pairs": int(len(group)),
            }
            for metric in metrics:
                values = pd.to_numeric(
                    group[metric],
                    errors="coerce",
                ).dropna()
                row[f"{metric}_valid_pairs"] = int(len(values))
                row[f"{metric}_mean"] = (
                    float(values.mean()) if len(values) else math.nan
                )
                row[f"{metric}_q25"] = (
                    float(values.quantile(0.25))
                    if len(values)
                    else math.nan
                )
                row[f"{metric}_median"] = (
                    float(values.median()) if len(values) else math.nan
                )
                row[f"{metric}_q75"] = (
                    float(values.quantile(0.75))
                    if len(values)
                    else math.nan
                )
            rows.append(row)
    return pd.DataFrame(rows)


def pad_recomputation_validation(
    *,
    frozen_pad_tokens: pd.DataFrame,
    recomputed_pad_tokens: pd.DataFrame,
    near_zero_threshold: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    key_columns = ["language", "source_row_id", "wiki_token_idx"]
    frozen = frozen_pad_tokens[
        [*key_columns, "ig_score"]
    ].rename(columns={"ig_score": "ig_score_pad_attended"})
    recomputed = recomputed_pad_tokens[
        [*key_columns, "ig_score"]
    ].rename(columns={"ig_score": "ig_score_pad_recomputed"})
    wide = frozen.merge(
        recomputed,
        on=key_columns,
        how="outer",
        validate="one_to_one",
        indicator=True,
    )
    if not wide["_merge"].eq("both").all():
        raise RuntimeError(
            "Recomputed PAD control does not match frozen token keys."
        )
    wide = wide.drop(columns="_merge")
    wide["ig_score_abs_difference"] = (
        wide["ig_score_pad_recomputed"]
        - wide["ig_score_pad_attended"]
    ).abs()
    temporary = frozen_pad_tokens[
        TOKEN_METADATA_COLUMNS
    ].merge(
        wide,
        on=key_columns,
        how="left",
        validate="one_to_one",
    )
    temporary = temporary.rename(
        columns={
            "ig_score_pad_recomputed": (
                "ig_score_pad_attended_recomputed"
            )
        }
    )
    temporary["ig_score_pad_attended_frozen"] = temporary[
        "ig_score_pad_attended"
    ]
    comparison_ready = temporary.rename(
        columns={
            "ig_score_pad_attended_recomputed": (
                "ig_score_pad_attended_recomputed_control"
            )
        }
    )
    stability_input = comparison_ready[
        [
            *key_columns,
            "ig_score_pad_attended_recomputed_control",
            "ig_score_pad_attended_frozen",
        ]
    ].copy()
    stability_rows: list[dict[str, object]] = []
    for (language, source_row_id), group in stability_input.groupby(
        ["language", "source_row_id"],
        sort=False,
    ):
        left = group[
            "ig_score_pad_attended_recomputed_control"
        ].to_numpy(dtype=float)
        right = group[
            "ig_score_pad_attended_frozen"
        ].to_numpy(dtype=float)
        eligible = (
            (np.abs(left) > near_zero_threshold)
            & (np.abs(right) > near_zero_threshold)
        )
        stability_rows.append(
            {
                "language": language,
                "source_row_id": int(source_row_id),
                "tokens": int(len(group)),
                "spearman": safe_rank_correlation(
                    left,
                    right,
                    method="spearman",
                ),
                "cosine_similarity": (
                    float(
                        np.dot(left, right)
                        / (
                            float(np.linalg.norm(left))
                            * float(np.linalg.norm(right))
                        )
                    )
                    if np.linalg.norm(left) > 0
                    and np.linalg.norm(right) > 0
                    else math.nan
                ),
                "sign_flip_share": (
                    float(
                        np.mean(
                            np.sign(left[eligible])
                            != np.sign(right[eligible])
                        )
                    )
                    if int(eligible.sum()) > 0
                    else math.nan
                ),
                "max_abs_score_difference": float(
                    np.max(np.abs(left - right))
                ),
                "mean_abs_score_difference": float(
                    np.mean(np.abs(left - right))
                ),
            }
        )
    by_pair = pd.DataFrame(stability_rows)
    summary_rows: list[dict[str, object]] = []
    groups = [
        (str(language), group)
        for language, group in by_pair.groupby("language", sort=False)
    ]
    groups.append(("all_languages_descriptive", by_pair))
    for language, group in groups:
        token_group = (
            comparison_ready[
                comparison_ready["language"].eq(language)
            ]
            if language != "all_languages_descriptive"
            else comparison_ready
        )
        labels = pd.to_numeric(
            token_group["h_i"],
            errors="raise",
        ).to_numpy(dtype=int)
        frozen_scores = pd.to_numeric(
            token_group["ig_score_pad_attended_frozen"],
            errors="raise",
        ).to_numpy(dtype=float)
        recomputed_scores = pd.to_numeric(
            token_group[
                "ig_score_pad_attended_recomputed_control"
            ],
            errors="raise",
        ).to_numpy(dtype=float)
        frozen_ap = average_precision(labels, frozen_scores)
        recomputed_ap = average_precision(labels, recomputed_scores)
        summary_rows.append(
            {
                "language": language,
                "pairs": int(len(group)),
                "tokens": int(
                    wide[
                        wide["language"].eq(language)
                    ].shape[0]
                    if language != "all_languages_descriptive"
                    else len(wide)
                ),
                "spearman_median": float(group["spearman"].median()),
                "spearman_p05": float(group["spearman"].quantile(0.05)),
                "cosine_median": float(
                    group["cosine_similarity"].median()
                ),
                "sign_flip_share_mean": float(
                    group["sign_flip_share"].mean()
                ),
                "max_abs_score_difference": float(
                    group["max_abs_score_difference"].max()
                ),
                "mean_abs_score_difference": float(
                    group["mean_abs_score_difference"].mean()
                ),
                "frozen_average_precision": frozen_ap,
                "recomputed_average_precision": recomputed_ap,
                "average_precision_abs_difference": abs(
                    recomputed_ap - frozen_ap
                ),
            }
        )
    return by_pair, pd.DataFrame(summary_rows)


def average_precision(
    labels: np.ndarray,
    scores: np.ndarray,
    *,
    sample_weight: np.ndarray | None = None,
) -> float:
    if labels.size == 0:
        return math.nan
    if int(labels.sum()) == 0:
        return 0.0
    return float(
        average_precision_score(
            labels,
            scores,
            sample_weight=sample_weight,
        )
    )


def bootstrap_average_precision_fixed_scores(
    *,
    labels: np.ndarray,
    scores: np.ndarray,
    pair_codes: np.ndarray,
    pair_multiplicities: np.ndarray,
) -> np.ndarray:
    """Evaluate weighted AP after one stable score sort.

    Pair bootstrap resampling changes token weights but not score order. This
    is algebraically identical to ``average_precision_score`` with
    ``sample_weight`` and handles tied scores at their shared threshold.
    """

    labels = np.asarray(labels, dtype=np.int8)
    scores = np.asarray(scores, dtype=float)
    pair_codes = np.asarray(pair_codes, dtype=int)
    multiplicities = np.asarray(pair_multiplicities)
    if not (
        labels.ndim == scores.ndim == pair_codes.ndim == 1
        and len(labels) == len(scores) == len(pair_codes)
    ):
        raise ValueError("Labels, scores, and pair codes must be aligned vectors.")
    if multiplicities.ndim != 2:
        raise ValueError("Pair multiplicities must be a two-dimensional matrix.")
    if not np.isfinite(scores).all():
        raise ValueError("Attribution scores must all be finite.")
    if not np.isin(labels, [0, 1]).all():
        raise ValueError("Edit labels must be binary.")
    if len(pair_codes) == 0:
        return np.full(multiplicities.shape[0], math.nan, dtype=float)
    if (
        int(pair_codes.min()) < 0
        or int(pair_codes.max()) >= multiplicities.shape[1]
    ):
        raise ValueError("Pair code is outside the multiplicity matrix.")

    order = np.argsort(-scores, kind="mergesort")
    sorted_scores = scores[order]
    sorted_labels = labels[order]
    sorted_pair_codes = pair_codes[order]
    group_ends = np.flatnonzero(
        np.r_[sorted_scores[:-1] != sorted_scores[1:], True]
    )
    results = np.empty(multiplicities.shape[0], dtype=float)
    for replicate, pair_weights in enumerate(multiplicities):
        token_weights = pair_weights[sorted_pair_codes]
        cumulative_total = np.cumsum(token_weights)
        cumulative_positive = np.cumsum(
            token_weights * sorted_labels
        )
        group_total = cumulative_total[group_ends]
        group_positive_cumulative = cumulative_positive[group_ends]
        positive_by_group = np.diff(
            np.r_[0, group_positive_cumulative]
        )
        total_positive = float(group_positive_cumulative[-1])
        if total_positive <= 0.0:
            results[replicate] = 0.0
            continue
        precision = np.divide(
            group_positive_cumulative,
            group_total,
            out=np.zeros_like(
                group_positive_cumulative,
                dtype=float,
            ),
            where=group_total > 0,
        )
        results[replicate] = float(
            np.sum(positive_by_group * precision) / total_positive
        )
    return results


def language_paired_ap_bootstrap(
    token_wide: pd.DataFrame,
    *,
    language: str,
    n_samples: int,
    seed: int,
) -> tuple[
    dict[str, float],
    dict[str, np.ndarray],
    float,
    int,
    int,
]:
    frame = token_wide[
        token_wide["language"].eq(language)
    ].sort_values(["source_row_id", "wiki_token_idx"])
    labels = pd.to_numeric(frame["h_i"], errors="raise").to_numpy(dtype=int)
    pair_ids = frame["source_row_id"].to_numpy(dtype=int)
    unique_pair_ids, pair_codes = np.unique(pair_ids, return_inverse=True)
    scores = {
        baseline: frame[f"ig_score_{baseline}"].to_numpy(dtype=float)
        for baseline in BASELINE_VARIANTS
    }
    observed = {
        baseline: average_precision(labels, baseline_scores)
        for baseline, baseline_scores in scores.items()
    }
    rng = np.random.default_rng(seed)
    pair_indices = np.arange(len(unique_pair_ids))
    pair_multiplicities = np.empty(
        (n_samples, len(pair_indices)),
        dtype=np.uint16,
    )
    for replicate in range(n_samples):
        resampled_pair_indices = rng.choice(
            pair_indices,
            size=len(pair_indices),
            replace=True,
        )
        pair_multiplicities[replicate] = np.bincount(
            resampled_pair_indices,
            minlength=len(pair_indices),
        ).astype(np.uint16)
    bootstrap = {
        baseline: bootstrap_average_precision_fixed_scores(
            labels=labels,
            scores=baseline_scores,
            pair_codes=pair_codes,
            pair_multiplicities=pair_multiplicities,
        )
        for baseline, baseline_scores in scores.items()
    }
    prevalence = float(labels.mean())
    return (
        observed,
        bootstrap,
        prevalence,
        int(len(unique_pair_ids)),
        int(len(labels)),
    )


def build_plausibility_summaries(
    token_wide: pd.DataFrame,
    *,
    languages: list[str],
    bootstrap_samples: int,
    bootstrap_seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    baseline_rows: list[dict[str, object]] = []
    difference_rows: list[dict[str, object]] = []
    observed_by_language: dict[str, dict[str, float]] = {}
    bootstrap_by_language: dict[str, dict[str, np.ndarray]] = {}
    language_metadata: dict[str, tuple[float, int, int]] = {}

    for language in languages:
        (
            observed,
            bootstrap,
            prevalence,
            pair_count,
            token_count,
        ) = language_paired_ap_bootstrap(
            token_wide,
            language=language,
            n_samples=bootstrap_samples,
            seed=bootstrap_seed + LANGUAGE_ORDER[language],
        )
        observed_by_language[language] = observed
        bootstrap_by_language[language] = bootstrap
        language_metadata[language] = (
            prevalence,
            pair_count,
            token_count,
        )
        positive_tokens = int(
            pd.to_numeric(
                token_wide.loc[
                    token_wide["language"].eq(language),
                    "h_i",
                ],
                errors="raise",
            ).sum()
        )
        for baseline in BASELINE_VARIANTS:
            values = bootstrap[baseline]
            baseline_rows.append(
                {
                    "row_type": "language",
                    "language": language,
                    "baseline_variant": baseline,
                    "pairs": pair_count,
                    "evaluable_tokens": token_count,
                    "positive_edit_tokens": positive_tokens,
                    "edit_prevalence": prevalence,
                    "average_precision": observed[baseline],
                    "ap_minus_prevalence": (
                        observed[baseline] - prevalence
                    ),
                    "ap_divided_by_prevalence": (
                        observed[baseline] / prevalence
                        if prevalence > 0
                        else math.nan
                    ),
                    "ap_ci_low": float(np.percentile(values, 2.5)),
                    "ap_ci_high": float(np.percentile(values, 97.5)),
                    "bootstrap_samples": bootstrap_samples,
                    "bootstrap_seed": (
                        bootstrap_seed + LANGUAGE_ORDER[language]
                    ),
                }
            )
        for left_baseline, right_baseline in BASELINE_COMPARISONS:
            differences = (
                bootstrap[left_baseline] - bootstrap[right_baseline]
            )
            observed_difference = (
                observed[left_baseline] - observed[right_baseline]
            )
            difference_rows.append(
                {
                    "row_type": "language",
                    "language": language,
                    "comparison": (
                        f"{left_baseline}_minus_{right_baseline}"
                    ),
                    "left_baseline": left_baseline,
                    "right_baseline": right_baseline,
                    "pairs": pair_count,
                    "observed_ap_difference": observed_difference,
                    "paired_ci_low": float(
                        np.percentile(differences, 2.5)
                    ),
                    "paired_ci_high": float(
                        np.percentile(differences, 97.5)
                    ),
                    "bootstrap_mean_difference": float(
                        np.mean(differences)
                    ),
                    "bootstrap_samples": bootstrap_samples,
                    "bootstrap_seed_design": (
                        "same pair multiplicities for every baseline; "
                        "language seed = base seed + language order"
                    ),
                }
            )

    total_pairs = sum(value[1] for value in language_metadata.values())
    total_tokens = sum(value[2] for value in language_metadata.values())
    total_positive = int(
        pd.to_numeric(token_wide["h_i"], errors="raise").sum()
    )
    macro_prevalence = float(
        np.mean(
            [value[0] for value in language_metadata.values()]
        )
    )
    for baseline in BASELINE_VARIANTS:
        observed_values = np.asarray(
            [
                observed_by_language[language][baseline]
                for language in languages
            ],
            dtype=float,
        )
        replicate_matrix = np.vstack(
            [
                bootstrap_by_language[language][baseline]
                for language in languages
            ]
        )
        macro_bootstrap = replicate_matrix.mean(axis=0)
        macro_ap = float(observed_values.mean())
        baseline_rows.append(
            {
                "row_type": "macro_unweighted_descriptive",
                "language": "macro_unweighted",
                "baseline_variant": baseline,
                "pairs": total_pairs,
                "evaluable_tokens": total_tokens,
                "positive_edit_tokens": total_positive,
                "edit_prevalence": macro_prevalence,
                "average_precision": macro_ap,
                "ap_minus_prevalence": macro_ap - macro_prevalence,
                "ap_divided_by_prevalence": (
                    macro_ap / macro_prevalence
                    if macro_prevalence > 0
                    else math.nan
                ),
                "ap_ci_low": float(
                    np.percentile(macro_bootstrap, 2.5)
                ),
                "ap_ci_high": float(
                    np.percentile(macro_bootstrap, 97.5)
                ),
                "bootstrap_samples": bootstrap_samples,
                "bootstrap_seed": bootstrap_seed,
            }
        )
    for left_baseline, right_baseline in BASELINE_COMPARISONS:
        observed_differences = np.asarray(
            [
                observed_by_language[language][left_baseline]
                - observed_by_language[language][right_baseline]
                for language in languages
            ],
            dtype=float,
        )
        macro_bootstrap_differences = np.vstack(
            [
                bootstrap_by_language[language][left_baseline]
                - bootstrap_by_language[language][right_baseline]
                for language in languages
            ]
        ).mean(axis=0)
        difference_rows.append(
            {
                "row_type": "macro_unweighted_descriptive",
                "language": "macro_unweighted",
                "comparison": (
                    f"{left_baseline}_minus_{right_baseline}"
                ),
                "left_baseline": left_baseline,
                "right_baseline": right_baseline,
                "pairs": total_pairs,
                "observed_ap_difference": float(
                    observed_differences.mean()
                ),
                "paired_ci_low": float(
                    np.percentile(
                        macro_bootstrap_differences,
                        2.5,
                    )
                ),
                "paired_ci_high": float(
                    np.percentile(
                        macro_bootstrap_differences,
                        97.5,
                    )
                ),
                "bootstrap_mean_difference": float(
                    macro_bootstrap_differences.mean()
                ),
                "bootstrap_samples": bootstrap_samples,
                "bootstrap_seed_design": (
                    "unweighted mean of language-specific paired "
                    "bootstrap replicates"
                ),
            }
        )
    return pd.DataFrame(baseline_rows), pd.DataFrame(difference_rows)


def build_completeness_summary(pair_long: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for language, language_frame in pair_long.groupby(
        "language",
        sort=False,
    ):
        for baseline, group in language_frame.groupby(
            "baseline_variant",
            sort=False,
        ):
            rows.append(
                completeness_summary_row(
                    group,
                    language=str(language),
                    baseline_variant=str(baseline),
                    computation_source=str(
                        group["computation_source"].iloc[0]
                    ),
                )
            )
    return pd.DataFrame(rows)


def build_endpoint_summary(pair_long: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    groups: list[tuple[str, pd.DataFrame]] = [
        (str(language), group)
        for language, group in pair_long.groupby("language", sort=False)
    ]
    groups.append(("all_languages_descriptive", pair_long))
    for language, language_frame in groups:
        for baseline, group in language_frame.groupby(
            "baseline_variant",
            sort=False,
        ):
            baseline_logits = pd.to_numeric(
                group["baseline_logit"],
                errors="raise",
            )
            baseline_probabilities = pd.to_numeric(
                group["baseline_probability"],
                errors="raise",
            )
            input_logits = pd.to_numeric(
                group["input_logit"],
                errors="raise",
            )
            lengths = pd.to_numeric(
                group["n_replaced_non_special_id_tokens"],
                errors="raise",
            )
            rows.append(
                {
                    "language": language,
                    "baseline_variant": baseline,
                    "pairs": int(len(group)),
                    "baseline_logit_mean": float(
                        baseline_logits.mean()
                    ),
                    "baseline_logit_median": float(
                        baseline_logits.median()
                    ),
                    "baseline_logit_p05": float(
                        baseline_logits.quantile(0.05)
                    ),
                    "baseline_logit_p95": float(
                        baseline_logits.quantile(0.95)
                    ),
                    "baseline_probability_median": float(
                        baseline_probabilities.median()
                    ),
                    "baseline_probability_p05": float(
                        baseline_probabilities.quantile(0.05)
                    ),
                    "baseline_probability_p95": float(
                        baseline_probabilities.quantile(0.95)
                    ),
                    "baseline_probability_ge_0_99_share": float(
                        (baseline_probabilities >= 0.99).mean()
                    ),
                    "baseline_logit_gt_input_share": float(
                        (baseline_logits > input_logits).mean()
                    ),
                    "logit_delta_median": float(
                        pd.to_numeric(
                            group["logit_delta"],
                            errors="raise",
                        ).median()
                    ),
                    "length_logit_spearman": safe_rank_correlation(
                        lengths.to_numpy(dtype=float),
                        baseline_logits.to_numpy(dtype=float),
                        method="spearman",
                    ),
                }
            )
    return pd.DataFrame(rows)


def write_json(path: Path, value: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def format_markdown_value(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, (float, np.floating)):
        if math.isnan(float(value)):
            return ""
        return f"{float(value):.4f}"
    return str(value)


def markdown_table(
    frame: pd.DataFrame,
    columns: list[str],
    labels: list[str] | None = None,
) -> str:
    headers = labels if labels is not None else columns
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in frame[columns].itertuples(index=False, name=None):
        lines.append(
            "| "
            + " | ".join(format_markdown_value(value) for value in row)
            + " |"
        )
    return "\n".join(lines)


def write_markdown_report(
    path: Path,
    *,
    plausibility: pd.DataFrame,
    ap_differences: pd.DataFrame,
    stability_summary: pd.DataFrame,
    completeness_summary: pd.DataFrame,
    endpoint_summary: pd.DataFrame,
    pad_validation_summary: pd.DataFrame,
    pair_counts: dict[str, int],
    token_counts: dict[str, int],
    manifest_sha256: str,
) -> None:
    ap_table = plausibility[
        plausibility["language"].isin([*DEFAULT_LANGS, "macro_unweighted"])
    ][
        [
            "language",
            "baseline_variant",
            "average_precision",
            "ap_ci_low",
            "ap_ci_high",
            "edit_prevalence",
        ]
    ].copy()
    delta_table = ap_differences[
        ap_differences["language"].isin(
            [*DEFAULT_LANGS, "macro_unweighted"]
        )
    ][
        [
            "language",
            "comparison",
            "observed_ap_difference",
            "paired_ci_low",
            "paired_ci_high",
        ]
    ].copy()
    stability_table = stability_summary[
        stability_summary["language"].eq("all_languages_descriptive")
    ][
        [
            "comparison",
            "spearman_median",
            "spearman_q25",
            "spearman_q75",
            "sign_flip_share_mean",
            "signed_top_k_overlap_share_median",
        ]
    ].copy()
    endpoint_table = endpoint_summary[
        endpoint_summary["language"].eq("all_languages_descriptive")
    ][
        [
            "baseline_variant",
            "baseline_logit_median",
            "baseline_probability_median",
            "baseline_probability_ge_0_99_share",
            "baseline_logit_gt_input_share",
            "length_logit_spearman",
        ]
    ].copy()
    completeness_table = completeness_summary[
        completeness_summary["baseline_variant"].isin(BASELINE_VARIANTS)
    ][
        [
            "language",
            "baseline_variant",
            "ig_steps",
            "median_abs_error",
            "p95_abs_error",
            "median_relative_error",
            "p95_relative_error",
            "passes_original_acceptance",
        ]
    ].copy()
    pad_control = pad_validation_summary[
        pad_validation_summary["language"].eq(
            "all_languages_descriptive"
        )
    ]

    lines = [
        "# IG baseline sensitivity: attended PAD vs MASK vs zero-word",
        "",
        "## Scope",
        "",
        (
            "This is a paired full-cohort comparison over the exact "
            "post-exclusion universe used by the original attended-PAD IG "
            "analysis. No sampling was used."
        ),
        "",
        "- Pairs: "
        + ", ".join(
            f"{language}={pair_counts[language]:,}"
            for language in DEFAULT_LANGS
        )
        + f"; total={sum(pair_counts.values()):,}.",
        "- Evaluable tokens: "
        + ", ".join(
            f"{language}={token_counts[language]:,}"
            for language in DEFAULT_LANGS
        )
        + f"; total={sum(token_counts.values()):,}.",
        f"- Ordered pair-manifest SHA-256: `{manifest_sha256}`.",
        (
            "- PAD scores are the frozen reported values. MASK and zero-word "
            "scores were recomputed with the same raw complex logit, "
            "closed alpha grid, trapezoidal rule, token universe, attention "
            "mask, and special-ID policy. The completeness table records the "
            "final integration-point count for every language and baseline."
        ),
        (
            "- PAD was also recomputed over the full cohort as an environment "
            "control, but the primary PAD column remains the frozen result."
        ),
        "",
        "## Observed-edit plausibility",
        "",
        markdown_table(
            ap_table,
            list(ap_table.columns),
            [
                "Language",
                "Baseline",
                "AP",
                "95% CI low",
                "95% CI high",
                "Edit prevalence",
            ],
        ),
        "",
        "## Paired AP differences",
        "",
        markdown_table(
            delta_table,
            list(delta_table.columns),
            [
                "Language",
                "Comparison",
                "AP difference",
                "Paired CI low",
                "Paired CI high",
            ],
        ),
        "",
        "A positive difference favors the left-hand baseline.",
        "",
        "## Token-attribution stability",
        "",
        markdown_table(
            stability_table,
            list(stability_table.columns),
            [
                "Comparison",
                "Median Spearman",
                "Q25",
                "Q75",
                "Mean sign-flip share",
                "Median signed top-k overlap",
            ],
        ),
        "",
        (
            "Signed top-k uses the highest signed scores with "
            "`k=min(5, ceil(10% of pair tokens))`. Near-zero scores are "
            "excluded only from the sign-flip denominator."
        ),
        "",
        "## Baseline endpoint behavior",
        "",
        markdown_table(
            endpoint_table,
            list(endpoint_table.columns),
            [
                "Baseline",
                "Median logit",
                "Median probability",
                "P≥0.99 share",
                "Baseline logit > input",
                "Length Spearman",
            ],
        ),
        "",
        "## Numerical completeness",
        "",
        markdown_table(
            completeness_table,
            list(completeness_table.columns),
            [
                "Language",
                "Baseline",
                "Steps",
                "Median abs.",
                "P95 abs.",
                "Median rel.",
                "P95 rel.",
                "Pass",
            ],
        ),
        "",
        "## Frozen-vs-recomputed PAD control",
        "",
    ]
    if not pad_control.empty:
        lines.extend(
            [
                markdown_table(
                    pad_control,
                    [
                        "pairs",
                        "tokens",
                        "spearman_median",
                        "spearman_p05",
                        "cosine_median",
                        "sign_flip_share_mean",
                        "max_abs_score_difference",
                        "average_precision_abs_difference",
                    ],
                    [
                        "Pairs",
                        "Tokens",
                        "Median Spearman",
                        "P05 Spearman",
                        "Median cosine",
                        "Mean sign flips",
                        "Max abs. difference",
                        "AP abs. difference",
                    ],
                ),
                "",
            ]
        )
    lines.extend(
        [
            (
                "All baseline comparisons use identical pair and token keys. "
                "Completeness includes all model subwords, including "
                "punctuation; plausibility AP uses the frozen evaluable-token "
                "universe."
            ),
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def validate_frozen_pad_ap(
    plausibility: pd.DataFrame,
    *,
    original_ig_dir: Path,
    tolerance: float = 1e-12,
) -> dict[str, float]:
    original_path = original_ig_dir / "auprc_summary_ig.csv"
    original = pd.read_csv(
        original_path,
        encoding="utf-8-sig",
        keep_default_na=False,
    )
    differences: dict[str, float] = {}
    for language in [*DEFAULT_LANGS, "macro_unweighted"]:
        current_row = plausibility[
            (plausibility["language"].eq(language))
            & (plausibility["baseline_variant"].eq("pad_attended"))
        ]
        original_language = (
            "macro_unweighted"
            if language == "macro_unweighted"
            else language
        )
        original_row = original[
            original["language"].eq(original_language)
        ]
        if len(current_row) != 1 or len(original_row) != 1:
            raise RuntimeError(
                f"Cannot validate frozen PAD AP for {language}."
            )
        difference = abs(
            float(current_row["average_precision"].iloc[0])
            - float(original_row["auprc_ap"].iloc[0])
        )
        differences[language] = difference
        if difference > tolerance:
            raise RuntimeError(
                f"Frozen PAD AP changed for {language}: difference "
                f"{difference} exceeds {tolerance}."
            )
    return differences


def validate_complete_output_shapes(
    *,
    manifest: pd.DataFrame,
    token_long: pd.DataFrame,
    pair_long: pd.DataFrame,
    recomputed_pad_tokens: pd.DataFrame,
    recomputed_pad_pairs: pd.DataFrame,
    token_wide: pd.DataFrame,
    stability_by_pair: pd.DataFrame,
    stability_summary: pd.DataFrame,
    plausibility: pd.DataFrame,
    ap_differences: pd.DataFrame,
    completeness_summary: pd.DataFrame,
    endpoint_summary: pd.DataFrame,
    pad_validation_by_pair: pd.DataFrame,
    pad_validation_summary: pd.DataFrame,
) -> dict[str, int]:
    """Reject any incomplete, duplicated, or noncanonical result collection."""

    pair_keys = set(
        zip(
            manifest["language"].astype(str),
            manifest["source_row_id"].astype(int),
        )
    )
    token_key_columns = ["language", "source_row_id", "wiki_token_idx"]
    frozen_token_rows = sum(EXPECTED_FULL_TOKEN_COUNTS.values())
    full_pair_rows = sum(EXPECTED_FULL_PAIR_COUNTS.values())
    if len(manifest) != full_pair_rows or len(pair_keys) != full_pair_rows:
        raise RuntimeError("Full-cohort manifest key/count validation failed.")

    expected_primary_pair_keys = {
        (language, source_row_id, baseline)
        for language, source_row_id in pair_keys
        for baseline in BASELINE_VARIANTS
    }
    observed_primary_pair_keys = set(
        zip(
            pair_long["language"].astype(str),
            pair_long["source_row_id"].astype(int),
            pair_long["baseline_variant"].astype(str),
        )
    )
    if (
        len(pair_long) != full_pair_rows * len(BASELINE_VARIANTS)
        or len(observed_primary_pair_keys) != len(pair_long)
        or observed_primary_pair_keys != expected_primary_pair_keys
    ):
        raise RuntimeError("Primary pair-by-baseline output is incomplete.")

    observed_control_pair_keys = set(
        zip(
            recomputed_pad_pairs["language"].astype(str),
            recomputed_pad_pairs["source_row_id"].astype(int),
        )
    )
    if (
        len(recomputed_pad_pairs) != full_pair_rows
        or observed_control_pair_keys != pair_keys
        or not recomputed_pad_pairs["baseline_variant"].eq(
            "pad_attended"
        ).all()
    ):
        raise RuntimeError("Recomputed PAD pair control is incomplete.")

    expected_token_long_rows = frozen_token_rows * len(BASELINE_VARIANTS)
    if len(token_long) != expected_token_long_rows:
        raise RuntimeError(
            "Primary token-by-baseline output has an unexpected row count."
        )
    if len(recomputed_pad_tokens) != frozen_token_rows:
        raise RuntimeError(
            "Recomputed PAD token control has an unexpected row count."
        )
    if (
        len(token_wide) != frozen_token_rows
        or token_wide.duplicated(token_key_columns).any()
    ):
        raise RuntimeError("Wide token output is incomplete or duplicated.")

    expected_stability_keys = {
        (
            language,
            source_row_id,
            f"{left}_vs_{right}",
        )
        for language, source_row_id in pair_keys
        for left, right in BASELINE_COMPARISONS
    }
    observed_stability_keys = set(
        zip(
            stability_by_pair["language"].astype(str),
            stability_by_pair["source_row_id"].astype(int),
            stability_by_pair["comparison"].astype(str),
        )
    )
    if (
        len(stability_by_pair) != len(expected_stability_keys)
        or observed_stability_keys != expected_stability_keys
    ):
        raise RuntimeError("Per-pair stability output is incomplete.")

    expected_languages = set(EXPECTED_FULL_PAIR_COUNTS)
    expected_summary_languages = {
        *expected_languages,
        "all_languages_descriptive",
    }
    expected_ap_languages = {*expected_languages, "macro_unweighted"}
    expected_comparisons = {
        f"{left}_vs_{right}"
        for left, right in BASELINE_COMPARISONS
    }
    expected_ap_comparisons = {
        f"{left}_minus_{right}"
        for left, right in BASELINE_COMPARISONS
    }
    expected_stability_summary_keys = {
        (language, comparison)
        for language in expected_summary_languages
        for comparison in expected_comparisons
    }
    observed_stability_summary_keys = set(
        zip(
            stability_summary["language"].astype(str),
            stability_summary["comparison"].astype(str),
        )
    )
    if (
        len(stability_summary) != len(expected_stability_summary_keys)
        or observed_stability_summary_keys
        != expected_stability_summary_keys
    ):
        raise RuntimeError("Stability summary is incomplete.")
    expected_plausibility_keys = {
        (language, baseline)
        for language in expected_ap_languages
        for baseline in BASELINE_VARIANTS
    }
    observed_plausibility_keys = set(
        zip(
            plausibility["language"].astype(str),
            plausibility["baseline_variant"].astype(str),
        )
    )
    if (
        len(plausibility) != len(expected_plausibility_keys)
        or observed_plausibility_keys != expected_plausibility_keys
    ):
        raise RuntimeError("Plausibility summary is incomplete.")
    expected_ap_difference_keys = {
        (language, comparison)
        for language in expected_ap_languages
        for comparison in expected_ap_comparisons
    }
    observed_ap_difference_keys = set(
        zip(
            ap_differences["language"].astype(str),
            ap_differences["comparison"].astype(str),
        )
    )
    if (
        len(ap_differences) != len(expected_ap_difference_keys)
        or observed_ap_difference_keys != expected_ap_difference_keys
    ):
        raise RuntimeError("Paired AP-difference summary is incomplete.")
    expected_completeness_keys = {
        (language, baseline)
        for language in expected_languages
        for baseline in BASELINE_VARIANTS
    }
    observed_completeness_keys = set(
        zip(
            completeness_summary["language"].astype(str),
            completeness_summary["baseline_variant"].astype(str),
        )
    )
    if (
        len(completeness_summary) != len(expected_completeness_keys)
        or observed_completeness_keys != expected_completeness_keys
    ):
        raise RuntimeError("Completeness summary is incomplete.")
    expected_endpoint_keys = {
        (language, baseline)
        for language in expected_summary_languages
        for baseline in BASELINE_VARIANTS
    }
    observed_endpoint_keys = set(
        zip(
            endpoint_summary["language"].astype(str),
            endpoint_summary["baseline_variant"].astype(str),
        )
    )
    if (
        len(endpoint_summary) != len(expected_endpoint_keys)
        or observed_endpoint_keys != expected_endpoint_keys
    ):
        raise RuntimeError("Endpoint summary is incomplete.")

    observed_validation_pair_keys = set(
        zip(
            pad_validation_by_pair["language"].astype(str),
            pad_validation_by_pair["source_row_id"].astype(int),
        )
    )
    if (
        len(pad_validation_by_pair) != full_pair_rows
        or observed_validation_pair_keys != pair_keys
        or len(pad_validation_summary) != len(
            expected_summary_languages
        )
        or set(pad_validation_summary["language"])
        != expected_summary_languages
    ):
        raise RuntimeError("PAD recomputation validation is incomplete.")

    return {
        "manifest": len(manifest),
        "token_long_internal": len(token_long),
        "pair_long": len(pair_long),
        "recomputed_pad_tokens_internal": len(recomputed_pad_tokens),
        "recomputed_pad_pairs_internal": len(recomputed_pad_pairs),
        "token_wide": len(token_wide),
        "stability_by_pair": len(stability_by_pair),
        "stability_summary": len(stability_summary),
        "plausibility": len(plausibility),
        "paired_ap_differences": len(ap_differences),
        "completeness": len(completeness_summary),
        "endpoint_summary": len(endpoint_summary),
        "pad_validation_by_pair": len(pad_validation_by_pair),
        "pad_validation_summary": len(pad_validation_summary),
    }


def main() -> None:
    global DEFAULT_LANGS, EXPECTED_FULL_PAIR_COUNTS, EXPECTED_FULL_TOKEN_COUNTS
    global EXPECTED_FULL_MANIFEST_SHA256, EXPECTED_FULL_CONTENT_SHA256
    global EXPECTED_FULL_TOKEN_KEYS_SHA256
    args = parse_args()
    args.project_root = args.project_root.resolve()
    custom_cohort = args.cohort_scope == "custom"
    if custom_cohort:
        # Observed values replace the frozen primary-cohort constants below.
        DEFAULT_LANGS = list(args.langs)
        EXPECTED_FULL_PAIR_COUNTS = {}
        EXPECTED_FULL_TOKEN_COUNTS = {}
    if not custom_cohort and args.langs != DEFAULT_LANGS:
        raise ValueError(
            "This canonical comparison requires languages in exact order: "
            f"{DEFAULT_LANGS}."
        )
    if args.ig_steps < 2 or args.rerun_steps < 2:
        raise ValueError("Both IG step counts must be at least two.")
    if (
        args.force_rerun_variants
        and args.rerun_steps <= args.ig_steps
    ):
        raise ValueError(
            "Forced dense reruns require --rerun-steps to exceed "
            "--ig-steps."
        )
    if args.ig_alpha_batch_size < 1:
        raise ValueError("IG alpha batch size must be positive.")
    if args.bootstrap_samples < 1:
        raise ValueError("Bootstrap replicate count must be positive.")
    if args.max_length < 2:
        raise ValueError("Tokenizer maximum length must be at least two.")
    run_root = (
        args.project_root
        / "reports"
        / "uncertainty_filtering"
        / args.run_id
    )
    original_ig_dir = (
        args.original_ig_dir.resolve()
        if args.original_ig_dir is not None
        else run_root / "observed_edit_plausibility" / "methods" / "ig"
    )
    baseline_audit_dir = (
        args.baseline_audit_dir.resolve()
        if args.baseline_audit_dir is not None
        else (
            run_root
            / "observed_edit_plausibility"
            / "diagnostics"
            / "ig_baseline_audit_5lang"
        )
    )
    output_dir = (
        args.output_dir.resolve()
        if args.output_dir is not None
        else run_root / DEFAULT_OUTPUT_RELATIVE
    )
    if output_dir.exists():
        raise FileExistsError(
            "Refusing to mix or overwrite baseline-sensitivity outputs: "
            f"{output_dir}"
        )

    manifest = load_full_frozen_manifest(
        original_ig_dir=original_ig_dir,
        languages=args.langs,
    )
    manifest_sha256 = ordered_manifest_sha256(manifest)
    content_sha256 = ordered_content_sha256(manifest)
    if custom_cohort:
        EXPECTED_FULL_MANIFEST_SHA256 = manifest_sha256
        EXPECTED_FULL_CONTENT_SHA256 = content_sha256
        EXPECTED_FULL_PAIR_COUNTS = {
            language: int((manifest["language"] == language).sum())
            for language in args.langs
        }
    if manifest_sha256 != EXPECTED_FULL_MANIFEST_SHA256:
        raise RuntimeError(
            "Frozen full-cohort pair manifest changed: "
            f"expected {EXPECTED_FULL_MANIFEST_SHA256}, "
            f"observed {manifest_sha256}."
        )
    if content_sha256 != EXPECTED_FULL_CONTENT_SHA256:
        raise RuntimeError(
            "Frozen full-cohort text content changed: "
            f"expected {EXPECTED_FULL_CONTENT_SHA256}, "
            f"observed {content_sha256}."
        )
    frozen_tokens = load_frozen_pad_tokens(
        original_ig_dir=original_ig_dir,
        manifest=manifest,
        languages=args.langs,
    )
    frozen_token_keys_sha256 = ordered_token_keys_sha256(frozen_tokens)
    if custom_cohort:
        EXPECTED_FULL_TOKEN_KEYS_SHA256 = frozen_token_keys_sha256
        EXPECTED_FULL_TOKEN_COUNTS = {
            language: int((frozen_tokens["language"] == language).sum())
            for language in args.langs
        }
    if frozen_token_keys_sha256 != EXPECTED_FULL_TOKEN_KEYS_SHA256:
        raise RuntimeError(
            "Frozen full-cohort token universe changed: "
            f"expected {EXPECTED_FULL_TOKEN_KEYS_SHA256}, "
            f"observed {frozen_token_keys_sha256}."
        )
    audit_subset = load_baseline_audit_subset(
        baseline_audit_dir=baseline_audit_dir,
        manifest=manifest,
    )
    baseline_audit_output_path = (
        baseline_audit_dir / "ig_baseline_outputs.csv"
    )
    baseline_audit_config_path = (
        baseline_audit_dir / "run_config_ig_baseline_audit.json"
    )
    baseline_audit_config = json.loads(
        baseline_audit_config_path.read_text(encoding="utf-8")
    )
    if not custom_cohort and (
        not bool(baseline_audit_config.get("canonical_frozen_run"))
        or baseline_audit_config.get("languages") != DEFAULT_LANGS
        or baseline_audit_config.get("cohort_manifest_sha256")
        != EXPECTED_FULL_MANIFEST_SHA256
        or baseline_audit_config.get("cohort_content_sha256")
        != EXPECTED_FULL_CONTENT_SHA256
    ):
        raise RuntimeError(
            "Baseline endpoint audit is not the canonical full-cohort run."
        )

    device = get_device(args.device)
    model, tokenizer = load_classifier(
        args.model_id,
        device=device,
        local_files_only=not args.allow_model_download,
    )
    print(
        "Full-cohort IG baseline sensitivity | "
        f"model={args.model_id} device={device} "
        f"pairs={len(manifest):,} tokens={len(frozen_tokens):,}",
        flush=True,
    )

    primary_token_frames: list[pd.DataFrame] = []
    primary_pair_frames: list[pd.DataFrame] = []
    recomputed_pad_token_frames: list[pd.DataFrame] = []
    recomputed_pad_pair_frames: list[pd.DataFrame] = []
    final_steps: dict[str, dict[str, int]] = {}
    forward_diagnostics: list[dict[str, object]] = []
    completeness_attempts: list[dict[str, object]] = []

    for language in args.langs:
        language_manifest = manifest[
            manifest["language"].eq(language)
        ].copy()
        pad_tokens, pad_pairs = frozen_pad_language_frames(
            language=language,
            manifest_language=language_manifest,
            frozen_tokens=frozen_tokens,
            audit_subset=audit_subset,
            forward_tolerance=args.forward_match_tolerance,
        )
        primary_token_frames.append(pad_tokens)
        primary_pair_frames.append(pad_pairs)
        final_steps[language] = {
            "pad_attended_frozen": int(pad_pairs["ig_steps"].max())
        }

        pad_control_tokens, pad_control_pairs, diagnostics = (
            recompute_variant_language(
                language=language,
                baseline_variant="pad_attended",
                manifest_language=language_manifest,
                frozen_tokens=frozen_tokens,
                audit_subset=audit_subset,
                model=model,
                tokenizer=tokenizer,
                device=device,
                target_label_id=args.target_label_id,
                max_length=args.max_length,
                steps=args.ig_steps,
                alpha_batch_size=args.ig_alpha_batch_size,
                forward_tolerance=args.forward_match_tolerance,
                progress_every=args.progress_every,
            )
        )
        recomputed_pad_token_frames.append(pad_control_tokens)
        recomputed_pad_pair_frames.append(pad_control_pairs)
        final_steps[language][
            "pad_attended_recomputed_control"
        ] = args.ig_steps
        forward_diagnostics.append(
            {
                "language": language,
                "baseline_variant": (
                    "pad_attended_recomputed_control"
                ),
                **diagnostics,
            }
        )

        for baseline_variant in CANDIDATE_VARIANTS:
            candidate_tokens, candidate_pairs, diagnostics = (
                recompute_variant_language(
                    language=language,
                    baseline_variant=baseline_variant,
                    manifest_language=language_manifest,
                    frozen_tokens=frozen_tokens,
                    audit_subset=audit_subset,
                    model=model,
                    tokenizer=tokenizer,
                    device=device,
                    target_label_id=args.target_label_id,
                    max_length=args.max_length,
                    steps=args.ig_steps,
                    alpha_batch_size=args.ig_alpha_batch_size,
                    forward_tolerance=args.forward_match_tolerance,
                    progress_every=args.progress_every,
                )
            )
            completeness = completeness_summary_row(
                candidate_pairs,
                language=language,
                baseline_variant=baseline_variant,
                computation_source="recomputed",
            )
            completeness_attempts.append(
                {
                    "attempt": "initial",
                    **completeness,
                }
            )
            force_dense_rerun = (
                baseline_variant in args.force_rerun_variants
            )
            if should_dense_rerun(
                passes_completeness=bool(
                    completeness["passes_original_acceptance"]
                ),
                automatic_rerun_enabled=(
                    not args.no_auto_rerun_completeness
                ),
                force_dense_rerun=force_dense_rerun,
                initial_steps=args.ig_steps,
                rerun_steps=args.rerun_steps,
            ):
                print(
                    f"[{language}:{baseline_variant}] "
                    + (
                        "dense rerun requested"
                        if force_dense_rerun
                        else (
                            f"completeness failed at {args.ig_steps}"
                        )
                    )
                    + f"; rerunning at {args.rerun_steps}.",
                    flush=True,
                )
                candidate_tokens, candidate_pairs, diagnostics = (
                    recompute_variant_language(
                        language=language,
                        baseline_variant=baseline_variant,
                        manifest_language=language_manifest,
                        frozen_tokens=frozen_tokens,
                        audit_subset=audit_subset,
                        model=model,
                        tokenizer=tokenizer,
                        device=device,
                        target_label_id=args.target_label_id,
                        max_length=args.max_length,
                        steps=args.rerun_steps,
                        alpha_batch_size=args.ig_alpha_batch_size,
                        forward_tolerance=args.forward_match_tolerance,
                        progress_every=args.progress_every,
                    )
                )
                completeness = completeness_summary_row(
                    candidate_pairs,
                    language=language,
                    baseline_variant=baseline_variant,
                    computation_source="recomputed",
                )
                completeness_attempts.append(
                    {
                        "attempt": (
                            "dense_rerun_forced"
                            if force_dense_rerun
                            else "dense_rerun"
                        ),
                        **completeness,
                    }
                )
            if not bool(completeness["passes_original_acceptance"]):
                print(
                    f"[{language}:{baseline_variant}] warning: final "
                    "aggregate completeness is outside the original "
                    "acceptance thresholds; retaining every frozen pair "
                    "and recording the diagnostics.",
                    flush=True,
                )
            primary_token_frames.append(candidate_tokens)
            primary_pair_frames.append(candidate_pairs)
            final_steps[language][baseline_variant] = int(
                candidate_pairs["ig_steps"].max()
            )
            forward_diagnostics.append(
                {
                    "language": language,
                    "baseline_variant": baseline_variant,
                    **diagnostics,
                }
            )

    token_long = pd.concat(primary_token_frames, ignore_index=True)
    pair_long = pd.concat(primary_pair_frames, ignore_index=True)
    recomputed_pad_tokens = pd.concat(
        recomputed_pad_token_frames,
        ignore_index=True,
    )
    recomputed_pad_pairs = pd.concat(
        recomputed_pad_pair_frames,
        ignore_index=True,
    )
    token_keys_sha256 = validate_token_universes(token_long)
    if token_keys_sha256 != EXPECTED_FULL_TOKEN_KEYS_SHA256:
        raise RuntimeError(
            "Computed baseline token universe changed from frozen PAD."
        )
    token_long = add_standardized_ranks(token_long)
    token_wide = token_scores_wide(token_long)

    pad_validation_by_pair, pad_validation_summary = (
        pad_recomputation_validation(
            frozen_pad_tokens=token_long[
                token_long["baseline_variant"].eq("pad_attended")
            ],
            recomputed_pad_tokens=recomputed_pad_tokens,
            near_zero_threshold=args.near_zero_threshold,
        )
    )
    pooled_pad_validation = pad_validation_summary[
        pad_validation_summary["language"].eq(
            "all_languages_descriptive"
        )
    ].iloc[0]
    language_pad_validation = pad_validation_summary[
        pad_validation_summary["language"].isin(DEFAULT_LANGS)
    ]
    minimum_pad_spearman_p05 = float(
        pd.to_numeric(
            language_pad_validation["spearman_p05"],
            errors="raise",
        ).min()
    )
    minimum_pad_cosine_median = float(
        pd.to_numeric(
            language_pad_validation["cosine_median"],
            errors="raise",
        ).min()
    )
    maximum_pad_ap_difference = float(
        pd.to_numeric(
            pad_validation_summary[
                "average_precision_abs_difference"
            ],
            errors="raise",
        ).max()
    )
    if (
        minimum_pad_spearman_p05 < PAD_CONTROL_MIN_SPEARMAN_P05
        or minimum_pad_cosine_median < PAD_CONTROL_MIN_COSINE_MEDIAN
        or float(
            pooled_pad_validation["max_abs_score_difference"]
        )
        > PAD_CONTROL_MAX_SCORE_ABS_ERROR
        or maximum_pad_ap_difference > PAD_CONTROL_MAX_AP_ABS_ERROR
    ):
        message = (
            "Recomputed PAD control is not sufficiently concordant with "
            "the frozen PAD attribution scores."
        )
        if not custom_cohort:
            raise RuntimeError(message)
        # Custom cohorts (e.g. robustness checkpoints frozen under another
        # library version) keep the frozen PAD scores; the control tables
        # written below document the discrepancy.
        print(
            f"WARNING: {message} spearman_p05_min={minimum_pad_spearman_p05:.4f} "
            f"cosine_median_min={minimum_pad_cosine_median:.4f} "
            f"max_ap_abs_diff={maximum_pad_ap_difference:.4f}",
            flush=True,
        )

    stability_by_pair = attribution_stability_by_pair(
        token_wide,
        comparisons=BASELINE_COMPARISONS,
        near_zero_threshold=args.near_zero_threshold,
    )
    stability_summary = summarize_stability(stability_by_pair)
    plausibility, ap_differences = build_plausibility_summaries(
        token_wide,
        languages=args.langs,
        bootstrap_samples=args.bootstrap_samples,
        bootstrap_seed=args.bootstrap_seed,
    )
    try:
        frozen_pad_ap_differences = validate_frozen_pad_ap(
            plausibility,
            original_ig_dir=original_ig_dir,
        )
    except RuntimeError as exc:
        if not custom_cohort:
            raise
        # Robustness IG summaries keep only the last per-language run.
        print(f"WARNING: frozen PAD AP not validated: {exc}", flush=True)
        frozen_pad_ap_differences = {}
    completeness_summary = build_completeness_summary(pair_long)
    endpoint_summary = build_endpoint_summary(pair_long)
    output_row_counts = validate_complete_output_shapes(
        manifest=manifest,
        token_long=token_long,
        pair_long=pair_long,
        recomputed_pad_tokens=recomputed_pad_tokens,
        recomputed_pad_pairs=recomputed_pad_pairs,
        token_wide=token_wide,
        stability_by_pair=stability_by_pair,
        stability_summary=stability_summary,
        plausibility=plausibility,
        ap_differences=ap_differences,
        completeness_summary=completeness_summary,
        endpoint_summary=endpoint_summary,
        pad_validation_by_pair=pad_validation_by_pair,
        pad_validation_summary=pad_validation_summary,
    )

    output_paths = {
        "full_cohort_manifest": output_dir / "full_cohort_manifest.csv",
        "token_attributions_wide": (
            output_dir / "token_attributions_ig_baselines_wide.csv"
        ),
        "pair_metrics_by_baseline": (
            output_dir / "pair_metrics_ig_baselines_long.csv"
        ),
        "attribution_stability_by_pair": (
            output_dir / "attribution_stability_by_pair.csv"
        ),
        "attribution_stability_summary": (
            output_dir / "attribution_stability_summary.csv"
        ),
        "plausibility_summary": (
            output_dir / "plausibility_by_baseline.csv"
        ),
        "paired_ap_differences": (
            output_dir / "paired_ap_differences.csv"
        ),
        "completeness_summary": (
            output_dir / "completeness_by_baseline.csv"
        ),
        "endpoint_summary": (
            output_dir / "baseline_endpoint_summary.csv"
        ),
        "pad_recompute_validation_by_pair": (
            output_dir / "pad_recompute_validation_by_pair.csv"
        ),
        "pad_recompute_validation_summary": (
            output_dir / "pad_recompute_validation_summary.csv"
        ),
        "report": output_dir / "ig_baseline_sensitivity_report.md",
        "run_config": output_dir / "run_config.json",
    }

    original_config_path = original_ig_dir / "run_config_ig.json"
    original_config = json.loads(
        original_config_path.read_text(encoding="utf-8")
    )
    current_environment = package_versions()
    pair_counts = {
        language: int(manifest["language"].eq(language).sum())
        for language in args.langs
    }
    token_counts = {
        language: int(frozen_tokens["language"].eq(language).sum())
        for language in args.langs
    }
    config = {
        "run_id": args.run_id,
        "project_root": str(args.project_root),
        "output_dir": str(output_dir),
        "scope": "complete frozen post-exclusion IG cohort; no sampling",
        "languages": args.langs,
        "pair_counts": pair_counts,
        "total_pairs": int(len(manifest)),
        "token_counts": token_counts,
        "total_evaluable_tokens": int(len(frozen_tokens)),
        "model_id": args.model_id,
        "resolved_device": str(device),
        "max_length": int(args.max_length),
        "target_label_id": int(args.target_label_id),
        "target_label_name": target_label_name(
            model,
            args.target_label_id,
        ),
        "model_id2label": model_id2label(model),
        "tokenizer_class": type(tokenizer).__name__,
        "tokenizer_is_fast": bool(tokenizer.is_fast),
        "embedding_width": int(
            model.get_input_embeddings().weight.shape[1]
        ),
        "cohort": {
            "source": (
                "exact pair_metrics_ig_<lang>.csv post-exclusion universe "
                "used by the original attended-PAD analysis"
            ),
            "manifest_sha256": manifest_sha256,
            "expected_manifest_sha256": EXPECTED_FULL_MANIFEST_SHA256,
            "content_sha256": content_sha256,
            "expected_content_sha256": EXPECTED_FULL_CONTENT_SHA256,
            "token_keys_sha256": token_keys_sha256,
            "expected_token_keys_sha256": (
                EXPECTED_FULL_TOKEN_KEYS_SHA256
            ),
        },
        "baseline_endpoint_audit": {
            "config_path": str(baseline_audit_config_path.resolve()),
            "config_sha256": sha256_file(baseline_audit_config_path),
            "output_path": str(baseline_audit_output_path.resolve()),
            "output_sha256": sha256_file(baseline_audit_output_path),
            "canonical_frozen_run": bool(
                baseline_audit_config["canonical_frozen_run"]
            ),
            "cohort_manifest_sha256": baseline_audit_config[
                "cohort_manifest_sha256"
            ],
            "cohort_content_sha256": baseline_audit_config[
                "cohort_content_sha256"
            ],
        },
        "baselines": {
            "pad_attended": {
                "primary_source": "reused frozen original IG scores",
                "recomputed_control": (
                    "full-cohort current-environment validation only"
                ),
            },
            "mask_attended": (
                "MASK word embedding at every attended non-special-ID "
                "position; original mask and specials preserved"
            ),
            "zero_word_attended": (
                "zero word-embedding component at every attended "
                "non-special-ID position; position/type embeddings, "
                "original mask, and specials preserved"
            ),
        },
        "integration": {
            "target": "raw complex-class logit",
            "path": "straight line in word-embedding input space",
            "alpha_points_requested": int(args.ig_steps),
            "trapezoid_intervals_requested": int(args.ig_steps - 1),
            "rerun_points": int(args.rerun_steps),
            "alpha_batch_size": int(args.ig_alpha_batch_size),
            "automatic_rerun_enabled": (
                not args.no_auto_rerun_completeness
            ),
            "forced_rerun_variants": list(
                args.force_rerun_variants
            ),
            "final_steps": final_steps,
            "candidate_completeness_attempts": completeness_attempts,
            "completeness_acceptance": {
                "median_relative_error_max": (
                    COMPLETENESS_MEDIAN_REL_MAX
                ),
                "p95_relative_error_max": (
                    COMPLETENESS_P95_REL_MAX
                ),
            },
        },
        "validation": {
            "forward_match_tolerance": float(
                args.forward_match_tolerance
            ),
            "forward_diagnostics": forward_diagnostics,
            "frozen_pad_ap_abs_differences": (
                frozen_pad_ap_differences
            ),
            "pad_recompute_control_summary": (
                pad_validation_summary.to_dict("records")
            ),
            "pad_recompute_control_thresholds": {
                "minimum_pair_spearman_p05": (
                    PAD_CONTROL_MIN_SPEARMAN_P05
                ),
                "minimum_pair_cosine_median": (
                    PAD_CONTROL_MIN_COSINE_MEDIAN
                ),
                "maximum_token_score_abs_error": (
                    PAD_CONTROL_MAX_SCORE_ABS_ERROR
                ),
                "maximum_average_precision_abs_error": (
                    PAD_CONTROL_MAX_AP_ABS_ERROR
                ),
            },
            "no_truncation_or_candidate_specific_exclusion_allowed": True,
            "validated_output_row_counts": output_row_counts,
        },
        "stability": {
            "near_zero_threshold": float(args.near_zero_threshold),
            "signed_top_k": "min(5, ceil(0.10 * n_pair_tokens))",
            "metrics": [
                "within-pair Spearman",
                "Kendall tau-b",
                "cosine similarity",
                "L1-normalized distance",
                "sign-flip share",
                "signed top-k Jaccard and overlap",
            ],
        },
        "bootstrap": {
            "samples": int(args.bootstrap_samples),
            "base_seed": int(args.bootstrap_seed),
            "unit": "sentence pair",
            "paired_design": (
                "same resampled pair multiplicities for every baseline"
            ),
        },
        "original_ig_run_config": str(original_config_path.resolve()),
        "original_environment": original_config.get("environment", {}),
        "current_environment": current_environment,
        "environment_matches_original": {
            key: str(current_environment.get(key, ""))
            == str(
                original_config.get("environment", {}).get(key, "")
            )
            for key in sorted(
                set(current_environment)
                | set(original_config.get("environment", {}))
            )
        },
        "script_sha256": hashlib.sha256(
            Path(__file__).read_bytes()
        ).hexdigest(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID", ""),
        "outputs": {
            key: str(value.resolve())
            for key, value in output_paths.items()
        },
    }
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging_dir = Path(
        tempfile.mkdtemp(
            prefix=f".{output_dir.name}.staging-",
            dir=output_dir.parent,
        )
    )
    staging_paths = {
        key: staging_dir / path.name
        for key, path in output_paths.items()
    }
    try:
        manifest.to_csv(
            staging_paths["full_cohort_manifest"],
            index=False,
        )
        token_wide.to_csv(
            staging_paths["token_attributions_wide"],
            index=False,
        )
        pair_long.to_csv(
            staging_paths["pair_metrics_by_baseline"],
            index=False,
        )
        stability_by_pair.to_csv(
            staging_paths["attribution_stability_by_pair"],
            index=False,
        )
        stability_summary.to_csv(
            staging_paths["attribution_stability_summary"],
            index=False,
        )
        plausibility.to_csv(
            staging_paths["plausibility_summary"],
            index=False,
        )
        ap_differences.to_csv(
            staging_paths["paired_ap_differences"],
            index=False,
        )
        completeness_summary.to_csv(
            staging_paths["completeness_summary"],
            index=False,
        )
        endpoint_summary.to_csv(
            staging_paths["endpoint_summary"],
            index=False,
        )
        pad_validation_by_pair.to_csv(
            staging_paths["pad_recompute_validation_by_pair"],
            index=False,
        )
        pad_validation_summary.to_csv(
            staging_paths["pad_recompute_validation_summary"],
            index=False,
        )
        write_json(staging_paths["run_config"], config)
        write_markdown_report(
            staging_paths["report"],
            plausibility=plausibility,
            ap_differences=ap_differences,
            stability_summary=stability_summary,
            completeness_summary=completeness_summary,
            endpoint_summary=endpoint_summary,
            pad_validation_summary=pad_validation_summary,
            pair_counts=pair_counts,
            token_counts=token_counts,
            manifest_sha256=manifest_sha256,
        )
        if output_dir.exists():
            raise FileExistsError(
                "Output directory appeared during the run; refusing to "
                f"overwrite it: {output_dir}"
            )
        os.replace(staging_dir, output_dir)
    except BaseException:
        shutil.rmtree(staging_dir, ignore_errors=True)
        raise
    print(f"Saved full-cohort baseline sensitivity to: {output_dir}", flush=True)


if __name__ == "__main__":
    main()
