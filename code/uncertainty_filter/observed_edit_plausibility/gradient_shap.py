#!/usr/bin/env python3
"""Observed-edit plausibility via manual GradientSHAP and edit-label AUPRC."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib
import json
import math
import os
import platform
import sys
import time
from pathlib import Path
from typing import Iterable

os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import precision_recall_curve

from .common import (
    DEFAULT_MODEL_ID,
    DEFAULT_RUN_ID,
    POSITIVE_EDIT_LABELS,
    SPACY_MODELS,
    average_precision,
    baseline_ids_from_input,
    bootstrap_pair_average_precision,
    check_critical_inputs,
    classifier_probability_and_logits,
    compute_completeness_errors,
    format_float,
    get_device,
    is_evaluable_token,
    load_classifier,
    load_edit_events,
    load_language_pairs,
    load_spacy_model,
    model_id2label,
    overlap_len,
    source_text,
    target_label_name,
    validate_event_token_alignment,
    validate_target_label_against_pipeline,
    validate_target_label_same_model,
)


DEFAULT_LANGS = ["en", "es", "fr", "it"]
DEFAULT_OUTPUT_RELATIVE = (
    Path("observed_edit_plausibility") / "methods" / "gradient_shap"
)
BASELINE_MODES = ("pad", "mask", "simple_distribution")
BASELINE_OUTPUT_DIRS = {
    "pad": "gradient_shap",
    "mask": "gradient_shap_mask",
    "simple_distribution": "gradient_shap_simple_distribution",
}
BASELINE_OUTPUT_SUFFIXES = {
    "pad": "gshap",
    "mask": "gshap_mask",
    "simple_distribution": "gshap_simple",
}
TARGET_LABEL_ID = 1
EPSILON = 1e-12


def parse_args() -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parents[3]
    parser = argparse.ArgumentParser(
        description=(
            "Run observed-edit plausibility with manual GradientSHAP over the fixed "
            "complexity classifier and edit-label AUPRC/AP over 1-to-1 pairs."
        )
    )
    parser.add_argument("--project-root", type=Path, default=repo_root)
    parser.add_argument("--run-id", default=DEFAULT_RUN_ID)
    parser.add_argument("--langs", nargs="+", default=DEFAULT_LANGS)
    parser.add_argument("--input-dir", type=Path, default=None)
    parser.add_argument("--morpholexical-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--allow-model-download", action="store_true")
    parser.add_argument(
        "--validation-mode",
        choices=["stored_prob", "same_model"],
        default="stored_prob",
        help=(
            "stored_prob validates against probabilities saved by the filtering model. "
            "same_model records diagnostics from the loaded checkpoint without comparing "
            "to stored probabilities."
        ),
    )
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--gshap-samples", type=int, default=50)
    parser.add_argument("--noise-stdev-scale", type=float, default=0.01)
    parser.add_argument("--gshap-seed", type=int, default=42)
    parser.add_argument(
        "--baseline-mode",
        choices=BASELINE_MODES,
        default="pad",
        help=(
            "Embedding reference: fixed PAD, fixed MASK, or a deterministic "
            "length-matched distribution of independent confident-simple sentences."
        ),
    )
    parser.add_argument(
        "--simple-baseline-pool-size",
        type=int,
        default=20,
        help=(
            "Number of independent length-matched Vikidia-simple references made "
            "available for random sampling per explained sentence."
        ),
    )
    parser.add_argument("--target-label-id", type=int, default=TARGET_LABEL_ID)
    parser.add_argument("--bootstrap-samples", type=int, default=1000)
    parser.add_argument("--bootstrap-seed", type=int, default=42)
    parser.add_argument("--max-rows-per-lang", type=int, default=0)
    parser.add_argument("--spacy-batch-size", type=int, default=64)
    parser.add_argument("--progress-every", type=int, default=100)
    parser.add_argument(
        "--stability-pilot-rows",
        type=int,
        default=0,
        help="If >0, rerun the first N pairs with two seeds and report ranking stability.",
    )
    parser.add_argument("--stability-second-seed", type=int, default=43)
    return parser.parse_args()


def write_csv(path: Path, rows: list[dict[str, object]] | pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(rows, pd.DataFrame):
        rows.to_csv(path, index=False)
        return
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def stable_pair_seed(base_seed: int, lang: str, source_row_id: int) -> int:
    payload = f"{base_seed}:{lang}:{source_row_id}".encode("utf-8")
    digest = hashlib.blake2b(payload, digest_size=8).digest()
    return int.from_bytes(digest, byteorder="little", signed=False) % (2**63 - 1)


def stable_candidate_tiebreak(
    base_seed: int,
    lang: str,
    source_row_id: int,
    candidate_source_row_id: int,
) -> int:
    payload = (
        f"{base_seed}:{lang}:{source_row_id}:{candidate_source_row_id}"
    ).encode("utf-8")
    digest = hashlib.blake2b(payload, digest_size=8).digest()
    return int.from_bytes(digest, byteorder="little", signed=False)


def output_suffix(baseline_mode: str) -> str:
    return BASELINE_OUTPUT_SUFFIXES[baseline_mode]


def default_output_relative(baseline_mode: str) -> Path:
    return (
        Path("observed_edit_plausibility")
        / "methods"
        / BASELINE_OUTPUT_DIRS[baseline_mode]
    )


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _content_token_ids(tokenizer, text: str, max_length: int) -> list[int]:
    encoded = tokenizer(
        source_text(text),
        add_special_tokens=False,
        truncation=True,
        max_length=max(max_length - 2, 1),
    )
    return [int(value) for value in encoded["input_ids"]]


def load_simple_baseline_pool(
    *,
    input_dir: Path,
    lang: str,
    tokenizer,
    max_length: int,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Load independent strict-confidence Vikidia-simple reference candidates."""

    source_path = input_dir / f"confident_wiki_complex_viki_simple_{lang}.csv"
    frame = pd.read_csv(source_path, encoding="utf-8-sig", keep_default_na=False)
    required = {"source_row_id", "viki_text", "viki_predicted_label_id"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(
            f"Simple-baseline pool for {lang} is missing columns: {sorted(missing)}"
        )
    predicted_simple = pd.to_numeric(
        frame["viki_predicted_label_id"],
        errors="raise",
    ).astype(int)
    if (predicted_simple != 0).any():
        examples = frame.loc[predicted_simple != 0, "source_row_id"].head(5).tolist()
        raise ValueError(
            f"Simple-baseline pool for {lang} contains non-simple predictions: "
            f"{examples}"
        )
    pool = frame[["source_row_id", "viki_text"]].copy()
    pool["source_row_id"] = pd.to_numeric(
        pool["source_row_id"],
        errors="raise",
    ).astype(int)
    if pool["source_row_id"].duplicated().any():
        raise ValueError(f"Simple-baseline pool for {lang} has duplicate source_row_id.")
    pool = pool.rename(columns={"viki_text": "baseline_text"})
    pool["content_token_count"] = [
        len(_content_token_ids(tokenizer, text, max_length))
        for text in pool["baseline_text"].tolist()
    ]
    pool = pool[pool["content_token_count"] > 0].reset_index(drop=True)
    metadata = {
        "language": lang,
        "source_file": str(source_path.resolve()),
        "source_sha256": file_sha256(source_path),
        "eligible_confident_simple_sentences": int(len(pool)),
        "minimum_content_tokens": int(pool["content_token_count"].min()),
        "maximum_content_tokens": int(pool["content_token_count"].max()),
        "mean_content_tokens": float(pool["content_token_count"].mean()),
        "selection": (
            "exclude current source_row_id; rank by absolute content-token length "
            "difference; break ties by BLAKE2b(seed, language, input row, candidate row)"
        ),
    }
    return pool, metadata


def select_simple_baseline_records(
    *,
    pool: pd.DataFrame,
    lang: str,
    source_row_id: int,
    input_content_tokens: int,
    pool_size: int,
    seed: int,
) -> list[dict[str, object]]:
    if pool_size < 1:
        raise ValueError("--simple-baseline-pool-size must be at least 1.")
    candidates = pool[pool["source_row_id"] != source_row_id].copy()
    if candidates.empty:
        raise ValueError(
            f"No independent simple baseline remains for {lang}:{source_row_id}."
        )
    candidates["length_gap"] = (
        candidates["content_token_count"].astype(int) - int(input_content_tokens)
    ).abs()
    candidates["tie_break"] = [
        stable_candidate_tiebreak(
            seed,
            lang,
            source_row_id,
            int(candidate_id),
        )
        for candidate_id in candidates["source_row_id"].tolist()
    ]
    selected = candidates.sort_values(
        ["length_gap", "tie_break", "source_row_id"],
        kind="stable",
    ).head(min(pool_size, len(candidates)))
    return selected[
        [
            "source_row_id",
            "baseline_text",
            "content_token_count",
            "length_gap",
        ]
    ].to_dict("records")


def _torch_generator(device: torch.device, seed: int) -> torch.Generator:
    generator = torch.Generator(device=device)
    generator.manual_seed(int(seed))
    return generator


def _active_token_mask(
    *,
    attention_mask: torch.Tensor,
    special_mask: Iterable[int | bool],
    hidden_size: int,
) -> torch.Tensor:
    special = torch.tensor(
        [bool(value) for value in special_mask],
        dtype=torch.bool,
        device=attention_mask.device,
    ).view(1, -1, 1)
    active_positions = attention_mask.to(dtype=torch.bool).view(1, -1, 1) & ~special
    return active_positions.expand(1, -1, hidden_size)


def baseline_ids_for_mode(
    *,
    tokenizer,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    baseline_mode: str,
    simple_baseline_records: list[dict[str, object]] | None = None,
    max_length: int = 512,
) -> tuple[torch.Tensor, list[int], dict[str, object]]:
    """Construct one or more embedding-reference sequences."""

    pad_baseline_ids, special_mask = baseline_ids_from_input(
        tokenizer,
        input_ids,
        attention_mask,
    )
    active_positions = [
        idx
        for idx, is_special in enumerate(special_mask)
        if not is_special and int(attention_mask[0, idx]) == 1
    ]
    if baseline_mode == "pad":
        return pad_baseline_ids, special_mask, {
            "baseline_count": 1,
            "baseline_source_row_ids": "",
            "baseline_content_tokens_mean": 0.0,
            "baseline_length_gap_mean": float(len(active_positions)),
        }
    if baseline_mode == "mask":
        mask_id = tokenizer.mask_token_id
        if mask_id is None:
            raise ValueError(
                "MASK baseline requested, but the tokenizer has no mask_token_id."
            )
        mask_baseline_ids = input_ids.clone()
        for idx in active_positions:
            mask_baseline_ids[0, idx] = int(mask_id)
        return mask_baseline_ids, special_mask, {
            "baseline_count": 1,
            "baseline_source_row_ids": "",
            "baseline_content_tokens_mean": float(len(active_positions)),
            "baseline_length_gap_mean": 0.0,
        }
    if baseline_mode != "simple_distribution":
        raise ValueError(f"Unsupported GradientSHAP baseline mode: {baseline_mode}")
    records = simple_baseline_records or []
    if not records:
        raise ValueError("Simple-distribution baseline requires reference records.")

    baseline_rows = []
    for record in records:
        row = pad_baseline_ids[0].clone()
        content_ids = _content_token_ids(
            tokenizer,
            str(record["baseline_text"]),
            max_length,
        )
        for position, token_id in zip(active_positions, content_ids, strict=False):
            row[position] = int(token_id)
        baseline_rows.append(row)
    baseline_ids = torch.stack(baseline_rows, dim=0)
    return baseline_ids, special_mask, {
        "baseline_count": len(records),
        "baseline_source_row_ids": ";".join(
            str(int(record["source_row_id"])) for record in records
        ),
        "baseline_content_tokens_mean": float(
            np.mean([int(record["content_token_count"]) for record in records])
        ),
        "baseline_length_gap_mean": float(
            np.mean([int(record["length_gap"]) for record in records])
        ),
    }


def gradient_shap_embedding_attribution(
    *,
    model,
    input_embeds: torch.Tensor,
    baseline_embeds: torch.Tensor,
    attention_mask: torch.Tensor,
    token_type_ids: torch.Tensor | None,
    target_label_id: int,
    samples: int,
    noise_stdev_scale: float,
    seed: int,
    special_mask: Iterable[int | bool],
) -> tuple[torch.Tensor, dict[str, object]]:
    """Approximate GradientSHAP over embedding inputs.

    The implementation follows the same baseline path as the IG script, samples
    points uniformly on that path, adds Gaussian noise in embedding space, and
    averages gradients before multiplying by input-baseline embedding deltas.
    Noise is masked out for special tokens and padding.
    """

    if samples < 1:
        raise ValueError("GradientSHAP requires at least one sample.")
    if noise_stdev_scale < 0:
        raise ValueError("--noise-stdev-scale must be non-negative.")

    if input_embeds.ndim != 3 or int(input_embeds.shape[0]) != 1:
        raise ValueError("GradientSHAP expects one input sentence at a time.")
    if baseline_embeds.ndim != 3:
        raise ValueError("GradientSHAP baselines must have shape [K, tokens, hidden].")
    if tuple(baseline_embeds.shape[1:]) != tuple(input_embeds.shape[1:]):
        raise ValueError(
            "GradientSHAP input and baseline token/embedding dimensions must match."
        )
    hidden_size = int(input_embeds.shape[-1])
    active_mask = _active_token_mask(
        attention_mask=attention_mask,
        special_mask=special_mask,
        hidden_size=hidden_size,
    )
    generator = _torch_generator(input_embeds.device, seed)
    baseline_count = int(baseline_embeds.shape[0])
    if baseline_count == 1:
        baseline_indices = torch.zeros(
            samples,
            dtype=torch.long,
            device=input_embeds.device,
        )
    else:
        baseline_indices = torch.randint(
            0,
            baseline_count,
            (samples,),
            generator=generator,
            device=input_embeds.device,
        )
    sampled_baselines = baseline_embeds[baseline_indices]
    sampled_diffs = input_embeds.expand(samples, -1, -1) - sampled_baselines
    expanded_active_mask = active_mask.expand(samples, -1, -1)
    active_values = sampled_diffs.detach().abs()[expanded_active_mask]
    mean_abs_delta = float(active_values.mean().detach().cpu()) if active_values.numel() else 0.0
    noise_stdev = float(noise_stdev_scale) * max(mean_abs_delta, EPSILON)

    alphas = torch.rand(
        (samples, 1, 1),
        generator=generator,
        device=input_embeds.device,
        dtype=input_embeds.dtype,
    )
    scaled_embeds = sampled_baselines + (alphas * sampled_diffs)
    if noise_stdev > 0:
        noise = torch.randn(
            scaled_embeds.shape,
            generator=generator,
            device=input_embeds.device,
            dtype=input_embeds.dtype,
        )
        noise = noise * noise_stdev
    else:
        noise = torch.zeros_like(scaled_embeds)
    noise = noise * expanded_active_mask.to(dtype=noise.dtype)
    sampled_embeds = (scaled_embeds + noise).detach().requires_grad_(True)

    repeated_attention_mask = attention_mask.repeat(samples, 1)
    kwargs = {
        "inputs_embeds": sampled_embeds,
        "attention_mask": repeated_attention_mask,
    }
    if token_type_ids is not None:
        kwargs["token_type_ids"] = token_type_ids.repeat(samples, 1)

    logits = model(**kwargs).logits[:, target_label_id]
    gradients = torch.autograd.grad(logits.sum(), sampled_embeds)[0]
    attributions = (sampled_diffs * gradients).mean(dim=0).sum(dim=-1)

    inactive_mask = ~expanded_active_mask
    active_noise_values = noise.detach().abs()[expanded_active_mask]
    inactive_noise_values = noise.detach().abs()[inactive_mask]
    diagnostics = {
        "gshap_samples": int(samples),
        "noise_stdev_scale": float(noise_stdev_scale),
        "mean_abs_embedding_delta": mean_abs_delta,
        "actual_noise_stdev": noise_stdev,
        "available_baselines": baseline_count,
        "sampled_unique_baselines": int(torch.unique(baseline_indices).numel()),
        "max_abs_noise_evaluable": (
            float(active_noise_values.max().detach().cpu()) if active_noise_values.numel() else 0.0
        ),
        "max_abs_noise_special_or_padding": (
            float(inactive_noise_values.max().detach().cpu()) if inactive_noise_values.numel() else 0.0
        ),
    }
    return attributions, diagnostics


def gradient_shap_attribution(
    text: str,
    model,
    tokenizer,
    device: torch.device,
    target_label_id: int,
    max_length: int,
    samples: int,
    noise_stdev_scale: float,
    seed: int,
    baseline_mode: str = "pad",
    simple_baseline_records: list[dict[str, object]] | None = None,
) -> dict[str, object]:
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

    baseline_ids, special_mask, baseline_metadata = baseline_ids_for_mode(
        tokenizer=tokenizer,
        input_ids=input_ids,
        attention_mask=attention_mask,
        baseline_mode=baseline_mode,
        simple_baseline_records=simple_baseline_records,
        max_length=max_length,
    )
    embedding_layer = model.get_input_embeddings()
    input_embeds = embedding_layer(input_ids)
    baseline_embeds = embedding_layer(baseline_ids)

    attributions, gshap_diagnostics = gradient_shap_embedding_attribution(
        model=model,
        input_embeds=input_embeds,
        baseline_embeds=baseline_embeds,
        attention_mask=attention_mask,
        token_type_ids=token_type_ids,
        target_label_id=target_label_id,
        samples=samples,
        noise_stdev_scale=noise_stdev_scale,
        seed=seed,
        special_mask=special_mask,
    )

    prob_complex, input_logit, probs = classifier_probability_and_logits(
        model=model,
        input_ids=input_ids,
        attention_mask=attention_mask,
        token_type_ids=token_type_ids,
        target_label_id=target_label_id,
    )
    repeated_attention_mask = attention_mask.repeat(int(baseline_ids.shape[0]), 1)
    baseline_kwargs = {
        "inputs_embeds": baseline_embeds,
        "attention_mask": repeated_attention_mask,
    }
    if token_type_ids is not None:
        baseline_kwargs["token_type_ids"] = token_type_ids.repeat(
            int(baseline_ids.shape[0]),
            1,
        )
    with torch.no_grad():
        baseline_logits = model(**baseline_kwargs).logits[:, target_label_id]
    baseline_logit = float(baseline_logits.mean().detach().cpu())

    attributions_np = attributions.detach().cpu().numpy()
    abs_error, rel_error, attribution_sum = compute_completeness_errors(
        attributions_np,
        input_logit=input_logit,
        baseline_logit=baseline_logit,
    )

    tokens = tokenizer.convert_ids_to_tokens(input_ids[0].detach().cpu().tolist())
    max_offset_end = max((end for start, end in offsets if end > start), default=0)
    is_truncated = max_offset_end < len(text.rstrip())
    return {
        "hf_tokens": tokens,
        "offsets": offsets,
        "attributions": attributions_np,
        "special_mask": special_mask,
        "prob_complex": prob_complex,
        "all_probabilities": probs,
        "input_logit": input_logit,
        "baseline_logit": baseline_logit,
        "logit_delta": input_logit - baseline_logit,
        "subword_attribution_sum": attribution_sum,
        "diagnostic_abs_error": abs_error,
        "diagnostic_rel_error": rel_error,
        "is_truncated": int(is_truncated),
        "n_model_tokens": int(input_ids.shape[1]),
        "baseline_mode": baseline_mode,
        **baseline_metadata,
        **gshap_diagnostics,
    }


def map_gradient_shap_to_spacy_tokens(doc, attribution_result: dict[str, object]) -> dict[int, dict[str, object]]:
    hf_tokens = attribution_result["hf_tokens"]
    offsets = attribution_result["offsets"]
    attributions = attribution_result["attributions"]
    special_mask = attribution_result["special_mask"]
    mapped: dict[int, dict[str, object]] = {}

    for token in doc:
        if not is_evaluable_token(token):
            continue
        token_start = token.idx
        token_end = token.idx + len(token.text)
        pieces = []
        score = 0.0
        for hf_idx, (span, attribution, is_special) in enumerate(
            zip(offsets, attributions, special_mask, strict=False)
        ):
            start, end = span
            if is_special or end <= start:
                continue
            overlap = overlap_len(token_start, token_end, int(start), int(end))
            if overlap <= 0:
                continue
            score += float(attribution)
            pieces.append(str(hf_tokens[hf_idx]))
        if pieces:
            mapped[token.i] = {
                "gshap_score": score,
                "hf_pieces": " ".join(pieces),
                "token_in_model": 1,
            }
        else:
            mapped[token.i] = {
                "gshap_score": math.nan,
                "hf_pieces": "",
                "token_in_model": 0,
            }
    return mapped


def add_gradient_shap_token_ranks(token_df: pd.DataFrame) -> pd.DataFrame:
    if token_df.empty:
        return token_df
    token_df = token_df.copy()
    token_df["language_gshap_rank_desc"] = (
        token_df["gshap_score"].rank(method="first", ascending=False).astype(int)
    )
    token_df["pair_gshap_rank_desc"] = (
        token_df.groupby("source_row_id")["gshap_score"].rank(method="first", ascending=False).astype(int)
    )
    return token_df.sort_values(["language_gshap_rank_desc"]).reset_index(drop=True)


def analyze_language(
    *,
    lang: str,
    pairs: pd.DataFrame,
    events_by_pair: dict[int, list[dict[str, object]]],
    edit_labels: dict[tuple[int, int], dict[str, object]],
    nlp,
    model,
    tokenizer,
    device: torch.device,
    target_label_id: int,
    max_length: int,
    gshap_samples: int,
    noise_stdev_scale: float,
    gshap_seed: int,
    baseline_mode: str,
    simple_baseline_pool: pd.DataFrame | None,
    simple_baseline_pool_size: int,
    spacy_batch_size: int,
    progress_every: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    token_rows: list[dict[str, object]] = []
    pair_rows: list[dict[str, object]] = []
    exclusion_rows: list[dict[str, object]] = []
    docs = list(nlp.pipe([source_text(text) for text in pairs["wiki_text"].tolist()], batch_size=spacy_batch_size))
    total = len(pairs)
    start_time = time.time()

    for position, (_, pair) in enumerate(pairs.iterrows(), start=1):
        if progress_every > 0 and (position == 1 or position % progress_every == 0 or position == total):
            elapsed = time.time() - start_time
            print(
                f"[{lang}] GradientSHAP {position:,}/{total:,} pairs "
                f"with {gshap_samples} samples ({elapsed:.1f}s)",
                flush=True,
            )

        source_row_id = int(pair["source_row_id"])
        text = source_text(pair["wiki_text"])
        simple_baseline_records = None
        if baseline_mode == "simple_distribution":
            if simple_baseline_pool is None:
                raise ValueError(
                    f"Missing simple-baseline pool for language {lang}."
                )
            input_content_tokens = len(
                _content_token_ids(tokenizer, text, max_length)
            )
            simple_baseline_records = select_simple_baseline_records(
                pool=simple_baseline_pool,
                lang=lang,
                source_row_id=source_row_id,
                input_content_tokens=input_content_tokens,
                pool_size=simple_baseline_pool_size,
                seed=gshap_seed,
            )
        doc = docs[position - 1]
        pair_events = events_by_pair.get(source_row_id, [])
        validate_event_token_alignment(
            lang=lang,
            source_row_id=source_row_id,
            doc=doc,
            events=pair_events,
        )

        attribution_result = gradient_shap_attribution(
            text=text,
            model=model,
            tokenizer=tokenizer,
            device=device,
            target_label_id=target_label_id,
            max_length=max_length,
            samples=gshap_samples,
            noise_stdev_scale=noise_stdev_scale,
            seed=stable_pair_seed(gshap_seed, lang, source_row_id),
            baseline_mode=baseline_mode,
            simple_baseline_records=simple_baseline_records,
        )
        base_pair_info = {
            "language": lang,
            "source_row_id": source_row_id,
            "num_doc": int(pair["num_doc"]),
            "doc_name": pair.get("doc_name", ""),
            "filtered_line_in_path": pair.get("filtered_line_in_path", ""),
            "wiki_prob_complex_filter": pair.get("wiki_prob_complex", math.nan),
            "wiki_prob_complex_model": attribution_result["prob_complex"],
            "input_logit_complex": attribution_result["input_logit"],
            "baseline_logit_complex": attribution_result["baseline_logit"],
            "logit_delta_complex": attribution_result["logit_delta"],
            "subword_attribution_sum": attribution_result["subword_attribution_sum"],
            "gshap_diagnostic_abs_error": attribution_result["diagnostic_abs_error"],
            "gshap_diagnostic_rel_error": attribution_result["diagnostic_rel_error"],
            "gshap_samples": gshap_samples,
            "noise_stdev_scale": noise_stdev_scale,
            "baseline_mode": attribution_result["baseline_mode"],
            "available_baselines": attribution_result["available_baselines"],
            "sampled_unique_baselines": attribution_result[
                "sampled_unique_baselines"
            ],
            "baseline_source_row_ids": attribution_result[
                "baseline_source_row_ids"
            ],
            "baseline_content_tokens_mean": attribution_result[
                "baseline_content_tokens_mean"
            ],
            "baseline_length_gap_mean": attribution_result[
                "baseline_length_gap_mean"
            ],
            "mean_abs_embedding_delta": attribution_result["mean_abs_embedding_delta"],
            "actual_noise_stdev": attribution_result["actual_noise_stdev"],
            "max_abs_noise_evaluable": attribution_result["max_abs_noise_evaluable"],
            "max_abs_noise_special_or_padding": attribution_result["max_abs_noise_special_or_padding"],
            "n_model_tokens": attribution_result["n_model_tokens"],
            "wiki_text": pair["wiki_text"],
            "viki_text": pair["viki_text"],
        }

        evaluable_tokens = [token for token in doc if is_evaluable_token(token)]
        if int(attribution_result["is_truncated"]):
            exclusion_rows.append(
                {
                    **base_pair_info,
                    "reason": "truncated_for_xai",
                    "n_evaluable_tokens": len(evaluable_tokens),
                    "details": "Tokenizer offsets do not cover the full normalized source sentence.",
                }
            )
            continue

        token_attributions = map_gradient_shap_to_spacy_tokens(doc, attribution_result)
        missing_scores = [
            f"{token.i}:{token.text}"
            for token in evaluable_tokens
            if token.i not in token_attributions
            or int(token_attributions[token.i]["token_in_model"]) != 1
            or math.isnan(float(token_attributions[token.i]["gshap_score"]))
        ]
        if missing_scores:
            exclusion_rows.append(
                {
                    **base_pair_info,
                    "reason": "unscored_evaluable_token",
                    "n_evaluable_tokens": len(evaluable_tokens),
                    "details": " ".join(missing_scores[:50]),
                }
            )
            continue
        if not evaluable_tokens:
            exclusion_rows.append(
                {
                    **base_pair_info,
                    "reason": "no_evaluable_tokens",
                    "n_evaluable_tokens": 0,
                    "details": "",
                }
            )
            continue

        positives = 0
        for token in evaluable_tokens:
            attribution = token_attributions[token.i]
            label_record = edit_labels.get((source_row_id, token.i))
            edit_label = str(label_record["edit_label"]) if label_record else "retained"
            event_type = str(label_record["event_type"]) if label_record else ""
            strategy = str(label_record["strategy"]) if label_record else ""
            h_i = int(edit_label in POSITIVE_EDIT_LABELS)
            positives += h_i
            token_rows.append(
                {
                    **base_pair_info,
                    "wiki_token_idx": token.i,
                    "wiki_token": token.text,
                    "wiki_lemma": token.lemma_,
                    "wiki_pos": token.pos_,
                    "wiki_morph": str(token.morph),
                    "wiki_is_stop": int(token.is_stop),
                    "wiki_token_start": token.idx,
                    "wiki_token_end": token.idx + len(token.text),
                    "hf_pieces": attribution["hf_pieces"],
                    "token_in_model": attribution["token_in_model"],
                    "gshap_score": attribution["gshap_score"],
                    "edit_label": edit_label,
                    "edit_event_type": event_type,
                    "edit_strategy": strategy,
                    "h_i": h_i,
                }
            )

        pair_rows.append(
            {
                **base_pair_info,
                "n_evaluable_tokens": len(evaluable_tokens),
                "n_positive_edit_tokens": positives,
                "edit_prevalence": positives / len(evaluable_tokens),
            }
        )

    token_df = add_gradient_shap_token_ranks(pd.DataFrame(token_rows))
    return token_df, pd.DataFrame(pair_rows), pd.DataFrame(exclusion_rows)


def build_pr_curve_rows(lang: str, token_df: pd.DataFrame, prevalence: float) -> list[dict[str, object]]:
    if token_df.empty:
        return []
    y_true = token_df["h_i"].to_numpy(dtype=int)
    y_score = token_df["gshap_score"].to_numpy(dtype=float)
    precision, recall, thresholds = precision_recall_curve(y_true, y_score)
    rows = []
    for idx, (p_value, r_value) in enumerate(zip(precision, recall, strict=False)):
        threshold = thresholds[idx] if idx < len(thresholds) else math.nan
        rows.append(
            {
                "language": lang,
                "curve_index": idx,
                "precision": float(p_value),
                "recall": float(r_value),
                "threshold": float(threshold) if not math.isnan(float(threshold)) else "",
                "edit_prevalence": prevalence,
            }
        )
    return rows


def summarize_language_metrics(
    *,
    lang: str,
    source_confident_pairs: int,
    token_df: pd.DataFrame,
    pair_df: pd.DataFrame,
    exclusion_df: pd.DataFrame,
    model_id: str,
    target_label_id: int,
    gshap_samples: int,
    noise_stdev_scale: float,
    gshap_seed: int,
    baseline_mode: str,
    bootstrap_samples: int,
    bootstrap_seed: int,
) -> tuple[dict[str, object], dict[str, object], list[dict[str, object]]]:
    y_true = token_df["h_i"].to_numpy(dtype=int) if not token_df.empty else np.asarray([], dtype=int)
    y_score = token_df["gshap_score"].to_numpy(dtype=float) if not token_df.empty else np.asarray([], dtype=float)
    ap = average_precision(y_true, y_score)
    positives = int(y_true.sum()) if y_true.size else 0
    prevalence = float(positives / len(y_true)) if y_true.size else math.nan
    ci_low, ci_high, _boot = bootstrap_pair_average_precision(
        pair_ids=token_df["source_row_id"].tolist() if not token_df.empty else [],
        y_true=y_true.tolist(),
        y_score=y_score.tolist(),
        n_samples=bootstrap_samples,
        seed=bootstrap_seed,
    )
    auprc_summary = {
        "row_type": "language",
        "language": lang,
        "model_id": model_id,
        "target_label_id": target_label_id,
        "score_target": "raw complex-class logit",
        "gshap_samples": gshap_samples,
        "noise_stdev_scale": noise_stdev_scale,
        "gshap_seed": gshap_seed,
        "baseline_mode": baseline_mode,
        "source_confident_pairs": source_confident_pairs,
        "evaluated_pairs": len(pair_df),
        "excluded_pairs": len(exclusion_df),
        "evaluable_tokens": len(token_df),
        "positive_edit_tokens": positives,
        "edit_prevalence": prevalence,
        "auprc_ap": ap,
        "auprc_ci_low": ci_low,
        "auprc_ci_high": ci_high,
        "bootstrap_samples": bootstrap_samples,
        "bootstrap_seed": bootstrap_seed,
    }

    rel_errors = pd.to_numeric(pair_df.get("gshap_diagnostic_rel_error", pd.Series(dtype=float)), errors="coerce")
    abs_errors = pd.to_numeric(pair_df.get("gshap_diagnostic_abs_error", pd.Series(dtype=float)), errors="coerce")
    diagnostics_summary = {
        "language": lang,
        "gshap_samples": gshap_samples,
        "noise_stdev_scale": noise_stdev_scale,
        "gshap_seed": gshap_seed,
        "baseline_mode": baseline_mode,
        "evaluated_pairs": len(pair_df),
        "median_abs_error": float(abs_errors.median()) if len(abs_errors.dropna()) else math.nan,
        "p95_abs_error": float(abs_errors.quantile(0.95)) if len(abs_errors.dropna()) else math.nan,
        "max_abs_error": float(abs_errors.max()) if len(abs_errors.dropna()) else math.nan,
        "median_relative_error": float(rel_errors.median()) if len(rel_errors.dropna()) else math.nan,
        "p95_relative_error": float(rel_errors.quantile(0.95)) if len(rel_errors.dropna()) else math.nan,
        "max_relative_error": float(rel_errors.max()) if len(rel_errors.dropna()) else math.nan,
        "mean_abs_embedding_delta": float(pair_df["mean_abs_embedding_delta"].mean()) if not pair_df.empty else math.nan,
        "mean_actual_noise_stdev": float(pair_df["actual_noise_stdev"].mean()) if not pair_df.empty else math.nan,
        "max_abs_noise_special_or_padding": (
            float(pair_df["max_abs_noise_special_or_padding"].max()) if not pair_df.empty else math.nan
        ),
        "mean_available_baselines": (
            float(pair_df["available_baselines"].mean())
            if not pair_df.empty
            else math.nan
        ),
        "mean_sampled_unique_baselines": (
            float(pair_df["sampled_unique_baselines"].mean())
            if not pair_df.empty
            else math.nan
        ),
        "stability_seed_a": "",
        "stability_seed_b": "",
        "stability_pairs": "",
        "stability_common_tokens": "",
        "stability_spearman": "",
        "stability_ap_a": "",
        "stability_ap_b": "",
        "stability_ap_delta": "",
    }
    pr_rows = build_pr_curve_rows(lang, token_df, prevalence)
    return auprc_summary, diagnostics_summary, pr_rows


def macro_summary_row(summary_rows: list[dict[str, object]]) -> dict[str, object]:
    language_rows = [row for row in summary_rows if row.get("row_type") == "language"]
    numeric_cols = ["edit_prevalence", "auprc_ap", "auprc_ci_low", "auprc_ci_high"]
    row = {
        "row_type": "macro_unweighted_descriptive",
        "language": "macro_unweighted",
        "model_id": language_rows[0]["model_id"] if language_rows else "",
        "target_label_id": language_rows[0]["target_label_id"] if language_rows else "",
        "score_target": language_rows[0]["score_target"] if language_rows else "",
        "gshap_samples": language_rows[0]["gshap_samples"] if language_rows else "",
        "noise_stdev_scale": language_rows[0]["noise_stdev_scale"] if language_rows else "",
        "gshap_seed": language_rows[0]["gshap_seed"] if language_rows else "",
        "baseline_mode": language_rows[0]["baseline_mode"] if language_rows else "",
        "source_confident_pairs": sum(int(item["source_confident_pairs"]) for item in language_rows),
        "evaluated_pairs": sum(int(item["evaluated_pairs"]) for item in language_rows),
        "excluded_pairs": sum(int(item["excluded_pairs"]) for item in language_rows),
        "evaluable_tokens": sum(int(item["evaluable_tokens"]) for item in language_rows),
        "positive_edit_tokens": sum(int(item["positive_edit_tokens"]) for item in language_rows),
        "bootstrap_samples": language_rows[0]["bootstrap_samples"] if language_rows else "",
        "bootstrap_seed": language_rows[0]["bootstrap_seed"] if language_rows else "",
    }
    for col in numeric_cols:
        values = [float(item[col]) for item in language_rows if not math.isnan(float(item[col]))]
        row[col] = float(np.mean(values)) if values else math.nan
    return row


def stability_summary(
    *,
    lang: str,
    pairs: pd.DataFrame,
    events_by_pair: dict[int, list[dict[str, object]]],
    edit_labels: dict[tuple[int, int], dict[str, object]],
    nlp,
    model,
    tokenizer,
    device: torch.device,
    target_label_id: int,
    max_length: int,
    gshap_samples: int,
    noise_stdev_scale: float,
    seed_a: int,
    seed_b: int,
    baseline_mode: str,
    simple_baseline_pool: pd.DataFrame | None,
    simple_baseline_pool_size: int,
    spacy_batch_size: int,
) -> dict[str, object]:
    if pairs.empty:
        return {}
    token_a, _pair_a, _excl_a = analyze_language(
        lang=lang,
        pairs=pairs,
        events_by_pair=events_by_pair,
        edit_labels=edit_labels,
        nlp=nlp,
        model=model,
        tokenizer=tokenizer,
        device=device,
        target_label_id=target_label_id,
        max_length=max_length,
        gshap_samples=gshap_samples,
        noise_stdev_scale=noise_stdev_scale,
        gshap_seed=seed_a,
        baseline_mode=baseline_mode,
        simple_baseline_pool=simple_baseline_pool,
        simple_baseline_pool_size=simple_baseline_pool_size,
        spacy_batch_size=spacy_batch_size,
        progress_every=0,
    )
    token_b, _pair_b, _excl_b = analyze_language(
        lang=lang,
        pairs=pairs,
        events_by_pair=events_by_pair,
        edit_labels=edit_labels,
        nlp=nlp,
        model=model,
        tokenizer=tokenizer,
        device=device,
        target_label_id=target_label_id,
        max_length=max_length,
        gshap_samples=gshap_samples,
        noise_stdev_scale=noise_stdev_scale,
        gshap_seed=seed_b,
        baseline_mode=baseline_mode,
        simple_baseline_pool=simple_baseline_pool,
        simple_baseline_pool_size=simple_baseline_pool_size,
        spacy_batch_size=spacy_batch_size,
        progress_every=0,
    )
    join_keys = ["source_row_id", "wiki_token_idx", "wiki_token"]
    common = token_a[join_keys + ["h_i", "gshap_score"]].merge(
        token_b[join_keys + ["h_i", "gshap_score"]],
        on=join_keys,
        how="inner",
        suffixes=("_a", "_b"),
        validate="one_to_one",
    )
    if common.empty:
        return {
            "stability_seed_a": seed_a,
            "stability_seed_b": seed_b,
            "stability_pairs": 0,
            "stability_common_tokens": 0,
            "stability_spearman": math.nan,
            "stability_ap_a": math.nan,
            "stability_ap_b": math.nan,
            "stability_ap_delta": math.nan,
        }
    mismatch = common[common["h_i_a"].astype(int) != common["h_i_b"].astype(int)]
    if not mismatch.empty:
        examples = mismatch[join_keys].head(5).to_dict("records")
        raise ValueError(f"GradientSHAP stability label mismatch for {lang}; examples: {examples}")
    common = common.rename(columns={"h_i_a": "h_i"}).drop(columns=["h_i_b"])
    spearman = common["gshap_score_a"].corr(common["gshap_score_b"], method="spearman")
    labels = common["h_i"].to_numpy(dtype=int)
    ap_a = average_precision(labels, common["gshap_score_a"].to_numpy(dtype=float))
    ap_b = average_precision(labels, common["gshap_score_b"].to_numpy(dtype=float))
    return {
        "stability_seed_a": seed_a,
        "stability_seed_b": seed_b,
        "stability_pairs": int(common["source_row_id"].nunique()),
        "stability_common_tokens": int(len(common)),
        "stability_spearman": float(spearman) if not math.isnan(float(spearman)) else math.nan,
        "stability_ap_a": ap_a,
        "stability_ap_b": ap_b,
        "stability_ap_delta": ap_b - ap_a,
    }


def package_versions() -> dict[str, str]:
    versions = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": getattr(torch, "__version__", ""),
        "cuda_available": str(torch.cuda.is_available()),
        "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "",
    }
    for module_name in ["transformers", "sklearn", "scipy", "spacy", "pandas", "numpy"]:
        try:
            module = importlib.import_module(module_name)
            versions[module_name] = str(getattr(module, "__version__", ""))
        except Exception as exc:  # pragma: no cover - diagnostic only.
            versions[module_name] = f"ERROR: {exc}"
    return versions


def write_run_config(
    path: Path,
    *,
    args: argparse.Namespace,
    output_dir: Path,
    target_validation_rows: list[dict[str, object]],
    target_label_name_value: str,
    id2label: dict[str, str],
    baseline_pool_metadata: list[dict[str, object]] | None = None,
    environment: dict[str, str] | None = None,
) -> dict[str, object]:
    baseline_mode = str(getattr(args, "baseline_mode", "pad"))
    simple_baseline_pool_size = int(
        getattr(args, "simple_baseline_pool_size", 20)
    )
    baseline_descriptions = {
        "pad": (
            "padding-token embeddings for every attended non-special source token; "
            "special tokens and padding positions are preserved"
        ),
        "mask": (
            "mask-token embeddings for every attended non-special source token; "
            "special tokens and padding positions are preserved"
        ),
        "simple_distribution": (
            f"uniform sampling from {simple_baseline_pool_size} independent "
            "same-language confident Vikidia-simple sentences selected per input "
            "by closest content-token length; current source_row_id excluded"
        ),
    }
    config = {
        "run_id": args.run_id,
        "project_root": str(args.project_root.resolve()),
        "output_dir": str(output_dir.resolve()),
        "languages": args.langs,
        "model_id": args.model_id,
        "target_label_id": args.target_label_id,
        "target_label_name": target_label_name_value,
        "model_id2label": id2label,
        "validation_mode": args.validation_mode,
        "target_label_validation": target_validation_rows,
        "baseline_mode": baseline_mode,
        "baseline_pool_provenance": baseline_pool_metadata or [],
        "bibliographic_basis": [
            {
                "citation": (
                    "Erion et al. (2021), Improving performance of deep learning "
                    "models with axiomatic attribution priors and expected gradients"
                ),
                "doi": "10.1038/s42256-021-00343-w",
                "use": (
                    "Expected Gradients integrates over a reference-data distribution "
                    "instead of relying on one arbitrary baseline."
                ),
            },
            {
                "citation": (
                    "Enguehard (2023), Sequential Integrated Gradients: a simple "
                    "but effective method for explaining language models"
                ),
                "arxiv": "2305.15853",
                "use": (
                    "Motivates MASK as a trained language-model reference and "
                    "documents baseline concerns in NLP."
                ),
            },
        ],
        "method": {
            "name": (
                "manual GradientSHAP over embedding inputs "
                f"({baseline_mode} baseline)"
            ),
            "score_target": "raw complex-class logit",
            "score_sign": "signed",
            "max_length": args.max_length,
            "truncation": True,
            "baseline_mode": baseline_mode,
            "baseline": baseline_descriptions[baseline_mode],
            "simple_baseline_pool_size": (
                simple_baseline_pool_size
                if baseline_mode == "simple_distribution"
                else 0
            ),
            "path": "straight line from baseline embeddings to input embeddings",
            "samples": args.gshap_samples,
            "alpha_distribution": "Uniform(0, 1)",
            "noise": (
                "independent standard Gaussian embedding-space noise scaled by actual_noise_stdev; "
                "noise is zeroed for special-token and padding dimensions"
            ),
            "actual_noise_stdev_formula": (
                "noise_stdev_scale * max(mean(abs(input_embedding - baseline_embedding)) "
                "over active token/embedding dimensions, 1e-12)"
            ),
            "noise_stdev_scale": args.noise_stdev_scale,
            "base_seed": args.gshap_seed,
            "pair_seed": (
                "BLAKE2b(base_seed:language:source_row_id), reduced modulo 2**63 - 1"
            ),
            "attribution_formula": (
                "mean over samples of ((input_embedding - sampled_baseline_embedding) "
                "* sampled_gradient), summed over embedding dimensions"
            ),
            "alignment": "subword attributions summed into spaCy tokens by character-offset overlap",
            "evaluable_tokens": "exclude special, punctuation, and whitespace tokens",
            "residual_policy": (
                "input-minus-baseline logit residual recorded as a diagnostic only; "
                "not used as an acceptance criterion"
            ),
        },
        "labels": {
            "positive_h_i_1": sorted(POSITIVE_EDIT_LABELS),
            "negative_h_i_0": ["inflection_change", "retained", "retained_or_other"],
            "note": "Observed edit targets induced by lexical links; not exhaustive human rationales.",
        },
        "bootstrap": {
            "samples": args.bootstrap_samples,
            "seed": args.bootstrap_seed,
            "unit": "sentence_pair",
        },
        "stability": {
            "pilot_rows": args.stability_pilot_rows,
            "seed_a": args.gshap_seed,
            "seed_b": args.stability_second_seed,
        },
        "environment": environment if environment is not None else package_versions(),
    }
    path.write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return config


def write_markdown_report(
    path: Path,
    summary_rows: list[dict[str, object]],
    diagnostics_rows: list[dict[str, object]],
    exclusion_rows: list[dict[str, object]],
    run_config: dict[str, object],
) -> None:
    language_rows = [row for row in summary_rows if row.get("row_type") == "language"]
    method = dict(run_config["method"])
    bootstrap = dict(run_config["bootstrap"])
    labels = dict(run_config["labels"])
    stability = dict(run_config["stability"])
    baseline_mode = str(run_config["baseline_mode"])
    suffix = output_suffix(baseline_mode)
    lines = [
        f"# GradientSHAP Observed-Edit Plausibility: {baseline_mode}",
        "",
        "This analysis evaluates whether signed GradientSHAP scores for the fixed "
        f"`{run_config['model_id']}` classifier prioritize observed source-token edits.",
        "GradientSHAP is implemented manually over embeddings with the raw "
        "complex-class logit target used by the IG analysis. The reference "
        f"condition in this run is `{baseline_mode}`.",
        "",
        "Positive labels are source tokens deleted, substituted, or expanded in the alignment-induced "
        "morpholexical events. Inflection-only changes and retained tokens are negative. These are "
        "observed edit targets, not exhaustive human rationales.",
        "",
        "## Method Configuration",
        "",
        "| Parameter | Value used |",
        "|---|---|",
        f"| Implementation | {method['name']} |",
        (
            f"| Explained output | {method['score_target']}; target label "
            f"`{run_config['target_label_id']}` (`{run_config['target_label_name']}`) |"
        ),
        f"| Attribution sign | {method['score_sign']} scores (no absolute-value transform) |",
        f"| Tokenization | truncation enabled; maximum sequence length `{method['max_length']}` |",
        f"| Embedding baseline | {method['baseline']} |",
        f"| Sampling path | {method['path']} |",
        (
            f"| Monte Carlo samples | `{method['samples']}` per sentence; "
            f"`alpha ~ {method['alpha_distribution']}` |"
        ),
        f"| Gaussian noise | {method['noise']} |",
        (
            f"| Noise scale | `{method['noise_stdev_scale']}`; "
            f"`actual_sigma = {method['actual_noise_stdev_formula']}` |"
        ),
        (
            f"| Randomness | base seed `{method['base_seed']}`; per-pair seed: "
            f"{method['pair_seed']} |"
        ),
        f"| Attribution | {method['attribution_formula']} |",
        f"| Subword-to-token mapping | {method['alignment']} |",
        f"| Evaluated tokens | {method['evaluable_tokens']} |",
        f"| Residual/completeness | {method['residual_policy']} |",
        (
            f"| Stability pilot | `{stability['pilot_rows']}` rows; seeds "
            f"`{stability['seed_a']}` and `{stability['seed_b']}` "
            f"(`0` rows means the pilot was not run) |"
        ),
        (
            f"| Observed-edit labels | positive: `{', '.join(labels['positive_h_i_1'])}`; "
            f"negative: `{', '.join(labels['negative_h_i_0'])}` |"
        ),
        (
            f"| Confidence interval | `{bootstrap['samples']}` sentence-pair bootstrap samples; "
            f"seed `{bootstrap['seed']}` |"
        ),
        "",
        "For each sample, the method draws a baseline from the configured reference "
        "condition, samples a point on its baseline-to-input embedding path, adds "
        "masked Gaussian noise, and differentiates the raw complex-class logit. "
        "The reported token score averages displacement-times-gradient across samples.",
        "",
        "## AUPRC/AP",
        "",
        "| Language | Pairs | Tokens | Positives | Prevalence | AP/AUPRC | 95% CI | Excluded pairs | Samples |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in language_rows:
        lines.append(
            "| {language} | {pairs} | {tokens} | {positives} | {prevalence} | {ap} | [{low}, {high}] | {excluded} | {samples} |".format(
                language=row["language"],
                pairs=row["evaluated_pairs"],
                tokens=row["evaluable_tokens"],
                positives=row["positive_edit_tokens"],
                prevalence=format_float(row["edit_prevalence"], 4),
                ap=format_float(row["auprc_ap"], 4),
                low=format_float(row["auprc_ci_low"], 4),
                high=format_float(row["auprc_ci_high"], 4),
                excluded=row["excluded_pairs"],
                samples=row["gshap_samples"],
            )
        )
    macro = next((row for row in summary_rows if row.get("row_type") == "macro_unweighted_descriptive"), None)
    if macro:
        lines.extend(["", f"Macro-unweighted descriptive AP/AUPRC: `{format_float(macro['auprc_ap'], 4)}`."])

    lines.extend(
        [
            "",
            "## Diagnostics",
            "",
            "The residual below is diagnostic only; unlike IG completeness, it is not an acceptance criterion for stochastic GradientSHAP.",
            "",
            "| Language | Median rel. residual | P95 rel. residual | Mean noise stdev | Available baselines | Sampled unique | Max inactive-token noise | Stability Spearman | Stability AP delta |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in diagnostics_rows:
        lines.append(
            "| {language} | {median_rel} | {p95_rel} | {noise} | {available} | {sampled} | {inactive_noise} | {stability} | {ap_delta} |".format(
                language=row["language"],
                median_rel=format_float(row["median_relative_error"], 6),
                p95_rel=format_float(row["p95_relative_error"], 6),
                noise=format_float(row["mean_actual_noise_stdev"], 6),
                available=format_float(
                    row.get("mean_available_baselines", ""),
                    2,
                ),
                sampled=format_float(
                    row.get("mean_sampled_unique_baselines", ""),
                    2,
                ),
                inactive_noise=format_float(row["max_abs_noise_special_or_padding"], 6),
                stability=format_float(row.get("stability_spearman", ""), 4),
                ap_delta=format_float(row.get("stability_ap_delta", ""), 4),
            )
        )

    lines.extend(["", "## Exclusions", ""])
    if exclusion_rows:
        exclusion_df = pd.DataFrame(exclusion_rows)
        grouped = exclusion_df.groupby(["language", "reason"]).size().reset_index(name="count")
        lines.extend(["| Language | Reason | Pairs |", "|---|---|---:|"])
        for row in grouped.to_dict("records"):
            lines.append(f"| {row['language']} | {row['reason']} | {row['count']} |")
    else:
        lines.append("No pair exclusions were recorded.")
    lines.extend(
        [
            "",
            "## Output Files",
            "",
            f"- `token_attributions_{suffix}_<lang>.csv`: token-level signed GradientSHAP scores and observed edit labels.",
            f"- `pair_metrics_{suffix}_<lang>.csv`: pair-level token counts and GradientSHAP diagnostics.",
            f"- `exclusions_{suffix}_<lang>.csv`: excluded pair records and reasons.",
            f"- `pr_curve_{suffix}_<lang>.csv`: precision-recall curve points and prevalence.",
            f"- `auprc_summary_{suffix}.csv`: AP/AUPRC, prevalence, counts, and pair-bootstrap confidence intervals.",
            "- `gradient_shap_diagnostics_summary.csv`: residual, noise, and optional stability diagnostics.",
            f"- `run_config_{suffix}.json`: configuration and package versions.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    if args.simple_baseline_pool_size < 1:
        raise ValueError("--simple-baseline-pool-size must be at least 1.")
    project_root = args.project_root.resolve()
    input_dir = (
        args.input_dir.resolve()
        if args.input_dir is not None
        else project_root / "reports" / "uncertainty_filtering" / args.run_id
    )
    morpholexical_dir = (
        args.morpholexical_dir.resolve()
        if args.morpholexical_dir is not None
        else input_dir / "morpholexical_analysis"
    )
    output_dir = (
        args.output_dir.resolve()
        if args.output_dir is not None
        else input_dir / default_output_relative(args.baseline_mode)
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    check_critical_inputs(project_root, args.run_id, args.langs, input_dir, morpholexical_dir)

    device = get_device(args.device)
    print(
        f"GradientSHAP plausibility | model={args.model_id} target_label_id={args.target_label_id} "
        f"device={device} samples={args.gshap_samples} "
        f"noise_stdev_scale={args.noise_stdev_scale} baseline={args.baseline_mode}",
        flush=True,
    )
    model, tokenizer = load_classifier(
        args.model_id,
        device=device,
        local_files_only=not args.allow_model_download,
    )

    first_lang_pairs = load_language_pairs(input_dir, morpholexical_dir, args.langs[0], args.max_rows_per_lang)
    if args.validation_mode == "stored_prob":
        target_validation_rows = validate_target_label_against_pipeline(
            model=model,
            tokenizer=tokenizer,
            device=device,
            pairs=first_lang_pairs,
            target_label_id=args.target_label_id,
            max_length=args.max_length,
        )
        print("Target label validation passed against stored complex probabilities.", flush=True)
    else:
        target_validation_rows = validate_target_label_same_model(
            model=model,
            tokenizer=tokenizer,
            device=device,
            pairs=first_lang_pairs,
            target_label_id=args.target_label_id,
            max_length=args.max_length,
        )
        print("Target label diagnostics recorded for loaded model.", flush=True)
    id2label = model_id2label(model)
    label_name = target_label_name(model, args.target_label_id)
    print(f"Target label: id={args.target_label_id} name={label_name}", flush=True)

    all_summary_rows: list[dict[str, object]] = []
    all_diagnostics_rows: list[dict[str, object]] = []
    all_exclusion_rows: list[dict[str, object]] = []
    simple_pools: dict[str, pd.DataFrame] = {}
    baseline_pool_metadata: list[dict[str, object]] = []
    if args.baseline_mode == "simple_distribution":
        for lang in args.langs:
            pool, metadata = load_simple_baseline_pool(
                input_dir=input_dir,
                lang=lang,
                tokenizer=tokenizer,
                max_length=args.max_length,
            )
            simple_pools[lang] = pool
            baseline_pool_metadata.append(metadata)
            print(
                f"[{lang}] independent confident-simple baseline pool: "
                f"{len(pool):,} sentences",
                flush=True,
            )

    for lang in args.langs:
        confident_path = input_dir / f"confident_wiki_complex_viki_simple_{lang}.csv"
        source_confident_pairs = len(pd.read_csv(confident_path, encoding="utf-8-sig"))
        pairs = load_language_pairs(input_dir, morpholexical_dir, lang, args.max_rows_per_lang)
        events_by_pair, edit_labels = load_edit_events(
            morpholexical_dir / f"morpholexical_events_{lang}.csv"
        )
        nlp = load_spacy_model(lang)
        token_df, pair_df, exclusion_df = analyze_language(
            lang=lang,
            pairs=pairs,
            events_by_pair=events_by_pair,
            edit_labels=edit_labels,
            nlp=nlp,
            model=model,
            tokenizer=tokenizer,
            device=device,
            target_label_id=args.target_label_id,
            max_length=args.max_length,
            gshap_samples=args.gshap_samples,
            noise_stdev_scale=args.noise_stdev_scale,
            gshap_seed=args.gshap_seed,
            baseline_mode=args.baseline_mode,
            simple_baseline_pool=simple_pools.get(lang),
            simple_baseline_pool_size=args.simple_baseline_pool_size,
            spacy_batch_size=args.spacy_batch_size,
            progress_every=args.progress_every,
        )
        summary, diagnostics, pr_rows = summarize_language_metrics(
            lang=lang,
            source_confident_pairs=source_confident_pairs,
            token_df=token_df,
            pair_df=pair_df,
            exclusion_df=exclusion_df,
            model_id=args.model_id,
            target_label_id=args.target_label_id,
            gshap_samples=args.gshap_samples,
            noise_stdev_scale=args.noise_stdev_scale,
            gshap_seed=args.gshap_seed,
            baseline_mode=args.baseline_mode,
            bootstrap_samples=args.bootstrap_samples,
            bootstrap_seed=args.bootstrap_seed,
        )

        if args.stability_pilot_rows > 0:
            pilot_pairs = pairs.head(args.stability_pilot_rows).copy()
            diagnostics.update(
                stability_summary(
                    lang=lang,
                    pairs=pilot_pairs,
                    events_by_pair=events_by_pair,
                    edit_labels=edit_labels,
                    nlp=nlp,
                    model=model,
                    tokenizer=tokenizer,
                    device=device,
                    target_label_id=args.target_label_id,
                    max_length=args.max_length,
                    gshap_samples=args.gshap_samples,
                    noise_stdev_scale=args.noise_stdev_scale,
                    seed_a=args.gshap_seed,
                    seed_b=args.stability_second_seed,
                    baseline_mode=args.baseline_mode,
                    simple_baseline_pool=simple_pools.get(lang),
                    simple_baseline_pool_size=args.simple_baseline_pool_size,
                    spacy_batch_size=args.spacy_batch_size,
                )
            )

        suffix = output_suffix(args.baseline_mode)
        write_csv(output_dir / f"token_attributions_{suffix}_{lang}.csv", token_df)
        write_csv(output_dir / f"pair_metrics_{suffix}_{lang}.csv", pair_df)
        write_csv(output_dir / f"exclusions_{suffix}_{lang}.csv", exclusion_df)
        write_csv(output_dir / f"pr_curve_{suffix}_{lang}.csv", pr_rows)
        all_summary_rows.append(summary)
        all_diagnostics_rows.append(diagnostics)
        if not exclusion_df.empty:
            all_exclusion_rows.extend(exclusion_df.to_dict("records"))
        print(
            f"[{lang}] pairs={summary['evaluated_pairs']:,} tokens={summary['evaluable_tokens']:,} "
            f"positives={summary['positive_edit_tokens']:,} AP={summary['auprc_ap']:.4f} "
            f"CI=[{summary['auprc_ci_low']:.4f}, {summary['auprc_ci_high']:.4f}] "
            f"median_rel_residual={diagnostics['median_relative_error']:.6f}",
            flush=True,
        )

    all_summary_rows.append(macro_summary_row(all_summary_rows))
    suffix = output_suffix(args.baseline_mode)
    write_csv(output_dir / f"auprc_summary_{suffix}.csv", all_summary_rows)
    write_csv(output_dir / "gradient_shap_diagnostics_summary.csv", all_diagnostics_rows)
    write_csv(output_dir / f"exclusions_summary_{suffix}.csv", all_exclusion_rows)
    run_config = write_run_config(
        output_dir / f"run_config_{suffix}.json",
        args=args,
        output_dir=output_dir,
        target_validation_rows=target_validation_rows,
        target_label_name_value=label_name,
        id2label=id2label,
        baseline_pool_metadata=baseline_pool_metadata,
    )
    report_filename = (
        "gradient_shap_plausibility_report.md"
        if args.baseline_mode == "pad"
        else f"gradient_shap_{args.baseline_mode}_plausibility_report.md"
    )
    write_markdown_report(
        output_dir / report_filename,
        all_summary_rows,
        all_diagnostics_rows,
        all_exclusion_rows,
        run_config,
    )
    print(f"Saved GradientSHAP observed-edit plausibility outputs to: {output_dir}", flush=True)


if __name__ == "__main__":
    main()
