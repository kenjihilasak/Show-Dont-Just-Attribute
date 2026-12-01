#!/usr/bin/env python3
"""Observed-edit plausibility via Integrated Gradients and edit-label AUPRC."""

from __future__ import annotations

import argparse
import csv
import importlib
import json
import math
import os
import platform
import re
import sys
import time
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Iterable

os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, precision_recall_curve

try:
    import spacy
except ImportError:  # pragma: no cover - handled at runtime.
    spacy = None

try:
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    from transformers.utils import logging as hf_logging

    hf_logging.set_verbosity_error()
except ImportError:  # pragma: no cover - handled at runtime.
    AutoModelForSequenceClassification = None
    AutoTokenizer = None


DEFAULT_RUN_ID = "2026-02-28_fullCorpus_v1"
DEFAULT_LANGS = ["en", "es", "fr", "it", "ca"]
DEFAULT_MODEL_ID = "hannah-khallaf/fr-Sent-GMM-sbert-latest"
DEFAULT_OUTPUT_RELATIVE = Path("observed_edit_plausibility") / "methods" / "ig"
DEFAULT_ALIGNMENT_STAGE = "03_word_alignments_simalign"
DEFAULT_SENTENCE_PAIRS_STAGE = "02_filtered_sentence_pairs"
TARGET_LABEL_ID = 1
COMPLETENESS_MEDIAN_REL_MAX = 0.01
COMPLETENESS_P95_REL_MAX = 0.05
EPSILON = 1e-12

SPACY_MODELS = {
    "en": "en_core_web_sm",
    "es": "es_core_news_sm",
    "fr": "fr_core_news_sm",
    "it": "it_core_news_sm",
    "ca": "ca_core_news_sm",
}

EXPANSION_EVENT_TYPES = {"multi_target_expansion", "function_expansion"}
SUBSTITUTION_EVENT_TYPES = {"lexical_substitution", "function_substitution"}
POSITIVE_EDIT_LABELS = {"deleted", "substituted", "expanded"}
EDIT_LABEL_PRIORITY = {
    "expanded": 5,
    "deleted": 4,
    "substituted": 3,
    "inflection_change": 2,
    "retained_or_other": 1,
    "retained": 0,
}


def parse_args() -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parents[3]
    parser = argparse.ArgumentParser(
        description=(
            "Run observed-edit plausibility: robust Integrated Gradients over the fixed "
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
            "to stored probabilities; use it for robustness runs with new checkpoints."
        ),
    )
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--ig-steps", type=int, default=50)
    parser.add_argument("--rerun-steps", type=int, default=100)
    parser.add_argument("--no-auto-rerun-completeness", action="store_true")
    parser.add_argument("--target-label-id", type=int, default=TARGET_LABEL_ID)
    parser.add_argument("--bootstrap-samples", type=int, default=1000)
    parser.add_argument("--bootstrap-seed", type=int, default=42)
    parser.add_argument("--max-rows-per-lang", type=int, default=0)
    parser.add_argument("--spacy-batch-size", type=int, default=64)
    parser.add_argument("--progress-every", type=int, default=100)
    return parser.parse_args()


def normalize_text(text: object) -> str:
    value = "" if text is None else str(text)
    value = unicodedata.normalize("NFKC", value)
    return re.sub(r"\s+", " ", value).strip()


def source_text(text: object) -> str:
    if text is None or pd.isna(text):
        return ""
    return str(text)


def format_float(value: object, digits: int = 4) -> str:
    if value is None or value == "":
        return ""
    number = float(value)
    if math.isnan(number):
        return ""
    return f"{number:.{digits}f}"


def get_device(device_arg: str) -> torch.device:
    if device_arg == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("--device cuda requested, but torch.cuda.is_available() is False.")
        return torch.device("cuda")
    if device_arg == "cpu":
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_spacy_model(lang: str):
    if spacy is None:
        raise RuntimeError("spaCy is required for observed-edit plausibility.")
    model_name = SPACY_MODELS.get(lang)
    if model_name is None:
        raise ValueError(f"No spaCy model configured for language {lang!r}.")
    return spacy.load(model_name, disable=["parser", "ner"])


def load_classifier(model_id: str, device: torch.device, local_files_only: bool):
    if AutoTokenizer is None or AutoModelForSequenceClassification is None:
        raise RuntimeError("transformers is required for Integrated Gradients.")
    tokenizer = AutoTokenizer.from_pretrained(
        model_id,
        use_fast=True,
        local_files_only=local_files_only,
    )
    model = AutoModelForSequenceClassification.from_pretrained(
        model_id,
        local_files_only=local_files_only,
    )
    model.to(device)
    model.eval()
    return model, tokenizer


def is_evaluable_token(token) -> bool:
    text = token.text.strip()
    return bool(text) and not token.is_space and not token.is_punct and any(ch.isalnum() for ch in text)


def overlap_len(left_start: int, left_end: int, right_start: int, right_end: int) -> int:
    return max(0, min(left_end, right_end) - max(left_start, right_start))


def classify_event(row: pd.Series | dict[str, object]) -> str:
    event_type = normalize_text(row.get("event_type", ""))
    strategy = normalize_text(row.get("strategy", ""))
    if strategy in {"explicit_gloss", "phrase_expansion"} or event_type in EXPANSION_EVENT_TYPES:
        return "expanded"
    if strategy == "deletion" or event_type == "deletion":
        return "deleted"
    if strategy == "direct_substitution" or event_type in SUBSTITUTION_EVENT_TYPES:
        return "substituted"
    if event_type == "inflection_change" or strategy == "morphological_change":
        return "inflection_change"
    return "retained_or_other"


def label_priority(label: str) -> int:
    return EDIT_LABEL_PRIORITY.get(label, 0)


def compute_completeness_errors(
    subword_attributions: Iterable[float],
    input_logit: float,
    baseline_logit: float,
) -> tuple[float, float, float]:
    attribution_sum = float(np.sum(np.asarray(list(subword_attributions), dtype=float)))
    logit_delta = float(input_logit - baseline_logit)
    abs_error = abs(attribution_sum - logit_delta)
    rel_error = abs_error / max(abs(logit_delta), EPSILON)
    return abs_error, rel_error, attribution_sum


def average_precision(y_true: Iterable[int], y_score: Iterable[float]) -> float:
    labels = np.asarray(list(y_true), dtype=int)
    scores = np.asarray(list(y_score), dtype=float)
    if labels.size == 0:
        return math.nan
    if labels.sum() == 0:
        return 0.0
    return float(average_precision_score(labels, scores))


def bootstrap_pair_average_precision(
    pair_ids: Iterable[object],
    y_true: Iterable[int],
    y_score: Iterable[float],
    *,
    n_samples: int = 1000,
    seed: int = 42,
) -> tuple[float, float, list[float]]:
    frame = pd.DataFrame(
        {
            "pair_id": list(pair_ids),
            "y_true": list(y_true),
            "y_score": list(y_score),
        }
    )
    if frame.empty:
        return math.nan, math.nan, []

    grouped = [
        (
            group["y_true"].to_numpy(dtype=int),
            group["y_score"].to_numpy(dtype=float),
        )
        for _, group in frame.groupby("pair_id", sort=False)
    ]
    rng = np.random.default_rng(seed)
    boot_values: list[float] = []
    group_indices = np.arange(len(grouped))
    for _ in range(n_samples):
        sampled_indices = rng.choice(group_indices, size=len(grouped), replace=True)
        sampled_y = np.concatenate([grouped[idx][0] for idx in sampled_indices])
        sampled_scores = np.concatenate([grouped[idx][1] for idx in sampled_indices])
        boot_values.append(average_precision(sampled_y, sampled_scores))

    clean = np.asarray([value for value in boot_values if not math.isnan(value)], dtype=float)
    if clean.size == 0:
        return math.nan, math.nan, boot_values
    return float(np.percentile(clean, 2.5)), float(np.percentile(clean, 97.5)), boot_values


def validate_event_token_alignment(
    *,
    lang: str,
    source_row_id: int,
    doc,
    events: Iterable[pd.Series | dict[str, object]],
) -> None:
    for event in events:
        if pd.isna(event.get("wiki_token_idx")):
            continue
        token_idx = int(event.get("wiki_token_idx"))
        expected = str(event.get("wiki_token"))
        if token_idx < 0 or token_idx >= len(doc):
            raise ValueError(
                f"Token-label mismatch for {lang} source_row_id={source_row_id}: "
                f"event index {token_idx} is outside spaCy doc length {len(doc)}."
            )
        observed = doc[token_idx].text
        if observed != expected:
            raise ValueError(
                f"Token-label mismatch for {lang} source_row_id={source_row_id}: "
                f"event index {token_idx} expected {expected!r}, spaCy token is {observed!r}."
            )


def check_critical_inputs(
    project_root: Path,
    run_id: str,
    langs: list[str],
    input_dir: Path,
    morpholexical_dir: Path,
) -> None:
    missing = []
    for lang in langs:
        required = [
            input_dir / f"confident_wiki_complex_viki_simple_{lang}.csv",
            morpholexical_dir / f"morpholexical_events_{lang}.csv",
            morpholexical_dir / f"morpholexical_pair_summary_{lang}.csv",
            project_root / "runs" / run_id / lang / DEFAULT_ALIGNMENT_STAGE,
        ]
        for path in required:
            if not path.exists():
                missing.append(path)

    sentence_pairs_dir = project_root / "runs" / run_id / DEFAULT_SENTENCE_PAIRS_STAGE
    if not sentence_pairs_dir.exists():
        missing.append(sentence_pairs_dir)

    if missing:
        formatted = "\n".join(f"- {path}" for path in missing)
        raise FileNotFoundError(f"Critical input(s) missing; stopping before full run:\n{formatted}")


def load_language_pairs(input_dir: Path, morpholexical_dir: Path, lang: str, max_rows: int) -> pd.DataFrame:
    confident_path = input_dir / f"confident_wiki_complex_viki_simple_{lang}.csv"
    pair_summary_path = morpholexical_dir / f"morpholexical_pair_summary_{lang}.csv"
    confident = pd.read_csv(confident_path, encoding="utf-8-sig")
    pair_summary = pd.read_csv(pair_summary_path)
    metadata_cols = [
        "source_row_id",
        "is_sentence_1_to_1",
        "alignment_found",
        "doc_name",
        "filtered_line_in_path",
        "n_events",
        "n_deletions",
        "n_lexical_substitutions",
        "n_multi_target_expansions",
        "n_inflection_changes",
        "n_gloss_events",
    ]
    available_cols = [column for column in metadata_cols if column in pair_summary.columns]
    pairs = confident.merge(
        pair_summary[available_cols],
        on="source_row_id",
        how="left",
        validate="one_to_one",
    )
    pairs = pairs[
        (pd.to_numeric(pairs["is_sentence_1_to_1"], errors="coerce") == 1)
        & (pd.to_numeric(pairs["alignment_found"], errors="coerce") == 1)
    ].copy()
    if max_rows > 0:
        pairs = pairs.head(max_rows).copy()
    return pairs.reset_index(drop=True)


def load_edit_events(events_path: Path) -> tuple[dict[int, list[dict[str, object]]], dict[tuple[int, int], dict[str, object]]]:
    events = pd.read_csv(events_path, keep_default_na=False)
    events_by_pair: dict[int, list[dict[str, object]]] = defaultdict(list)
    labels: dict[tuple[int, int], dict[str, object]] = {}
    for _, row in events.iterrows():
        if normalize_text(row.get("wiki_token_idx", "")) == "":
            continue
        source_row_id = int(row["source_row_id"])
        token_idx = int(row["wiki_token_idx"])
        label = classify_event(row)
        event_record = {
            "source_row_id": source_row_id,
            "wiki_token_idx": token_idx,
            "wiki_token": str(row.get("wiki_token", "")),
            "event_type": normalize_text(row.get("event_type", "")),
            "strategy": normalize_text(row.get("strategy", "")),
            "edit_label": label,
        }
        events_by_pair[source_row_id].append(event_record)
        key = (source_row_id, token_idx)
        previous = labels.get(key, {"edit_label": "retained"})
        if label_priority(label) > label_priority(str(previous["edit_label"])):
            labels[key] = event_record
    return dict(events_by_pair), labels


def classifier_probability_and_logits(
    model,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    token_type_ids: torch.Tensor | None,
    target_label_id: int,
) -> tuple[float, float, list[float]]:
    kwargs = {"input_ids": input_ids, "attention_mask": attention_mask}
    if token_type_ids is not None:
        kwargs["token_type_ids"] = token_type_ids
    with torch.no_grad():
        logits = model(**kwargs).logits[0]
        probs = torch.softmax(logits, dim=-1)
    return (
        float(probs[target_label_id].detach().cpu()),
        float(logits[target_label_id].detach().cpu()),
        [float(value) for value in probs.detach().cpu().tolist()],
    )


def baseline_ids_from_input(tokenizer, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> tuple[torch.Tensor, list[int]]:
    special_mask = tokenizer.get_special_tokens_mask(
        input_ids[0].detach().cpu().tolist(),
        already_has_special_tokens=True,
    )
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.unk_token_id
    if pad_id is None:
        pad_id = 0

    baseline_ids = input_ids.clone()
    for idx, is_special in enumerate(special_mask):
        if is_special or int(attention_mask[0, idx]) == 0:
            continue
        baseline_ids[0, idx] = int(pad_id)
    return baseline_ids, special_mask


def integrated_gradients_attribution(
    text: str,
    model,
    tokenizer,
    device: torch.device,
    target_label_id: int,
    max_length: int,
    steps: int,
) -> dict[str, object]:
    if steps < 2:
        raise ValueError("IG trapezoidal integration requires at least two steps.")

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

    baseline_ids, special_mask = baseline_ids_from_input(tokenizer, input_ids, attention_mask)
    embedding_layer = model.get_input_embeddings()
    input_embeds = embedding_layer(input_ids)
    baseline_embeds = embedding_layer(baseline_ids)
    diff = input_embeds - baseline_embeds

    alphas = torch.linspace(0.0, 1.0, steps, device=device, dtype=input_embeds.dtype).view(steps, 1, 1)
    scaled_embeds = baseline_embeds + (alphas * diff)
    scaled_embeds.requires_grad_(True)
    repeated_attention_mask = attention_mask.repeat(steps, 1)
    kwargs = {
        "inputs_embeds": scaled_embeds,
        "attention_mask": repeated_attention_mask,
    }
    if token_type_ids is not None:
        kwargs["token_type_ids"] = token_type_ids.repeat(steps, 1)

    logits = model(**kwargs).logits[:, target_label_id]
    gradients = torch.autograd.grad(logits.sum(), scaled_embeds)[0]
    weights = torch.ones(steps, device=device, dtype=gradients.dtype)
    weights[0] = 0.5
    weights[-1] = 0.5
    integral_gradients = (gradients * weights.view(steps, 1, 1)).sum(dim=0) / float(steps - 1)
    attributions = (diff[0] * integral_gradients).sum(dim=-1)

    prob_complex, input_logit, probs = classifier_probability_and_logits(
        model=model,
        input_ids=input_ids,
        attention_mask=attention_mask,
        token_type_ids=token_type_ids,
        target_label_id=target_label_id,
    )
    _, baseline_logit, _ = classifier_probability_and_logits(
        model=model,
        input_ids=baseline_ids,
        attention_mask=attention_mask,
        token_type_ids=token_type_ids,
        target_label_id=target_label_id,
    )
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
        "completeness_abs_error": abs_error,
        "completeness_rel_error": rel_error,
        "is_truncated": int(is_truncated),
        "n_model_tokens": int(input_ids.shape[1]),
    }


def map_attributions_to_spacy_tokens(doc, attribution_result: dict[str, object]) -> dict[int, dict[str, object]]:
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
                "ig_score": score,
                "hf_pieces": " ".join(pieces),
                "token_in_model": 1,
            }
        else:
            mapped[token.i] = {
                "ig_score": math.nan,
                "hf_pieces": "",
                "token_in_model": 0,
            }
    return mapped


def validate_target_label_against_pipeline(
    *,
    model,
    tokenizer,
    device: torch.device,
    pairs: pd.DataFrame,
    target_label_id: int,
    max_length: int,
    sample_size: int = 3,
    tolerance: float = 1e-4,
) -> list[dict[str, object]]:
    rows = []
    for _, row in pairs.head(sample_size).iterrows():
        for side, text_col, stored_col in [
            ("wiki", "wiki_text", "wiki_prob_complex"),
            ("viki", "viki_text", "viki_prob_complex"),
        ]:
            encoded = tokenizer(
                source_text(row[text_col]),
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            encoded = {key: value.to(device) for key, value in encoded.items()}
            prob, _logit, probs = classifier_probability_and_logits(
                model=model,
                input_ids=encoded["input_ids"],
                attention_mask=encoded["attention_mask"],
                token_type_ids=encoded.get("token_type_ids"),
                target_label_id=target_label_id,
            )
            stored = float(row[stored_col])
            delta = abs(prob - stored)
            record = {
                "source_row_id": int(row["source_row_id"]),
                "side": side,
                "target_prob": prob,
                "stored_complex_prob": stored,
                "abs_delta": delta,
                "probabilities": probs,
            }
            rows.append(record)
            if delta > tolerance:
                raise RuntimeError(
                    f"Target label id {target_label_id} does not match pipeline complex probability: "
                    f"source_row_id={row['source_row_id']} side={side} model={prob:.6f} "
                    f"stored={stored:.6f} delta={delta:.6f}."
                )
    return rows


def model_id2label(model) -> dict[str, str]:
    id2label = getattr(getattr(model, "config", None), "id2label", {}) or {}
    return {str(key): str(value) for key, value in dict(id2label).items()}


def target_label_name(model, target_label_id: int) -> str:
    return model_id2label(model).get(str(target_label_id), f"LABEL_{target_label_id}")


def validate_target_label_same_model(
    *,
    model,
    tokenizer,
    device: torch.device,
    pairs: pd.DataFrame,
    target_label_id: int,
    max_length: int,
    sample_size: int = 3,
) -> list[dict[str, object]]:
    rows = []
    label_name = target_label_name(model, target_label_id)
    for _, row in pairs.head(sample_size).iterrows():
        side_records = []
        for side, text_col in [
            ("wiki", "wiki_text"),
            ("viki", "viki_text"),
        ]:
            encoded = tokenizer(
                source_text(row[text_col]),
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            encoded = {key: value.to(device) for key, value in encoded.items()}
            prob, logit, probs = classifier_probability_and_logits(
                model=model,
                input_ids=encoded["input_ids"],
                attention_mask=encoded["attention_mask"],
                token_type_ids=encoded.get("token_type_ids"),
                target_label_id=target_label_id,
            )
            side_records.append(
                {
                    "side": side,
                    "target_prob": prob,
                    "target_logit": logit,
                    "probabilities": probs,
                }
            )
        wiki_prob = float(side_records[0]["target_prob"])
        viki_prob = float(side_records[1]["target_prob"])
        rows.append(
            {
                "validation_mode": "same_model",
                "source_row_id": int(row["source_row_id"]),
                "target_label_id": int(target_label_id),
                "target_label_name": label_name,
                "wiki_target_prob": wiki_prob,
                "viki_target_prob": viki_prob,
                "wiki_minus_viki_target_prob": wiki_prob - viki_prob,
                "wiki_prob_gt_viki_prob": bool(wiki_prob > viki_prob),
                "side_records": side_records,
            }
        )
    return rows


def add_token_ranks(token_df: pd.DataFrame) -> pd.DataFrame:
    if token_df.empty:
        return token_df
    token_df = token_df.copy()
    token_df["language_ig_rank_desc"] = (
        token_df["ig_score"].rank(method="first", ascending=False).astype(int)
    )
    token_df["pair_ig_rank_desc"] = (
        token_df.groupby("source_row_id")["ig_score"].rank(method="first", ascending=False).astype(int)
    )
    return token_df.sort_values(["language_ig_rank_desc"]).reset_index(drop=True)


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
    ig_steps: int,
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
            print(f"[{lang}] IG {position:,}/{total:,} pairs at {ig_steps} steps ({elapsed:.1f}s)", flush=True)

        source_row_id = int(pair["source_row_id"])
        text = source_text(pair["wiki_text"])
        doc = docs[position - 1]
        pair_events = events_by_pair.get(source_row_id, [])
        validate_event_token_alignment(
            lang=lang,
            source_row_id=source_row_id,
            doc=doc,
            events=pair_events,
        )

        attribution_result = integrated_gradients_attribution(
            text=text,
            model=model,
            tokenizer=tokenizer,
            device=device,
            target_label_id=target_label_id,
            max_length=max_length,
            steps=ig_steps,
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
            "ig_completeness_abs_error": attribution_result["completeness_abs_error"],
            "ig_completeness_rel_error": attribution_result["completeness_rel_error"],
            "ig_steps": ig_steps,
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

        token_attributions = map_attributions_to_spacy_tokens(doc, attribution_result)
        missing_scores = [
            f"{token.i}:{token.text}"
            for token in evaluable_tokens
            if token.i not in token_attributions
            or int(token_attributions[token.i]["token_in_model"]) != 1
            or math.isnan(float(token_attributions[token.i]["ig_score"]))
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
                    "ig_score": attribution["ig_score"],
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

    token_df = add_token_ranks(pd.DataFrame(token_rows))
    return token_df, pd.DataFrame(pair_rows), pd.DataFrame(exclusion_rows)


def build_pr_curve_rows(lang: str, token_df: pd.DataFrame, prevalence: float) -> list[dict[str, object]]:
    if token_df.empty:
        return []
    y_true = token_df["h_i"].to_numpy(dtype=int)
    y_score = token_df["ig_score"].to_numpy(dtype=float)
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
    ig_steps: int,
    bootstrap_samples: int,
    bootstrap_seed: int,
    rerun_due_to_completeness: bool,
) -> tuple[dict[str, object], dict[str, object], list[dict[str, object]]]:
    y_true = token_df["h_i"].to_numpy(dtype=int) if not token_df.empty else np.asarray([], dtype=int)
    y_score = token_df["ig_score"].to_numpy(dtype=float) if not token_df.empty else np.asarray([], dtype=float)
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
        "ig_steps": ig_steps,
        "rerun_due_to_completeness": int(rerun_due_to_completeness),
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

    rel_errors = pd.to_numeric(pair_df.get("ig_completeness_rel_error", pd.Series(dtype=float)), errors="coerce")
    abs_errors = pd.to_numeric(pair_df.get("ig_completeness_abs_error", pd.Series(dtype=float)), errors="coerce")
    completeness_summary = {
        "language": lang,
        "ig_steps": ig_steps,
        "rerun_due_to_completeness": int(rerun_due_to_completeness),
        "evaluated_pairs": len(pair_df),
        "median_abs_error": float(abs_errors.median()) if len(abs_errors.dropna()) else math.nan,
        "p95_abs_error": float(abs_errors.quantile(0.95)) if len(abs_errors.dropna()) else math.nan,
        "max_abs_error": float(abs_errors.max()) if len(abs_errors.dropna()) else math.nan,
        "median_relative_error": float(rel_errors.median()) if len(rel_errors.dropna()) else math.nan,
        "p95_relative_error": float(rel_errors.quantile(0.95)) if len(rel_errors.dropna()) else math.nan,
        "max_relative_error": float(rel_errors.max()) if len(rel_errors.dropna()) else math.nan,
    }
    completeness_summary["passes_acceptance"] = int(
        not math.isnan(float(completeness_summary["median_relative_error"]))
        and float(completeness_summary["median_relative_error"]) <= COMPLETENESS_MEDIAN_REL_MAX
        and float(completeness_summary["p95_relative_error"]) <= COMPLETENESS_P95_REL_MAX
    )
    pr_rows = build_pr_curve_rows(lang, token_df, prevalence)
    return auprc_summary, completeness_summary, pr_rows


def completeness_failed(completeness_summary: dict[str, object]) -> bool:
    if math.isnan(float(completeness_summary["median_relative_error"])):
        return True
    return not bool(int(completeness_summary["passes_acceptance"]))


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


def macro_summary_row(summary_rows: list[dict[str, object]]) -> dict[str, object]:
    language_rows = [row for row in summary_rows if row.get("row_type") == "language"]
    numeric_cols = ["edit_prevalence", "auprc_ap", "auprc_ci_low", "auprc_ci_high"]
    row = {
        "row_type": "macro_unweighted_descriptive",
        "language": "macro_unweighted",
        "model_id": language_rows[0]["model_id"] if language_rows else "",
        "target_label_id": language_rows[0]["target_label_id"] if language_rows else "",
        "ig_steps": "",
        "rerun_due_to_completeness": "",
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


def package_versions() -> dict[str, str]:
    versions = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": getattr(torch, "__version__", ""),
        "cuda_available": str(torch.cuda.is_available()),
        "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "",
    }
    for module_name in ["transformers", "sklearn", "scipy", "spacy", "pandas", "numpy", "matplotlib"]:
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
    per_language_steps: dict[str, int],
    target_validation_rows: list[dict[str, object]],
    target_label_name_value: str,
    id2label: dict[str, str],
    environment: dict[str, str] | None = None,
) -> dict[str, object]:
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
        "baseline": "padding-token embeddings for non-special source tokens; special tokens preserved",
        "method": {
            "name": "manual Integrated Gradients over embedding inputs",
            "score_target": "raw complex-class logit",
            "score_sign": "signed",
            "max_length": args.max_length,
            "truncation": True,
            "baseline": (
                "padding-token embeddings for every attended non-special source token; "
                "special tokens and padding positions are preserved"
            ),
            "path": "straight line from baseline embeddings to input embeddings",
            "alpha_grid": (
                f"{args.ig_steps} evenly spaced points on the closed interval [0, 1], "
                "including both endpoints"
            ),
            "integration_rule": "trapezoidal rule over path gradients",
            "attribution_formula": (
                "(input_embedding - baseline_embedding) * integrated_gradient, "
                "summed over embedding dimensions"
            ),
            "alignment": "subword attributions summed into spaCy tokens by character-offset overlap",
            "evaluable_tokens": "exclude special, punctuation, and whitespace tokens",
        },
        "integration": {
            "method": "Integrated Gradients",
            "rule": "trapezoidal",
            "requested_steps": args.ig_steps,
            "rerun_steps": args.rerun_steps,
            "automatic_rerun_enabled": not args.no_auto_rerun_completeness,
            "per_language_final_steps": per_language_steps,
            "completeness_acceptance": {
                "median_relative_error_max": COMPLETENESS_MEDIAN_REL_MAX,
                "p95_relative_error_max": COMPLETENESS_P95_REL_MAX,
            },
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
        "environment": environment if environment is not None else package_versions(),
    }
    path.write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return config


def write_markdown_report(
    path: Path,
    summary_rows: list[dict[str, object]],
    completeness_rows: list[dict[str, object]],
    exclusion_rows: list[dict[str, object]],
    run_config: dict[str, object],
) -> None:
    language_rows = [row for row in summary_rows if row.get("row_type") == "language"]
    method = dict(run_config["method"])
    integration = dict(run_config["integration"])
    bootstrap = dict(run_config["bootstrap"])
    labels = dict(run_config["labels"])
    final_steps = dict(integration["per_language_final_steps"])
    final_steps_text = ", ".join(f"{lang}={steps}" for lang, steps in final_steps.items())
    acceptance = dict(integration["completeness_acceptance"])
    lines = [
        "# Integrated Gradients Observed-Edit Plausibility",
        "",
        "This analysis evaluates whether signed Integrated Gradients scores for the fixed "
        f"`{run_config['model_id']}` classifier prioritize observed source-token edits.",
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
        f"| Integration path | {method['path']} |",
        f"| Alpha grid | {method['alpha_grid']} |",
        f"| Numerical integration | {method['integration_rule']} |",
        f"| Final steps by language | `{final_steps_text}` |",
        f"| Attribution | {method['attribution_formula']} |",
        f"| Subword-to-token mapping | {method['alignment']} |",
        f"| Evaluated tokens | {method['evaluable_tokens']} |",
        (
            "| Completeness rerun | "
            f"`{integration['rerun_steps']}` points if median relative error exceeds "
            f"`{acceptance['median_relative_error_max']}` or P95 exceeds "
            f"`{acceptance['p95_relative_error_max']}`; automatic rerun "
            f"`{'enabled' if integration['automatic_rerun_enabled'] else 'disabled'}` |"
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
        "For each token, the reported score is the embedding displacement from the PAD baseline "
        "multiplied by the path-integrated gradient of the raw complex-class logit, then summed "
        "over embedding dimensions. Completeness is checked against the input-minus-baseline "
        "logit difference.",
        "",
        "## AUPRC/AP",
        "",
        "| Language | Pairs | Tokens | Positives | Prevalence | AP/AUPRC | 95% CI | Excluded pairs | IG steps |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in language_rows:
        lines.append(
            "| {language} | {pairs} | {tokens} | {positives} | {prevalence} | {ap} | [{low}, {high}] | {excluded} | {steps} |".format(
                language=row["language"],
                pairs=row["evaluated_pairs"],
                tokens=row["evaluable_tokens"],
                positives=row["positive_edit_tokens"],
                prevalence=format_float(row["edit_prevalence"], 4),
                ap=format_float(row["auprc_ap"], 4),
                low=format_float(row["auprc_ci_low"], 4),
                high=format_float(row["auprc_ci_high"], 4),
                excluded=row["excluded_pairs"],
                steps=int(float(row["ig_steps"])),
            )
        )
    macro = next((row for row in summary_rows if row.get("row_type") == "macro_unweighted_descriptive"), None)
    if macro:
        lines.extend(
            [
                "",
                "Macro-unweighted descriptive AP/AUPRC: `{}`.".format(format_float(macro["auprc_ap"], 4)),
            ]
        )
    lines.extend(
        [
            "",
            "## IG Completeness",
            "",
            "| Language | Median rel. error | P95 rel. error | Max rel. error | Median abs. error | P95 abs. error | Pass | Rerun |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in completeness_rows:
        lines.append(
            "| {language} | {median_rel} | {p95_rel} | {max_rel} | {median_abs} | {p95_abs} | {passed} | {rerun} |".format(
                language=row["language"],
                median_rel=format_float(row["median_relative_error"], 6),
                p95_rel=format_float(row["p95_relative_error"], 6),
                max_rel=format_float(row["max_relative_error"], 6),
                median_abs=format_float(row["median_abs_error"], 6),
                p95_abs=format_float(row["p95_abs_error"], 6),
                passed="yes" if int(row["passes_acceptance"]) else "no",
                rerun="yes" if int(row["rerun_due_to_completeness"]) else "no",
            )
        )
    lines.extend(["", "## Exclusions", ""])
    if exclusion_rows:
        exclusion_df = pd.DataFrame(exclusion_rows)
        grouped = exclusion_df.groupby(["language", "reason"]).size().reset_index(name="count")
        lines.extend(
            [
                "| Language | Reason | Pairs |",
                "|---|---|---:|",
            ]
        )
        for row in grouped.to_dict("records"):
            lines.append(f"| {row['language']} | {row['reason']} | {row['count']} |")
    else:
        lines.append("No pair exclusions were recorded.")
    lines.extend(
        [
            "",
            "## Output Files",
            "",
            "- `token_attributions_ig_<lang>.csv`: token-level signed IG scores and observed edit labels.",
            "- `pair_metrics_ig_<lang>.csv`: pair-level token counts and IG completeness diagnostics.",
            "- `exclusions_ig_<lang>.csv`: excluded pair records and reasons.",
            "- `pr_curve_ig_<lang>.csv`: precision-recall curve points and prevalence.",
            "- `auprc_summary_ig.csv`: AP/AUPRC, prevalence, counts, and pair-bootstrap confidence intervals.",
            "- `ig_completeness_summary.csv`: completeness error summaries.",
            "- `fig_pr_curves_ig.pdf`: five-panel IG-only PR figure.",
            "- `run_config_ig.json`: configuration and package versions.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_plot(output_dir: Path, langs: list[str]) -> None:
    try:
        from .plot_pr_curves import plot_pr_curves
    except ImportError:
        return
    plot_pr_curves(
        output_dir=output_dir,
        langs=langs,
        output_path=output_dir / "fig_pr_curves_ig.pdf",
    )


def main() -> None:
    args = parse_args()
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
        else input_dir / DEFAULT_OUTPUT_RELATIVE
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    check_critical_inputs(project_root, args.run_id, args.langs, input_dir, morpholexical_dir)

    device = get_device(args.device)
    print(
        f"Observed-edit plausibility | model={args.model_id} target_label_id={args.target_label_id} "
        f"device={device} requested_ig_steps={args.ig_steps}",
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
    all_completeness_rows: list[dict[str, object]] = []
    all_exclusion_rows: list[dict[str, object]] = []
    per_language_steps: dict[str, int] = {}

    for lang in args.langs:
        confident_path = input_dir / f"confident_wiki_complex_viki_simple_{lang}.csv"
        source_confident_pairs = len(pd.read_csv(confident_path, encoding="utf-8-sig"))
        pairs = load_language_pairs(input_dir, morpholexical_dir, lang, args.max_rows_per_lang)
        events_by_pair, edit_labels = load_edit_events(
            morpholexical_dir / f"morpholexical_events_{lang}.csv"
        )
        nlp = load_spacy_model(lang)

        rerun_due_to_completeness = False
        final_steps = args.ig_steps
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
            ig_steps=final_steps,
            spacy_batch_size=args.spacy_batch_size,
            progress_every=args.progress_every,
        )
        summary, completeness, pr_rows = summarize_language_metrics(
            lang=lang,
            source_confident_pairs=source_confident_pairs,
            token_df=token_df,
            pair_df=pair_df,
            exclusion_df=exclusion_df,
            model_id=args.model_id,
            target_label_id=args.target_label_id,
            ig_steps=final_steps,
            bootstrap_samples=args.bootstrap_samples,
            bootstrap_seed=args.bootstrap_seed,
            rerun_due_to_completeness=rerun_due_to_completeness,
        )
        if (
            completeness_failed(completeness)
            and not args.no_auto_rerun_completeness
            and args.rerun_steps > args.ig_steps
        ):
            print(
                f"[{lang}] completeness failed at {args.ig_steps} steps; rerunning with {args.rerun_steps} steps.",
                flush=True,
            )
            rerun_due_to_completeness = True
            final_steps = args.rerun_steps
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
                ig_steps=final_steps,
                spacy_batch_size=args.spacy_batch_size,
                progress_every=args.progress_every,
            )
            summary, completeness, pr_rows = summarize_language_metrics(
                lang=lang,
                source_confident_pairs=source_confident_pairs,
                token_df=token_df,
                pair_df=pair_df,
                exclusion_df=exclusion_df,
                model_id=args.model_id,
                target_label_id=args.target_label_id,
                ig_steps=final_steps,
                bootstrap_samples=args.bootstrap_samples,
                bootstrap_seed=args.bootstrap_seed,
                rerun_due_to_completeness=rerun_due_to_completeness,
            )

        per_language_steps[lang] = final_steps
        write_csv(output_dir / f"token_attributions_ig_{lang}.csv", token_df)
        write_csv(output_dir / f"pair_metrics_ig_{lang}.csv", pair_df)
        write_csv(output_dir / f"exclusions_ig_{lang}.csv", exclusion_df)
        write_csv(output_dir / f"pr_curve_ig_{lang}.csv", pr_rows)
        all_summary_rows.append(summary)
        all_completeness_rows.append(completeness)
        if not exclusion_df.empty:
            all_exclusion_rows.extend(exclusion_df.to_dict("records"))
        print(
            f"[{lang}] pairs={summary['evaluated_pairs']:,} tokens={summary['evaluable_tokens']:,} "
            f"positives={summary['positive_edit_tokens']:,} AP={summary['auprc_ap']:.4f} "
            f"CI=[{summary['auprc_ci_low']:.4f}, {summary['auprc_ci_high']:.4f}] "
            f"median_rel={completeness['median_relative_error']:.6f} "
            f"p95_rel={completeness['p95_relative_error']:.6f}",
            flush=True,
        )

    all_summary_rows.append(macro_summary_row(all_summary_rows))
    write_csv(output_dir / "auprc_summary_ig.csv", all_summary_rows)
    write_csv(output_dir / "ig_completeness_summary.csv", all_completeness_rows)
    write_csv(output_dir / "exclusions_summary_ig.csv", all_exclusion_rows)
    run_config = write_run_config(
        output_dir / "run_config_ig.json",
        args=args,
        output_dir=output_dir,
        per_language_steps=per_language_steps,
        target_validation_rows=target_validation_rows,
        target_label_name_value=label_name,
        id2label=id2label,
    )
    write_markdown_report(
        output_dir / "ig_plausibility_report.md",
        all_summary_rows,
        all_completeness_rows,
        all_exclusion_rows,
        run_config,
    )
    write_plot(output_dir, args.langs)
    print(f"Saved observed-edit plausibility outputs to: {output_dir}", flush=True)


if __name__ == "__main__":
    main()
