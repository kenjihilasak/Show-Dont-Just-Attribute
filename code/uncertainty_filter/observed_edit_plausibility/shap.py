#!/usr/bin/env python3
"""Observed-edit plausibility via SHAP and edit-label AUPRC for English."""

from __future__ import annotations

import argparse
import csv
import importlib
import json
import math
import os
import platform
import sys
import time
from pathlib import Path
from typing import Iterable, Sequence

os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import precision_recall_curve

try:
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, pipeline
    from transformers.utils import logging as hf_logging

    hf_logging.set_verbosity_error()
except ImportError:  # pragma: no cover - handled at runtime.
    AutoModelForSequenceClassification = None
    AutoTokenizer = None
    pipeline = None

from .common import (
    DEFAULT_MODEL_ID,
    DEFAULT_RUN_ID,
    POSITIVE_EDIT_LABELS,
    SPACY_MODELS,
    average_precision,
    bootstrap_pair_average_precision,
    check_critical_inputs,
    format_float,
    get_device,
    is_evaluable_token,
    load_edit_events,
    load_language_pairs,
    load_spacy_model,
    overlap_len,
    source_text,
    validate_event_token_alignment,
)


DEFAULT_OUTPUT_RELATIVE = Path("observed_edit_plausibility") / "methods" / "shap"
DEFAULT_LOGIT_OUTPUT_RELATIVE = Path("observed_edit_plausibility") / "methods" / "shap_logit"
TARGET_LABEL_ID = 1


def parse_args() -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parents[3]
    parser = argparse.ArgumentParser(
        description=(
            "Run SHAP observed-edit plausibility over the fixed complexity classifier "
            "using the same edit labels and spaCy-token alignment protocol as IG."
        )
    )
    parser.add_argument("--project-root", type=Path, default=repo_root)
    parser.add_argument("--run-id", default=DEFAULT_RUN_ID)
    parser.add_argument("--lang", default="en")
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
    parser.add_argument("--target-label-id", type=int, default=TARGET_LABEL_ID)
    parser.add_argument("--bootstrap-samples", type=int, default=1000)
    parser.add_argument("--bootstrap-seed", type=int, default=42)
    parser.add_argument("--max-pairs", type=int, default=0)
    parser.add_argument("--spacy-batch-size", type=int, default=64)
    parser.add_argument("--progress-every", type=int, default=25)
    parser.add_argument(
        "--output-space",
        choices=["prob", "logit"],
        default="prob",
        help=(
            "prob explains the pipeline class probability (original configuration). "
            "logit explains the raw classifier logits, matching the IG target, with the "
            "same shap.maskers.Text(tokenizer) masker SHAP infers for the pipeline."
        ),
    )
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


def package_versions() -> dict[str, str]:
    versions = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": getattr(torch, "__version__", ""),
        "cuda_available": str(torch.cuda.is_available()),
        "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "",
    }
    for module_name in ["transformers", "shap", "sklearn", "scipy", "spacy", "pandas", "numpy"]:
        try:
            module = importlib.import_module(module_name)
            versions[module_name] = str(getattr(module, "__version__", ""))
        except Exception as exc:  # pragma: no cover - diagnostic only.
            versions[module_name] = f"ERROR: {exc}"
    return versions


def pipeline_device_index(device: torch.device) -> int:
    return 0 if device.type == "cuda" else -1


def load_classifier_pipeline(
    *,
    model_id: str,
    device: torch.device,
    local_files_only: bool,
    max_length: int,
):
    if AutoTokenizer is None or AutoModelForSequenceClassification is None or pipeline is None:
        raise RuntimeError("transformers is required for SHAP plausibility.")
    tokenizer = AutoTokenizer.from_pretrained(
        model_id,
        use_fast=True,
        local_files_only=local_files_only,
    )
    model = AutoModelForSequenceClassification.from_pretrained(
        model_id,
        local_files_only=local_files_only,
    )
    if not tokenizer.is_fast:
        raise RuntimeError("A fast tokenizer is required so token offsets can be audited.")

    pipe_kwargs = {
        "task": "text-classification",
        "model": model,
        "tokenizer": tokenizer,
        "device": pipeline_device_index(device),
        "truncation": True,
        "max_length": max_length,
    }
    try:
        classifier_pipeline = pipeline(return_all_scores=True, **pipe_kwargs)
    except TypeError:
        classifier_pipeline = pipeline(top_k=None, **pipe_kwargs)

    # SHAP calls the pipeline directly, so keep truncation/all-score behavior attached
    # to the pipeline object instead of relying only on call-site kwargs.
    if hasattr(classifier_pipeline, "_preprocess_params"):
        classifier_pipeline._preprocess_params["truncation"] = True
        classifier_pipeline._preprocess_params["max_length"] = max_length
    if hasattr(classifier_pipeline, "_postprocess_params"):
        classifier_pipeline._postprocess_params.pop("return_all_scores", None)
        classifier_pipeline._postprocess_params["top_k"] = None
    return classifier_pipeline, tokenizer, model


def build_shap_explainer(classifier_pipeline):
    try:
        import shap
    except ImportError as exc:  # pragma: no cover - handled at runtime.
        raise RuntimeError("shap is required for SHAP plausibility.") from exc
    return shap.Explainer(classifier_pipeline)


def build_logit_shap_explainer(*, model, tokenizer, device: torch.device, max_length: int):
    """Partition SHAP over raw logits with the masker SHAP infers for the pipeline."""
    try:
        import shap
    except ImportError as exc:  # pragma: no cover - handled at runtime.
        raise RuntimeError("shap is required for SHAP plausibility.") from exc

    model = model.to(device).eval()
    n_labels = int(model.config.num_labels)
    output_names = [model.config.id2label[i] for i in range(n_labels)]

    def raw_logits(texts) -> np.ndarray:
        encoded = tokenizer(
            [str(text) for text in texts],
            truncation=True,
            max_length=max_length,
            padding=True,
            return_tensors="pt",
        ).to(device)
        with torch.no_grad():
            return model(**encoded).logits.float().cpu().numpy()

    return shap.Explainer(raw_logits, shap.maskers.Text(tokenizer), output_names=output_names)


def label_name_for_id(model, target_label_id: int) -> str:
    id2label = getattr(getattr(model, "config", None), "id2label", {}) or {}
    return str(id2label.get(target_label_id, f"LABEL_{target_label_id}"))


def model_id2label(model) -> dict[str, str]:
    id2label = getattr(getattr(model, "config", None), "id2label", {}) or {}
    return {str(key): str(value) for key, value in dict(id2label).items()}


def _as_single_example_array(value: object) -> np.ndarray:
    array = np.asarray(value, dtype=object)
    if array.ndim >= 2 and array.shape[0] == 1:
        array = array[0]
    return array


def _flatten_segments(data: object) -> list[str]:
    array = _as_single_example_array(data)
    if array.ndim == 0:
        return [str(array.item())]
    return [str(item) for item in array.reshape(-1).tolist()]


def _resolve_output_index(
    output_names: object,
    *,
    target_label_id: int,
    target_label_name: str,
    n_outputs: int,
) -> int:
    names_array = np.asarray(output_names, dtype=object) if output_names is not None else np.asarray([])
    if names_array.ndim >= 2 and names_array.shape[0] == 1:
        names_array = names_array[0]
    names = [str(item) for item in names_array.reshape(-1).tolist()]
    if target_label_name in names:
        return names.index(target_label_name)
    label_alias = f"LABEL_{target_label_id}"
    if label_alias in names:
        return names.index(label_alias)
    if target_label_id < n_outputs:
        return target_label_id
    raise ValueError(
        f"Cannot resolve target label id {target_label_id} from SHAP outputs "
        f"{names or '<no output names>'}."
    )


def extract_target_class_shap_values(
    explanation,
    *,
    target_label_id: int,
    target_label_name: str,
) -> tuple[list[str], np.ndarray, int]:
    """Return SHAP text segments and signed scores for one output class."""

    values = np.asarray(explanation.values, dtype=float)
    if values.ndim == 3:
        if values.shape[0] != 1:
            raise ValueError(f"Expected one explained sentence, got SHAP shape {values.shape}.")
        values = values[0]
    if values.ndim != 2:
        raise ValueError(f"Expected SHAP values shaped tokens x outputs, got {values.shape}.")

    segments = _flatten_segments(explanation.data)
    if values.shape[0] == len(segments):
        n_outputs = values.shape[1]
        output_index = _resolve_output_index(
            getattr(explanation, "output_names", None),
            target_label_id=target_label_id,
            target_label_name=target_label_name,
            n_outputs=n_outputs,
        )
        scores = values[:, output_index]
    elif values.shape[1] == len(segments):
        n_outputs = values.shape[0]
        output_index = _resolve_output_index(
            getattr(explanation, "output_names", None),
            target_label_id=target_label_id,
            target_label_name=target_label_name,
            n_outputs=n_outputs,
        )
        scores = values[output_index, :]
    else:
        raise ValueError(
            f"SHAP segment/value mismatch: {len(segments)} segments vs value shape {values.shape}."
        )
    return segments, np.asarray(scores, dtype=float), output_index


def reconstruct_segment_offsets(text: str, segments: Sequence[str]) -> list[tuple[int, int]]:
    """Reconstruct monotonic character offsets for SHAP text segments."""

    offsets: list[tuple[int, int]] = []
    cursor = 0
    for segment in segments:
        if segment == "":
            offsets.append((cursor, cursor))
            continue
        start = text.find(segment, cursor)
        if start < 0:
            compact = segment.strip()
            if compact and compact != segment:
                start = text.find(compact, cursor)
                segment = compact
        if start < 0:
            raise ValueError(
                f"Cannot map SHAP segment {segment!r} to source text after char {cursor}."
            )
        end = start + len(segment)
        offsets.append((start, end))
        cursor = end
    return offsets


def tokenizer_is_truncated(text: str, tokenizer, max_length: int) -> tuple[bool, int, int]:
    encoded = tokenizer(
        text,
        truncation=True,
        max_length=max_length,
        return_offsets_mapping=True,
    )
    offsets = encoded["offset_mapping"]
    max_offset_end = max((int(end) for start, end in offsets if int(end) > int(start)), default=0)
    return max_offset_end < len(text.rstrip()), max_offset_end, len(text.rstrip())


def map_shap_segments_to_spacy_tokens(
    doc,
    *,
    segments: Sequence[str],
    offsets: Sequence[tuple[int, int]],
    scores: Sequence[float],
) -> dict[int, dict[str, object]]:
    mapped: dict[int, dict[str, object]] = {}
    for token in doc:
        if not is_evaluable_token(token):
            continue
        token_start = token.idx
        token_end = token.idx + len(token.text)
        pieces = []
        score = 0.0
        for segment, (start, end), shap_score in zip(segments, offsets, scores, strict=False):
            if end <= start:
                continue
            overlap = overlap_len(token_start, token_end, int(start), int(end))
            if overlap <= 0:
                continue
            score += float(shap_score)
            pieces.append(str(segment))
        if pieces:
            mapped[token.i] = {
                "shap_score": score,
                "shap_segments": " ".join(pieces),
                "token_in_model": 1,
            }
        else:
            mapped[token.i] = {
                "shap_score": math.nan,
                "shap_segments": "",
                "token_in_model": 0,
            }
    return mapped


def add_shap_token_ranks(token_df: pd.DataFrame) -> pd.DataFrame:
    if token_df.empty:
        return token_df
    token_df = token_df.copy()
    token_df["language_shap_rank_desc"] = (
        token_df["shap_score"].rank(method="first", ascending=False).astype(int)
    )
    token_df["pair_shap_rank_desc"] = (
        token_df.groupby("source_row_id")["shap_score"].rank(method="first", ascending=False).astype(int)
    )
    return token_df.sort_values(["language_shap_rank_desc"]).reset_index(drop=True)


def _flatten_pipeline_output(output: object) -> list[dict[str, object]]:
    current = output
    while isinstance(current, list) and len(current) == 1 and isinstance(current[0], list):
        current = current[0]
    if isinstance(current, list) and all(isinstance(item, dict) for item in current):
        return current
    raise ValueError(f"Unexpected text-classification pipeline output: {output!r}")


def pipeline_target_probability(
    classifier_pipeline,
    text: str,
    *,
    target_label_id: int,
    target_label_name: str,
    max_length: int,
) -> tuple[float, list[dict[str, object]]]:
    try:
        output = classifier_pipeline(
            text,
            truncation=True,
            max_length=max_length,
            return_all_scores=True,
        )
    except TypeError as exc:
        if "return_all_scores" not in str(exc):
            raise
        output = classifier_pipeline(
            text,
            truncation=True,
            max_length=max_length,
            top_k=None,
        )
    rows = _flatten_pipeline_output(output)
    for row in rows:
        if str(row.get("label")) == target_label_name:
            return float(row["score"]), rows
    if target_label_id < len(rows):
        return float(rows[target_label_id]["score"]), rows
    raise ValueError(f"Target label {target_label_name!r} not found in pipeline output {rows!r}.")


def validate_pipeline_target_against_stored_probabilities(
    *,
    classifier_pipeline,
    pairs: pd.DataFrame,
    target_label_id: int,
    target_label_name: str,
    max_length: int,
    sample_size: int = 3,
    tolerance: float = 1e-4,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for _, pair in pairs.head(sample_size).iterrows():
        for side, text_col, stored_col in [
            ("wiki", "wiki_text", "wiki_prob_complex"),
            ("viki", "viki_text", "viki_prob_complex"),
        ]:
            prob, raw_output = pipeline_target_probability(
                classifier_pipeline,
                source_text(pair[text_col]),
                target_label_id=target_label_id,
                target_label_name=target_label_name,
                max_length=max_length,
            )
            stored = float(pair[stored_col])
            delta = abs(prob - stored)
            record = {
                "source_row_id": int(pair["source_row_id"]),
                "side": side,
                "target_prob": prob,
                "stored_complex_prob": stored,
                "abs_delta": delta,
                "pipeline_output": raw_output,
            }
            rows.append(record)
            if delta > tolerance:
                raise RuntimeError(
                    f"Target label id {target_label_id} does not match stored complex probability: "
                    f"source_row_id={pair['source_row_id']} side={side} pipeline={prob:.6f} "
                    f"stored={stored:.6f} delta={delta:.6f}."
                )
    return rows


def validate_pipeline_target_same_model(
    *,
    classifier_pipeline,
    pairs: pd.DataFrame,
    target_label_id: int,
    target_label_name: str,
    max_length: int,
    sample_size: int = 3,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for _, pair in pairs.head(sample_size).iterrows():
        side_records = []
        for side, text_col in [
            ("wiki", "wiki_text"),
            ("viki", "viki_text"),
        ]:
            prob, raw_output = pipeline_target_probability(
                classifier_pipeline,
                source_text(pair[text_col]),
                target_label_id=target_label_id,
                target_label_name=target_label_name,
                max_length=max_length,
            )
            side_records.append(
                {
                    "side": side,
                    "target_prob": prob,
                    "pipeline_output": raw_output,
                }
            )
        wiki_prob = float(side_records[0]["target_prob"])
        viki_prob = float(side_records[1]["target_prob"])
        rows.append(
            {
                "validation_mode": "same_model",
                "source_row_id": int(pair["source_row_id"]),
                "target_label_id": int(target_label_id),
                "target_label_name": target_label_name,
                "wiki_target_prob": wiki_prob,
                "viki_target_prob": viki_prob,
                "wiki_minus_viki_target_prob": wiki_prob - viki_prob,
                "wiki_prob_gt_viki_prob": bool(wiki_prob > viki_prob),
                "side_records": side_records,
            }
        )
    return rows


def explain_sentence_shap(
    *,
    text: str,
    explainer,
    target_label_id: int,
    target_label_name: str,
) -> dict[str, object]:
    explanation = explainer([text])
    segments, scores, output_index = extract_target_class_shap_values(
        explanation,
        target_label_id=target_label_id,
        target_label_name=target_label_name,
    )
    offsets = reconstruct_segment_offsets(text, segments)
    max_offset_end = max((end for start, end in offsets if end > start), default=0)
    if max_offset_end < len(text.rstrip()):
        raise ValueError(
            f"SHAP segments cover chars through {max_offset_end}, but text length is {len(text.rstrip())}."
        )
    return {
        "segments": segments,
        "scores": scores,
        "offsets": offsets,
        "target_output_index": output_index,
        "n_shap_segments": len(segments),
    }


def analyze_language(
    *,
    lang: str,
    pairs: pd.DataFrame,
    events_by_pair: dict[int, list[dict[str, object]]],
    edit_labels: dict[tuple[int, int], dict[str, object]],
    nlp,
    classifier_pipeline,
    tokenizer,
    explainer,
    target_label_id: int,
    target_label_name: str,
    max_length: int,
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
            print(f"[{lang}] SHAP {position:,}/{total:,} pairs ({elapsed:.1f}s)", flush=True)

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
        evaluable_tokens = [token for token in doc if is_evaluable_token(token)]

        try:
            prob_complex, all_pipeline_scores = pipeline_target_probability(
                classifier_pipeline,
                text,
                target_label_id=target_label_id,
                target_label_name=target_label_name,
                max_length=max_length,
            )
        except Exception as exc:
            prob_complex = math.nan
            all_pipeline_scores = []
            prob_error = repr(exc)
        else:
            prob_error = ""

        base_pair_info = {
            "language": lang,
            "source_row_id": source_row_id,
            "num_doc": int(pair["num_doc"]),
            "doc_name": pair.get("doc_name", ""),
            "filtered_line_in_path": pair.get("filtered_line_in_path", ""),
            "wiki_prob_complex_filter": pair.get("wiki_prob_complex", math.nan),
            "wiki_prob_complex_pipeline": prob_complex,
            "pipeline_scores": json.dumps(all_pipeline_scores, ensure_ascii=False),
            "pipeline_probability_error": prob_error,
            "target_label_id": target_label_id,
            "target_label_name": target_label_name,
            "wiki_text": pair["wiki_text"],
            "viki_text": pair["viki_text"],
        }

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

        is_truncated, max_offset_end, stripped_len = tokenizer_is_truncated(text, tokenizer, max_length)
        if is_truncated:
            exclusion_rows.append(
                {
                    **base_pair_info,
                    "reason": "truncated_for_xai",
                    "n_evaluable_tokens": len(evaluable_tokens),
                    "details": f"Tokenizer offsets cover chars through {max_offset_end}; text length is {stripped_len}.",
                }
            )
            continue

        try:
            shap_result = explain_sentence_shap(
                text=text,
                explainer=explainer,
                target_label_id=target_label_id,
                target_label_name=target_label_name,
            )
        except Exception as exc:
            reason = "shap_tokenization_mismatch" if isinstance(exc, ValueError) else "shap_internal_error"
            exclusion_rows.append(
                {
                    **base_pair_info,
                    "reason": reason,
                    "n_evaluable_tokens": len(evaluable_tokens),
                    "details": repr(exc),
                }
            )
            continue

        token_attributions = map_shap_segments_to_spacy_tokens(
            doc,
            segments=shap_result["segments"],
            offsets=shap_result["offsets"],
            scores=shap_result["scores"],
        )
        missing_scores = [
            f"{token.i}:{token.text}"
            for token in evaluable_tokens
            if token.i not in token_attributions
            or int(token_attributions[token.i]["token_in_model"]) != 1
            or math.isnan(float(token_attributions[token.i]["shap_score"]))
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
                    "shap_segments": attribution["shap_segments"],
                    "token_in_model": attribution["token_in_model"],
                    "shap_score": attribution["shap_score"],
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
                "target_output_index": shap_result["target_output_index"],
                "n_shap_segments": shap_result["n_shap_segments"],
            }
        )

    token_df = add_shap_token_ranks(pd.DataFrame(token_rows))
    return token_df, pd.DataFrame(pair_rows), pd.DataFrame(exclusion_rows)


def build_pr_curve_rows(lang: str, token_df: pd.DataFrame, prevalence: float) -> list[dict[str, object]]:
    if token_df.empty:
        return []
    y_true = token_df["h_i"].to_numpy(dtype=int)
    y_score = token_df["shap_score"].to_numpy(dtype=float)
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
    target_label_name: str,
    bootstrap_samples: int,
    bootstrap_seed: int,
) -> tuple[dict[str, object], list[dict[str, object]]]:
    y_true = token_df["h_i"].to_numpy(dtype=int) if not token_df.empty else np.asarray([], dtype=int)
    y_score = token_df["shap_score"].to_numpy(dtype=float) if not token_df.empty else np.asarray([], dtype=float)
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
        "target_label_name": target_label_name,
        "score_target": "text-classification pipeline score/probability",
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
    return auprc_summary, build_pr_curve_rows(lang, token_df, prevalence)


def write_run_config(
    path: Path,
    *,
    args: argparse.Namespace,
    output_dir: Path,
    target_validation_rows: list[dict[str, object]],
    target_label_name: str,
    id2label: dict[str, str],
    environment: dict[str, str] | None = None,
) -> dict[str, object]:
    config = {
        "run_id": args.run_id,
        "project_root": str(args.project_root.resolve()),
        "output_dir": str(output_dir.resolve()),
        "language": args.lang,
        "model_id": args.model_id,
        "target_label_id": args.target_label_id,
        "target_label_name": target_label_name,
        "model_id2label": id2label,
        "validation_mode": args.validation_mode,
        "target_label_validation": target_validation_rows,
        "output_space": args.output_space,
        "method": {
            "name": "SHAP PartitionExplainer via shap.Explainer(text-classification pipeline)",
            "explainer_construction": "shap.Explainer(classifier_pipeline)",
            "algorithm": "automatically selected PartitionExplainer; no algorithm argument supplied",
            "score_target": "pipeline class score/probability, not the raw complex logit",
            "score_sign": "signed",
            "pipeline_outputs": "scores/probabilities for all classifier labels",
            "max_length": args.max_length,
            "truncation": True,
            "masker_and_baseline": (
                "inferred by SHAP from the Hugging Face pipeline/tokenizer; "
                "no explicit masker or custom baseline supplied"
            ),
            "max_evals": "SHAP library default; no max_evals argument supplied",
            "alignment": "SHAP text segments reconstructed to character offsets and summed into spaCy tokens by overlap",
            "evaluable_tokens": "exclude special, punctuation, and whitespace tokens",
            "mismatch_policy": "exclude sentence and log reason; token-label index/text mismatches raise explicitly",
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
    if getattr(args, "output_space", "prob") == "logit":
        config["method"].update(
            {
                "name": "SHAP PartitionExplainer over raw classifier logits",
                "explainer_construction": "shap.Explainer(raw_logits_fn, shap.maskers.Text(tokenizer), output_names=id2label)",
                "score_target": "raw complex-class logit, matching the IG target",
                "pipeline_outputs": "raw logits for all classifier labels",
                "masker_and_baseline": (
                    "shap.maskers.Text(tokenizer) with defaults, the same masker SHAP infers "
                    "for a text-classification pipeline"
                ),
            }
        )
    path.write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return config


def write_markdown_report(
    path: Path,
    *,
    summary_row: dict[str, object],
    exclusion_rows: list[dict[str, object]],
    run_config: dict[str, object],
) -> None:
    method = dict(run_config["method"])
    bootstrap = dict(run_config["bootstrap"])
    labels = dict(run_config["labels"])
    environment = dict(run_config["environment"])
    lang = str(summary_row["language"])
    lines = [
        "# SHAP Observed-Edit Plausibility",
        "",
        "This analysis evaluates whether signed SHAP scores for the fixed "
        f"`{run_config['model_id']}` text-classification pipeline prioritize "
        f"observed source-token edits in `{lang}` 1-to-1 pairs.",
        "",
        "SHAP scores here explain the pipeline class score/probability for `complex`, not the raw logit. "
        "Positive labels are source tokens deleted, substituted, or expanded in the alignment-induced "
        "morpholexical events; these are observed edit targets, not exhaustive human rationales.",
        "",
        "## Method Configuration",
        "",
        "| Parameter | Value used |",
        "|---|---|",
        f"| Implementation | {method['name']} |",
        f"| Explainer construction | `{method['explainer_construction']}` |",
        f"| Algorithm selection | {method['algorithm']} |",
        (
            f"| Explained output | {method['score_target']}; target label "
            f"`{run_config['target_label_id']}` (`{run_config['target_label_name']}`) |"
        ),
        f"| Pipeline output | {method['pipeline_outputs']} |",
        f"| Attribution sign | {method['score_sign']} scores (no absolute-value transform) |",
        f"| Tokenization | truncation enabled; maximum sequence length `{method['max_length']}` |",
        f"| Masker/baseline | {method['masker_and_baseline']} |",
        f"| Evaluation budget | {method['max_evals']} |",
        f"| SHAP version | `{environment.get('shap', '')}` |",
        f"| Segment-to-token mapping | {method['alignment']} |",
        f"| Evaluated tokens | {method['evaluable_tokens']} |",
        f"| Mismatch policy | {method['mismatch_policy']} |",
        (
            f"| Observed-edit labels | positive: `{', '.join(labels['positive_h_i_1'])}`; "
            f"negative: `{', '.join(labels['negative_h_i_0'])}` |"
        ),
        (
            f"| Confidence interval | `{bootstrap['samples']}` sentence-pair bootstrap samples; "
            f"seed `{bootstrap['seed']}` |"
        ),
        "",
        "No explicit SHAP masker, baseline, algorithm, or `max_evals` value was passed. Those "
        "choices therefore follow the behavior of the recorded SHAP version and the Hugging Face "
        "pipeline/tokenizer. This differs from IG and GradientSHAP, which use an explicit PAD "
        "embedding baseline and explain the raw complex-class logit.",
        "",
        "## AUPRC/AP",
        "",
        "| Language | Pairs | Tokens | Positives | Prevalence | AP/AUPRC | 95% CI | Excluded pairs |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        "| {language} | {pairs} | {tokens} | {positives} | {prevalence} | {ap} | [{low}, {high}] | {excluded} |".format(
            language=summary_row["language"],
            pairs=summary_row["evaluated_pairs"],
            tokens=summary_row["evaluable_tokens"],
            positives=summary_row["positive_edit_tokens"],
            prevalence=format_float(summary_row["edit_prevalence"], 4),
            ap=format_float(summary_row["auprc_ap"], 4),
            low=format_float(summary_row["auprc_ci_low"], 4),
            high=format_float(summary_row["auprc_ci_high"], 4),
            excluded=summary_row["excluded_pairs"],
        ),
        "",
        "## Exclusions",
        "",
    ]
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
            f"- `token_attributions_shap_{lang}.csv`: token-level signed SHAP scores and observed edit labels.",
            f"- `pair_metrics_shap_{lang}.csv`: pair-level token counts and SHAP segmentation diagnostics.",
            f"- `exclusions_shap_{lang}.csv`: excluded pair records and reasons.",
            f"- `pr_curve_shap_{lang}.csv`: precision-recall curve points and prevalence.",
            f"- `auprc_summary_shap_{lang}.csv`: AP/AUPRC, prevalence, counts, and pair-bootstrap confidence interval.",
            f"- `run_config_shap_{lang}.json`: configuration and package versions.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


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
        else input_dir
        / (DEFAULT_LOGIT_OUTPUT_RELATIVE if args.output_space == "logit" else DEFAULT_OUTPUT_RELATIVE)
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    check_critical_inputs(project_root, args.run_id, [args.lang], input_dir, morpholexical_dir)

    if args.lang not in SPACY_MODELS:
        raise ValueError(f"Unsupported language {args.lang!r}; configured languages are {sorted(SPACY_MODELS)}.")

    device = get_device(args.device)
    print(
        f"SHAP plausibility | model={args.model_id} lang={args.lang} "
        f"target_label_id={args.target_label_id} device={device}",
        flush=True,
    )
    classifier_pipeline, tokenizer, model = load_classifier_pipeline(
        model_id=args.model_id,
        device=device,
        local_files_only=not args.allow_model_download,
        max_length=args.max_length,
    )
    target_label_name = label_name_for_id(model, args.target_label_id)
    id2label = model_id2label(model)
    print(f"Target label: id={args.target_label_id} name={target_label_name}", flush=True)

    pairs = load_language_pairs(input_dir, morpholexical_dir, args.lang, args.max_pairs)
    if args.validation_mode == "stored_prob":
        target_validation_rows = validate_pipeline_target_against_stored_probabilities(
            classifier_pipeline=classifier_pipeline,
            pairs=pairs,
            target_label_id=args.target_label_id,
            target_label_name=target_label_name,
            max_length=args.max_length,
        )
        print("Target label validation passed against stored complex probabilities.", flush=True)
    else:
        target_validation_rows = validate_pipeline_target_same_model(
            classifier_pipeline=classifier_pipeline,
            pairs=pairs,
            target_label_id=args.target_label_id,
            target_label_name=target_label_name,
            max_length=args.max_length,
        )
        print("Target label diagnostics recorded for loaded model.", flush=True)

    if args.output_space == "logit":
        print("Initializing shap.Explainer(raw logits, shap.maskers.Text(tokenizer))...", flush=True)
        explainer = build_logit_shap_explainer(
            model=model, tokenizer=tokenizer, device=device, max_length=args.max_length
        )
    else:
        print("Initializing shap.Explainer(text-classification pipeline)...", flush=True)
        explainer = build_shap_explainer(classifier_pipeline)

    source_confident_pairs = len(
        pd.read_csv(input_dir / f"confident_wiki_complex_viki_simple_{args.lang}.csv", encoding="utf-8-sig")
    )
    events_by_pair, edit_labels = load_edit_events(
        morpholexical_dir / f"morpholexical_events_{args.lang}.csv"
    )
    nlp = load_spacy_model(args.lang)

    token_df, pair_df, exclusion_df = analyze_language(
        lang=args.lang,
        pairs=pairs,
        events_by_pair=events_by_pair,
        edit_labels=edit_labels,
        nlp=nlp,
        classifier_pipeline=classifier_pipeline,
        tokenizer=tokenizer,
        explainer=explainer,
        target_label_id=args.target_label_id,
        target_label_name=target_label_name,
        max_length=args.max_length,
        spacy_batch_size=args.spacy_batch_size,
        progress_every=args.progress_every,
    )
    summary_row, pr_rows = summarize_language_metrics(
        lang=args.lang,
        source_confident_pairs=source_confident_pairs,
        token_df=token_df,
        pair_df=pair_df,
        exclusion_df=exclusion_df,
        model_id=args.model_id,
        target_label_id=args.target_label_id,
        target_label_name=target_label_name,
        bootstrap_samples=args.bootstrap_samples,
        bootstrap_seed=args.bootstrap_seed,
    )

    suffix = f"shap_{args.lang}"
    write_csv(output_dir / f"token_attributions_{suffix}.csv", token_df)
    write_csv(output_dir / f"pair_metrics_{suffix}.csv", pair_df)
    write_csv(output_dir / f"exclusions_{suffix}.csv", exclusion_df)
    write_csv(output_dir / f"pr_curve_{suffix}.csv", pr_rows)
    write_csv(output_dir / f"auprc_summary_{suffix}.csv", [summary_row])
    run_config = write_run_config(
        output_dir / f"run_config_{suffix}.json",
        args=args,
        output_dir=output_dir,
        target_validation_rows=target_validation_rows,
        target_label_name=target_label_name,
        id2label=id2label,
    )
    write_markdown_report(
        output_dir / f"shap_plausibility_report_{args.lang}.md",
        summary_row=summary_row,
        exclusion_rows=exclusion_df.to_dict("records"),
        run_config=run_config,
    )
    print(
        "Done | evaluated_pairs={evaluated_pairs} excluded_pairs={excluded_pairs} "
        "tokens={evaluable_tokens} positives={positive_edit_tokens} AP={ap}".format(
            evaluated_pairs=summary_row["evaluated_pairs"],
            excluded_pairs=summary_row["excluded_pairs"],
            evaluable_tokens=summary_row["evaluable_tokens"],
            positive_edit_tokens=summary_row["positive_edit_tokens"],
            ap=format_float(summary_row["auprc_ap"], 6),
        ),
        flush=True,
    )
    print(f"Outputs written to {output_dir}", flush=True)


if __name__ == "__main__":
    main()
