#!/usr/bin/env python3
"""Observed-edit plausibility via Attention-aware LRP (AttnLRP)."""

from __future__ import annotations

import argparse
import csv
import gc
import importlib
import importlib.metadata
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
    average_precision,
    bootstrap_pair_average_precision,
    check_critical_inputs,
    format_float,
    get_device,
    is_evaluable_token,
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

try:
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    from transformers.utils import logging as hf_logging

    hf_logging.set_verbosity_error()
except ImportError:  # pragma: no cover - handled at runtime.
    AutoModelForSequenceClassification = None
    AutoTokenizer = None

try:
    from lxt.efficient import monkey_patch as lxt_monkey_patch
except ImportError:  # pragma: no cover - handled at runtime.
    lxt_monkey_patch = None


DEFAULT_LANGS = ["en", "es", "fr", "it"]
DEFAULT_OUTPUT_RELATIVE = Path("observed_edit_plausibility") / "methods" / "attention_lrp"
TARGET_LABEL_ID = 1
EPSILON = 1e-12
_BERT_PATCHED = False


def parse_args() -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parents[3]
    parser = argparse.ArgumentParser(
        description=(
            "Run AttnLRP observed-edit plausibility over the fixed complexity "
            "classifier and the existing token-level edit targets."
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
    )
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--target-label-id", type=int, default=TARGET_LABEL_ID)
    parser.add_argument("--bootstrap-samples", type=int, default=1000)
    parser.add_argument("--bootstrap-seed", type=int, default=42)
    parser.add_argument("--max-rows-per-lang", type=int, default=0)
    parser.add_argument("--spacy-batch-size", type=int, default=64)
    parser.add_argument("--progress-every", type=int, default=100)
    parser.add_argument("--forward-equivalence-samples", type=int, default=3)
    parser.add_argument("--forward-equivalence-atol", type=float, default=1e-5)
    parser.add_argument("--forward-equivalence-rtol", type=float, default=1e-5)
    parser.add_argument("--lxt-verbose", action="store_true")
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


def patch_bert_for_attention_lrp(*, verbose: bool = False) -> None:
    """Patch Hugging Face BERT's backward rules once per process."""

    global _BERT_PATCHED
    if _BERT_PATCHED:
        return
    if lxt_monkey_patch is None:
        raise RuntimeError(
            "Attention LRP requires LXT. Install the pinned attention-lrp environment "
            "or make lxt==2.1 available on PYTHONPATH."
        )
    import transformers.models.bert.modeling_bert as modeling_bert

    lxt_monkey_patch(modeling_bert, verbose=verbose)
    _BERT_PATCHED = True


def _batch_logits(
    model,
    tokenizer,
    texts: list[str],
    *,
    device: torch.device,
    max_length: int,
) -> torch.Tensor:
    encoded = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    encoded = {key: value.to(device) for key, value in encoded.items()}
    with torch.no_grad():
        return model(**encoded).logits.detach().cpu()


def validate_forward_equivalence(
    reference_logits: torch.Tensor,
    patched_logits: torch.Tensor,
    *,
    atol: float,
    rtol: float,
) -> dict[str, object]:
    if reference_logits.shape != patched_logits.shape:
        raise RuntimeError(
            "LXT forward-equivalence validation failed: "
            f"reference shape {tuple(reference_logits.shape)} != "
            f"patched shape {tuple(patched_logits.shape)}."
        )
    max_delta = float((patched_logits - reference_logits).abs().max())
    passed = bool(
        torch.allclose(
            patched_logits,
            reference_logits,
            atol=atol,
            rtol=rtol,
        )
    )
    diagnostics = {
        "atol": atol,
        "rtol": rtol,
        "max_abs_logit_delta": max_delta,
        "passed": int(passed),
    }
    if not passed:
        raise RuntimeError(
            "LXT forward-equivalence validation failed: "
            f"max_abs_logit_delta={max_delta:.8g}, atol={atol}, rtol={rtol}."
        )
    return diagnostics


def load_attention_lrp_classifier(
    model_id: str,
    *,
    device: torch.device,
    local_files_only: bool,
    equivalence_texts: list[str],
    max_length: int,
    equivalence_atol: float,
    equivalence_rtol: float,
    lxt_verbose: bool,
) -> tuple[object, object, dict[str, object]]:
    """Load an LXT-patched classifier and verify forward equivalence."""

    if AutoTokenizer is None or AutoModelForSequenceClassification is None:
        raise RuntimeError("transformers is required for Attention LRP.")
    tokenizer = AutoTokenizer.from_pretrained(
        model_id,
        use_fast=True,
        local_files_only=local_files_only,
    )

    reference_logits = None
    if equivalence_texts:
        reference_model = AutoModelForSequenceClassification.from_pretrained(
            model_id,
            local_files_only=local_files_only,
        )
        reference_model.to(device)
        reference_model.eval()
        reference_logits = _batch_logits(
            reference_model,
            tokenizer,
            equivalence_texts,
            device=device,
            max_length=max_length,
        )
        del reference_model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    patch_bert_for_attention_lrp(verbose=lxt_verbose)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_id,
        local_files_only=local_files_only,
    )
    model.to(device)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)

    diagnostics: dict[str, object] = {
        "checked_examples": len(equivalence_texts),
        "atol": equivalence_atol,
        "rtol": equivalence_rtol,
        "max_abs_logit_delta": math.nan,
        "passed": 1,
    }
    if reference_logits is not None:
        patched_logits = _batch_logits(
            model,
            tokenizer,
            equivalence_texts,
            device=device,
            max_length=max_length,
        )
        diagnostics.update(
            validate_forward_equivalence(
                reference_logits,
                patched_logits,
                atol=equivalence_atol,
                rtol=equivalence_rtol,
            )
        )
    return model, tokenizer, diagnostics


def attention_lrp_embedding_relevance(
    *,
    model,
    input_embeds: torch.Tensor,
    attention_mask: torch.Tensor,
    token_type_ids: torch.Tensor | None,
    target_label_id: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run one AttnLRP backward pass and return token relevance and logits.

    LXT implements its propagation rules through a patched backward pass. The
    final input relevance therefore has the familiar Input x Gradient form,
    while the gradients themselves follow AttnLRP rules.
    """

    leaf_embeds = input_embeds.detach().requires_grad_(True)
    model.zero_grad(set_to_none=True)
    kwargs = {
        "inputs_embeds": leaf_embeds,
        "attention_mask": attention_mask,
    }
    if token_type_ids is not None:
        kwargs["token_type_ids"] = token_type_ids
    logits = model(**kwargs).logits
    target_logit = logits[:, target_label_id].sum()
    target_logit.backward()
    if leaf_embeds.grad is None:
        raise RuntimeError("AttnLRP backward pass did not produce input-embedding gradients.")
    relevance = (leaf_embeds * leaf_embeds.grad).float().sum(dim=-1)
    return relevance[0].detach(), logits[0].detach()


def attention_lrp_attribution(
    text: str,
    model,
    tokenizer,
    device: torch.device,
    target_label_id: int,
    max_length: int,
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
    special_mask = tokenizer.get_special_tokens_mask(
        input_ids[0].detach().cpu().tolist(),
        already_has_special_tokens=True,
    )

    input_embeds = model.get_input_embeddings()(input_ids)
    relevance, logits = attention_lrp_embedding_relevance(
        model=model,
        input_embeds=input_embeds,
        attention_mask=attention_mask,
        token_type_ids=token_type_ids,
        target_label_id=target_label_id,
    )
    probabilities = torch.softmax(logits.float(), dim=-1)
    target_logit = float(logits[target_label_id].cpu())
    relevance_np = relevance.cpu().numpy()
    attended = attention_mask[0].detach().cpu().to(dtype=torch.bool).numpy()
    special = np.asarray([bool(value) for value in special_mask], dtype=bool)
    padding = ~attended
    active_non_special = attended & ~special
    active_special = attended & special

    relevance_sum = float(relevance_np[attended].sum())
    residual_abs = abs(relevance_sum - target_logit)
    residual_rel = residual_abs / max(abs(target_logit), EPSILON)
    total_abs = float(np.abs(relevance_np[attended]).sum())
    special_abs = float(np.abs(relevance_np[active_special]).sum())
    non_special_abs = float(np.abs(relevance_np[active_non_special]).sum())
    padding_abs = float(np.abs(relevance_np[padding]).sum())

    tokens = tokenizer.convert_ids_to_tokens(input_ids[0].detach().cpu().tolist())
    max_offset_end = max((end for start, end in offsets if end > start), default=0)
    is_truncated = max_offset_end < len(text.rstrip())
    return {
        "hf_tokens": tokens,
        "offsets": offsets,
        "attributions": relevance_np,
        "special_mask": special_mask,
        "prob_complex": float(probabilities[target_label_id].cpu()),
        "all_probabilities": [float(value) for value in probabilities.cpu().tolist()],
        "input_logit": target_logit,
        "subword_relevance_sum": relevance_sum,
        "conservation_abs_residual": residual_abs,
        "conservation_rel_residual": residual_rel,
        "special_relevance_sum": float(relevance_np[active_special].sum()),
        "non_special_relevance_sum": float(relevance_np[active_non_special].sum()),
        "special_abs_relevance": special_abs,
        "non_special_abs_relevance": non_special_abs,
        "special_abs_relevance_share": special_abs / total_abs if total_abs else 0.0,
        "padding_abs_relevance": padding_abs,
        "is_truncated": int(is_truncated),
        "n_model_tokens": int(input_ids.shape[1]),
    }


def map_attention_lrp_to_spacy_tokens(
    doc,
    attribution_result: dict[str, object],
) -> dict[int, dict[str, object]]:
    hf_tokens = attribution_result["hf_tokens"]
    offsets = attribution_result["offsets"]
    relevance = attribution_result["attributions"]
    special_mask = attribution_result["special_mask"]
    mapped: dict[int, dict[str, object]] = {}

    for token in doc:
        if not is_evaluable_token(token):
            continue
        token_start = token.idx
        token_end = token.idx + len(token.text)
        pieces: list[str] = []
        score = 0.0
        for hf_idx, (span, value, is_special) in enumerate(
            zip(offsets, relevance, special_mask, strict=False)
        ):
            start, end = span
            if is_special or end <= start:
                continue
            if overlap_len(token_start, token_end, int(start), int(end)) <= 0:
                continue
            score += float(value)
            pieces.append(str(hf_tokens[hf_idx]))
        mapped[token.i] = {
            "attnlrp_score": score if pieces else math.nan,
            "hf_pieces": " ".join(pieces),
            "token_in_model": int(bool(pieces)),
        }
    return mapped


def add_attention_lrp_token_ranks(token_df: pd.DataFrame) -> pd.DataFrame:
    if token_df.empty:
        return token_df
    ranked = token_df.copy()
    ranked["language_attnlrp_rank_desc"] = (
        ranked["attnlrp_score"].rank(method="first", ascending=False).astype(int)
    )
    ranked["pair_attnlrp_rank_desc"] = (
        ranked.groupby("source_row_id")["attnlrp_score"]
        .rank(method="first", ascending=False)
        .astype(int)
    )
    return ranked.sort_values("language_attnlrp_rank_desc").reset_index(drop=True)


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
    spacy_batch_size: int,
    progress_every: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    token_rows: list[dict[str, object]] = []
    pair_rows: list[dict[str, object]] = []
    exclusion_rows: list[dict[str, object]] = []
    docs = list(
        nlp.pipe(
            [source_text(text) for text in pairs["wiki_text"].tolist()],
            batch_size=spacy_batch_size,
        )
    )
    total = len(pairs)
    start_time = time.time()

    for position, (_, pair) in enumerate(pairs.iterrows(), start=1):
        if progress_every > 0 and (
            position == 1 or position % progress_every == 0 or position == total
        ):
            elapsed = time.time() - start_time
            print(f"[{lang}] AttnLRP {position:,}/{total:,} pairs ({elapsed:.1f}s)", flush=True)

        source_row_id = int(pair["source_row_id"])
        text = source_text(pair["wiki_text"])
        doc = docs[position - 1]
        validate_event_token_alignment(
            lang=lang,
            source_row_id=source_row_id,
            doc=doc,
            events=events_by_pair.get(source_row_id, []),
        )
        attribution = attention_lrp_attribution(
            text,
            model,
            tokenizer,
            device,
            target_label_id,
            max_length,
        )
        base_pair_info = {
            "language": lang,
            "source_row_id": source_row_id,
            "num_doc": int(pair["num_doc"]),
            "doc_name": pair.get("doc_name", ""),
            "filtered_line_in_path": pair.get("filtered_line_in_path", ""),
            "wiki_prob_complex_filter": pair.get("wiki_prob_complex", math.nan),
            "wiki_prob_complex_model": attribution["prob_complex"],
            "input_logit_complex": attribution["input_logit"],
            "subword_relevance_sum": attribution["subword_relevance_sum"],
            "attnlrp_conservation_abs_residual": attribution["conservation_abs_residual"],
            "attnlrp_conservation_rel_residual": attribution["conservation_rel_residual"],
            "attnlrp_special_relevance_sum": attribution["special_relevance_sum"],
            "attnlrp_non_special_relevance_sum": attribution["non_special_relevance_sum"],
            "attnlrp_special_abs_relevance": attribution["special_abs_relevance"],
            "attnlrp_non_special_abs_relevance": attribution["non_special_abs_relevance"],
            "attnlrp_special_abs_relevance_share": attribution[
                "special_abs_relevance_share"
            ],
            "attnlrp_padding_abs_relevance": attribution["padding_abs_relevance"],
            "n_model_tokens": attribution["n_model_tokens"],
            "wiki_text": pair["wiki_text"],
            "viki_text": pair["viki_text"],
        }
        evaluable_tokens = [token for token in doc if is_evaluable_token(token)]
        if int(attribution["is_truncated"]):
            exclusion_rows.append(
                {
                    **base_pair_info,
                    "reason": "truncated_for_xai",
                    "n_evaluable_tokens": len(evaluable_tokens),
                    "details": "Tokenizer offsets do not cover the full source sentence.",
                }
            )
            continue
        mapped = map_attention_lrp_to_spacy_tokens(doc, attribution)
        missing_scores = [
            f"{token.i}:{token.text}"
            for token in evaluable_tokens
            if token.i not in mapped
            or int(mapped[token.i]["token_in_model"]) != 1
            or math.isnan(float(mapped[token.i]["attnlrp_score"]))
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
                    "hf_pieces": mapped[token.i]["hf_pieces"],
                    "token_in_model": mapped[token.i]["token_in_model"],
                    "attnlrp_score": mapped[token.i]["attnlrp_score"],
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

    return (
        add_attention_lrp_token_ranks(pd.DataFrame(token_rows)),
        pd.DataFrame(pair_rows),
        pd.DataFrame(exclusion_rows),
    )


def build_pr_curve_rows(
    lang: str,
    token_df: pd.DataFrame,
    prevalence: float,
) -> list[dict[str, object]]:
    if token_df.empty:
        return []
    labels = token_df["h_i"].to_numpy(dtype=int)
    scores = token_df["attnlrp_score"].to_numpy(dtype=float)
    precision, recall, thresholds = precision_recall_curve(labels, scores)
    return [
        {
            "language": lang,
            "curve_index": idx,
            "precision": float(p_value),
            "recall": float(r_value),
            "threshold": (
                float(thresholds[idx]) if idx < len(thresholds) else ""
            ),
            "edit_prevalence": prevalence,
        }
        for idx, (p_value, r_value) in enumerate(
            zip(precision, recall, strict=False)
        )
    ]


def summarize_language_metrics(
    *,
    lang: str,
    source_confident_pairs: int,
    token_df: pd.DataFrame,
    pair_df: pd.DataFrame,
    exclusion_df: pd.DataFrame,
    model_id: str,
    target_label_id: int,
    bootstrap_samples: int,
    bootstrap_seed: int,
) -> tuple[dict[str, object], dict[str, object], list[dict[str, object]]]:
    labels = (
        token_df["h_i"].to_numpy(dtype=int)
        if not token_df.empty
        else np.asarray([], dtype=int)
    )
    scores = (
        token_df["attnlrp_score"].to_numpy(dtype=float)
        if not token_df.empty
        else np.asarray([], dtype=float)
    )
    positives = int(labels.sum()) if labels.size else 0
    prevalence = float(positives / len(labels)) if labels.size else math.nan
    ci_low, ci_high, _ = bootstrap_pair_average_precision(
        pair_ids=token_df["source_row_id"].tolist() if not token_df.empty else [],
        y_true=labels.tolist(),
        y_score=scores.tolist(),
        n_samples=bootstrap_samples,
        seed=bootstrap_seed,
    )
    summary = {
        "row_type": "language",
        "language": lang,
        "model_id": model_id,
        "target_label_id": target_label_id,
        "source_confident_pairs": source_confident_pairs,
        "evaluated_pairs": len(pair_df),
        "excluded_pairs": len(exclusion_df),
        "evaluable_tokens": len(token_df),
        "positive_edit_tokens": positives,
        "edit_prevalence": prevalence,
        "auprc_ap": average_precision(labels, scores),
        "auprc_ci_low": ci_low,
        "auprc_ci_high": ci_high,
        "bootstrap_samples": bootstrap_samples,
        "bootstrap_seed": bootstrap_seed,
    }
    rel = pd.to_numeric(
        pair_df.get("attnlrp_conservation_rel_residual", pd.Series(dtype=float)),
        errors="coerce",
    )
    absolute = pd.to_numeric(
        pair_df.get("attnlrp_conservation_abs_residual", pd.Series(dtype=float)),
        errors="coerce",
    )
    special_share = pd.to_numeric(
        pair_df.get("attnlrp_special_abs_relevance_share", pd.Series(dtype=float)),
        errors="coerce",
    )
    padding_abs = pd.to_numeric(
        pair_df.get("attnlrp_padding_abs_relevance", pd.Series(dtype=float)),
        errors="coerce",
    )
    diagnostics = {
        "language": lang,
        "evaluated_pairs": len(pair_df),
        "median_abs_conservation_residual": (
            float(absolute.median()) if absolute.notna().any() else math.nan
        ),
        "p95_abs_conservation_residual": (
            float(absolute.quantile(0.95)) if absolute.notna().any() else math.nan
        ),
        "median_rel_conservation_residual": (
            float(rel.median()) if rel.notna().any() else math.nan
        ),
        "p95_rel_conservation_residual": (
            float(rel.quantile(0.95)) if rel.notna().any() else math.nan
        ),
        "median_special_abs_relevance_share": (
            float(special_share.median()) if special_share.notna().any() else math.nan
        ),
        "p95_special_abs_relevance_share": (
            float(special_share.quantile(0.95)) if special_share.notna().any() else math.nan
        ),
        "max_padding_abs_relevance": (
            float(padding_abs.max()) if padding_abs.notna().any() else math.nan
        ),
    }
    return summary, diagnostics, build_pr_curve_rows(lang, token_df, prevalence)


def macro_summary_row(summary_rows: Iterable[dict[str, object]]) -> dict[str, object]:
    language_rows = [
        row for row in summary_rows if row.get("row_type") == "language"
    ]
    row: dict[str, object] = {
        "row_type": "macro_unweighted_descriptive",
        "language": "macro_unweighted",
        "model_id": language_rows[0]["model_id"] if language_rows else "",
        "target_label_id": language_rows[0]["target_label_id"] if language_rows else "",
        "source_confident_pairs": sum(
            int(item["source_confident_pairs"]) for item in language_rows
        ),
        "evaluated_pairs": sum(int(item["evaluated_pairs"]) for item in language_rows),
        "excluded_pairs": sum(int(item["excluded_pairs"]) for item in language_rows),
        "evaluable_tokens": sum(int(item["evaluable_tokens"]) for item in language_rows),
        "positive_edit_tokens": sum(
            int(item["positive_edit_tokens"]) for item in language_rows
        ),
        "bootstrap_samples": (
            language_rows[0]["bootstrap_samples"] if language_rows else ""
        ),
        "bootstrap_seed": language_rows[0]["bootstrap_seed"] if language_rows else "",
    }
    for column in ["edit_prevalence", "auprc_ap", "auprc_ci_low", "auprc_ci_high"]:
        values = [
            float(item[column])
            for item in language_rows
            if not math.isnan(float(item[column]))
        ]
        row[column] = float(np.mean(values)) if values else math.nan
    return row


def package_versions() -> dict[str, str]:
    versions = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": getattr(torch, "__version__", ""),
        "cuda_available": str(torch.cuda.is_available()),
        "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "",
    }
    for module_name in [
        "lxt",
        "transformers",
        "sklearn",
        "scipy",
        "spacy",
        "pandas",
        "numpy",
    ]:
        try:
            module = importlib.import_module(module_name)
            reported = str(getattr(module, "__version__", ""))
            versions[module_name] = (
                reported
                if reported
                else importlib.metadata.version(
                    "scikit-learn" if module_name == "sklearn" else module_name
                )
            )
        except Exception as exc:  # pragma: no cover - diagnostic only.
            versions[module_name] = f"ERROR: {exc}"
    return versions


def write_run_config(
    path: Path,
    *,
    args: argparse.Namespace,
    output_dir: Path,
    target_validation_rows: list[dict[str, object]],
    forward_equivalence: dict[str, object],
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
        "forward_equivalence": forward_equivalence,
        "method": {
            "name": "Attention-aware Layer-wise Relevance Propagation via LXT",
            "implementation": "LXT efficient monkey-patched BERT backward rules",
            "score_target": "raw complex-class logit",
            "score_sign": "signed",
            "max_length": args.max_length,
            "truncation": True,
            "baseline": "none",
            "sampling": "none; one forward and one backward pass per sentence",
            "attribution_formula": (
                "input_embedding * LXT-patched gradient, summed over embedding dimensions"
            ),
            "alignment": (
                "subword relevance summed into spaCy tokens by character-offset overlap"
            ),
            "evaluable_tokens": (
                "exclude special, punctuation, and whitespace tokens from AP"
            ),
            "special_token_policy": (
                "preserve special-token relevance and report its absolute-mass share; "
                "do not include special tokens in token-level plausibility"
            ),
            "normalization": (
                "none for saved scores or AP; any visualization normalization is separate"
            ),
            "conservation_policy": (
                "target-logit residual recorded as a diagnostic only"
            ),
        },
        "labels": {
            "positive_h_i_1": sorted(POSITIVE_EDIT_LABELS),
            "negative_h_i_0": [
                "inflection_change",
                "retained",
                "retained_or_other",
            ],
            "note": (
                "Observed edit targets induced by lexical links; "
                "not exhaustive human rationales."
            ),
        },
        "bootstrap": {
            "samples": args.bootstrap_samples,
            "seed": args.bootstrap_seed,
            "unit": "sentence_pair",
        },
        "environment": environment if environment is not None else package_versions(),
    }
    path.write_text(
        json.dumps(config, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return config


def write_markdown_report(
    path: Path,
    summary_rows: list[dict[str, object]],
    diagnostics_rows: list[dict[str, object]],
    exclusion_rows: list[dict[str, object]],
    run_config: dict[str, object],
) -> None:
    language_rows = [
        row for row in summary_rows if row.get("row_type") == "language"
    ]
    method = dict(run_config["method"])
    bootstrap = dict(run_config["bootstrap"])
    equivalence = dict(run_config["forward_equivalence"])
    lines = [
        "# Attention LRP Observed-Edit Plausibility",
        "",
        "This analysis evaluates whether signed AttnLRP relevance for the fixed "
        f"`{run_config['model_id']}` classifier prioritizes observed source-token edits.",
        "AttnLRP is a fourth attribution method alongside IG, GradientSHAP, and SHAP.",
        "",
        "## Method Configuration",
        "",
        "| Parameter | Value used |",
        "|---|---|",
        f"| Implementation | {method['name']} |",
        f"| LXT mechanism | {method['implementation']} |",
        (
            f"| Explained output | {method['score_target']}; target label "
            f"`{run_config['target_label_id']}` (`{run_config['target_label_name']}`) |"
        ),
        f"| Attribution sign | {method['score_sign']} (no absolute-value transform) |",
        f"| Tokenization | truncation enabled; maximum length `{method['max_length']}` |",
        f"| Baseline | {method['baseline']} |",
        f"| Computation | {method['sampling']} |",
        f"| Attribution | {method['attribution_formula']} |",
        f"| Subword-to-token mapping | {method['alignment']} |",
        f"| Evaluated tokens | {method['evaluable_tokens']} |",
        f"| Special tokens | {method['special_token_policy']} |",
        f"| Score normalization | {method['normalization']} |",
        f"| Conservation | {method['conservation_policy']} |",
        (
            f"| Forward equivalence | `{equivalence['checked_examples']}` examples; "
            f"max logit delta `{format_float(equivalence['max_abs_logit_delta'], 8)}`; "
            f"passed `{'yes' if int(equivalence['passed']) else 'no'}` |"
        ),
        (
            f"| Confidence interval | `{bootstrap['samples']}` sentence-pair "
            f"bootstrap samples; seed `{bootstrap['seed']}` |"
        ),
        "",
        "LXT changes the backward propagation rules but should leave the forward "
        "classifier unchanged. The forward-equivalence check is therefore required "
        "before corpus attribution.",
        "",
        "## AUPRC/AP",
        "",
        "| Language | Pairs | Tokens | Positives | Prevalence | AP/AUPRC | 95% CI | Excluded |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in language_rows:
        lines.append(
            "| {language} | {pairs} | {tokens} | {positives} | {prev} | {ap} | "
            "[{low}, {high}] | {excluded} |".format(
                language=row["language"],
                pairs=row["evaluated_pairs"],
                tokens=row["evaluable_tokens"],
                positives=row["positive_edit_tokens"],
                prev=format_float(row["edit_prevalence"], 4),
                ap=format_float(row["auprc_ap"], 4),
                low=format_float(row["auprc_ci_low"], 4),
                high=format_float(row["auprc_ci_high"], 4),
                excluded=row["excluded_pairs"],
            )
        )
    macro = next(
        (
            row
            for row in summary_rows
            if row.get("row_type") == "macro_unweighted_descriptive"
        ),
        None,
    )
    if macro:
        lines.extend(
            [
                "",
                f"Macro-unweighted descriptive AP/AUPRC: "
                f"`{format_float(macro['auprc_ap'], 4)}`.",
            ]
        )
    lines.extend(
        [
            "",
            "## Diagnostics",
            "",
            "| Language | Median relative conservation residual | P95 residual | "
            "Median special-token absolute share | P95 special share | Max padding relevance |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for row in diagnostics_rows:
        lines.append(
            "| {language} | {median_rel} | {p95_rel} | {special} | "
            "{special_p95} | {padding} |".format(
                language=row["language"],
                median_rel=format_float(
                    row["median_rel_conservation_residual"], 6
                ),
                p95_rel=format_float(row["p95_rel_conservation_residual"], 6),
                special=format_float(
                    row["median_special_abs_relevance_share"], 6
                ),
                special_p95=format_float(
                    row["p95_special_abs_relevance_share"], 6
                ),
                padding=format_float(row["max_padding_abs_relevance"], 6),
            )
        )
    lines.extend(["", "## Exclusions", ""])
    if exclusion_rows:
        grouped = (
            pd.DataFrame(exclusion_rows)
            .groupby(["language", "reason"])
            .size()
            .reset_index(name="count")
        )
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
            "- `token_attributions_attnlrp_<lang>.csv`: signed token relevance and edit labels.",
            "- `pair_metrics_attnlrp_<lang>.csv`: pair-level relevance diagnostics.",
            "- `exclusions_attnlrp_<lang>.csv`: excluded pairs.",
            "- `pr_curve_attnlrp_<lang>.csv`: precision-recall curves.",
            "- `auprc_summary_attnlrp.csv`: language and macro AP summaries.",
            "- `attention_lrp_diagnostics_summary.csv`: conservation and special-token diagnostics.",
            "- `run_config_attnlrp.json`: complete method and environment configuration.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    if args.forward_equivalence_samples < 1:
        raise ValueError("--forward-equivalence-samples must be at least 1.")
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
    check_critical_inputs(
        project_root,
        args.run_id,
        args.langs,
        input_dir,
        morpholexical_dir,
    )

    first_pairs = load_language_pairs(
        input_dir,
        morpholexical_dir,
        args.langs[0],
        args.max_rows_per_lang,
    )
    equivalence_texts = [
        source_text(value)
        for value in first_pairs["wiki_text"]
        .head(args.forward_equivalence_samples)
        .tolist()
    ]
    device = get_device(args.device)
    print(
        f"AttnLRP plausibility | model={args.model_id} "
        f"target_label_id={args.target_label_id} device={device}",
        flush=True,
    )
    model, tokenizer, forward_equivalence = load_attention_lrp_classifier(
        args.model_id,
        device=device,
        local_files_only=not args.allow_model_download,
        equivalence_texts=equivalence_texts,
        max_length=args.max_length,
        equivalence_atol=args.forward_equivalence_atol,
        equivalence_rtol=args.forward_equivalence_rtol,
        lxt_verbose=args.lxt_verbose,
    )
    print(
        "LXT forward-equivalence passed; "
        f"max_abs_logit_delta={forward_equivalence['max_abs_logit_delta']}",
        flush=True,
    )
    if args.validation_mode == "stored_prob":
        target_validation_rows = validate_target_label_against_pipeline(
            model=model,
            tokenizer=tokenizer,
            device=device,
            pairs=first_pairs,
            target_label_id=args.target_label_id,
            max_length=args.max_length,
        )
        print("Target label validation passed against stored probabilities.", flush=True)
    else:
        target_validation_rows = validate_target_label_same_model(
            model=model,
            tokenizer=tokenizer,
            device=device,
            pairs=first_pairs,
            target_label_id=args.target_label_id,
            max_length=args.max_length,
        )
    id2label = model_id2label(model)
    label_name = target_label_name(model, args.target_label_id)

    all_summaries: list[dict[str, object]] = []
    all_diagnostics: list[dict[str, object]] = []
    all_exclusions: list[dict[str, object]] = []
    for lang in args.langs:
        confident_path = input_dir / f"confident_wiki_complex_viki_simple_{lang}.csv"
        source_confident_pairs = len(
            pd.read_csv(confident_path, encoding="utf-8-sig")
        )
        pairs = load_language_pairs(
            input_dir,
            morpholexical_dir,
            lang,
            args.max_rows_per_lang,
        )
        events_by_pair, edit_labels = load_edit_events(
            morpholexical_dir / f"morpholexical_events_{lang}.csv"
        )
        token_df, pair_df, exclusion_df = analyze_language(
            lang=lang,
            pairs=pairs,
            events_by_pair=events_by_pair,
            edit_labels=edit_labels,
            nlp=load_spacy_model(lang),
            model=model,
            tokenizer=tokenizer,
            device=device,
            target_label_id=args.target_label_id,
            max_length=args.max_length,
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
            bootstrap_samples=args.bootstrap_samples,
            bootstrap_seed=args.bootstrap_seed,
        )
        write_csv(output_dir / f"token_attributions_attnlrp_{lang}.csv", token_df)
        write_csv(output_dir / f"pair_metrics_attnlrp_{lang}.csv", pair_df)
        write_csv(output_dir / f"exclusions_attnlrp_{lang}.csv", exclusion_df)
        write_csv(output_dir / f"pr_curve_attnlrp_{lang}.csv", pr_rows)
        all_summaries.append(summary)
        all_diagnostics.append(diagnostics)
        if not exclusion_df.empty:
            all_exclusions.extend(exclusion_df.to_dict("records"))
        print(
            f"[{lang}] pairs={summary['evaluated_pairs']:,} "
            f"tokens={summary['evaluable_tokens']:,} "
            f"AP={summary['auprc_ap']:.4f}",
            flush=True,
        )

    all_summaries.append(macro_summary_row(all_summaries))
    write_csv(output_dir / "auprc_summary_attnlrp.csv", all_summaries)
    write_csv(
        output_dir / "attention_lrp_diagnostics_summary.csv",
        all_diagnostics,
    )
    write_csv(output_dir / "exclusions_summary_attnlrp.csv", all_exclusions)
    config = write_run_config(
        output_dir / "run_config_attnlrp.json",
        args=args,
        output_dir=output_dir,
        target_validation_rows=target_validation_rows,
        forward_equivalence=forward_equivalence,
        target_label_name_value=label_name,
        id2label=id2label,
    )
    write_markdown_report(
        output_dir / "attention_lrp_plausibility_report.md",
        all_summaries,
        all_diagnostics,
        all_exclusions,
        config,
    )
    print(f"Saved AttnLRP outputs to: {output_dir}", flush=True)


if __name__ == "__main__":
    main()
