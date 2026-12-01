"""Shared protocol helpers used by observed-edit attribution methods.

The current implementations originated in the IG pipeline. This module provides
the method-neutral import surface while preserving the validated implementation.
"""

from .ig import (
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

__all__ = [
    "DEFAULT_MODEL_ID",
    "DEFAULT_RUN_ID",
    "POSITIVE_EDIT_LABELS",
    "SPACY_MODELS",
    "average_precision",
    "baseline_ids_from_input",
    "bootstrap_pair_average_precision",
    "check_critical_inputs",
    "classifier_probability_and_logits",
    "compute_completeness_errors",
    "format_float",
    "get_device",
    "is_evaluable_token",
    "load_classifier",
    "load_edit_events",
    "load_language_pairs",
    "load_spacy_model",
    "model_id2label",
    "overlap_len",
    "source_text",
    "target_label_name",
    "validate_event_token_alignment",
    "validate_target_label_against_pipeline",
    "validate_target_label_same_model",
]
