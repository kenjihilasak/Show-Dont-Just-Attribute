#!/usr/bin/env python3
"""Compare observed-edit plausibility across attribution methods."""

from __future__ import annotations

import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve


DEFAULT_RUN_ID = "2026-02-28_fullCorpus_v1"
DEFAULT_LANGS = ["en", "es", "fr", "it"]
DEFAULT_METHODS = ["ig", "shap", "gshap"]
FOUR_METHODS = ["ig", "shap", "gshap", "attnlrp"]
PRIMARY_SIX_METHODS = [
    "ig",
    "ig_mask",
    "ig_zero_word",
    "shap",
    "gshap",
    "attnlrp",
]
BASELINE_STUDY_METHODS = [
    "ig",
    "gshap",
    "gshap_mask",
    "gshap_simple",
    "shap",
    "attnlrp",
]
COMBINED_BASELINE_METHODS = [
    "ig",
    "ig_mask",
    "ig_zero_word",
    "gshap",
    "gshap_mask",
    "gshap_simple",
    "shap",
    "attnlrp",
]
METHOD_SPECS = {
    "ig": {
        "display": "IG–PAD",
        "score_col": "ig_score",
        "filename": "token_attributions_ig_{lang}.csv",
        "directory": "ig",
    },
    "ig_mask": {
        "display": "IG–MASK",
        "score_col": "ig_score_mask_attended",
        "filename": "token_attributions_ig_baselines_wide.csv",
        "directory": (
            "ig/baseline_sensitivity/"
            "pad_vs_mask_vs_zero_5lang_full9624"
        ),
        "language_col": "language",
    },
    "ig_zero_word": {
        "display": "IG–ZERO",
        "score_col": "ig_score_zero_word_attended",
        "filename": "token_attributions_ig_baselines_wide.csv",
        "directory": (
            "ig/baseline_sensitivity/"
            "pad_vs_mask_vs_zero_5lang_full9624"
        ),
        "language_col": "language",
    },
    "shap": {
        "display": "SHAP",
        "score_col": "shap_score",
        "filename": "token_attributions_shap_{lang}.csv",
        "directory": "shap",
    },
    "shap_logit": {
        "display": "SHAP–logit",
        "score_col": "shap_logit_score",
        "source_score_col": "shap_score",
        "filename": "token_attributions_shap_{lang}.csv",
        "directory": "shap_logit",
    },
    "gshap": {
        "display": "GradientSHAP–PAD",
        "score_col": "gshap_score",
        "filename": "token_attributions_gshap_{lang}.csv",
        "directory": "gradient_shap",
    },
    "gshap_mask": {
        "display": "GradientSHAP (MASK)",
        "score_col": "gshap_mask_score",
        "source_score_col": "gshap_score",
        "filename": "token_attributions_gshap_mask_{lang}.csv",
        "directory": "gradient_shap_mask",
    },
    "gshap_simple": {
        "display": "GradientSHAP (simple distribution)",
        "score_col": "gshap_simple_score",
        "source_score_col": "gshap_score",
        "filename": "token_attributions_gshap_simple_{lang}.csv",
        "directory": "gradient_shap_simple_distribution",
    },
    "attnlrp": {
        "display": "Attention LRP",
        "score_col": "attnlrp_score",
        "filename": "token_attributions_attnlrp_{lang}.csv",
        "directory": "attention_lrp",
    },
}
METHOD_COLUMNS = {
    key: (str(spec["display"]), str(spec["score_col"]))
    for key, spec in METHOD_SPECS.items()
}
JOIN_KEYS = ["source_row_id", "wiki_token_idx", "wiki_token"]
CANONICAL_IG_PAD_POINTS = 50
CANONICAL_IG_DENSE_POINTS = 1000


def parse_args() -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parents[3]
    parser = argparse.ArgumentParser(
        description=(
            "Compare attribution methods on a common observed-edit token "
            "universe."
        )
    )
    parser.add_argument("--project-root", type=Path, default=repo_root)
    parser.add_argument("--run-id", default=DEFAULT_RUN_ID)
    parser.add_argument("--langs", nargs="+", default=DEFAULT_LANGS)
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=sorted(METHOD_SPECS),
        default=DEFAULT_METHODS,
    )
    parser.add_argument("--ig-dir", type=Path, default=None)
    parser.add_argument(
        "--ig-baselines-dir",
        type=Path,
        default=None,
        help=(
            "Shared directory containing the multilingual IG PAD/MASK/"
            "zero-word sensitivity table."
        ),
    )
    parser.add_argument("--shap-dir", type=Path, default=None)
    parser.add_argument("--shap-logit-dir", type=Path, default=None)
    parser.add_argument("--gshap-dir", type=Path, default=None)
    parser.add_argument("--gshap-mask-dir", type=Path, default=None)
    parser.add_argument("--gshap-simple-dir", type=Path, default=None)
    parser.add_argument("--attnlrp-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--bootstrap-samples", type=int, default=1000)
    parser.add_argument("--bootstrap-seed", type=int, default=42)
    return parser.parse_args()


def average_precision(labels: np.ndarray, scores: np.ndarray) -> float:
    if labels.size == 0:
        return math.nan
    if int(labels.sum()) == 0:
        return 0.0
    return float(average_precision_score(labels, scores))


def validate_primary_ig_baseline_run(
    directory: Path,
    languages: list[str],
) -> None:
    config_path = directory / "run_config.json"
    if not config_path.exists():
        raise FileNotFoundError(
            f"IG reference-sensitivity run config not found: {config_path}"
        )
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config.get("scope") != (
        "complete frozen post-exclusion IG cohort; no sampling"
    ):
        raise ValueError(
            "The canonical comparison requires the complete, unsampled "
            f"IG cohort; found scope={config.get('scope')!r}."
        )
    final_steps = config.get("integration", {}).get("final_steps", {})
    invalid: list[str] = []
    for language in languages:
        values = final_steps.get(language, {})
        expected = {
            "pad_attended_frozen": CANONICAL_IG_PAD_POINTS,
            "mask_attended": CANONICAL_IG_DENSE_POINTS,
            "zero_word_attended": CANONICAL_IG_DENSE_POINTS,
        }
        for baseline, expected_points in expected.items():
            observed = values.get(baseline)
            # PAD may use a denser grid when its completeness check forced a rerun.
            if baseline == "pad_attended_frozen" and observed is not None and observed >= expected_points:
                continue
            if observed != expected_points:
                invalid.append(
                    f"{language}:{baseline}="
                    f"{values.get(baseline)!r} "
                    f"(expected {expected_points})"
                )
    if invalid:
        raise ValueError(
            "The canonical comparison requires dense MASK and zero-word "
            "IG integrations: "
            + "; ".join(invalid)
        )


def bootstrap_pair_average_precision(
    frame: pd.DataFrame,
    *,
    score_col: str,
    n_samples: int,
    seed: int,
) -> tuple[float, float]:
    if frame.empty:
        return math.nan, math.nan
    grouped = [
        (
            group["h_i"].to_numpy(dtype=int),
            group[score_col].to_numpy(dtype=float),
        )
        for _, group in frame.groupby("source_row_id", sort=False)
    ]
    rng = np.random.default_rng(seed)
    group_indices = np.arange(len(grouped))
    values = []
    for _ in range(n_samples):
        sampled = rng.choice(group_indices, size=len(grouped), replace=True)
        sampled_y = np.concatenate([grouped[idx][0] for idx in sampled])
        sampled_scores = np.concatenate([grouped[idx][1] for idx in sampled])
        values.append(average_precision(sampled_y, sampled_scores))
    clean = np.asarray(
        [value for value in values if not math.isnan(value)],
        dtype=float,
    )
    if clean.size == 0:
        return math.nan, math.nan
    return float(np.percentile(clean, 2.5)), float(np.percentile(clean, 97.5))


def bootstrap_pair_average_precision_matrix(
    frame: pd.DataFrame,
    *,
    score_cols: list[str],
    n_samples: int,
    seed: int,
) -> np.ndarray:
    """AP for every score column on the same pair-level resamples.

    Uses the same RNG stream as ``bootstrap_pair_average_precision``, so each
    column's percentile interval matches the per-method interval, while the
    shared resamples also give paired intervals for method differences.
    """
    if frame.empty:
        return np.full((0, len(score_cols)), math.nan)
    grouped = [
        (
            group["h_i"].to_numpy(dtype=int),
            group[score_cols].to_numpy(dtype=float),
        )
        for _, group in frame.groupby("source_row_id", sort=False)
    ]
    rng = np.random.default_rng(seed)
    group_indices = np.arange(len(grouped))
    values = np.full((n_samples, len(score_cols)), math.nan)
    for sample_idx in range(n_samples):
        sampled = rng.choice(group_indices, size=len(grouped), replace=True)
        sampled_y = np.concatenate([grouped[idx][0] for idx in sampled])
        sampled_scores = np.concatenate([grouped[idx][1] for idx in sampled])
        for col_idx in range(len(score_cols)):
            values[sample_idx, col_idx] = average_precision(
                sampled_y, sampled_scores[:, col_idx]
            )
    return values


def _percentile_interval(values: np.ndarray) -> tuple[float, float]:
    clean = values[~np.isnan(values)]
    if clean.size == 0:
        return math.nan, math.nan
    return float(np.percentile(clean, 2.5)), float(np.percentile(clean, 97.5))


def _read_method_frame(
    path: Path,
    *,
    method_key: str,
    lang: str,
) -> pd.DataFrame:
    spec = METHOD_SPECS[method_key]
    score_col = str(spec["score_col"])
    source_score_col = str(spec.get("source_score_col", score_col))
    language_col = spec.get("language_col")
    if not path.exists():
        raise FileNotFoundError(
            f"{spec['display']} token attribution CSV not found: {path}"
        )
    usecols = JOIN_KEYS + ["h_i", source_score_col]
    if language_col is not None:
        usecols.append(str(language_col))
    frame = pd.read_csv(
        path,
        usecols=usecols,
        keep_default_na=False,
    )
    if language_col is not None:
        language_col = str(language_col)
        frame = frame[frame[language_col].astype(str).eq(lang)].copy()
        if frame.empty:
            raise ValueError(
                f"{spec['display']} has no rows for language {lang!r}: "
                f"{path}"
            )
        frame = frame.drop(columns=language_col)
    if source_score_col != score_col:
        frame = frame.rename(columns={source_score_col: score_col})
    raw_labels = pd.to_numeric(frame["h_i"], errors="raise")
    invalid_labels = ~raw_labels.isin([0, 1])
    frame["h_i"] = raw_labels
    frame[score_col] = frame[score_col].astype(float)
    if invalid_labels.any():
        examples = frame.loc[invalid_labels, JOIN_KEYS + ["h_i"]].head(5)
        raise ValueError(
            f"{spec['display']} contains non-binary h_i labels; "
            f"examples: {examples.to_dict('records')}"
        )
    frame["h_i"] = raw_labels.astype(int)
    finite_scores = np.isfinite(frame[score_col].to_numpy(dtype=float))
    if not finite_scores.all():
        examples = frame.loc[~finite_scores, JOIN_KEYS + [score_col]].head(5)
        raise ValueError(
            f"{spec['display']} contains non-finite scores; "
            f"examples: {examples.to_dict('records')}"
        )
    if frame.duplicated(JOIN_KEYS).any():
        examples = (
            frame.loc[frame.duplicated(JOIN_KEYS, keep=False), JOIN_KEYS]
            .head(5)
            .to_dict("records")
        )
        raise ValueError(
            f"{spec['display']} contains duplicate token keys; examples: {examples}"
        )
    return frame


def load_selected_common_token_scores(
    method_dirs: dict[str, Path],
    methods: list[str],
    lang: str,
) -> pd.DataFrame:
    if len(methods) < 2:
        raise ValueError("At least two methods are required for comparison.")
    unknown = [method for method in methods if method not in METHOD_SPECS]
    if unknown:
        raise ValueError(f"Unknown attribution methods: {unknown}")
    if len(set(methods)) != len(methods):
        raise ValueError(f"Duplicate methods are not allowed: {methods}")

    frames: dict[str, pd.DataFrame] = {}
    for method in methods:
        spec = METHOD_SPECS[method]
        path = method_dirs[method] / str(spec["filename"]).format(lang=lang)
        frames[method] = _read_method_frame(
            path,
            method_key=method,
            lang=lang,
        ).rename(
            columns={"h_i": f"h_i_{method}"}
        )

    if "ig" in frames:
        original_keys = pd.MultiIndex.from_frame(frames["ig"][JOIN_KEYS])
        for variant in ("ig_mask", "ig_zero_word"):
            if variant not in frames:
                continue
            variant_keys = pd.MultiIndex.from_frame(frames[variant][JOIN_KEYS])
            missing = original_keys.difference(variant_keys)
            extra = variant_keys.difference(original_keys)
            if len(missing) or len(extra):
                raise ValueError(
                    f"{METHOD_SPECS[variant]['display']} token universe must "
                    f"exactly match original IG for {lang}; "
                    f"missing={len(missing)}, extra={len(extra)}."
                )
            original_labels = frames["ig"][
                JOIN_KEYS + ["h_i_ig"]
            ]
            variant_labels = frames[variant][
                JOIN_KEYS + [f"h_i_{variant}"]
            ]
            label_check = original_labels.merge(
                variant_labels,
                on=JOIN_KEYS,
                how="inner",
                validate="one_to_one",
            )
            mismatch = (
                label_check["h_i_ig"]
                != label_check[f"h_i_{variant}"]
            )
            if mismatch.any():
                examples = label_check.loc[mismatch, JOIN_KEYS].head(5)
                raise ValueError(
                    f"{METHOD_SPECS[variant]['display']} labels must "
                    f"exactly match original IG for {lang}; examples: "
                    f"{examples.to_dict('records')}"
                )

    common: pd.DataFrame | None = None
    label_columns: list[str] = []
    for method in methods:
        frame = frames[method]
        label_columns.append(f"h_i_{method}")
        if common is None:
            common = frame
        else:
            common = common.merge(
                frame,
                on=JOIN_KEYS,
                how="inner",
                validate="one_to_one",
            )
        if common.empty:
            joined = "/".join(METHOD_SPECS[key]["display"] for key in methods)
            raise ValueError(f"No common {joined} token rows for {lang}.")

    assert common is not None
    reference_label = label_columns[0]
    mismatch_mask = np.zeros(len(common), dtype=bool)
    for label_col in label_columns[1:]:
        mismatch_mask |= (
            common[reference_label].astype(int) != common[label_col].astype(int)
        ).to_numpy()
    mismatched = common.loc[mismatch_mask]
    if not mismatched.empty:
        examples = mismatched[JOIN_KEYS].head(5).to_dict("records")
        raise ValueError(
            f"Attribution-method label mismatch for {lang}; examples: {examples}"
        )
    common = common.rename(columns={reference_label: "h_i"}).drop(
        columns=label_columns[1:]
    )
    common["h_i"] = common["h_i"].astype(int)
    return common


def load_common_token_scores(
    ig_dir: Path,
    shap_dir: Path,
    gshap_dir: Path,
    lang: str,
    attnlrp_dir: Path | None = None,
) -> pd.DataFrame:
    """Backward-compatible wrapper for the original three-method API."""

    method_dirs = {
        "ig": ig_dir,
        "shap": shap_dir,
        "gshap": gshap_dir,
    }
    methods = list(DEFAULT_METHODS)
    if attnlrp_dir is not None:
        method_dirs["attnlrp"] = attnlrp_dir
        methods.append("attnlrp")
    return load_selected_common_token_scores(method_dirs, methods, lang)


def methods_present(frame: pd.DataFrame) -> list[str]:
    return [
        method
        for method in METHOD_SPECS
        if str(METHOD_SPECS[method]["score_col"]) in frame.columns
    ]


def summarize_language(
    *,
    lang: str,
    common: pd.DataFrame,
    bootstrap_samples: int,
    bootstrap_seed: int,
    methods: list[str] | None = None,
) -> dict[str, object]:
    selected = methods if methods is not None else methods_present(common)
    labels = common["h_i"].to_numpy(dtype=int)
    prevalence = float(common["h_i"].mean())
    row: dict[str, object] = {
        "row_type": "language",
        "language": lang,
        "methods": ",".join(selected),
        "evaluated_pairs_common": int(common["source_row_id"].nunique()),
        "evaluable_tokens_common": int(len(common)),
        "positive_edit_tokens_common": int(common["h_i"].sum()),
        "edit_prevalence": prevalence,
        "bootstrap_samples": bootstrap_samples,
        "bootstrap_seed": bootstrap_seed,
    }
    score_cols = [str(METHOD_SPECS[method]["score_col"]) for method in selected]
    boot = bootstrap_pair_average_precision_matrix(
        common,
        score_cols=score_cols,
        n_samples=bootstrap_samples,
        seed=bootstrap_seed,
    )
    for method_idx, method in enumerate(selected):
        score_col = score_cols[method_idx]
        scores = common[score_col].to_numpy(dtype=float)
        ap = average_precision(labels, scores)
        ci_low, ci_high = _percentile_interval(boot[:, method_idx])
        row[f"{method}_auprc_ap"] = ap
        row[f"{method}_auprc_ci_low"] = ci_low
        row[f"{method}_auprc_ci_high"] = ci_high
        row[f"{method}_minus_prev_pp"] = (ap - prevalence) * 100.0

    for minuend, subtrahend in itertools.permutations(selected, 2):
        row[f"{minuend}_minus_{subtrahend}_pp"] = (
            float(row[f"{minuend}_auprc_ap"])
            - float(row[f"{subtrahend}_auprc_ap"])
        ) * 100.0
        diff_low, diff_high = _percentile_interval(
            (boot[:, selected.index(minuend)] - boot[:, selected.index(subtrahend)]) * 100.0
        )
        row[f"{minuend}_minus_{subtrahend}_pp_ci_low"] = diff_low
        row[f"{minuend}_minus_{subtrahend}_pp_ci_high"] = diff_high
    return row


def macro_row(
    language_rows: list[dict[str, object]],
    methods: list[str] | None = None,
) -> dict[str, object]:
    selected = (
        methods
        if methods is not None
        else (
            str(language_rows[0].get("methods", "")).split(",")
            if language_rows
            else []
        )
    )
    row: dict[str, object] = {
        "row_type": "macro_unweighted_descriptive",
        "language": "macro_unweighted",
        "methods": ",".join(selected),
        "evaluated_pairs_common": "",
        "evaluable_tokens_common": "",
        "positive_edit_tokens_common": "",
        "bootstrap_samples": (
            language_rows[0]["bootstrap_samples"] if language_rows else ""
        ),
        "bootstrap_seed": language_rows[0]["bootstrap_seed"] if language_rows else "",
    }
    numeric_cols = ["edit_prevalence"]
    for method in selected:
        numeric_cols.extend(
            [
                f"{method}_auprc_ap",
                f"{method}_auprc_ci_low",
                f"{method}_auprc_ci_high",
                f"{method}_minus_prev_pp",
            ]
        )
    numeric_cols.extend(
        f"{left}_minus_{right}_pp"
        for left, right in itertools.permutations(selected, 2)
    )
    for column in numeric_cols:
        values = [
            float(item[column])
            for item in language_rows
            if column in item and not math.isnan(float(item[column]))
        ]
        row[column] = float(np.mean(values)) if values else math.nan
    return row


def build_curve_rows(
    lang: str,
    common: pd.DataFrame,
    methods: list[str] | None = None,
) -> list[dict[str, object]]:
    selected = methods if methods is not None else methods_present(common)
    rows: list[dict[str, object]] = []
    prevalence = float(common["h_i"].mean())
    labels = common["h_i"].to_numpy(dtype=int)
    for method in selected:
        spec = METHOD_SPECS[method]
        score_col = str(spec["score_col"])
        precision, recall, thresholds = precision_recall_curve(
            labels,
            common[score_col].to_numpy(dtype=float),
        )
        for idx, (p_value, r_value) in enumerate(
            zip(precision, recall, strict=False)
        ):
            rows.append(
                {
                    "language": lang,
                    "method_key": method,
                    "method": spec["display"],
                    "curve_index": idx,
                    "precision": float(p_value),
                    "recall": float(r_value),
                    "threshold": (
                        float(thresholds[idx]) if idx < len(thresholds) else ""
                    ),
                    "edit_prevalence": prevalence,
                }
            )
    return rows


def write_report(
    path: Path,
    rows: list[dict[str, object]],
    methods: list[str] | None = None,
) -> None:
    language_rows = [row for row in rows if row.get("row_type") == "language"]
    selected = (
        methods
        if methods is not None
        else (
            str(language_rows[0].get("methods", "")).split(",")
            if language_rows
            else []
        )
    )
    method_names = ", ".join(
        str(METHOD_SPECS[method]["display"]) for method in selected
    )
    total_pairs = sum(
        int(row["evaluated_pairs_common"]) for row in language_rows
    )
    total_tokens = sum(
        int(row["evaluable_tokens_common"]) for row in language_rows
    )
    header = "| Language | Prev. | " + " | ".join(
        f"{METHOD_SPECS[method]['display']} AP" for method in selected
    ) + " |"
    separator = "|---|---:|" + "---:|" * len(selected)
    lines = [
        "# Attribution-Configuration Observed-Edit Plausibility",
        "",
        f"This report compares {method_names} on the common evaluated token universe.",
        "",
        (
            f"Scope: {total_pairs:,} sentence pairs and {total_tokens:,} "
            f"tokens across {', '.join(str(row['language']) for row in language_rows)}."
        ),
        "",
    ]
    selected_set = set(selected)
    if {"ig", "ig_mask", "ig_zero_word"}.issubset(selected_set):
        lines.extend(
            [
                (
                    "IG–PAD, IG–MASK, and IG–ZERO are three reference "
                    "configurations of the same Integrated Gradients "
                    "algorithm, not three independent XAI algorithms."
                ),
                (
                    "They use the same model, complex-class logit, "
                    "straight-line path rule, attention mask, and token "
                    "cohort. Their explainer definitions differ only in "
                    "the word-embedding reference. "
                    "“Attended” means the original attention-mask value "
                    "remains 1; IG–ZERO zeroes only the word-embedding "
                    "component, while position and token-type embeddings "
                    "remain."
                ),
                (
                    "The canonical scores use 50 alpha points for "
                    "IG–PAD and 1,000 for both dense IG–MASK and "
                    "IG–ZERO integrations."
                ),
                "",
            ]
        )
    if (
        {str(row["language"]) for row in language_rows}
        == set(DEFAULT_LANGS)
        and {"gshap", "attnlrp"}.intersection(selected_set)
    ):
        lines.extend(
            [
                (
                    "Catalan is retained in the five-language IG "
                    "reference-sensitivity analysis but excluded from "
                    "this common-universe report because not all selected "
                    "comparator configurations have Catalan outputs."
                ),
                "",
            ]
        )
    lines.extend(
        [
            "## Language Summary",
            "",
            header,
            separator,
        ]
    )
    for row in language_rows:
        values = " | ".join(
            f"{float(row[f'{method}_auprc_ap']):.4f}" for method in selected
        )
        lines.append(
            f"| {row['language']} | {float(row['edit_prevalence']):.4f} | "
            f"{values} |"
        )

    macro = next(
        (
            row
            for row in rows
            if row.get("row_type") == "macro_unweighted_descriptive"
        ),
        None,
    )
    if macro:
        lines.extend(
            [
                "",
                "## Unweighted Four-Language Macro (Descriptive)",
                "",
            ]
        )
        for method in selected:
            lines.append(
                f"- {METHOD_SPECS[method]['display']} AP: "
                f"`{float(macro[f'{method}_auprc_ap']):.4f}`."
            )
        contrast_pairs = (
            [
                ("ig_mask", "ig"),
                ("ig_zero_word", "ig"),
                ("ig_zero_word", "ig_mask"),
                ("gshap", "ig"),
                ("shap", "ig_mask"),
                ("shap", "ig_zero_word"),
                ("attnlrp", "ig_mask"),
                ("attnlrp", "ig_zero_word"),
            ]
            if selected == PRIMARY_SIX_METHODS
            else list(itertools.combinations(selected, 2))
        )
        lines.extend(
            [
                "",
                "## Descriptive Pairwise Macro Gaps",
                "",
                (
                    "These are point differences; no paired confidence "
                    "intervals are reported in this cross-configuration "
                    "table."
                ),
                (
                    "The source IG reference-sensitivity report contains "
                    "paired pair-bootstrap intervals for the three "
                    "within-IG contrasts."
                ),
                "",
                "| Difference | Percentage points |",
                "|---|---:|",
            ]
        )
        for left, right in contrast_pairs:
            key = f"{left}_minus_{right}_pp"
            lines.append(
                f"| {METHOD_SPECS[left]['display']} - "
                f"{METHOD_SPECS[right]['display']} | "
                f"{float(macro[key]):.3f} |"
            )
    lines.extend(
        [
            "",
            "## Output Files",
            "",
            (
                "- `method_language_auprc.csv`: language-level AP, "
                "intervals, prevalence gaps, and pairwise gaps."
            ),
            "- `method_macro_auprc.csv`: unweighted macro summary.",
            "- `method_pr_curves_<lang>.csv`: common-universe PR curves.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def default_output_dir(protocol_dir: Path, methods: list[str]) -> Path:
    if methods == DEFAULT_METHODS:
        name = "ig_vs_gradient_shap_vs_shap_4lang"
    elif methods == FOUR_METHODS:
        name = (
            "ig_vs_gradient_shap_vs_shap_vs_attention_lrp_legacy4_4lang"
        )
    elif methods == PRIMARY_SIX_METHODS:
        name = "ig_vs_gradient_shap_vs_shap_vs_attention_lrp_4lang"
    elif methods == BASELINE_STUDY_METHODS:
        name = "ig_vs_gradient_shap_baselines_vs_shap_vs_attention_lrp_4lang"
    elif methods == COMBINED_BASELINE_METHODS:
        name = "ig_vs_gradient_shap_vs_shap_vs_attention_lrp_4lang"
    else:
        name = "_vs_".join(methods) + "_4lang"
    return protocol_dir / "comparisons" / name


def main() -> None:
    args = parse_args()
    input_dir = (
        args.project_root.resolve()
        / "reports"
        / "uncertainty_filtering"
        / args.run_id
    )
    protocol_dir = input_dir / "observed_edit_plausibility"
    methods_dir = protocol_dir / "methods"
    explicit_dirs = {
        "ig": args.ig_dir,
        "ig_mask": args.ig_baselines_dir,
        "ig_zero_word": args.ig_baselines_dir,
        "shap": args.shap_dir,
        "shap_logit": args.shap_logit_dir,
        "gshap": args.gshap_dir,
        "gshap_mask": args.gshap_mask_dir,
        "gshap_simple": args.gshap_simple_dir,
        "attnlrp": args.attnlrp_dir,
    }
    method_dirs = {
        method: (
            explicit_dirs[method].resolve()
            if explicit_dirs[method] is not None
            else methods_dir / str(METHOD_SPECS[method]["directory"])
        )
        for method in args.methods
    }
    if {"ig_mask", "ig_zero_word"}.issubset(args.methods):
        validate_primary_ig_baseline_run(
            method_dirs["ig_mask"],
            args.langs,
        )
    output_dir = (
        args.output_dir.resolve()
        if args.output_dir is not None
        else default_output_dir(protocol_dir, args.methods)
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    language_rows: list[dict[str, object]] = []
    for lang in args.langs:
        common = load_selected_common_token_scores(
            method_dirs,
            args.methods,
            lang,
        )
        language_rows.append(
            summarize_language(
                lang=lang,
                common=common,
                bootstrap_samples=args.bootstrap_samples,
                bootstrap_seed=args.bootstrap_seed,
                methods=args.methods,
            )
        )
        pd.DataFrame(build_curve_rows(lang, common, args.methods)).to_csv(
            output_dir / f"method_pr_curves_{lang}.csv",
            index=False,
        )

    all_rows = language_rows + [macro_row(language_rows, args.methods)]
    summary = pd.DataFrame(all_rows)
    summary[summary["row_type"] == "language"].to_csv(
        output_dir / "method_language_auprc.csv",
        index=False,
    )
    summary[summary["row_type"] != "language"].to_csv(
        output_dir / "method_macro_auprc.csv",
        index=False,
    )
    write_report(
        output_dir / "attribution_methods_plausibility_report.md",
        all_rows,
        args.methods,
    )
    print(f"Saved attribution-method comparison to: {output_dir}")


if __name__ == "__main__":
    main()
