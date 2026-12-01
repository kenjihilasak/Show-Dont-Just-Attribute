#!/usr/bin/env python3
"""Refresh the observed-edit output README from completed comparison files."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from .compare_methods import COMBINED_BASELINE_METHODS, METHOD_SPECS


BEGIN_MARKER = "<!-- BEGIN GSHAP BASELINE STUDY STATUS -->"
END_MARKER = "<!-- END GSHAP BASELINE STUDY STATUS -->"
EXPECTED_LANGUAGES = ["en", "es", "fr", "it"]
COMPARISON_DIRNAME = "ig_vs_gradient_shap_vs_shap_vs_attention_lrp_4lang"


def parse_args() -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parents[3]
    parser = argparse.ArgumentParser(
        description="Refresh observed-edit README from the eight-configuration comparison."
    )
    parser.add_argument("--project-root", type=Path, default=repo_root)
    parser.add_argument("--run-id", default="2026-02-28_fullCorpus_v1")
    return parser.parse_args()


def validate_comparison(
    language_df: pd.DataFrame,
    macro_df: pd.DataFrame,
) -> None:
    languages = language_df["language"].astype(str).tolist()
    if languages != EXPECTED_LANGUAGES:
        raise ValueError(
            f"Expected comparison languages {EXPECTED_LANGUAGES}, found {languages}."
        )
    if len(macro_df) != 1:
        raise ValueError(f"Expected one macro row, found {len(macro_df)}.")
    expected_methods = ",".join(COMBINED_BASELINE_METHODS)
    found_methods = str(macro_df.iloc[0]["methods"])
    if found_methods != expected_methods:
        raise ValueError(
            f"Expected methods {expected_methods!r}, found {found_methods!r}."
        )
    missing = [
        f"{method}_auprc_ap"
        for method in COMBINED_BASELINE_METHODS
        if f"{method}_auprc_ap" not in macro_df.columns
    ]
    if missing:
        raise ValueError(f"Comparison is missing AP columns: {missing}")


def build_status_block(
    language_df: pd.DataFrame,
    macro_df: pd.DataFrame,
) -> str:
    macro = macro_df.iloc[0]
    lines = [
        BEGIN_MARKER,
        "## Completed GradientSHAP Baseline Study",
        "",
        "The MASK and independent-simple GradientSHAP runs are complete. The",
        "canonical comparison path",
        f"`comparisons/{COMPARISON_DIRNAME}/` now contains eight configurations on one",
        "common token universe:",
        "",
        "| Method | Reference | Macro AP | AP minus prevalence (pp) |",
        "|---|---|---:|---:|",
    ]
    references = {
        "ig": "PAD",
        "ig_mask": "MASK",
        "ig_zero_word": "Zero word embedding",
        "gshap": "PAD",
        "gshap_mask": "MASK",
        "gshap_simple": "Independent confident-simple distribution",
        "shap": "SHAP tokenizer-inferred masker",
        "attnlrp": "None",
    }
    for method in COMBINED_BASELINE_METHODS:
        display = str(METHOD_SPECS[method]["display"])
        ap = float(macro[f"{method}_auprc_ap"])
        gap = float(macro[f"{method}_minus_prev_pp"])
        lines.append(
            f"| {display} | {references[method]} | {ap:.4f} | {gap:+.3f} |"
        )
    lines.extend(
        [
            "",
            "### Common Universe",
            "",
            "| Language | Sentence pairs | Tokens | Positive edit tokens | Prevalence |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for row in language_df.to_dict("records"):
        lines.append(
            "| {language} | {pairs:,} | {tokens:,} | {positives:,} | "
            "{prevalence:.4f} |".format(
                language=row["language"],
                pairs=int(row["evaluated_pairs_common"]),
                tokens=int(row["evaluable_tokens_common"]),
                positives=int(row["positive_edit_tokens_common"]),
                prevalence=float(row["edit_prevalence"]),
            )
        )
    lines.extend(
        [
            "",
            "IG reference variants are in `methods/ig/baseline_sensitivity/`.",
            "GradientSHAP variant outputs are in `methods/gradient_shap/`,",
            "`methods/gradient_shap_mask/`, and",
            "`methods/gradient_shap_simple_distribution/`. Configuration JSON files",
            "record baseline definitions, seeds, source hashes, and sampled baseline",
            "row IDs.",
            END_MARKER,
        ]
    )
    return "\n".join(lines)


def replace_status_block(readme_text: str, new_block: str) -> str:
    if readme_text.count(BEGIN_MARKER) != 1 or readme_text.count(END_MARKER) != 1:
        raise ValueError("README must contain exactly one baseline-study marker pair.")
    before, remainder = readme_text.split(BEGIN_MARKER, maxsplit=1)
    _old, after = remainder.split(END_MARKER, maxsplit=1)
    return before + new_block + after


def main() -> None:
    args = parse_args()
    protocol_dir = (
        args.project_root.resolve()
        / "reports"
        / "uncertainty_filtering"
        / args.run_id
        / "observed_edit_plausibility"
    )
    comparison_dir = protocol_dir / "comparisons" / COMPARISON_DIRNAME
    language_df = pd.read_csv(comparison_dir / "method_language_auprc.csv")
    macro_df = pd.read_csv(comparison_dir / "method_macro_auprc.csv")
    validate_comparison(language_df, macro_df)

    readme_path = protocol_dir / "README.md"
    refreshed = replace_status_block(
        readme_path.read_text(encoding="utf-8"),
        build_status_block(language_df, macro_df),
    )
    readme_path.write_text(refreshed, encoding="utf-8")
    print(f"Refreshed completed baseline-study status in: {readme_path}")


if __name__ == "__main__":
    main()
