#!/usr/bin/env python3
"""Plot observed-edit plausibility precision-recall curves."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve


DEFAULT_RUN_ID = "2026-02-28_fullCorpus_v1"
DEFAULT_LANGS = ["en", "es", "fr", "it", "ca"]


def parse_args() -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parents[3]
    protocol_dir = (
        repo_root
        / "reports"
        / "uncertainty_filtering"
        / DEFAULT_RUN_ID
        / "observed_edit_plausibility"
    )
    default_output_dir = protocol_dir / "methods" / "ig"
    parser = argparse.ArgumentParser(description="Plot PR curves for observed-edit plausibility.")
    parser.add_argument("--output-dir", type=Path, default=default_output_dir)
    parser.add_argument("--shap-output-dir", type=Path, default=None)
    parser.add_argument(
        "--comparison-output-dir",
        type=Path,
        default=protocol_dir / "comparisons" / "ig_vs_shap_5lang",
    )
    parser.add_argument("--langs", nargs="+", default=DEFAULT_LANGS)
    parser.add_argument("--output-path", type=Path, default=None)
    parser.add_argument("--compare-shap", action="store_true")
    parser.add_argument("--bootstrap-samples", type=int, default=1000)
    parser.add_argument("--bootstrap-seed", type=int, default=42)
    return parser.parse_args()


def plot_pr_curves(output_dir: Path, langs: list[str], output_path: Path | None = None) -> Path:
    output_dir = output_dir.resolve()
    output_path = (
        output_path.resolve()
        if output_path is not None
        else output_dir / "fig_pr_curves_ig.pdf"
    )
    fig, axes = plt.subplots(1, len(langs), figsize=(3.2 * len(langs), 3.3), sharey=True)
    if len(langs) == 1:
        axes = [axes]

    for ax, lang in zip(axes, langs, strict=False):
        curve_path = output_dir / f"pr_curve_ig_{lang}.csv"
        if not curve_path.exists():
            raise FileNotFoundError(f"PR curve CSV not found: {curve_path}")
        curve = pd.read_csv(curve_path)
        if curve.empty:
            raise ValueError(f"PR curve CSV is empty: {curve_path}")
        prevalence = float(pd.to_numeric(curve["edit_prevalence"], errors="coerce").dropna().iloc[0])
        ax.plot(curve["recall"], curve["precision"], color="#1f77b4", linewidth=1.8)
        ax.axhline(prevalence, color="#777777", linestyle="--", linewidth=1.0)
        ax.set_title(lang)
        ax.set_xlabel("Recall")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.grid(True, color="#dddddd", linewidth=0.6, alpha=0.8)
        ax.text(
            0.04,
            0.06,
            f"prev={prevalence:.3f}",
            transform=ax.transAxes,
            fontsize=8,
            color="#555555",
        )
    axes[0].set_ylabel("Precision")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def average_precision(y_true: np.ndarray, y_score: np.ndarray) -> float:
    if y_true.size == 0:
        return math.nan
    if int(y_true.sum()) == 0:
        return 0.0
    return float(average_precision_score(y_true, y_score))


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
    boot_values = []
    for _ in range(n_samples):
        sampled_indices = rng.choice(group_indices, size=len(grouped), replace=True)
        sampled_y = np.concatenate([grouped[idx][0] for idx in sampled_indices])
        sampled_scores = np.concatenate([grouped[idx][1] for idx in sampled_indices])
        boot_values.append(average_precision(sampled_y, sampled_scores))
    clean = np.asarray([value for value in boot_values if not math.isnan(value)], dtype=float)
    if clean.size == 0:
        return math.nan, math.nan
    return float(np.percentile(clean, 2.5)), float(np.percentile(clean, 97.5))


def load_common_token_scores(output_dir: Path, shap_output_dir: Path, lang: str) -> pd.DataFrame:
    ig_path = output_dir / f"token_attributions_ig_{lang}.csv"
    shap_path = shap_output_dir / f"token_attributions_shap_{lang}.csv"
    if not ig_path.exists():
        raise FileNotFoundError(f"IG token attribution CSV not found: {ig_path}")
    if not shap_path.exists():
        raise FileNotFoundError(f"SHAP token attribution CSV not found: {shap_path}")

    join_keys = ["source_row_id", "wiki_token_idx", "wiki_token"]
    ig = pd.read_csv(ig_path, usecols=join_keys + ["h_i", "ig_score"])
    shap = pd.read_csv(shap_path, usecols=join_keys + ["h_i", "shap_score"])
    common = ig.merge(shap, on=join_keys, how="inner", suffixes=("_ig", "_shap"), validate="one_to_one")
    if common.empty:
        raise ValueError(f"No common IG/SHAP token rows for language {lang}.")
    mismatched_labels = common[common["h_i_ig"].astype(int) != common["h_i_shap"].astype(int)]
    if not mismatched_labels.empty:
        examples = mismatched_labels[join_keys].head(5).to_dict("records")
        raise ValueError(f"IG/SHAP label mismatch for {lang}; examples: {examples}")
    common = common.rename(columns={"h_i_ig": "h_i"}).drop(columns=["h_i_shap"])
    common["h_i"] = common["h_i"].astype(int)
    common["ig_score"] = common["ig_score"].astype(float)
    common["shap_score"] = common["shap_score"].astype(float)
    return common


def build_common_curve_rows(lang: str, common: pd.DataFrame, prevalence: float) -> list[dict[str, object]]:
    rows = []
    for method, score_col in [("IG", "ig_score"), ("SHAP", "shap_score")]:
        precision, recall, thresholds = precision_recall_curve(
            common["h_i"].to_numpy(dtype=int),
            common[score_col].to_numpy(dtype=float),
        )
        for idx, (p_value, r_value) in enumerate(zip(precision, recall, strict=False)):
            threshold = thresholds[idx] if idx < len(thresholds) else math.nan
            rows.append(
                {
                    "language": lang,
                    "method": method,
                    "curve_index": idx,
                    "precision": float(p_value),
                    "recall": float(r_value),
                    "threshold": float(threshold) if not math.isnan(float(threshold)) else "",
                    "edit_prevalence": prevalence,
                }
            )
    return rows


def macro_comparison_row(summary_rows: list[dict[str, object]]) -> dict[str, object]:
    numeric_cols = [
        "edit_prevalence",
        "ig_auprc_ap",
        "ig_auprc_ci_low",
        "ig_auprc_ci_high",
        "shap_auprc_ap",
        "shap_auprc_ci_low",
        "shap_auprc_ci_high",
        "ig_minus_prev_pp",
        "shap_minus_prev_pp",
        "shap_minus_ig_pp",
    ]
    row = {
        "row_type": "macro_unweighted_descriptive",
        "language": "macro_unweighted",
        "evaluated_pairs_common": "",
        "evaluable_tokens_common": "",
        "positive_edit_tokens_common": "",
        "bootstrap_samples": summary_rows[0]["bootstrap_samples"] if summary_rows else "",
        "bootstrap_seed": summary_rows[0]["bootstrap_seed"] if summary_rows else "",
    }
    for col in numeric_cols:
        values = [float(item[col]) for item in summary_rows if not math.isnan(float(item[col]))]
        row[col] = float(np.mean(values)) if values else math.nan
    return row


def plot_common_ig_shap_pr_curves(
    *,
    output_dir: Path,
    shap_output_dir: Path,
    comparison_output_dir: Path,
    langs: list[str],
    output_path: Path | None = None,
    bootstrap_samples: int = 1000,
    bootstrap_seed: int = 42,
) -> Path:
    output_dir = output_dir.resolve()
    shap_output_dir = shap_output_dir.resolve()
    comparison_output_dir = comparison_output_dir.resolve()
    comparison_output_dir.mkdir(parents=True, exist_ok=True)
    output_path = (
        output_path.resolve()
        if output_path is not None
        else comparison_output_dir / "fig_pr_curves.pdf"
    )

    curves_by_lang: dict[str, pd.DataFrame] = {}
    summary_rows: list[dict[str, object]] = []

    for lang in langs:
        common = load_common_token_scores(output_dir, shap_output_dir, lang)
        prevalence = float(common["h_i"].mean())
        y_true = common["h_i"].to_numpy(dtype=int)
        ig_scores = common["ig_score"].to_numpy(dtype=float)
        shap_scores = common["shap_score"].to_numpy(dtype=float)
        ig_ap = average_precision(y_true, ig_scores)
        shap_ap = average_precision(y_true, shap_scores)
        ig_ci_low, ig_ci_high = bootstrap_pair_average_precision(
            common,
            score_col="ig_score",
            n_samples=bootstrap_samples,
            seed=bootstrap_seed,
        )
        shap_ci_low, shap_ci_high = bootstrap_pair_average_precision(
            common,
            score_col="shap_score",
            n_samples=bootstrap_samples,
            seed=bootstrap_seed,
        )

        curve_rows = build_common_curve_rows(lang, common, prevalence)
        curve = pd.DataFrame(curve_rows)
        curves_by_lang[lang] = curve
        curve.to_csv(
            comparison_output_dir / f"pr_curve_common_ig_shap_{lang}.csv",
            index=False,
        )

        summary_rows.append(
            {
                "row_type": "language",
                "language": lang,
                "evaluated_pairs_common": int(common["source_row_id"].nunique()),
                "evaluable_tokens_common": int(len(common)),
                "positive_edit_tokens_common": int(common["h_i"].sum()),
                "edit_prevalence": prevalence,
                "ig_auprc_ap": ig_ap,
                "ig_auprc_ci_low": ig_ci_low,
                "ig_auprc_ci_high": ig_ci_high,
                "shap_auprc_ap": shap_ap,
                "shap_auprc_ci_low": shap_ci_low,
                "shap_auprc_ci_high": shap_ci_high,
                "ig_minus_prev_pp": (ig_ap - prevalence) * 100.0,
                "shap_minus_prev_pp": (shap_ap - prevalence) * 100.0,
                "shap_minus_ig_pp": (shap_ap - ig_ap) * 100.0,
                "bootstrap_samples": bootstrap_samples,
                "bootstrap_seed": bootstrap_seed,
            }
        )

    summary = pd.DataFrame(summary_rows + [macro_comparison_row(summary_rows)])
    summary.to_csv(
        comparison_output_dir / "auprc_comparison_ig_shap_common.csv",
        index=False,
    )

    fig, axes = plt.subplots(1, len(langs), figsize=(3.35 * len(langs), 3.35), sharey=True)
    if len(langs) == 1:
        axes = [axes]

    for ax, lang in zip(axes, langs, strict=False):
        curve = curves_by_lang[lang]
        prevalence = float(pd.to_numeric(curve["edit_prevalence"], errors="coerce").dropna().iloc[0])
        ig_curve = curve[curve["method"] == "IG"]
        shap_curve = curve[curve["method"] == "SHAP"]
        ax.axhline(prevalence, color="#777777", linestyle="--", linewidth=1.0, label="Prevalence")
        ax.plot(ig_curve["recall"], ig_curve["precision"], color="#1f77b4", linewidth=1.9, label="IG")
        ax.plot(shap_curve["recall"], shap_curve["precision"], color="#ff7f0e", linewidth=1.9, label="SHAP")
        ax.set_title(lang)
        ax.set_xlabel("Recall")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.grid(True, color="#dddddd", linewidth=0.6, alpha=0.8)
        ax.text(
            0.04,
            0.06,
            f"prev={prevalence:.3f}",
            transform=ax.transAxes,
            fontsize=8,
            color="#555555",
        )
    axes[0].set_ylabel("Precision")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def main() -> None:
    args = parse_args()
    if args.compare_shap:
        shap_output_dir = (
            args.shap_output_dir
            if args.shap_output_dir is not None
            else args.output_dir.parent / "shap"
        )
        path = plot_common_ig_shap_pr_curves(
            output_dir=args.output_dir,
            shap_output_dir=shap_output_dir,
            comparison_output_dir=args.comparison_output_dir,
            langs=args.langs,
            output_path=args.output_path,
            bootstrap_samples=args.bootstrap_samples,
            bootstrap_seed=args.bootstrap_seed,
        )
    else:
        path = plot_pr_curves(args.output_dir, args.langs, args.output_path)
    print(f"Saved PR curve figure to: {path}")


if __name__ == "__main__":
    main()
