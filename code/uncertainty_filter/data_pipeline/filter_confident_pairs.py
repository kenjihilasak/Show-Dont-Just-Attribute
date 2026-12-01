#!/usr/bin/env python3
"""Filter confident Wiki-complex/Vikidia-simple sentence pairs."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


DEFAULT_RUN_ID = "2026-02-28_fullCorpus_v1"
DEFAULT_LANGS = ["en", "es", "fr", "it", "ca"]
REQUIRED_COLUMNS = {
    "language",
    "source_row_id",
    "num_doc",
    "wiki_text",
    "viki_text",
    "wiki_predicted_label",
    "wiki_SMP_max_mean_uncertainty",
    "viki_predicted_label",
    "viki_SMP_max_mean_uncertainty",
}


def parse_args() -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parents[3]

    parser = argparse.ArgumentParser(
        description=(
            "Filter uncertainty-scored pairs where Wikipedia is confidently "
            "complex and Vikidia is confidently simple."
        )
    )
    parser.add_argument("--run-id", default=DEFAULT_RUN_ID)
    parser.add_argument("--langs", nargs="+", default=DEFAULT_LANGS)
    parser.add_argument("--input-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--uncertainty-threshold", type=float, default=0.10)
    parser.add_argument("--complex-label", default="complex")
    parser.add_argument("--simple-label", default="simple")
    args = parser.parse_args()

    default_dir = repo_root / "reports" / "uncertainty_filtering" / args.run_id
    if args.input_dir is None:
        args.input_dir = default_dir
    if args.output_dir is None:
        args.output_dir = default_dir
    if args.uncertainty_threshold < 0:
        raise ValueError("--uncertainty-threshold must be non-negative.")
    return args


def count_and_pct(mask: pd.Series, total: int) -> tuple[int, float]:
    count = int(mask.sum())
    pct = (count / total * 100.0) if total else 0.0
    return count, pct


def summarize_and_filter(
    df: pd.DataFrame,
    lang: str,
    threshold: float,
    complex_label: str,
    simple_label: str,
) -> tuple[pd.DataFrame, dict[str, float | int | str]]:
    total = len(df)
    wiki_complex = df["wiki_predicted_label"].eq(complex_label)
    wiki_confident_complex = wiki_complex & df["wiki_SMP_max_mean_uncertainty"].lt(threshold)
    viki_simple = df["viki_predicted_label"].eq(simple_label)
    viki_confident_simple = viki_simple & df["viki_SMP_max_mean_uncertainty"].lt(threshold)
    selected = wiki_confident_complex & viki_confident_simple

    filtered = df.loc[selected].copy()

    summary: dict[str, float | int | str] = {
        "language": lang,
        "total_pairs": total,
        "uncertainty_threshold": threshold,
    }
    metrics = {
        "wiki_predicted_complex": wiki_complex,
        "wiki_confident_complex": wiki_confident_complex,
        "viki_predicted_simple": viki_simple,
        "viki_confident_simple": viki_confident_simple,
        "confident_wiki_complex_viki_simple": selected,
    }
    for name, mask in metrics.items():
        count, pct = count_and_pct(mask, total)
        summary[f"{name}_count"] = count
        summary[f"{name}_pct"] = pct

    return filtered, summary


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    summary_rows = []
    for lang in args.langs:
        scores_path = args.input_dir / f"uncertainty_scores_{lang}.csv"
        df = pd.read_csv(scores_path, encoding="utf-8-sig")
        missing = REQUIRED_COLUMNS.difference(df.columns)
        if missing:
            raise ValueError(f"{scores_path} is missing required columns: {sorted(missing)}")

        filtered, summary = summarize_and_filter(
            df=df,
            lang=lang,
            threshold=args.uncertainty_threshold,
            complex_label=args.complex_label,
            simple_label=args.simple_label,
        )
        filtered_path = args.output_dir / f"confident_wiki_complex_viki_simple_{lang}.csv"
        filtered.to_csv(filtered_path, index=False)
        summary_rows.append(summary)
        print(f"Saved {len(filtered):,} filtered rows: {filtered_path}")

    summary_df = pd.DataFrame(summary_rows)
    summary_path = args.output_dir / "confident_filter_summary.csv"
    summary_df.to_csv(summary_path, index=False)
    print(f"Saved summary: {summary_path}")
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
