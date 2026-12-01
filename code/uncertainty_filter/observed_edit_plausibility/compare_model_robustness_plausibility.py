#!/usr/bin/env python3
"""Compare IG vs SHAP observed-edit plausibility across classifier checkpoints."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score


DEFAULT_RUN_ID = "2026-02-28_fullCorpus_v1"
DEFAULT_LANGS = ["en", "es", "fr", "it", "ca"]


def parse_args() -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parents[3]
    parser = argparse.ArgumentParser(description="Summarize model-robustness IG/SHAP plausibility outputs.")
    parser.add_argument("--project-root", type=Path, default=repo_root)
    parser.add_argument("--run-id", default=DEFAULT_RUN_ID)
    parser.add_argument("--langs", nargs="+", default=DEFAULT_LANGS)
    parser.add_argument(
        "--registry",
        type=Path,
        default=repo_root / "config" / "model_robustness_checkpoints.json",
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--bootstrap-samples", type=int, default=1000)
    parser.add_argument("--bootstrap-seed", type=int, default=42)
    return parser.parse_args()


def load_registry(path: Path) -> list[dict[str, object]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    models = data.get("models", [])
    if not isinstance(models, list) or not models:
        raise ValueError(f"No models found in registry: {path}")
    required = {"slug", "model_id", "train_language", "reuse_existing_outputs", "target_label_id"}
    for model in models:
        missing = required.difference(model)
        if missing:
            raise ValueError(f"Model registry row missing {sorted(missing)}: {model}")
    return models


def model_output_dirs(input_dir: Path, model: dict[str, object]) -> tuple[Path, Path]:
    if bool(model["reuse_existing_outputs"]):
        methods_dir = input_dir / "observed_edit_plausibility" / "methods"
        return methods_dir / "ig", methods_dir / "shap"
    base = input_dir / "model_robustness" / str(model["slug"])
    methods_dir = base / "observed_edit_plausibility" / "methods"
    return methods_dir / "ig", methods_dir / "shap"


def average_precision(labels: np.ndarray, scores: np.ndarray) -> float:
    if labels.size == 0:
        return math.nan
    if int(labels.sum()) == 0:
        return 0.0
    return float(average_precision_score(labels, scores))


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
        (group["h_i"].to_numpy(dtype=int), group[score_col].to_numpy(dtype=float))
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
    clean = np.asarray([value for value in values if not math.isnan(value)], dtype=float)
    if clean.size == 0:
        return math.nan, math.nan
    return float(np.percentile(clean, 2.5)), float(np.percentile(clean, 97.5))


def load_common_token_scores(ig_dir: Path, shap_dir: Path, lang: str) -> pd.DataFrame:
    ig_path = ig_dir / f"token_attributions_ig_{lang}.csv"
    shap_path = shap_dir / f"token_attributions_shap_{lang}.csv"
    if not ig_path.exists() or not shap_path.exists():
        missing = [str(path) for path in [ig_path, shap_path] if not path.exists()]
        raise FileNotFoundError("; ".join(missing))

    join_keys = ["source_row_id", "wiki_token_idx", "wiki_token"]
    ig = pd.read_csv(ig_path, usecols=join_keys + ["h_i", "ig_score"])
    shap = pd.read_csv(shap_path, usecols=join_keys + ["h_i", "shap_score"])
    common = ig.merge(shap, on=join_keys, how="inner", suffixes=("_ig", "_shap"), validate="one_to_one")
    if common.empty:
        raise ValueError(f"No common token rows for {lang}: {ig_path} vs {shap_path}")
    mismatched = common[common["h_i_ig"].astype(int) != common["h_i_shap"].astype(int)]
    if not mismatched.empty:
        examples = mismatched[join_keys].head(5).to_dict("records")
        raise ValueError(f"IG/SHAP label mismatch for {lang}; examples: {examples}")
    common = common.rename(columns={"h_i_ig": "h_i"}).drop(columns=["h_i_shap"])
    common["h_i"] = common["h_i"].astype(int)
    common["ig_score"] = common["ig_score"].astype(float)
    common["shap_score"] = common["shap_score"].astype(float)
    return common


def summarize_model_language(
    *,
    model: dict[str, object],
    lang: str,
    common: pd.DataFrame,
    bootstrap_samples: int,
    bootstrap_seed: int,
) -> dict[str, object]:
    labels = common["h_i"].to_numpy(dtype=int)
    ig_scores = common["ig_score"].to_numpy(dtype=float)
    shap_scores = common["shap_score"].to_numpy(dtype=float)
    prevalence = float(common["h_i"].mean())
    ig_ap = average_precision(labels, ig_scores)
    shap_ap = average_precision(labels, shap_scores)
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
    train_language = str(model["train_language"])
    return {
        "row_type": "language",
        "model_slug": model["slug"],
        "model_id": model["model_id"],
        "train_language": train_language,
        "language": lang,
        "heldout_language": bool(lang != train_language),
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


def macro_rows(language_rows: list[dict[str, object]]) -> list[dict[str, object]]:
    rows = []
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
    for model_slug, model_rows in pd.DataFrame(language_rows).groupby("model_slug", sort=False):
        for heldout_only in [False, True]:
            subset = model_rows[model_rows["heldout_language"]] if heldout_only else model_rows
            if subset.empty:
                continue
            first = subset.iloc[0].to_dict()
            row = {
                "row_type": "macro_heldout" if heldout_only else "macro_all_available",
                "model_slug": model_slug,
                "model_id": first["model_id"],
                "train_language": first["train_language"],
                "language": "macro_heldout" if heldout_only else "macro_all_available",
                "heldout_language": heldout_only,
                "evaluated_pairs_common": "",
                "evaluable_tokens_common": "",
                "positive_edit_tokens_common": "",
                "bootstrap_samples": first["bootstrap_samples"],
                "bootstrap_seed": first["bootstrap_seed"],
            }
            for col in numeric_cols:
                row[col] = float(subset[col].astype(float).mean())
            rows.append(row)
    return rows


def write_report(path: Path, language_rows: list[dict[str, object]], macro_summary: pd.DataFrame) -> None:
    lines = [
        "# Model Robustness Observed-Edit Plausibility",
        "",
        "This report summarizes IG vs SHAP AP/AUPRC on the fixed 1-to-1 observed-edit corpus.",
        "Training-language rows are excluded from `macro_heldout` summaries.",
        "",
        "## Held-out macro summary",
        "",
    ]
    heldout = macro_summary[macro_summary["row_type"] == "macro_heldout"]
    if heldout.empty:
        lines.append("No held-out macro rows are available yet.")
    else:
        for _, row in heldout.iterrows():
            lines.append(
                f"- `{row['model_slug']}` ({row['model_id']}): "
                f"IG AP={row['ig_auprc_ap']:.4f}, SHAP AP={row['shap_auprc_ap']:.4f}, "
                f"SHAP-IG={row['shap_minus_ig_pp']:.1f} pp"
            )
    lines.extend(["", "## Available language rows", ""])
    for row in language_rows:
        lines.append(
            f"- `{row['model_slug']}` {row['language']} heldout={row['heldout_language']}: "
            f"IG={row['ig_auprc_ap']:.4f}, SHAP={row['shap_auprc_ap']:.4f}, "
            f"prev={row['edit_prevalence']:.4f}"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    project_root = args.project_root.resolve()
    input_dir = project_root / "reports" / "uncertainty_filtering" / args.run_id
    output_dir = (
        args.output_dir.resolve()
        if args.output_dir is not None
        else input_dir / "model_robustness" / "comparison"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    models = load_registry(args.registry.resolve())
    language_rows: list[dict[str, object]] = []
    missing_rows: list[dict[str, object]] = []
    for model in models:
        ig_dir, shap_dir = model_output_dirs(input_dir, model)
        train_language = str(model["train_language"])
        for lang in args.langs:
            if lang == train_language and not bool(model["reuse_existing_outputs"]):
                continue
            try:
                common = load_common_token_scores(ig_dir, shap_dir, lang)
            except FileNotFoundError as exc:
                missing_rows.append(
                    {
                        "model_slug": model["slug"],
                        "model_id": model["model_id"],
                        "language": lang,
                        "reason": "missing_output",
                        "detail": str(exc),
                    }
                )
                continue
            language_rows.append(
                summarize_model_language(
                    model=model,
                    lang=lang,
                    common=common,
                    bootstrap_samples=args.bootstrap_samples,
                    bootstrap_seed=args.bootstrap_seed,
                )
            )

    language_summary = pd.DataFrame(language_rows)
    macro_summary = pd.DataFrame(macro_rows(language_rows)) if language_rows else pd.DataFrame()
    missing = pd.DataFrame(missing_rows)

    language_summary.to_csv(output_dir / "model_language_auprc.csv", index=False)
    macro_summary.to_csv(output_dir / "model_macro_auprc.csv", index=False)
    missing.to_csv(output_dir / "missing_outputs.csv", index=False)
    write_report(output_dir / "model_robustness_report.md", language_rows, macro_summary)
    print(f"Saved model robustness comparison to: {output_dir}")


if __name__ == "__main__":
    main()
