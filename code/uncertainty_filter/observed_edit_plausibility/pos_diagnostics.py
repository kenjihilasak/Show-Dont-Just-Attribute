#!/usr/bin/env python3
"""POS-based diagnostics for IG vs SHAP observed-edit plausibility."""

from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
from typing import Iterable

os.environ.setdefault("MPLCONFIGDIR", str(Path(os.environ.get("TMPDIR", "/tmp")) / "matplotlib"))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score


DEFAULT_RUN_ID = "2026-02-28_fullCorpus_v1"
DEFAULT_LANGS = ["en", "es", "fr", "it", "ca"]
DEFAULT_TOP_FRACTIONS = [0.05, 0.10, 0.20]
DEFAULT_PLOT_POS_ORDER = [
    "NOUN",
    "PROPN",
    "VERB",
    "ADJ",
    "ADV",
    "NUM",
    "ADP",
    "AUX",
    "CCONJ",
    "SCONJ",
    "DET",
    "PRON",
    "PART",
]

POS_ORDER = [
    "NOUN",
    "PROPN",
    "VERB",
    "ADJ",
    "ADV",
    "NUM",
    "ADP",
    "AUX",
    "CCONJ",
    "SCONJ",
    "DET",
    "PRON",
    "PART",
    "INTJ",
    "SYM",
    "X",
    "OTHER",
]
MACRO_POS_ORDER = ["lexical", "numeric", "function", "other"]
METHODS = [("IG", "ig_score", "ig_topness"), ("SHAP", "shap_score", "shap_topness")]

LEXICAL_POS = {"NOUN", "PROPN", "VERB", "ADJ", "ADV"}
FUNCTION_POS = {"ADP", "AUX", "CCONJ", "SCONJ", "DET", "PRON", "PART"}


def parse_args() -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parents[3]
    protocol_dir = (
        repo_root
        / "reports"
        / "uncertainty_filtering"
        / DEFAULT_RUN_ID
        / "observed_edit_plausibility"
    )
    ig_dir = protocol_dir / "methods" / "ig"
    parser = argparse.ArgumentParser(
        description="Build POS diagnostics for common IG/SHAP token attributions."
    )
    parser.add_argument(
        "--ig-output-dir",
        "--observed-output-dir",
        dest="ig_output_dir",
        type=Path,
        default=ig_dir,
    )
    parser.add_argument("--shap-output-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--langs", nargs="+", default=DEFAULT_LANGS)
    parser.add_argument("--top-fractions", nargs="+", type=float, default=DEFAULT_TOP_FRACTIONS)
    parser.add_argument("--plot-top-fraction", type=float, default=0.10)
    parser.add_argument(
        "--plot-pos-tags",
        nargs="+",
        default=DEFAULT_PLOT_POS_ORDER,
        help=(
            "POS tags to include in figures. CSV outputs remain complete. "
            "Default excludes sparse/opaque tags such as INTJ, SYM, X, and OTHER."
        ),
    )
    parser.add_argument("--min-ap-tokens", type=int, default=10)
    return parser.parse_args()


def normalize_pos(pos: object) -> str:
    if pd.isna(pos):
        return "OTHER"
    value = str(pos).strip().upper()
    if not value or value == "NAN":
        return "OTHER"
    return value if value in POS_ORDER else "OTHER"


def macro_pos(pos: object) -> str:
    value = normalize_pos(pos)
    if value in LEXICAL_POS:
        return "lexical"
    if value == "NUM":
        return "numeric"
    if value in FUNCTION_POS:
        return "function"
    return "other"


def ordered_pos_values(values: Iterable[object]) -> list[str]:
    present = {normalize_pos(value) for value in values}
    ordered = [pos for pos in POS_ORDER if pos in present]
    extras = sorted(present.difference(POS_ORDER))
    return ordered + extras


def ordered_plot_pos_values(values: Iterable[object], plot_pos_tags: Iterable[str]) -> list[str]:
    present = {normalize_pos(value) for value in values}
    requested = [normalize_pos(value) for value in plot_pos_tags]
    return [pos for pos in requested if pos in present]


def filter_plot_pos(frame: pd.DataFrame, plot_pos_tags: Iterable[str]) -> pd.DataFrame:
    keep = set(ordered_plot_pos_values(frame["wiki_pos"], plot_pos_tags))
    return frame[frame["wiki_pos"].isin(keep)].copy()


def average_precision(y_true: pd.Series | np.ndarray, y_score: pd.Series | np.ndarray) -> float:
    labels = np.asarray(y_true, dtype=int)
    scores = np.asarray(y_score, dtype=float)
    if labels.size == 0 or int(labels.sum()) == 0:
        return math.nan
    return float(average_precision_score(labels, scores))


def load_common_attributions(ig_output_dir: Path, shap_output_dir: Path, lang: str) -> pd.DataFrame:
    ig_path = ig_output_dir / f"token_attributions_ig_{lang}.csv"
    shap_path = shap_output_dir / f"token_attributions_shap_{lang}.csv"
    if not ig_path.exists():
        raise FileNotFoundError(f"IG token attribution CSV not found: {ig_path}")
    if not shap_path.exists():
        raise FileNotFoundError(f"SHAP token attribution CSV not found: {shap_path}")

    join_keys = ["source_row_id", "wiki_token_idx", "wiki_token"]
    ig_cols = join_keys + ["language", "wiki_pos", "h_i", "ig_score"]
    shap_cols = join_keys + ["language", "wiki_pos", "h_i", "shap_score"]
    ig = pd.read_csv(ig_path, usecols=ig_cols)
    shap = pd.read_csv(shap_path, usecols=shap_cols)

    common = ig.merge(
        shap,
        on=join_keys,
        how="inner",
        suffixes=("_ig", "_shap"),
        validate="one_to_one",
    )
    if common.empty:
        raise ValueError(f"No common IG/SHAP token rows for language {lang}.")

    mismatch_checks = {
        "language": common["language_ig"].astype(str) != common["language_shap"].astype(str),
        "h_i": common["h_i_ig"].astype(int) != common["h_i_shap"].astype(int),
        "wiki_pos": common["wiki_pos_ig"].map(normalize_pos) != common["wiki_pos_shap"].map(normalize_pos),
    }
    for field, mask in mismatch_checks.items():
        mismatches = common[mask]
        if not mismatches.empty:
            examples = mismatches[join_keys + [f"{field}_ig", f"{field}_shap"]].head(5).to_dict("records")
            raise ValueError(f"IG/SHAP {field} mismatch for {lang}; examples: {examples}")

    common = common.rename(
        columns={
            "language_ig": "language",
            "wiki_pos_ig": "wiki_pos",
            "h_i_ig": "h_i",
        }
    ).drop(columns=["language_shap", "wiki_pos_shap", "h_i_shap"])
    common["language"] = lang
    common["wiki_pos"] = common["wiki_pos"].map(normalize_pos)
    common["macro_pos"] = common["wiki_pos"].map(macro_pos)
    common["h_i"] = common["h_i"].astype(int)
    common["ig_score"] = common["ig_score"].astype(float)
    common["shap_score"] = common["shap_score"].astype(float)
    common = common.sort_values(["source_row_id", "wiki_token_idx", "wiki_token"]).reset_index(drop=True)
    return add_rank_topness(common)


def rank_topness(scores: pd.Series | np.ndarray) -> np.ndarray:
    score_series = pd.Series(scores, dtype=float)
    n_items = len(score_series)
    if n_items == 0:
        return np.asarray([], dtype=float)
    if n_items == 1:
        return np.asarray([1.0], dtype=float)
    rank_desc = score_series.rank(method="first", ascending=False).to_numpy(dtype=float)
    return 1.0 - ((rank_desc - 1.0) / (n_items - 1.0))


def add_rank_topness(frame: pd.DataFrame) -> pd.DataFrame:
    ranked = frame.copy()
    for _method, score_col, topness_col in METHODS:
        ranked[topness_col] = rank_topness(ranked[score_col])
    return ranked


def build_common_token_summary(common_by_lang: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for lang, frame in common_by_lang.items():
        rows.append(
            {
                "language": lang,
                "common_pairs": int(frame["source_row_id"].nunique()),
                "common_tokens": int(len(frame)),
                "positive_edit_tokens": int(frame["h_i"].sum()),
                "edit_prevalence": float(frame["h_i"].mean()) if len(frame) else math.nan,
                "pos_tags_observed": " ".join(ordered_pos_values(frame["wiki_pos"])),
            }
        )
    return pd.DataFrame(rows)


def compute_pos_edit_prevalence(common_by_lang: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for lang, frame in common_by_lang.items():
        for pos, group in frame.groupby("wiki_pos", sort=False):
            rows.append(
                {
                    "language": lang,
                    "wiki_pos": pos,
                    "macro_pos": macro_pos(pos),
                    "tokens": int(len(group)),
                    "positive_edit_tokens": int(group["h_i"].sum()),
                    "edit_prevalence": float(group["h_i"].mean()) if len(group) else math.nan,
                }
            )
    return pd.DataFrame(rows)


def compute_pos_edit_share(pos_prevalence: pd.DataFrame) -> pd.DataFrame:
    """Compute the share of all observed edits contributed by each POS per language."""
    frame = pos_prevalence.copy()
    totals = frame.groupby("language")["positive_edit_tokens"].transform("sum")
    frame["positive_edit_share"] = np.where(
        totals > 0,
        frame["positive_edit_tokens"] / totals,
        math.nan,
    )
    return frame


def compute_top_enrichment(
    common_by_lang: dict[str, pd.DataFrame],
    *,
    top_fractions: list[float],
) -> pd.DataFrame:
    rows = []
    for lang, frame in common_by_lang.items():
        n_total = len(frame)
        if n_total == 0:
            continue
        for top_fraction in top_fractions:
            if not 0 < top_fraction <= 1:
                raise ValueError(f"top_fraction must be in (0, 1], got {top_fraction}")
            n_top = max(1, int(math.ceil(n_total * top_fraction)))
            for method, score_col, _topness_col in METHODS:
                ordered = frame.sort_values(
                    [score_col, "source_row_id", "wiki_token_idx", "wiki_token"],
                    ascending=[False, True, True, True],
                    kind="mergesort",
                )
                top = ordered.head(n_top)
                total_counts = frame["wiki_pos"].value_counts()
                top_counts = top["wiki_pos"].value_counts()
                for pos in ordered_pos_values(frame["wiki_pos"]):
                    total_pos = int(total_counts.get(pos, 0))
                    top_pos = int(top_counts.get(pos, 0))
                    overall_share = total_pos / n_total if n_total else math.nan
                    top_share = top_pos / n_top if n_top else math.nan
                    enrichment = top_share / overall_share if overall_share > 0 else math.nan
                    rows.append(
                        {
                            "language": lang,
                            "method": method,
                            "top_fraction": top_fraction,
                            "wiki_pos": pos,
                            "macro_pos": macro_pos(pos),
                            "language_tokens": n_total,
                            "top_tokens": n_top,
                            "pos_tokens": total_pos,
                            "pos_top_tokens": top_pos,
                            "pos_share_overall": overall_share,
                            "pos_share_top": top_share,
                            "enrichment": enrichment,
                        }
                    )
    return pd.DataFrame(rows)


def compute_pos_ap_lift(
    common_by_lang: dict[str, pd.DataFrame],
    *,
    min_ap_tokens: int,
) -> pd.DataFrame:
    rows = []
    for lang, frame in common_by_lang.items():
        for pos, group in frame.groupby("wiki_pos", sort=False):
            prevalence = float(group["h_i"].mean()) if len(group) else math.nan
            positives = int(group["h_i"].sum())
            negatives = int(len(group) - positives)
            ap_defined = len(group) >= min_ap_tokens and positives > 0 and negatives > 0
            for method, score_col, _topness_col in METHODS:
                ap = average_precision(group["h_i"], group[score_col]) if ap_defined else math.nan
                rows.append(
                    {
                        "language": lang,
                        "method": method,
                        "wiki_pos": pos,
                        "macro_pos": macro_pos(pos),
                        "tokens": int(len(group)),
                        "positive_edit_tokens": positives,
                        "negative_tokens": negatives,
                        "edit_prevalence": prevalence,
                        "ap": ap,
                        "ap_lift": ap - prevalence if not math.isnan(ap) else math.nan,
                        "ap_defined": bool(ap_defined),
                    }
                )
    return pd.DataFrame(rows)


def build_rank_percentiles(common_by_lang: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for lang, frame in common_by_lang.items():
        common_cols = ["language", "source_row_id", "wiki_token_idx", "wiki_token", "wiki_pos", "macro_pos", "h_i"]
        for method, score_col, topness_col in METHODS:
            method_frame = frame[common_cols + [score_col, topness_col]].copy()
            method_frame = method_frame.rename(columns={score_col: "score", topness_col: "topness"})
            method_frame["method"] = method
            rows.append(method_frame)
    if not rows:
        return pd.DataFrame()
    return pd.concat(rows, ignore_index=True)


def compute_method_disagreement(common_by_lang: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for lang, frame in common_by_lang.items():
        temp = frame.copy()
        temp["shap_minus_ig_topness"] = temp["shap_topness"] - temp["ig_topness"]
        for pos, group in temp.groupby("wiki_pos", sort=False):
            rows.append(
                {
                    "language": lang,
                    "wiki_pos": pos,
                    "macro_pos": macro_pos(pos),
                    "tokens": int(len(group)),
                    "mean_shap_minus_ig_topness": float(group["shap_minus_ig_topness"].mean()),
                    "median_shap_minus_ig_topness": float(group["shap_minus_ig_topness"].median()),
                }
            )
    return pd.DataFrame(rows)


def macro_average_for_plot(frame: pd.DataFrame, value_col: str, group_cols: list[str]) -> pd.DataFrame:
    clean = frame.dropna(subset=[value_col]).copy()
    if clean.empty:
        return pd.DataFrame(columns=group_cols + [value_col])
    return clean.groupby(group_cols, as_index=False)[value_col].mean()


def grouped_pos_layout(pos_values: list[str]) -> tuple[np.ndarray, list[float], list[str], list[float]]:
    positions = []
    group_centers = []
    group_labels = []
    separators = []
    current = 0.0
    previous_group_last = None
    grouped: dict[str, list[str]] = {}

    for pos in pos_values:
        grouped.setdefault(macro_pos(pos), []).append(pos)

    ordered_groups = [group for group in MACRO_POS_ORDER if group in grouped]
    for group_idx, group in enumerate(ordered_groups):
        group_positions = []
        if group_idx > 0 and previous_group_last is not None:
            current += 0.8
            separators.append((previous_group_last + current) / 2.0)
        for _pos in grouped[group]:
            positions.append(current)
            group_positions.append(current)
            previous_group_last = current
            current += 1.0
        if group_positions:
            group_centers.append(float(np.mean(group_positions)))
            group_labels.append(group)
    return np.asarray(positions, dtype=float), group_centers, group_labels, separators


def plot_heatmap(
    frame: pd.DataFrame,
    *,
    value_col: str,
    output_path: Path,
    title: str,
    cmap: str,
    center: float | None = None,
    value_format: str = ".2f",
    pos_values: list[str] | None = None,
) -> None:
    pos_values = pos_values if pos_values is not None else ordered_pos_values(frame["wiki_pos"])
    lang_values = [lang for lang in DEFAULT_LANGS if lang in set(frame["language"])]
    if not lang_values:
        lang_values = sorted(frame["language"].unique())
    matrix = (
        frame.pivot_table(index="wiki_pos", columns="language", values=value_col, aggfunc="mean")
        .reindex(index=pos_values, columns=lang_values)
    )

    values = matrix.to_numpy(dtype=float)
    masked = np.ma.masked_invalid(values)
    if center is None:
        vmin = float(np.nanmin(values)) if np.isfinite(values).any() else 0.0
        vmax = float(np.nanmax(values)) if np.isfinite(values).any() else 1.0
    else:
        max_abs = float(np.nanmax(np.abs(values))) if np.isfinite(values).any() else 1.0
        vmin, vmax = -max_abs, max_abs

    fig_height = max(4.2, 0.36 * len(pos_values) + 1.4)
    fig, ax = plt.subplots(figsize=(6.6, fig_height))
    image = ax.imshow(masked, aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_title(title)
    ax.set_xticks(np.arange(len(lang_values)), labels=lang_values)
    ax.set_yticks(np.arange(len(pos_values)), labels=pos_values)
    ax.tick_params(axis="x", labelrotation=0)
    for row_idx, pos in enumerate(pos_values):
        for col_idx, lang in enumerate(lang_values):
            value = matrix.loc[pos, lang]
            if pd.notna(value):
                ax.text(col_idx, row_idx, format(float(value), value_format), ha="center", va="center", fontsize=7)
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_grouped_bars(
    frame: pd.DataFrame,
    *,
    value_col: str,
    output_path: Path,
    title: str,
    ylabel: str,
    baseline: float | None = None,
    pos_values: list[str] | None = None,
) -> None:
    pos_values = pos_values if pos_values is not None else ordered_pos_values(frame["wiki_pos"])
    methods = [method for method, _score, _topness in METHODS if method in set(frame["method"])]
    if not pos_values:
        raise ValueError(f"No POS values available for plot: {output_path}")
    x, group_centers, group_labels, separators = grouped_pos_layout(pos_values)
    width = 0.36
    offsets = np.linspace(-width / 2, width / 2, num=max(len(methods), 1))
    colors = {"IG": "#1f77b4", "SHAP": "#ff7f0e"}

    fig_width = max(8.2, 0.58 * len(pos_values) + 3.0)
    fig, ax = plt.subplots(figsize=(fig_width, 4.7))
    for idx, method in enumerate(methods):
        values = (
            frame[frame["method"] == method]
            .set_index("wiki_pos")
            .reindex(pos_values)[value_col]
            .to_numpy(dtype=float)
        )
        ax.bar(x + offsets[idx], values, width=width, label=method, color=colors.get(method))
    if baseline is not None:
        ax.axhline(baseline, color="#555555", linestyle="--", linewidth=1.0)
    for separator in separators:
        ax.axvline(separator, color="#bbbbbb", linestyle=":", linewidth=0.8)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.set_xticks(x, labels=pos_values, rotation=45, ha="right")
    ax.set_xlim(float(x.min()) - 0.8, float(x.max()) + 0.8)
    for center, group_label in zip(group_centers, group_labels, strict=False):
        ax.text(
            center,
            -0.33,
            group_label,
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="top",
            fontsize=9,
            color="#444444",
            clip_on=False,
        )
    ax.grid(axis="y", color="#dddddd", linewidth=0.6, alpha=0.8)
    ax.legend(frameon=False, ncol=len(methods), loc="center right", bbox_to_anchor=(1.0, 1.12))
    fig.tight_layout(rect=[0, 0.12, 1, 0.94])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_pos_ap_lift_by_language(
    frame: pd.DataFrame,
    *,
    output_path: Path,
    langs: list[str],
    pos_values: list[str],
) -> None:
    methods = [method for method, _score, _topness in METHODS if method in set(frame["method"])]
    if not pos_values:
        raise ValueError(f"No POS values available for plot: {output_path}")
    if not methods:
        raise ValueError(f"No methods available for plot: {output_path}")

    x, group_centers, group_labels, separators = grouped_pos_layout(pos_values)
    width = 0.36
    offsets = np.linspace(-width / 2, width / 2, num=max(len(methods), 1))
    colors = {"IG": "#1f77b4", "SHAP": "#ff7f0e"}

    fig_height = max(7.6, 1.28 * len(langs) + 1.25)
    fig, axes = plt.subplots(len(langs), 1, figsize=(12.2, fig_height), sharex=True, sharey=False)
    if len(langs) == 1:
        axes = [axes]

    for ax, lang in zip(axes, langs, strict=False):
        lang_frame = frame[frame["language"] == lang]
        for idx, method in enumerate(methods):
            values = (
                lang_frame[lang_frame["method"] == method]
                .set_index("wiki_pos")
                .reindex(pos_values)["ap_lift"]
                .to_numpy(dtype=float)
            )
            ax.bar(x + offsets[idx], values, width=width, label=method, color=colors.get(method))
        finite_values = lang_frame["ap_lift"].dropna().to_numpy(dtype=float)
        if finite_values.size:
            y_min = min(0.0, float(finite_values.min()))
            y_max = max(0.0, float(finite_values.max()))
            span = max(y_max - y_min, 0.05)
            y_pad = max(0.012, span * 0.15)
            ax.set_ylim(y_min - y_pad, y_max + y_pad)
        else:
            ax.set_ylim(-0.05, 0.05)
        ax.axhline(0.0, color="#555555", linestyle="--", linewidth=0.9)
        for separator in separators:
            ax.axvline(separator, color="#bbbbbb", linestyle=":", linewidth=0.75)
        ax.set_title(lang, loc="left", fontsize=10, fontweight="bold", pad=2)
        ax.set_xlim(float(x.min()) - 0.8, float(x.max()) + 0.8)
        ax.grid(axis="y", color="#dddddd", linewidth=0.55, alpha=0.8)

    bottom_ax = axes[-1]
    bottom_ax.set_xticks(x, labels=pos_values, rotation=45, ha="right")
    for center, group_label in zip(group_centers, group_labels, strict=False):
        bottom_ax.text(
            center,
            -0.72,
            group_label,
            transform=bottom_ax.get_xaxis_transform(),
            ha="center",
            va="top",
            fontsize=9,
            color="#444444",
            clip_on=False,
        )
    for ax in axes[:-1]:
        ax.tick_params(axis="x", labelbottom=False)

    axes[len(axes) // 2].set_ylabel("AP - POS prevalence")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.suptitle("POS-Conditioned AP Lift by Language", y=0.965)
    fig.legend(handles, labels, frameon=False, ncol=len(methods), loc="upper right", bbox_to_anchor=(0.985, 0.972))
    fig.tight_layout(rect=[0.035, 0.065, 1, 0.925], h_pad=0.75)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_rank_percentile_boxplot(rank_frame: pd.DataFrame, output_path: Path) -> None:
    macros = [macro for macro in MACRO_POS_ORDER if macro in set(rank_frame["macro_pos"])]
    methods = [method for method, _score, _topness in METHODS if method in set(rank_frame["method"])]
    colors = {"IG": "#1f77b4", "SHAP": "#ff7f0e"}
    positions = []
    data = []
    patch_colors = []
    tick_positions = []
    tick_labels = []
    gap = 0.9
    current = 1.0
    for macro in macros:
        method_positions = []
        for method in methods:
            values = rank_frame[
                (rank_frame["macro_pos"] == macro) & (rank_frame["method"] == method)
            ]["topness"].dropna()
            if values.empty:
                continue
            positions.append(current)
            method_positions.append(current)
            data.append(values.to_numpy(dtype=float))
            patch_colors.append(colors.get(method, "#777777"))
            current += 0.42
        if method_positions:
            tick_positions.append(float(np.mean(method_positions)))
            tick_labels.append(macro)
        current += gap

    fig, ax = plt.subplots(figsize=(7.2, 4.5))
    box = ax.boxplot(
        data,
        positions=positions,
        widths=0.32,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": "#222222", "linewidth": 1.1},
    )
    for patch, color in zip(box["boxes"], patch_colors, strict=False):
        patch.set_facecolor(color)
        patch.set_alpha(0.72)
        patch.set_edgecolor("#333333")
    ax.set_title("Rank Topness by Macro POS")
    ax.set_ylabel("Rank topness")
    ax.set_ylim(-0.02, 1.02)
    ax.set_xticks(tick_positions, labels=tick_labels)
    ax.grid(axis="y", color="#dddddd", linewidth=0.6, alpha=0.8)
    handles = [
        plt.Line2D([0], [0], color=colors[method], linewidth=8, alpha=0.72, label=method)
        for method in methods
    ]
    ax.legend(handles=handles, frameon=False, ncol=len(methods), loc="center right", bbox_to_anchor=(1.0, 1.12))
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def write_outputs(
    *,
    common_by_lang: dict[str, pd.DataFrame],
    output_dir: Path,
    top_fractions: list[float],
    plot_top_fraction: float,
    min_ap_tokens: int,
    plot_pos_tags: list[str],
) -> dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = build_common_token_summary(common_by_lang)
    prevalence = compute_pos_edit_prevalence(common_by_lang)
    edit_share = compute_pos_edit_share(prevalence)
    enrichment = compute_top_enrichment(common_by_lang, top_fractions=top_fractions)
    ap_lift = compute_pos_ap_lift(common_by_lang, min_ap_tokens=min_ap_tokens)
    rank_percentiles = build_rank_percentiles(common_by_lang)
    disagreement = compute_method_disagreement(common_by_lang)

    paths = {
        "summary": output_dir / "pos_common_token_summary.csv",
        "prevalence": output_dir / "pos_edit_prevalence.csv",
        "edit_share": output_dir / "pos_edit_share.csv",
        "enrichment": output_dir / "pos_top10_enrichment.csv",
        "ap_lift": output_dir / "pos_ap_lift.csv",
        "rank_percentiles": output_dir / "pos_rank_percentiles.csv",
        "disagreement": output_dir / "pos_method_disagreement.csv",
        "prevalence_fig": output_dir / "fig_pos_edit_prevalence_heatmap.pdf",
        "edit_share_fig": output_dir / "fig_pos_edit_share_heatmap.pdf",
        "enrichment_fig": output_dir / "fig_top10_pos_enrichment.pdf",
        "ap_lift_fig": output_dir / "fig_pos_ap_lift.pdf",
        "ap_lift_unified_fig": output_dir / "fig_pos_ap_lift_unified.pdf",
        "rank_fig": output_dir / "fig_rank_percentile_by_macro_pos.pdf",
        "disagreement_fig": output_dir / "fig_method_disagreement_heatmap.pdf",
    }

    summary.to_csv(paths["summary"], index=False)
    prevalence.to_csv(paths["prevalence"], index=False)
    edit_share.to_csv(paths["edit_share"], index=False)
    enrichment.to_csv(paths["enrichment"], index=False)
    ap_lift.to_csv(paths["ap_lift"], index=False)
    rank_percentiles.to_csv(paths["rank_percentiles"], index=False)
    disagreement.to_csv(paths["disagreement"], index=False)

    prevalence_plot = filter_plot_pos(prevalence, plot_pos_tags)
    prevalence_pos_values = ordered_plot_pos_values(prevalence_plot["wiki_pos"], plot_pos_tags)
    plot_heatmap(
        prevalence_plot,
        value_col="edit_prevalence",
        output_path=paths["prevalence_fig"],
        title="Observed Edit Prevalence by POS",
        cmap="YlGnBu",
        value_format=".2f",
        pos_values=prevalence_pos_values,
    )

    edit_share_plot = filter_plot_pos(edit_share, plot_pos_tags)
    edit_share_pos_values = ordered_plot_pos_values(edit_share_plot["wiki_pos"], plot_pos_tags)
    plot_heatmap(
        edit_share_plot,
        value_col="positive_edit_share",
        output_path=paths["edit_share_fig"],
        title="Share of Observed Edits by POS",
        cmap="YlOrRd",
        value_format=".0%",
        pos_values=edit_share_pos_values,
    )

    plot_enrichment = enrichment[np.isclose(enrichment["top_fraction"], plot_top_fraction)]
    plot_enrichment = filter_plot_pos(plot_enrichment, plot_pos_tags)
    if plot_enrichment.empty:
        raise ValueError(f"No enrichment rows found for plot_top_fraction={plot_top_fraction}")
    plot_enrichment_macro = macro_average_for_plot(
        plot_enrichment,
        value_col="enrichment",
        group_cols=["method", "wiki_pos"],
    )
    enrichment_pos_values = ordered_plot_pos_values(plot_enrichment_macro["wiki_pos"], plot_pos_tags)
    plot_grouped_bars(
        plot_enrichment_macro,
        value_col="enrichment",
        output_path=paths["enrichment_fig"],
        title=f"Top {plot_top_fraction:.0%} POS Enrichment",
        ylabel="Top-share / overall-share",
        baseline=1.0,
        pos_values=enrichment_pos_values,
    )

    plot_ap_lift = filter_plot_pos(ap_lift[ap_lift["ap_defined"]], plot_pos_tags)
    ap_lift_pos_values = ordered_plot_pos_values(plot_ap_lift["wiki_pos"], plot_pos_tags)
    plot_pos_ap_lift_by_language(
        plot_ap_lift,
        output_path=paths["ap_lift_fig"],
        langs=[lang for lang in common_by_lang if lang in set(plot_ap_lift["language"])],
        pos_values=ap_lift_pos_values,
    )
    plot_ap_lift_unified = macro_average_for_plot(
        plot_ap_lift,
        value_col="ap_lift",
        group_cols=["method", "wiki_pos"],
    )
    unified_pos_values = ordered_plot_pos_values(plot_ap_lift_unified["wiki_pos"], plot_pos_tags)
    plot_grouped_bars(
        plot_ap_lift_unified,
        value_col="ap_lift",
        output_path=paths["ap_lift_unified_fig"],
        title="POS-Conditioned AP Lift",
        ylabel="AP - POS prevalence",
        baseline=0.0,
        pos_values=unified_pos_values,
    )

    plot_rank_percentile_boxplot(filter_plot_pos(rank_percentiles, plot_pos_tags), paths["rank_fig"])

    disagreement_plot = filter_plot_pos(disagreement, plot_pos_tags)
    disagreement_pos_values = ordered_plot_pos_values(disagreement_plot["wiki_pos"], plot_pos_tags)
    plot_heatmap(
        disagreement_plot,
        value_col="mean_shap_minus_ig_topness",
        output_path=paths["disagreement_fig"],
        title="SHAP-minus-IG Rank Topness",
        cmap="coolwarm",
        center=0.0,
        value_format=".2f",
        pos_values=disagreement_pos_values,
    )
    return paths


def main() -> None:
    args = parse_args()
    ig_output_dir = args.ig_output_dir.resolve()
    shap_output_dir = (
        args.shap_output_dir.resolve()
        if args.shap_output_dir is not None
        else ig_output_dir.parent / "shap"
    )
    output_dir = (
        args.output_dir.resolve()
        if args.output_dir is not None
        else ig_output_dir.parents[1]
        / "diagnostics"
        / "pos_ig_vs_shap_5lang"
    )
    common_by_lang = {
        lang: load_common_attributions(ig_output_dir, shap_output_dir, lang)
        for lang in args.langs
    }
    paths = write_outputs(
        common_by_lang=common_by_lang,
        output_dir=output_dir,
        top_fractions=args.top_fractions,
        plot_top_fraction=args.plot_top_fraction,
        min_ap_tokens=args.min_ap_tokens,
        plot_pos_tags=args.plot_pos_tags,
    )
    print(f"Saved POS diagnostics to: {output_dir}")
    for label, path in paths.items():
        print(f"{label}: {path}")


if __name__ == "__main__":
    main()
