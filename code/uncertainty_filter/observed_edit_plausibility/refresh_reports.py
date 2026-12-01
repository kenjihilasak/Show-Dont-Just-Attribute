#!/usr/bin/env python3
"""Refresh IG, GradientSHAP, and SHAP reports from saved tabular outputs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

from .ig import (
    DEFAULT_RUN_ID,
    write_markdown_report as write_ig_report,
    write_run_config as write_ig_config,
)
from .gradient_shap import (
    write_markdown_report as write_gshap_report,
    write_run_config as write_gshap_config,
)
from .shap import (
    write_markdown_report as write_shap_report,
    write_run_config as write_shap_config,
)


def parse_args() -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parents[3]
    parser = argparse.ArgumentParser(
        description=(
            "Regenerate attribution-method JSON/Markdown reports from existing configurations "
            "and CSV summaries, without loading a classifier or recomputing attributions."
        )
    )
    parser.add_argument("--project-root", type=Path, default=repo_root)
    parser.add_argument("--run-id", default=DEFAULT_RUN_ID)
    return parser.parse_args()


def read_json(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def read_records(path: Path) -> list[dict[str, object]]:
    try:
        return pd.read_csv(path).to_dict("records")
    except pd.errors.EmptyDataError:
        return []


def inferred_id2label(config: dict[str, object]) -> dict[str, str]:
    stored = config.get("model_id2label")
    if isinstance(stored, dict) and stored:
        return {str(key): str(value) for key, value in stored.items()}
    return {"0": "LABEL_0", "1": "LABEL_1"}


def inferred_target_label_name(config: dict[str, object]) -> str:
    stored = config.get("target_label_name")
    if stored:
        return str(stored)
    label_id = int(config["target_label_id"])
    return inferred_id2label(config).get(str(label_id), f"LABEL_{label_id}")


def refresh_ig_output(output_dir: Path) -> Path:
    config_path = output_dir / "run_config_ig.json"
    old = read_json(config_path)
    integration = dict(old["integration"])
    bootstrap = dict(old["bootstrap"])
    old_method = dict(old.get("method", {}))
    args = SimpleNamespace(
        run_id=old["run_id"],
        project_root=Path(str(old["project_root"])),
        langs=list(old["languages"]),
        model_id=old["model_id"],
        target_label_id=int(old["target_label_id"]),
        validation_mode=old.get("validation_mode", "stored_prob"),
        max_length=int(old_method.get("max_length", 512)),
        ig_steps=int(integration["requested_steps"]),
        rerun_steps=int(integration["rerun_steps"]),
        no_auto_rerun_completeness=not bool(
            integration.get("automatic_rerun_enabled", True)
        ),
        bootstrap_samples=int(bootstrap["samples"]),
        bootstrap_seed=int(bootstrap["seed"]),
    )
    run_config = write_ig_config(
        config_path,
        args=args,
        output_dir=output_dir,
        per_language_steps={
            str(lang): int(steps)
            for lang, steps in dict(integration["per_language_final_steps"]).items()
        },
        target_validation_rows=list(old.get("target_label_validation", [])),
        target_label_name_value=inferred_target_label_name(old),
        id2label=inferred_id2label(old),
        environment=dict(old["environment"]),
    )
    report_path = output_dir / "ig_plausibility_report.md"
    write_ig_report(
        report_path,
        read_records(output_dir / "auprc_summary_ig.csv"),
        read_records(output_dir / "ig_completeness_summary.csv"),
        read_records(output_dir / "exclusions_summary_ig.csv"),
        run_config,
    )
    return report_path


def refresh_ig(run_root: Path) -> Path:
    return refresh_ig_output(
        run_root / "observed_edit_plausibility" / "methods" / "ig"
    )


def refresh_gshap(run_root: Path) -> Path:
    output_dir = (
        run_root
        / "observed_edit_plausibility"
        / "methods"
        / "gradient_shap"
    )
    config_path = output_dir / "run_config_gshap.json"
    old = read_json(config_path)
    method = dict(old["method"])
    bootstrap = dict(old["bootstrap"])
    stability = dict(old["stability"])
    args = SimpleNamespace(
        run_id=old["run_id"],
        project_root=Path(str(old["project_root"])),
        langs=list(old["languages"]),
        model_id=old["model_id"],
        target_label_id=int(old["target_label_id"]),
        validation_mode=old.get("validation_mode", "stored_prob"),
        max_length=int(method.get("max_length", 512)),
        gshap_samples=int(method["samples"]),
        noise_stdev_scale=float(method["noise_stdev_scale"]),
        gshap_seed=int(method.get("base_seed", method.get("seed", 42))),
        bootstrap_samples=int(bootstrap["samples"]),
        bootstrap_seed=int(bootstrap["seed"]),
        stability_pilot_rows=int(stability["pilot_rows"]),
        stability_second_seed=int(stability["seed_b"]),
    )
    run_config = write_gshap_config(
        config_path,
        args=args,
        output_dir=output_dir,
        target_validation_rows=list(old.get("target_label_validation", [])),
        target_label_name_value=inferred_target_label_name(old),
        id2label=inferred_id2label(old),
        environment=dict(old["environment"]),
    )
    report_path = output_dir / "gradient_shap_plausibility_report.md"
    write_gshap_report(
        report_path,
        read_records(output_dir / "auprc_summary_gshap.csv"),
        read_records(output_dir / "gradient_shap_diagnostics_summary.csv"),
        read_records(output_dir / "exclusions_summary_gshap.csv"),
        run_config,
    )
    return report_path


def refresh_shap_output(output_dir: Path) -> list[Path]:
    report_paths: list[Path] = []
    for config_path in sorted(output_dir.glob("run_config_shap_*.json")):
        old = read_json(config_path)
        method = dict(old["method"])
        bootstrap = dict(old["bootstrap"])
        lang = str(old["language"])
        args = SimpleNamespace(
            run_id=old["run_id"],
            project_root=Path(str(old["project_root"])),
            lang=lang,
            model_id=old["model_id"],
            target_label_id=int(old["target_label_id"]),
            validation_mode=old.get("validation_mode", "stored_prob"),
            max_length=int(method.get("max_length", 512)),
            bootstrap_samples=int(bootstrap["samples"]),
            bootstrap_seed=int(bootstrap["seed"]),
        )
        run_config = write_shap_config(
            config_path,
            args=args,
            output_dir=output_dir,
            target_validation_rows=list(old.get("target_label_validation", [])),
            target_label_name=inferred_target_label_name(old),
            id2label=inferred_id2label(old),
            environment=dict(old["environment"]),
        )
        summary_rows = read_records(output_dir / f"auprc_summary_shap_{lang}.csv")
        if len(summary_rows) != 1:
            raise ValueError(
                f"Expected one SHAP summary row for {lang}, found {len(summary_rows)}."
            )
        report_path = output_dir / f"shap_plausibility_report_{lang}.md"
        write_shap_report(
            report_path,
            summary_row=summary_rows[0],
            exclusion_rows=read_records(output_dir / f"exclusions_shap_{lang}.csv"),
            run_config=run_config,
        )
        report_paths.append(report_path)
    return report_paths


def refresh_shap(run_root: Path) -> list[Path]:
    return refresh_shap_output(
        run_root / "observed_edit_plausibility" / "methods" / "shap"
    )


def refresh_model_robustness(run_root: Path) -> list[Path]:
    refreshed: list[Path] = []
    robustness_root = run_root / "model_robustness"
    for protocol_dir in sorted(
        robustness_root.glob("*/observed_edit_plausibility")
    ):
        methods_dir = protocol_dir / "methods"
        ig_dir = methods_dir / "ig"
        shap_dir = methods_dir / "shap"
        if (ig_dir / "run_config_ig.json").exists():
            refreshed.append(refresh_ig_output(ig_dir))
        if shap_dir.exists():
            refreshed.extend(refresh_shap_output(shap_dir))
    return refreshed


def main() -> None:
    args = parse_args()
    run_root = (
        args.project_root.resolve()
        / "reports"
        / "uncertainty_filtering"
        / args.run_id
    )
    refreshed = [
        refresh_ig(run_root),
        refresh_gshap(run_root),
        *refresh_shap(run_root),
        *refresh_model_robustness(run_root),
    ]
    for path in refreshed:
        print(f"Refreshed {path}")


if __name__ == "__main__":
    main()
