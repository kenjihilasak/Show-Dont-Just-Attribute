import argparse
import csv
import json
import shutil
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from time import perf_counter
import inspect


DEFAULT_LANGS = "en,es,fr,it,ca"
DEFAULT_MODELS = "bge,labse,sonar"
DEFAULT_INPUT_STAGE = "03_word_alignments_eflomal_gdfa"
DEFAULT_OUTPUT_STAGE = "03_word_alignments_simalign"
DEFAULT_SELECTION_MODE = "best_f1"
DEFAULT_THRESHOLDS_CSV = "config/best_thresholds_strict_fullcorpus.csv"
THRESHOLD_SOURCE = "experiments_analysis_strict_f1"

THRESHOLDS_REQUIRED_COLUMNS = {
    "language",
    "model",
    "min_score",
    "max_score",
    "f1_strict",
    "threshold_source",
    "source_note",
}

SUMMARY_FIELDS = [
    "run_tag",
    "language",
    "model",
    "n_input_docs",
    "n_input_rows",
    "n_rows_aligned",
    "n_invalid_alignment_links",
    "selection_mode",
    "heuristic",
    "encoder",
    "device",
    "extract_seconds",
    "align_seconds",
    "write_seconds",
    "total_seconds",
]

CSV_OUTPUT_FIELDS = [
    "run_tag",
    "language",
    "model",
    "doc_name",
    "line_in_path",
    "score",
    "src_indices",
    "tgt_indices",
    "src_text",
    "tgt_text",
    "src_tokens_json",
    "tgt_tokens_json",
    "n_src_tokens",
    "n_tgt_tokens",
    "simalign_align",
    "n_links_simalign",
    "heuristic",
    "encoder",
    "device",
    "one_to_one_applied",
]

HEURISTIC_KEY_CANDIDATES = {
    "itermax": ["itermax", "i"],
    "intersection": ["intersection", "inter", "a"],
    "mwmf": ["mwmf", "m"],
}


def detect_default_project_root():
    return Path(__file__).resolve().parents[1]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run SimAlign word alignment for 1-1 sentence pairs."
    )
    parser.add_argument("--run-tag", required=True, help="Run tag under runs/<RUN_TAG>/")
    parser.add_argument(
        "--project-root",
        default=str(detect_default_project_root()),
        help="Project root (default: autodetected from src/).",
    )
    parser.add_argument(
        "--input-stage",
        default=DEFAULT_INPUT_STAGE,
        help=f"Input stage with existing pairs (default: {DEFAULT_INPUT_STAGE}).",
    )
    parser.add_argument(
        "--output-stage",
        default=DEFAULT_OUTPUT_STAGE,
        help=f"Output stage for SimAlign alignments (default: {DEFAULT_OUTPUT_STAGE}).",
    )
    parser.add_argument(
        "--languages",
        default=DEFAULT_LANGS,
        help=f"Comma-separated languages (default: {DEFAULT_LANGS}).",
    )
    parser.add_argument(
        "--models",
        default=DEFAULT_MODELS,
        help=f"Comma-separated models (default: {DEFAULT_MODELS}).",
    )
    parser.add_argument(
        "--selection-mode",
        choices=["best_f1", "all_models"],
        default=DEFAULT_SELECTION_MODE,
        help=(
            "best_f1: one model per language from thresholds CSV (default). "
            "all_models: process all language/model combinations."
        ),
    )
    parser.add_argument(
        "--thresholds-csv",
        default=DEFAULT_THRESHOLDS_CSV,
        help=f"Thresholds CSV used for best_f1 selection (default: {DEFAULT_THRESHOLDS_CSV}).",
    )
    parser.add_argument(
        "--heuristic",
        choices=["itermax", "intersection", "mwmf"],
        default="itermax",
        help="SimAlign heuristic to use (default: itermax).",
    )
    parser.add_argument(
        "--model-name",
        default="xlm-roberta-large",
        help="Transformer encoder name for SimAlign (default: xlm-roberta-large).",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="Device for SimAlign encoder: auto|cpu|cuda (default: auto).",
    )
    parser.add_argument(
        "--max-pairs-per-group",
        type=int,
        default=0,
        help="Limit candidates per language/model for smoke runs (0 = no limit).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate and count candidates without running SimAlign or writing outputs.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow deleting and recreating output stage folders if they already exist.",
    )
    return parser.parse_args()


def parse_csv_list(raw_values):
    values = []
    seen = set()
    for token in raw_values.split(","):
        value = token.strip()
        if not value:
            continue
        if value not in seen:
            values.append(value)
            seen.add(value)
    if not values:
        raise ValueError("Could not parse a non-empty list from the provided value.")
    return values


def load_thresholds_table(thresholds_csv_path):
    if not thresholds_csv_path.exists():
        raise FileNotFoundError(f"Thresholds CSV not found: {thresholds_csv_path}")

    table = {}
    with thresholds_csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = set(reader.fieldnames or [])
        missing = THRESHOLDS_REQUIRED_COLUMNS - fieldnames
        if missing:
            raise ValueError(
                f"Thresholds CSV missing required columns: {', '.join(sorted(missing))}"
            )

        for row_no, row in enumerate(reader, start=2):
            language = row["language"].strip()
            model = row["model"].strip()
            if not language or not model:
                raise ValueError(
                    f"Invalid row {row_no} in {thresholds_csv_path}: empty language/model."
                )

            key = (language, model)
            if key in table:
                raise ValueError(
                    f"Duplicate row in thresholds CSV for ({language}, {model})."
                )

            source = row["threshold_source"].strip()
            if source != THRESHOLD_SOURCE:
                raise ValueError(
                    f"Invalid threshold_source in row {row_no}: {source} (expected {THRESHOLD_SOURCE})."
                )

            try:
                f1_strict = float(row["f1_strict"])
            except ValueError as exc:
                raise ValueError(
                    f"Invalid f1_strict in row {row_no} of {thresholds_csv_path}."
                ) from exc

            table[key] = {
                "language": language,
                "model": model,
                "f1_strict": f1_strict,
            }
    return table


def build_requested_pairs(languages, models, selection_mode, thresholds_table):
    if selection_mode == "all_models":
        return [(language, model) for language in languages for model in models]

    requested_pairs = []
    errors = []
    for language in languages:
        candidates = []
        for model in models:
            record = thresholds_table.get((language, model))
            if record is not None:
                candidates.append(record)

        if not candidates:
            errors.append(
                f"No thresholds rows found for language={language} within requested models={models}."
            )
            continue

        best = sorted(candidates, key=lambda x: (-x["f1_strict"], x["model"]))[0]
        requested_pairs.append((language, best["model"]))
        print(
            f"[select best_f1] {language}: model={best['model']} f1_strict={best['f1_strict']:.6f}"
        )

    if errors:
        raise RuntimeError("Model selection failed:\n- " + "\n- ".join(errors))

    return requested_pairs


def detect_device(device):
    if device != "auto":
        return device
    try:
        import torch
    except Exception:
        return "cpu"
    return "cuda" if torch.cuda.is_available() else "cpu"


def init_simalign(model_name, device):
    try:
        from simalign import SentenceAligner
    except ImportError as exc:
        raise RuntimeError(
            "SimAlign is not installed in the active environment. "
            "Install it first (for example: python -m pip install simalign)."
        ) from exc

    sig = inspect.signature(SentenceAligner.__init__)
    kwargs = {}
    if "model" in sig.parameters:
        kwargs["model"] = model_name
    elif "model_name" in sig.parameters:
        kwargs["model_name"] = model_name
    if "token_type" in sig.parameters:
        kwargs["token_type"] = "bpe"
    if "device" in sig.parameters:
        kwargs["device"] = device
    return SentenceAligner(**kwargs)


def get_alignment(aligner, src_tokens, tgt_tokens, heuristic):
    src_sent = " ".join(src_tokens)
    tgt_sent = " ".join(tgt_tokens)
    aligns = aligner.get_word_aligns(src_sent, tgt_sent)
    if isinstance(aligns, dict):
        for key in HEURISTIC_KEY_CANDIDATES[heuristic]:
            if key in aligns:
                return aligns[key]
    raise RuntimeError(
        f"SimAlign output does not contain heuristic '{heuristic}'. Available keys: {list(aligns.keys())}"
    )


def serialize_pharaoh_pairs(pairs):
    if not pairs:
        return ""
    return " ".join(f"{i}-{j}" for i, j in sorted(pairs))


def sanitize_pairs(pairs, src_len, tgt_len):
    valid = set()
    invalid_count = 0
    for i, j in pairs:
        if 0 <= i < src_len and 0 <= j < tgt_len:
            valid.add((i, j))
        else:
            invalid_count += 1
    return valid, invalid_count


def validate_combinations(project_root, run_tag, input_stage, output_stage, requested_pairs, dry_run, overwrite):
    run_root = project_root / "runs" / run_tag
    if not run_root.exists():
        raise FileNotFoundError(f"Run root not found: {run_root}")

    combinations = []
    errors = []
    for language, model in requested_pairs:
        input_dir = run_root / language / input_stage / model / "csv"
        output_dir = run_root / language / output_stage / model

        if not input_dir.exists():
            errors.append(f"Missing input CSV directory: {input_dir}")
            continue
        if output_dir.exists() and (not dry_run) and (not overwrite):
            errors.append(f"Output exists and --overwrite is not set: {output_dir}")
            continue

        combinations.append((language, model, input_dir, output_dir))

    if errors:
        raise RuntimeError("Validation failed:\n- " + "\n- ".join(errors))

    return run_root, combinations


def read_input_rows(input_dir, max_pairs):
    rows = []
    files = sorted(input_dir.glob("*.wordalign.csv"))
    for csv_path in files:
        with csv_path.open("r", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                rows.append(row)
                if max_pairs > 0 and len(rows) >= max_pairs:
                    return rows, len(files)
    return rows, len(files)


def write_outputs(output_dir, rows, alignments, heuristic, encoder, device):
    csv_dir = output_dir / "csv"
    align_dir = output_dir / "align"
    csv_dir.mkdir(parents=True, exist_ok=True)
    align_dir.mkdir(parents=True, exist_ok=True)

    rows_by_doc = defaultdict(list)
    for row, align_str, n_links in alignments:
        row_out = dict(row)
        row_out["simalign_align"] = align_str
        row_out["n_links_simalign"] = n_links
        row_out["heuristic"] = heuristic
        row_out["encoder"] = encoder
        row_out["device"] = device
        rows_by_doc[row_out["doc_name"]].append(row_out)

    for doc_name, doc_rows in rows_by_doc.items():
        csv_path = csv_dir / f"{doc_name}.wordalign.csv"
        align_path = align_dir / f"{doc_name}.simalign.align"

        with csv_path.open("w", encoding="utf-8", newline="") as csv_handle:
            writer = csv.DictWriter(csv_handle, fieldnames=CSV_OUTPUT_FIELDS)
            writer.writeheader()
            for row in doc_rows:
                writer.writerow(
                    {
                        "run_tag": row["run_tag"],
                        "language": row["language"],
                        "model": row["model"],
                        "doc_name": row["doc_name"],
                        "line_in_path": row["line_in_path"],
                        "score": row["score"],
                        "src_indices": row["src_indices"],
                        "tgt_indices": row["tgt_indices"],
                        "src_text": row["src_text"],
                        "tgt_text": row["tgt_text"],
                        "src_tokens_json": row["src_tokens_json"],
                        "tgt_tokens_json": row["tgt_tokens_json"],
                        "n_src_tokens": row["n_src_tokens"],
                        "n_tgt_tokens": row["n_tgt_tokens"],
                        "simalign_align": row["simalign_align"],
                        "n_links_simalign": row["n_links_simalign"],
                        "heuristic": row["heuristic"],
                        "encoder": row["encoder"],
                        "device": row["device"],
                        "one_to_one_applied": row["one_to_one_applied"],
                    }
                )

        with align_path.open("w", encoding="utf-8") as align_handle:
            for row in doc_rows:
                align_handle.write(row["simalign_align"])
                align_handle.write("\n")

    return len(rows_by_doc)


def write_summary_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def write_summary_json(path, rows):
    with path.open("w", encoding="utf-8") as handle:
        json.dump(rows, handle, indent=2, ensure_ascii=False)


def write_run_metadata(run_root, run_tag, args, requested_pairs):
    meta_dir = run_root / "meta"
    meta_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = meta_dir / f"word_align_simalign_config_{run_tag}.json"
    payload = {
        "run_tag": run_tag,
        "created_at_utc": datetime.utcnow().isoformat(timespec="seconds") + "Z",
        "tool": "word_align_simalign.py",
        "args": vars(args),
        "requested_pairs": [{"language": lang, "model": model} for lang, model in requested_pairs],
    }
    with metadata_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
    return metadata_path


def main():
    args = parse_args()
    project_root = Path(args.project_root).resolve()
    run_root = project_root / "runs" / args.run_tag
    thresholds_csv_path = (project_root / args.thresholds_csv).resolve()

    languages = parse_csv_list(args.languages)
    models = parse_csv_list(args.models)
    thresholds_table = load_thresholds_table(thresholds_csv_path)
    requested_pairs = build_requested_pairs(
        languages=languages,
        models=models,
        selection_mode=args.selection_mode,
        thresholds_table=thresholds_table,
    )

    run_root, combinations = validate_combinations(
        project_root=project_root,
        run_tag=args.run_tag,
        input_stage=args.input_stage,
        output_stage=args.output_stage,
        requested_pairs=requested_pairs,
        dry_run=args.dry_run,
        overwrite=args.overwrite,
    )

    device = detect_device(args.device)
    print("PROJECT_ROOT:", project_root)
    print("RUN_TAG:", args.run_tag)
    print("INPUT_STAGE:", args.input_stage)
    print("OUTPUT_STAGE:", args.output_stage)
    print("LANGUAGES:", languages)
    print("MODELS (candidates):", models)
    print("SELECTION_MODE:", args.selection_mode)
    print("REQUESTED_PAIRS:", requested_pairs)
    print("HEURISTIC:", args.heuristic)
    print("ENCODER:", args.model_name)
    print("DEVICE:", device)
    print("DRY_RUN:", args.dry_run)

    aligner = None
    if not args.dry_run:
        aligner = init_simalign(args.model_name, device)

    summary_rows = []
    for language, model, input_dir, output_dir in combinations:
        print()
        print(f"[{language}/{model}] starting")
        combo_start = perf_counter()

        extract_start = perf_counter()
        input_rows, n_files = read_input_rows(input_dir, args.max_pairs_per_group)
        extract_seconds = perf_counter() - extract_start

        if args.dry_run:
            print(
                f"[{language}/{model}] dry-run: input_rows={len(input_rows)} input_docs={n_files}"
            )
            summary_rows.append(
                {
                    "run_tag": args.run_tag,
                    "language": language,
                    "model": model,
                    "n_input_docs": n_files,
                    "n_input_rows": len(input_rows),
                    "n_rows_aligned": 0,
                    "n_invalid_alignment_links": 0,
                    "selection_mode": args.selection_mode,
                    "heuristic": args.heuristic,
                    "encoder": args.model_name,
                    "device": device,
                    "extract_seconds": f"{extract_seconds:.3f}",
                    "align_seconds": "0.000",
                    "write_seconds": "0.000",
                    "total_seconds": f"{(perf_counter() - combo_start):.3f}",
                }
            )
            continue

        if output_dir.exists() and args.overwrite:
            shutil.rmtree(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        align_start = perf_counter()
        alignments = []
        invalid_links = 0
        for row in input_rows:
            src_tokens = json.loads(row["src_tokens_json"])
            tgt_tokens = json.loads(row["tgt_tokens_json"])
            pairs = get_alignment(aligner, src_tokens, tgt_tokens, args.heuristic)
            valid_pairs, invalid = sanitize_pairs(pairs, len(src_tokens), len(tgt_tokens))
            invalid_links += invalid
            align_str = serialize_pharaoh_pairs(valid_pairs)
            alignments.append((row, align_str, len(valid_pairs)))
        align_seconds = perf_counter() - align_start

        write_start = perf_counter()
        n_docs_written = write_outputs(
            output_dir=output_dir,
            rows=input_rows,
            alignments=alignments,
            heuristic=args.heuristic,
            encoder=args.model_name,
            device=device,
        )
        write_seconds = perf_counter() - write_start

        total_seconds = perf_counter() - combo_start
        summary_rows.append(
            {
                "run_tag": args.run_tag,
                "language": language,
                "model": model,
                "n_input_docs": n_docs_written,
                "n_input_rows": len(input_rows),
                "n_rows_aligned": len(alignments),
                "n_invalid_alignment_links": invalid_links,
                "selection_mode": args.selection_mode,
                "heuristic": args.heuristic,
                "encoder": args.model_name,
                "device": device,
                "extract_seconds": f"{extract_seconds:.3f}",
                "align_seconds": f"{align_seconds:.3f}",
                "write_seconds": f"{write_seconds:.3f}",
                "total_seconds": f"{total_seconds:.3f}",
            }
        )

        print(
            f"[{language}/{model}] aligned_rows={len(alignments)} "
            f"output_docs={n_docs_written}"
        )

    report_dir = project_root / "reports" / "word_align_simalign"
    report_dir.mkdir(parents=True, exist_ok=True)
    summary_csv = report_dir / f"word_align_simalign_summary_{args.run_tag}.csv"
    summary_json = report_dir / f"word_align_simalign_summary_{args.run_tag}.json"
    write_summary_csv(summary_csv, summary_rows)
    write_summary_json(summary_json, summary_rows)

    print()
    print("Summary CSV:", summary_csv)
    print("Summary JSON:", summary_json)

    if not args.dry_run:
        metadata_path = write_run_metadata(
            run_root=run_root,
            run_tag=args.run_tag,
            args=args,
            requested_pairs=requested_pairs,
        )
        print("Run metadata:", metadata_path)


if __name__ == "__main__":
    main()
