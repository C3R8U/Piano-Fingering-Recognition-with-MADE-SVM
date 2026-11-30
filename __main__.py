"""Piano fingering classification, teaching feedback, and numerical benchmarks."""

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys

from settings import (CEC_ARCHIVE_URL, MADE, PIANOMOTION10M_URL, PIANOVAM_RESOLVE_URL,
                      PIANOVAM_URL, REFERENCE_HARDWARE, SVM)


def file_hash(path):
    """Identify the loaded file without retaining the input in the run folder."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def plot_recognition(rows, output):
    """Plot the mean and sample standard deviation within each holdout protocol."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    for protocol in dict.fromkeys(row["protocol"] for row in rows):
        groups = [row for row in rows if row["protocol"] == protocol]
        labels = [f"{row['features']} / {row['optimizer']}" for row in groups]
        y = np.arange(len(groups))
        fig, ax = plt.subplots(figsize=(7.5, max(2.6, len(groups) * 0.37 + 1.5)), layout="constrained")
        series = ((-0.10, "accuracy_pct", "Accuracy", "#125A72", "o"),
                  (0.10, "macro_f1_pct", "Macro F1", "#A64513", "s"))
        for offset, metric, label, color, marker in series:
            values = [row[f"{metric}_mean"] for row in groups]
            spread = [row[f"{metric}_sample_sd"] or 0 for row in groups]
            ax.errorbar(values, y + offset, xerr=spread, fmt=marker, capsize=2.5,
                        linewidth=1.2, color=color, label=label)
        ax.set(yticks=y, yticklabels=labels, ylim=(len(groups) - 0.5, -0.5), xlim=(-1, 105), xlabel="Score (%)")
        ax.set_title(f"{output.name} | {protocol} holdout", loc="left", weight="bold")
        ax.grid(axis="x", alpha=0.25)
        ax.legend(loc="best")
        fig.savefig(output / f"{protocol}_performance.png", dpi=170)
        plt.close(fig)


def run_motion(args):
    """Load external event records and run one or more dataset partitions."""
    import numpy as np
    from threadpoolctl import threadpool_limits

    from metrics import write_table
    from motion import load_motion
    from recognition import run_recognition
    from runlog import RunLog

    data = load_motion(args.input, window_s=args.window_seconds)
    events = [asdict(event) for event in data.events]
    available = list(dict.fromkeys(event["dataset"] for event in events))
    if not available:
        raise ValueError("No events passed the motion and label filters.")
    if args.dataset and args.dataset not in available:
        raise ValueError(f"Unknown dataset {args.dataset!r}. Available: {available}")
    seeds = tuple(dict.fromkeys(args.seeds)) if args.seeds is not None else (
        SVM.seeds if args.runs is None else tuple(range(args.runs))
    )
    protocols = tuple(dict.fromkeys(args.protocols))
    landmark_file = "hand_landmarks.csv.gz" if (args.input / "hand_landmarks.csv.gz").is_file() else "hand_landmarks.csv"
    input_hashes = {name: file_hash(args.input / name) for name in ("note_events.csv", landmark_file)}
    if args.reference_file:
        input_hashes["teaching_reference"] = file_hash(args.reference_file)

    for dataset in (args.dataset,) if args.dataset else available:
        if dataset in {".", ".."} or dataset.endswith((".", " ")) or any(c in dataset for c in '/\\:<>"|?*'):
            raise ValueError(f"Dataset name is not a valid output-directory component: {dataset!r}")
        idx = np.array([i for i, event in enumerate(events) if event["dataset"] == dataset])
        selected = [dict(events[i], segment_split=events[i]["split"], midi_note=events[i]["midi_pitch"]) for i in idx]
        source_kinds = sorted({event["data_origin"] for event in selected})
        destination = args.output / dataset
        destination.mkdir(parents=True, exist_ok=False)
        blocks = {key: matrix[idx] for key, matrix in data.features.items()}
        parameters = dict(dataset=dataset, data_origins=source_kinds, protocols=protocols, seeds=seeds,
                          population=args.population, generations=args.generations,
                          evaluation_budget=args.population * (1 + args.generations),
                          window_seconds=args.window_seconds, ablations=args.ablations,
                          accepted_events=len(idx), inputs_sha256=input_hashes, svm_defaults=asdict(SVM),
                          made_settings=asdict(MADE), workstation_profile=asdict(REFERENCE_HARDWARE))
        with RunLog(destination / "training_log.jsonl", experiment="recognition", settings=parameters) as log:
            write_table(destination / "excluded_events.csv",
                        [dict(event_id=event_id, reason=reason) for event_id, reason in data.exclusions],
                        ("event_id", "reason"))
            with threadpool_limits(limits=1):
                summary = run_recognition(blocks, selected, destination, protocols=protocols,
                                          source_kind="|".join(source_kinds), seeds=seeds,
                                          population=args.population, generations=args.generations,
                                          ablations=args.ablations, reference_path=args.reference_file, log=log)
            plot_recognition(summary, destination)
            (destination / "parameters.json").write_text(json.dumps(parameters, indent=2) + "\n", encoding="utf-8")
        print(f"{dataset}: {len(idx)} accepted events, {len(summary)} configurations; {destination}", flush=True)


def show_sources():
    """Expose the input locations and CSV schema without opening a data source."""
    from motion import LANDMARK_COLUMNS, NOTE_COLUMNS

    information = {
        "PianoVAM": {"dataset": PIANOVAM_URL, "pinned_files": PIANOVAM_RESOLVE_URL,
                     "prepare": "pianovam-fetch RAW_DIR; pianovam-prepare RAW_DIR DATA_DIR"},
        "PianoMotion10M": {"dataset": PIANOMOTION10M_URL,
                           "labels": "Supply aligned, independently verified note-event finger labels."},
        "CEC2022": {"parameters": CEC_ARCHIVE_URL, "archive_argument": "benchmark --parameters"},
        "recognize_input": {"note_events.csv": NOTE_COLUMNS, "hand_landmarks.csv.gz": LANDMARK_COLUMNS,
                            "teaching_reference": ["event_id", "acceptable_fingers", "actual_finger",
                                                   "teacher_approved", "rated_prediction", "rated_recommendation"]},
    }
    print(json.dumps(information, indent=2))


def main():
    """Dispatch the experiment and data preparation entry points."""
    if sys.argv[1:2] == ["benchmark"]:
        from run_cec import main as benchmark_main
        benchmark_main(sys.argv[2:])
        return
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("benchmark", help="Optimize and summarize the CEC2022 functions.")
    commands.add_parser("sources", help="List data locations and input fields.")
    fetch = commands.add_parser("pianovam-fetch", help="Fetch a bounded set of PianoVAM source files.")
    fetch.add_argument("output", type=Path)
    prepare = commands.add_parser("pianovam-prepare", help="Convert local PianoVAM source files to event inputs.")
    prepare.add_argument("source", type=Path)
    prepare.add_argument("output", type=Path)
    fit = commands.add_parser("recognize", help="Fit grouped SVM models from an external event dataset.")
    fit.add_argument("input", type=Path)
    fit.add_argument("output", type=Path)
    fit.add_argument("--dataset")
    fit.add_argument("--protocols", nargs="+", choices=("segment", "performer"), default=("segment",))
    fit.add_argument("--window-seconds", type=float, default=SVM.window_seconds)
    fit.add_argument("--population", type=int, default=SVM.population_size)
    fit.add_argument("--generations", type=int, default=SVM.generations)
    seed_selection = fit.add_mutually_exclusive_group()
    seed_selection.add_argument("--runs", type=int, help=f"Number of seeds starting at zero (default: {SVM.runs}).")
    seed_selection.add_argument("--seeds", type=int, nargs="+")
    fit.add_argument("--ablations", action="store_true")
    fit.add_argument("--reference-file", type=Path, help="Event-level finger references and optional teacher ratings.")
    figure = commands.add_parser("workflow", help="Draw the MADE algorithm flowchart.")
    figure.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.command == "sources":
        show_sources()
    elif args.command == "pianovam-fetch":
        from fetch_pianovam_prefix import fetch_subset
        fetch_subset(args.output)
    elif args.command == "pianovam-prepare":
        from pianovam_subset import build_subset
        print(dict(build_subset(args.source, args.output)))
    elif args.command == "recognize":
        if ((args.runs is not None and args.runs < 1) or args.population < 4 or args.generations < 0
                or any(seed < 0 for seed in args.seeds or ())):
            parser.error("Use positive runs, a population of at least four, and nonnegative generations and seeds.")
        run_motion(args)
    else:
        from workflow_figure import plot_workflow
        plot_workflow(args.output)


if __name__ == "__main__":
    main()
