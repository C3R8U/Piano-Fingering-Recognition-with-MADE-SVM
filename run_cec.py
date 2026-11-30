"""Run independent CEC2022 optimization trials and export per-seed results."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
from itertools import product
from pathlib import Path

import numpy as np

from benchmark import optimize
from cec2022 import CEC2022, DIMENSION
from metrics import holm_adjust, write_table
from runlog import RunLog
from settings import CEC, DE, LSHADE, MADE, REFERENCE_HARDWARE, SHADE


POPULATIONS = {"MADE": CEC.made_population_size, "DE": DE.population_size,
               "SHADE": SHADE.population_size, "L-SHADE": LSHADE.population_size}
ALGORITHM_STREAMS = {"MADE": 0, "DE": 1, "SHADE": 2, "L-SHADE": 3}


def _run(task):
    """Use a function- and method-specific random stream for each trial."""
    function, variant, seed, budget, directory = task
    objective = CEC2022(function, directory)
    population_size = POPULATIONS[variant]
    checkpoints = sorted(set(min(budget, budget * k // 4) for k in range(1, 5)))
    seed_stream = np.random.SeedSequence(seed, spawn_key=(function, ALGORITHM_STREAMS[variant]))
    result = optimize(
        objective, CEC.bounds,
        seed=seed_stream, population_size=population_size, generations=budget // population_size - 1,
        budget=budget, variant=variant, batched=True, milestones=checkpoints,
    )
    return [
        {
            "function": f"F{function}", "algorithm": variant, "seed": seed,
            "evaluations": evaluations, "best_objective": best,
            "theoretical_optimum": objective.optimum,
            "optimization_error": best - objective.optimum,
        }
        for evaluations, best in result.checkpoints.items()
    ]


def _summarize(path):
    """Group checkpoint errors by function, method, and evaluation count."""
    with path.open(encoding="utf-8", newline="") as stream:
        records = list(csv.DictReader(stream))
    arrays, seeds = defaultdict(list), defaultdict(set)
    for row in records:
        key = row["function"], row["algorithm"], int(row["evaluations"])
        seed = int(row["seed"])
        if seed in seeds[key]:
            raise ValueError(f"Duplicate trial seed {seed} for {key}")
        seeds[key].add(seed)
        arrays[key].append(float(row["optimization_error"]))
    if not arrays:
        raise ValueError("No CEC2022 trial records")
    table = []
    for (function, algorithm, evaluations), sample in sorted(
        arrays.items(), key=lambda pair: (int(pair[0][0][1:]), pair[0][2], pair[0][1])
    ):
        q25, median, q75 = np.quantile(sample, [0.25, 0.5, 0.75])
        table.append(
            {
                "function": function, "algorithm": algorithm, "evaluations": evaluations, "runs": len(sample),
                "mean_error": np.mean(sample), "sample_sd": np.std(sample, ddof=1) if len(sample) > 1 else "",
                "median_error": median, "p25_error": q25, "p75_error": q75,
            }
        )
    return table


def _welch(final):
    """Test mean error differences across the selected functions."""
    from scipy.stats import ttest_ind_from_stats

    by_function = defaultdict(dict)
    for row in final:
        by_function[row["function"]][row["algorithm"]] = row
    comparisons = []
    for function, group in by_function.items():
        if "MADE" not in group or "L-SHADE" not in group:
            continue
        made, shade = group["MADE"], group["L-SHADE"]
        testable = min(made["runs"], shade["runs"]) >= 2 and (made["sample_sd"] + shade["sample_sd"] > 0)
        if testable:
            t, p = ttest_ind_from_stats(
                made["mean_error"], made["sample_sd"], made["runs"],
                shade["mean_error"], shade["sample_sd"], shade["runs"], equal_var=False,
            )
        else:
            t, p = "", ""
        comparisons.append(
            {
                "function": function, "comparator": "L-SHADE",
                "made_minus_comparator_mean_error": made["mean_error"] - shade["mean_error"],
                "welch_t": t, "p_raw": p, "status": "tested" if testable else "insufficient_variation_or_runs",
            }
        )
    if comparisons:
        # Keep the intended function family when assigning Holm factors.
        raw_or_one = [row["p_raw"] if row["status"] == "tested" else 1.0 for row in comparisons]
        for row, adjusted in zip(comparisons, holm_adjust(raw_or_one)):
            row["holm_family_tests"] = len(comparisons)
            row["p_holm"] = adjusted if row["status"] == "tested" else ""
            row["significant_at_0_05"] = adjusted < 0.05 if row["status"] == "tested" else ""
    return comparisons


def _plot_f6(path, rows):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter

    styles = {
        "DE": ("#414141", "s"), "SHADE": ("#0072B2", "D"),
        "L-SHADE": ("#00775D", "^"), "MADE": ("#C84A00", "o"),
    }
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.65), layout="constrained", sharex=True, sharey=True)
    for method, (color, marker) in styles.items():
        samples = [row for row in rows if row["algorithm"] == method]
        if not samples:
            continue
        x = [row["evaluations"] for row in samples]
        axes[0].plot(x, [row["mean_error"] for row in samples], label=method, color=color, marker=marker)
        axes[1].plot(x, [row["median_error"] for row in samples], color=color, marker=marker)
        axes[1].fill_between(x, [row["p25_error"] for row in samples], [row["p75_error"] for row in samples],
                             color=color, alpha=0.15, linewidth=0)
    positive = all(row["p25_error"] > 0 and row["mean_error"] > 0 for row in rows)
    evaluations = sorted({row["evaluations"] for row in rows})
    for axis, title in zip(axes, ("Mean error", "Median and interquartile range")):
        axis.set(title=title, xlabel="Objective function evaluations", xticks=evaluations)
        if positive:
            axis.set_yscale("log")
        axis.grid(axis="y", alpha=0.22, linewidth=0.7)
        axis.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value / 1000:g}k"))
        axis.spines[["top", "right"]].set_visible(False)
    scale_label = " (log scale)" if positive else ""
    axes[0].set_ylabel(f"Optimization error{scale_label}")
    axes[0].legend(loc="best", frameon=False)
    runs = {row["runs"] for row in rows}
    count_label = f" · {next(iter(runs))} runs per optimizer" if len(runs) == 1 else ""
    fig.suptitle(f"CEC2022 F6 convergence{count_label}", fontweight="semibold")
    fig.savefig(path, dpi=300, facecolor="white")
    plt.close(fig)


def summarize_cec(path, destination):
    """Summarize run errors and plot the F6 checkpoints."""
    output = Path(destination)
    output.mkdir(parents=True, exist_ok=True)
    table = _summarize(Path(path))
    final_limit = max(row["evaluations"] for row in table)
    final = [row for row in table if row["evaluations"] == final_limit]
    write_table(output / "cec2022_final_errors.csv", final)
    comparisons = _welch(final)
    if comparisons:
        write_table(output / "cec2022_welch_lshade.csv", comparisons)
    f6 = [row for row in table if row["function"] == "F6"]
    if f6:
        write_table(output / "cec2022_f6_convergence.csv", f6)
        _plot_f6(output / "cec2022_f6_convergence.png", f6)


def main(argv=None):
    """Dispatch independent trials and write rows as each seed finishes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parameters", type=Path, required=True,
                        help="Official Python-CEC2022.zip or its extracted input_data directory")
    parser.add_argument("--output", type=Path, required=True, help="Per-seed results CSV to write")
    parser.add_argument("--budget", type=int, default=CEC.evaluation_budget)
    seed_selection = parser.add_mutually_exclusive_group()
    seed_selection.add_argument("--runs", type=int, help=f"Number of seeds starting at zero (default: {CEC.runs})")
    seed_selection.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--functions", type=int, nargs="+", default=CEC.functions, choices=CEC.functions)
    parser.add_argument("--algorithms", nargs="+", default=list(POPULATIONS), choices=POPULATIONS)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--summary-directory", type=Path, help="Write aggregate CSVs and an F6 plot here")
    parser.add_argument("--run-log", type=Path, help="JSON Lines log path for completed trials")
    args = parser.parse_args(argv)
    if ((args.runs is not None and args.runs < 1) or args.workers < 1
            or args.budget < max(POPULATIONS[name] for name in args.algorithms)
            or any(seed < 0 for seed in args.seeds or ())):
        parser.error("Use positive runs and workers, nonnegative seeds, and a budget covering the initial population.")
    functions = tuple(dict.fromkeys(args.functions))
    algorithms = tuple(dict.fromkeys(args.algorithms))
    seeds = tuple(dict.fromkeys(args.seeds)) if args.seeds is not None else (
        CEC.seeds if args.runs is None else tuple(range(args.runs))
    )
    tasks = (
        (function, algorithm, seed, args.budget, args.parameters.resolve())
        for function, algorithm, seed in product(functions, algorithms, seeds)
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    log_path = args.run_log or args.output.with_suffix(".training.jsonl")
    if log_path.resolve() == args.output.resolve():
        parser.error("The trial CSV and log must have different paths.")
    settings = dict(functions=functions, algorithms=algorithms, seeds=seeds, evaluation_budget=args.budget,
                    dimension=DIMENSION, bounds=CEC.coordinate_bounds, parameters=args.parameters,
                    workers=args.workers, population_by_algorithm=POPULATIONS,
                    made=MADE, de=DE, shade=SHADE, lshade=LSHADE, workstation_profile=REFERENCE_HARDWARE)
    with RunLog(log_path, experiment="cec2022", settings=settings) as log:
        fields = [
            "function", "algorithm", "seed", "evaluations",
            "best_objective", "theoretical_optimum", "optimization_error",
        ]
        with args.output.open("x", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()

            def record_trials(trials):
                for rows in trials:
                    writer.writerows(rows)
                    stream.flush()
                    final = rows[-1]
                    log.event("trial_finished", function=final["function"], algorithm=final["algorithm"],
                              seed=final["seed"], evaluations=final["evaluations"], checkpoints=rows)

            if args.workers == 1:
                record_trials(map(_run, tasks))
            else:
                with ProcessPoolExecutor(max_workers=args.workers) as pool:
                    record_trials(pool.map(_run, tasks, chunksize=1))
        if args.summary_directory is not None:
            summarize_cec(args.output, args.summary_directory)


if __name__ == "__main__":
    main()
