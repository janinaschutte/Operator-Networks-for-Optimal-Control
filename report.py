"""Recreate the paper table and interface figure from archived or new errors."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FixedLocator, FuncFormatter

PROBLEMS = {"rectangle": "Rectangle", "interface": "Interface", "affine": "Smooth affine"}
STAGES = (1, 2, 3, 5, 7)
REPEATS = range(1, 6)


def select_stages(records):
    """Select architectures using validation errors only, before reading test errors."""
    expected = {(problem, repeat, stages) for problem in PROBLEMS
                for repeat in REPEATS for stages in STAGES}
    keys = [(row["problem"], row["repeat"], row["stages"]) for row in records]
    if len(keys) != len(expected) or set(keys) != expected:
        raise ValueError("Expected exactly five repetitions of all five architectures for all three problems.")
    for row in records:
        errors = np.asarray(row["validation_errors"])
        if errors.shape != (13,) or not np.isfinite(errors).all() or (errors < 0).any():
            raise ValueError("Each model must have 13 finite, nonnegative relative validation errors.")
    return {problem: min(STAGES, key=lambda stages: np.mean([
        np.mean(row["validation_errors"]) for row in records
        if row["problem"] == problem and row["stages"] == stages]))
        for problem in PROBLEMS}


def load_results(directory):
    """Load exactly the 75 independently trained models; missing runs are errors."""
    records = [json.loads((Path(directory) / problem / f"repeat_{repeat:02}"
                           / f"stages_{stages}" / "metrics.json").read_text())
               for problem in PROBLEMS for repeat in REPEATS for stages in STAGES]
    select_stages(records)
    return records


def test_statistics(row, field):
    errors = np.asarray(row[field])
    if errors.shape != (100,) or not np.isfinite(errors).all() or (errors < 0).any():
        raise ValueError(f"{field} must contain 100 finite, nonnegative relative errors.")
    return errors.mean(), errors.max()


def scientific(mean, std):
    exponent = int(np.floor(np.log10(mean)))
    scale = 10.0 ** exponent
    return rf"$({mean / scale:.2f}\pm{std / scale:.2f})\times10^{{{exponent}}}$"


def scientific_tick(value, _):
    exponent = int(np.floor(np.log10(value)))
    factor = round(value / 10.0 ** exponent, 8)
    prefix = "" if factor == 1 else rf"{factor:g}\cdot"
    return rf"${prefix}10^{{{exponent}}}$"


def generate(output, records):
    """Write the CPU table and original-GPU-style interface test-error figure."""
    selected = select_stages(records)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for problem, name in PROBLEMS.items():
        for architecture, stages in (("Single U-Net", 1), ("Selected", selected[problem])):
            statistics = np.array([test_statistics(row, "test_errors") for row in records
                                   if row["problem"] == problem and row["stages"] == stages])
            mean, std = statistics.mean(axis=0), statistics.std(axis=0, ddof=1)
            rows.append(dict(problem=name, architecture=architecture, stages=stages,
                             mean_error=mean[0], mean_error_std=std[0],
                             maximum_error=mean[1], maximum_error_std=std[1]))
    with (output / "table.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    table = [r"\begin{tabular}{llccc}", r"\toprule",
             r"Problem & Architecture & Stages & $\mathcal E_{\mathrm{mean}}$ & $\mathcal E_{\mathrm{max}}$\\\midrule"]
    for row in rows:
        table.append(f"{row['problem']} & {row['architecture']} & {row['stages']} & "
                     + scientific(row['mean_error'], row['mean_error_std']) + " & "
                     + scientific(row['maximum_error'], row['maximum_error_std']) + r"\\")
    (output / "table.tex").write_text("\n".join(table + [r"\bottomrule", r"\end{tabular}"]) + "\n")
    figure, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for index, (axis, title, filename) in enumerate(zip(
            axes, ("Mean test error", "Maximum test error"), ("mean.dat", "max.dat"))):
        errors = np.array([[test_statistics(next(
            row for row in records if row["problem"] == "interface"
            and row["repeat"] == repeat and row["stages"] == stages), "test_errors_gpu")[index]
            for stages in STAGES] for repeat in REPEATS])
        mean, std = errors.mean(axis=0), errors.std(axis=0, ddof=1)
        data = np.column_stack((STAGES, mean, std, errors.T))
        np.savetxt(output / filename, data, fmt="%.17g", comments="",
                   header="stage mean std repeat1 repeat2 repeat3 repeat4 repeat5")
        axis.plot(STAGES, errors.T, "o-", color="#0072b2", alpha=.22, markersize=3)
        axis.errorbar(STAGES, mean, yerr=std, fmt="o-", color="#0072b2",
                      capsize=3, label="Mean ± 1 sample std.")
        axis.set(yscale="log", xticks=STAGES, xlabel="Number of stacked U-Nets",
                 ylabel=r"Relative test adjoint $L^2$ error", title=title)
        axis.yaxis.set_major_locator(FixedLocator([.03, .04, .05, .06, .07, .08] if index == 0 else [.1, .2]))
        axis.yaxis.set_major_formatter(FuncFormatter(scientific_tick))
        axis.grid(True, which="both", alpha=.2)
        axis.legend(frameon=False, fontsize=8)
    figure.savefig(output / "figure4.png", dpi=200)
    figure.savefig(output / "figure4.pdf")
    plt.close(figure)
    summary = {"selection": selected, "table": rows,
               "table_evaluation": "CPU", "figure4_evaluation": "GPU",
               "standard_deviation": "sample standard deviation (ddof=1)"}
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, help="Use a complete new training run instead of archived paper errors.")
    parser.add_argument("--output", type=Path, default=Path("figures"))
    args = parser.parse_args()
    if args.results is None:
        archive = Path(__file__).parent / "published/metrics.json"
        records = json.loads(archive.read_text())["records"]
    else:
        records = load_results(args.results)
    summary = generate(args.output, records)
    print("Selected stages:", summary["selection"])
    print("Table and figure:", args.output.resolve())
