"""Plot held-out operation costs and single-call sampling coverage."""

import argparse
import csv
from pathlib import Path

from matplotlib import rc_context
from matplotlib.figure import Figure
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator

from TokenSim.mooncake.profile import OPERATIONS

INK = "#173048"
TEAL = "#007d78"
GRAY = "#586e7e"
COLORS = (INK, "#b9c7d1", TEAL)
SERIES = ("measured_ms", "host_only_ms", "predicted_ms")


def read(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def draw(directory):
    means = read(directory / "means.csv")
    errors = {
        (r["id"], r["operation"], r["percentile"]): float(r["error_pct"])
        for r in read(directory / "holdout.csv")
    }
    fig = Figure(figsize=(12.5, 6.2))
    fig.text(
        0.055,
        0.93,
        "Mooncake store calls on held-out AgentX runs",
        size=18,
        weight="bold",
        color=INK,
    )
    fig.text(
        0.055,
        0.877,
        "Mean latency per call in milliseconds across all successful calls at the measured prefill endpoint.",
        color=GRAY,
        size=11,
    )
    fig.legend(
        handles=[
            Patch(color=c, label=n)
            for c, n in zip(COLORS, ("Measured", "Host DMA only", "Calibrated mean"))
        ],
        loc="upper right",
        bbox_to_anchor=(0.983, 0.985),
        frameon=False,
        ncols=3,
        handlelength=1,
        columnspacing=1.1,
        fontsize=9,
    )
    grid = fig.add_gridspec(
        1, 3, left=0.065, right=0.98, top=0.77, bottom=0.405, wspace=0.25
    )
    for col, (op, title) in enumerate(
        zip(OPERATIONS, ("Read", "Write", "Duplicate check"))
    ):
        ax = fig.add_subplot(grid[col])
        rows = sorted(
            (r for r in means if r["operation"] == op),
            key=lambda r: (r["device"], int(r["concurrency"])),
        )
        ax.set_title(title, loc="left", size=13, pad=12, weight="bold", color=INK)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dfe6eb", linewidth=0.7)
        ax.spines[:].set_visible(False)
        ax.axhline(0, color=GRAY, lw=0.8)
        ax.tick_params(length=0, labelsize=9, colors=GRAY, pad=6)
        ax.set_xticks(
            range(len(rows)),
            [f"{r['device'].upper()}\n{r['concurrency']} lanes" for r in rows],
        )
        for j, key in enumerate(SERIES):
            ax.bar(
                [i + 0.235 * (j - 1) for i in range(len(rows))],
                [float(r[key]) for r in rows],
                0.21,
                color=COLORS[j],
            )
        ax.set_xlim(-0.5, len(rows) - 0.5)
        ax.set_ylim(0, ax.get_ylim()[1] * 1.12)
        for i, r in enumerate(rows):
            ax.annotate(
                f"{float(r['error_pct']):+.1f}%",
                (i, max(float(r[k]) for k in SERIES)),
                xytext=(0, 5),
                textcoords="offset points",
                ha="center",
                color=TEAL,
                weight="bold",
                size=9.5,
            )
            label = dict(transform=ax.get_xaxis_transform(), ha="center")
            ax.text(i, -0.215, f"{int(r['calls']):,}", **label, size=9, color=GRAY)
            ax.text(
                i, -0.56, f"{int(r['single_calls']):,}", **label, size=10, color=GRAY
            )
            for j, pct in enumerate(("50", "90"), 1):
                error = errors[r["id"], op, pct]
                ax.text(
                    i,
                    -0.56 - j * 0.105,
                    f"{error:+.1f}%",
                    **label,
                    size=10,
                    color=INK if abs(error) < 20 else "#a34311",
                )
        for j, label in enumerate(("n", "P50", "P90")):
            ax.text(
                -0.52,
                -0.56 - j * 0.105,
                label,
                transform=ax.get_xaxis_transform(),
                ha="right",
                size=8.5,
                color=GRAY,
            )
    fig.text(
        0.055,
        0.258,
        "Latency error in single-call windows",
        size=12.5,
        color=INK,
        weight="bold",
    )
    fig.text(
        0.352,
        0.258,
        "Only these windows pair a batch size with one call duration.",
        size=10,
        color=GRAY,
    )
    fig.text(
        0.055,
        0.04,
        "Errors are relative to measurements. Counts below the bars cover all calls. Orange marks absolute percentile errors of 20% or more.",
        color=GRAY,
        size=9,
    )
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "directory", type=Path, nargs="?", default=Path(__file__).parent
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with rc_context({"pdf.fonttype": 42}):
        figure = draw(args.directory)
        for ext in ("png", "pdf"):
            figure.savefig(args.output / f"holdout.{ext}", dpi=200)


if __name__ == "__main__":
    main()
