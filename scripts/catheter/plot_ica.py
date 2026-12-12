"""Audit the complete experiment and make a slide-ready sensitivity figure."""
import csv
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def collect(base):
    rows = []
    for group in ("native", "coarse", "free", "double", "refine"):
        with (base/f"ica-{group}"/"summary.csv").open() as f:
            batch = list(csv.DictReader(f))
        if group in ("native", "coarse"):
            grid = [r for r in batch if r["run"] not in ("repeat", "no_wall")]
            assert len(batch) == 11 and len(grid) == 9
            assert {(float(r["bend"]), float(r["mu"])) for r in grid} == {
                (b, m) for b in (0.5, 1, 2) for m in (0, .05, .1)}
            assert all(int(r["geometry_pass"]) for r in grid)
            by_name = {r["run"]: r for r in batch}
            assert float(by_name["repeat"]["max_tip_delta_mm"]) < 1e-4
            assert int(by_name["no_wall"]["geometry_pass"]) == 0
        else:
            assert len(batch) == 1
        rows.extend(dict(group=group, **r) for r in batch)
    with (base/"ica_results.csv").open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=rows[0])
        out.writeheader()
        out.writerows(rows)
    return rows


def plot(rows, dest):
    plt.rcParams.update({"font.size": 11, "font.family": "DejaVu Sans",
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#a4b4c4", "text.color": "#122e46",
                         "axes.labelcolor": "#122e46", "xtick.color": "#334d63",
                         "ytick.color": "#334d63", "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    fig.subplots_adjust(left=.09, right=.97, top=.75, bottom=.23, wspace=.31)
    fig.text(.04, .9, "Right ICA    /    Tip depth after 30 mm of axial feed", weight="bold", size=18)
    fig.text(.04, .83, "Case 8     •     300 mm tapered rod     •     10 mm/s     •     Start 1 mm outside inlet", color="#46647b")
    for ax, group, color in zip(axes, ("native", "coarse"), ("#006f78", "#b84c20")):
        grid = [r for r in rows if r["group"] == group and r["run"] not in ("repeat","no_wall")]
        for j, (bend, marker) in enumerate(zip((.5, 1, 2), ("o", "s", "^"))):
            vals = sorted((float(r["mu"]), float(r["depth_mm"])) for r in grid if float(r["bend"]) == bend)
            # Offset symbols horizontally so near-identical depths remain visible.
            ax.scatter(np.arange(3)+(j-1)*.14, [v[1] for v in vals], marker=marker, s=53,
                       color=color, alpha=(.55, 1, .75)[j], label=f"{bend:g}×")
        ax.set(xticks=[0, 1, 2], xticklabels=["0", "0.05", "0.10"], xlabel="Friction coefficient",
               ylabel="Axial depth (mm)", xlim=(-.48, 2.48))
        ax.set_title("Native mask" if group == "native" else "Every second voxel", weight="bold", loc="left")
        ax.grid(axis="y", alpha=.3)
        ax.set_axisbelow(True)
        ax.ticklabel_format(axis="y", useOffset=False)
    low, high = min(a.get_ylim()[0] for a in axes), max(a.get_ylim()[1] for a in axes)
    for ax in axes:
        ax.set_ylim(low-.003, high+.003)
    axes[0].legend(loc="lower left", frameon=False, ncol=3, columnspacing=.5, handletextpad=.1,
                   title="Bending multiplier", fontsize=10)
    fig.text(.04, .046, "Each marker is one simulation. Horizontal spacing separates bending settings. The vertical scale is expanded.", size=10)
    for ext in ("png", "pdf"):
        fig.savefig(dest/f"ica_sensitivity.{ext}", dpi=220)


if __name__ == "__main__":
    directory = Path(sys.argv[1])
    plot(collect(directory), directory)
