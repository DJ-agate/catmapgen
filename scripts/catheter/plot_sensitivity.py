"""Plot the sweep, test its controls and keep failures visible on every comparison."""
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def read_rows(path):
    with path.open() as f:
        return {r["run"]: r for r in csv.DictReader(f)}


def main(folder):
    raw = read_rows(folder / "summary.csv")
    audit = read_rows(folder / "sign_audit.csv")
    if len(raw) != 11 or raw.keys() != audit.keys():
        raise ValueError("Wait for all nine conditions and both controls, then rerun the contact audit.")
    ref = np.load(folder / "reference.npz")
    x = ref["command_mm"]
    origin = ref["tip_ras_mm"]
    valid = []
    traces = {}
    condensed = []
    for key, row in raw.items():
        check = audit[key]
        with np.load(folder / (key + ".npz")) as sample:
            tip = sample["tip_ras_mm"]
            np.testing.assert_array_equal(sample["command_mm"], x)
            np.testing.assert_allclose(tip[0], origin[0], atol=1e-5)
            if not np.isfinite(tip).all():
                raise ValueError("Non-finite trajectory in " + key)
            delta = np.linalg.norm(tip - origin, axis=1)
            np.testing.assert_allclose(delta.max(), float(row["max_tip_delta_mm"]), atol=1e-6)
            if key == "repeat":
                np.testing.assert_allclose(sample["frames"], ref["frames"], atol=1e-7, rtol=0)
            if key == "no_wall":
                if not check["first_gap_failure_mm"]:
                    raise ValueError("Free-space control did not leave the wall envelope")
                continue
            if float(row["drag"]) > 0 and float(row["peak_damping_mm_s"]) <= 0:
                raise ValueError("Damping inactive for " + key)
            if key == "repeat":
                continue
            b, d = float(row["bend"]), float(row["drag"])
            if (b, d) in traces:
                raise ValueError("Duplicate setting")
            # Reconcile sign disagreements but never erase a length failure.
            # The raw labels are evaluated with the more conservative original history.
            crossed = row["L_PCA_strict_mm"]
            failure = check["first_gap_failure_mm"]
            if crossed and failure and float(crossed) + 4*np.diff(x)[0] >= float(failure):
                crossed = ""
            length_ok = float(row["max_length_error_mm"]) <= 0.10
            full_ok = length_ok and not failure
            valid.append(full_ok)
            traces[b, d] = (delta, full_ok, float(crossed) if crossed else np.nan)
            condensed.append(dict(run=key, bend=b, damping=d, left_entry_mm=crossed,
                                  right_entry_mm=row["R_PCA_strict_mm"], whole_run_ok=full_ok,
                                  max_error_mm=round(float(row["max_length_error_mm"]),6),
                                  min_gap_mm=round(float(check["min_gap_mm"]),6),
                                  peak_tip_difference_mm=round(float(delta.max()),6),
                                  final_tip_difference_mm=round(float(delta[-1]),6)))
    with (folder/"comparison.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(condensed[0]))
        writer.writeheader()
        writer.writerows(sorted(condensed, key=lambda r: (r["bend"], r["damping"])))
    print(json.dumps({"whole_run_passes": sum(valid), "repeat_matches": True,
                      "negative_control_failed_at_mm": audit["no_wall"]["first_gap_failure_mm"]}))
    colors = ["#15607c", "#087f68", "#bd4b28"]
    plt.rcParams.update({"font.size": 11, "text.color": "#142d44", "axes.labelcolor": "#142d44",
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 5.4), sharex=True, sharey=True)
    fig.subplots_adjust(left=.082, right=.979, top=.74, bottom=.25, wspace=.14)
    fig.text(.046, .91, "How far did the tip move from the reference path?", fontsize=21, weight="bold")
    fig.text(.047, .837, "Case 008    /    Basilar inlet    /    3D distance at equal base travel    /    Reference bend 0.10 and damping 0.05", fontsize=12)
    for ax, b in zip(axes, (0.05, 0.10, 0.20)):
        for d, color in zip((0, 0.05, 0.10), colors):
            delta, ok, entry = traces[b, d]
            ax.plot(x, delta, lw=1.65, color=color, label=f"Damping {d:.2f}", ls="-" if ok else "--")
        ax.set_title(f"Bend multiplier {b:.2f}", fontsize=13, pad=10, weight="bold")
        ax.set_xlabel("Base travel (mm)")
        ax.set_xlim(0, x[-1])
        ax.set_ylim(bottom=-0.025)
        ax.grid(axis="y", color="#dfe7ee")
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Tip separation (mm)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower left", bbox_to_anchor=(.035,.065), ncol=3, frameon=False)
    fig.text(.047,.04,"Dashed curves include a tolerance failure. Separation describes sensitivity to settings and does not measure clinical accuracy.", fontsize=10)
    fig.savefig(folder/"tip_separation.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10.6, 5.7))
    fig.subplots_adjust(left=.10, right=.96, top=.77, bottom=.21)
    fig.text(.06,.90,"Reference run through the basilar inlet", fontsize=20, weight="bold")
    fig.text(.06,.83,"Tapered rod, 5 mm/s base speed, 240 updates per second", fontsize=12)
    ax.plot(x, ref["frames"][:, -1, 0]*1000, color=colors[0], lw=2.4, label="With vessel contact")
    with np.load(folder/"no_wall.npz") as free:
        ax.plot(x, free["frames"][:, -1, 0]*1000, color="#788895", ls="--", label="Free motion control")
    entry = traces[0.1, 0.05][2]
    if np.isfinite(entry):
        ax.axvline(entry, color=colors[2], lw=1.5, label=f"First left PCA window at {entry:.2f} mm")
    ax.set_ylabel("Tip position along inlet axis (mm)")
    ax.set_xlabel("Commanded base travel (mm)")
    ax.set_xlim(0, x[-1])
    ax.grid(axis="y", color="#dfe7ee")
    ax.legend(loc="upper left", frameon=False)
    fig.text(.06,.048,"A bend can reduce axial progress even as the tip continues moving through the vessel.",fontsize=11)
    fig.savefig(folder/"axial_progress.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
