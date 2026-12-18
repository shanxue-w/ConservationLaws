"""Export final-time panels and rollout RelL1 curves for 2D Burgers.

    python Burgers2D/export_conv_fno_pdfs.py

Reads saved statistics and trajectories and writes individual PDF figures.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


HERE = Path(__file__).resolve().parent
MODEL_NAMES = ("hybrid", "fno16", "fno", "conv_fno", "conv_fno64")
ROLLOUT_NAMES = ("hybrid", "fno", "conv_fno", "conv_fno64")
LABELS = {
    "reference": "WENO-Z",
    "hybrid": "LGNO",
    "fno16": "FNO (16)",
    "fno": "FNO",
    "conv_fno": "UNet-FNO_43",
    "conv_fno64": "UNet-FNO_64",
}
DISPLAY_LABELS = {
    **LABELS,
    "conv_fno": r"UNet-FNO$_{43}$",
    "conv_fno64": r"UNet-FNO$_{64}$",
}
COLORS = {
    "reference": "black",
    "hybrid": "tab:orange",
    "fno16": "tab:purple",
    "fno": "tab:blue",
    "conv_fno": "tab:green",
    "conv_fno64": "tab:red",
}
FILE_NAMES = {
    "reference": "reference",
    "hybrid": "lgno",
    "fno16": "fno16",
    "fno": "fno24",
    "conv_fno": "conv_fno",
    "conv_fno64": "conv_fno_w64",
}


def read_rows(path):
    with Path(path).open() as handle:
        return {row["model"]: row for row in csv.DictReader(handle)}


def tex_mean_std(mean, std):
    mean, std = float(mean), float(std)
    scale = max(abs(mean), abs(std))
    exponent = int(np.floor(np.log10(scale))) if scale > 0 else 0
    factor = 10.0**exponent
    return rf"$({mean / factor:.4g}\pm {std / factor:.4g})\times 10^{{{exponent}}}$"


def export_one_step_table(source, destination, names):
    metrics_path = source / "test_metrics.csv"
    if not metrics_path.exists():
        return None
    metrics = read_rows(metrics_path)
    counts = read_rows(source / "parameter_counts.csv")
    rows = []
    tex = [
        "% One-step test errors; mean +/- population std across test samples.",
        r"\begin{tabular}{lccc}",
        r"\toprule",
        r"Model & Parameters & Relative $L^1$ & Relative $L^\infty$ \\",
        r"\midrule",
    ]
    for name in names:
        values = metrics[name]
        count = int(counts[name]["params"])
        row = dict(model=LABELS[name], params=count, n_samples=int(values["n_samples"]))
        for norm in ("rel_l1", "rel_linf"):
            for statistic in ("mean", "std"):
                key = f"{norm}_{statistic}"
                row[key] = float(values[key])
        rows.append(row)
        tex.append(
            f"{DISPLAY_LABELS[name]} & {count / 1e6:.2f}M & "
            f"{tex_mean_std(values['rel_l1_mean'], values['rel_l1_std'])} & "
            f"{tex_mean_std(values['rel_linf_mean'], values['rel_linf_std'])} "
            + r"\\"
        )
    tex += [r"\bottomrule", r"\end{tabular}"]
    with (destination / "one_step_summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (destination / "one_step_table.tex").write_text("\n".join(tex) + "\n")
    return dict(
        path=str(metrics_path.resolve()),
        samples=int(rows[0]["n_samples"]),
        statistic="mean and population std across test samples",
    )


def export_pdfs(source, times, reference, predictions, destination=None):
    source = Path(source)
    destination = Path(destination) if destination else source / "individual_pdfs"
    destination.mkdir(parents=True, exist_ok=True)
    names = tuple(name for name in ROLLOUT_NAMES if name in predictions)
    if len(times) < 2 or reference.shape[0] != len(times):
        raise ValueError("A complete saved trajectory with at least one step is required")
    for name in names:
        if predictions[name].shape != reference.shape or not np.isfinite(predictions[name]).all():
            raise ValueError(f"{name}: invalid saved trajectory")
        np.testing.assert_array_equal(predictions[name][0], reference[0])

    plt.rcParams.update(
        {
            "font.size": 12,
            "axes.labelsize": 14,
            "legend.fontsize": 10,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    produced = []

    def save(fig, filename):
        fig.savefig(destination / filename, bbox_inches="tight")
        plt.close(fig)
        produced.append(filename)

    # Final-time solutions share a color scale; each error panel uses its own range.
    index = len(times) - 1
    time_tag = f"{float(times[index]):.3f}".replace(".", "p")
    fields = {"reference": reference[index], **{name: predictions[name][index] for name in names}}
    vmin = min(float(u.min()) for u in fields.values())
    vmax = max(float(u.max()) for u in fields.values())
    error_max = {
        name: max(float(np.max(abs(fields[name] - fields["reference"]))), 1e-12)
        for name in names
    }

    def field_pdf(values, filename, lo, hi, label):
        fig, ax = plt.subplots(figsize=(5.2, 4.2), layout="constrained")
        image = ax.imshow(
            values,
            origin="lower",
            extent=(0, 1, 0, 1),
            interpolation="none",
            cmap="turbo",
            vmin=lo,
            vmax=hi,
        )
        ax.set_xticks([])
        ax.set_yticks([])
        fig.colorbar(image, ax=ax, label=label, fraction=0.046, pad=0.04)
        save(fig, filename)

    for name, values in fields.items():
        field_pdf(values, f"solution_{FILE_NAMES[name]}_t{time_tag}.pdf", vmin, vmax, "u")
    for name in names:
        field_pdf(
            abs(fields[name] - fields["reference"]),
            f"error_{FILE_NAMES[name]}_t{time_tag}.pdf",
            0,
            error_max[name],
            "",
        )

    # Horizontal slices matching eval.py grid selection.
    ny, nx = reference.shape[-2:]
    x = np.arange(nx) / nx
    slices = []
    for requested_y in np.arange(0.1, 1.0, 0.1):
        j = int(round(float(requested_y) * (ny - 1)))
        tag = f"{requested_y:.1f}".replace(".", "p")
        fig, ax = plt.subplots(figsize=(6, 4), layout="constrained")
        for name, values in fields.items():
            ax.plot(
                x,
                values[j],
                label=DISPLAY_LABELS[name],
                color=COLORS[name],
                lw=1.6,
                linestyle="--" if name == "reference" else "-",
            )
        ax.set(xlabel="x", ylabel="u", xlim=(0, 1))
        ax.grid(alpha=0.25)
        ax.legend(ncol=2)
        filename = f"slice_final_y{tag}_t{time_tag}.pdf"
        save(fig, filename)
        slices.append(dict(file=filename, requested_y=float(requested_y), index=j, actual_y=j / ny))

    # FNO16 is included in the table but omitted from rollout figures.
    plotted = {}
    for name in names:
        curve = np.mean(abs(predictions[name] - reference), axis=(-2, -1)) / (
            np.mean(abs(reference), axis=(-2, -1)) + 1e-12
        )
        plotted[name] = curve
    for scale, filename in (("linear", "rollout_rel_l1.pdf"), ("log", "rollout_rel_l1_log.pdf")):
        fig, ax = plt.subplots(figsize=(6, 4))
        fig.subplots_adjust(left=0.20, bottom=0.16, right=0.98, top=0.98)
        for name, curve in plotted.items():
            visible = curve > 0 if scale == "log" else np.ones(curve.shape, dtype=bool)
            ax.plot(times[visible], curve[visible], label=DISPLAY_LABELS[name], color=COLORS[name], lw=1.8)
        ax.set(
            xlabel="t",
            ylabel=r"Relative $L^1$ error",
            xlim=(float(times[0]), float(times[-1])),
            yscale=scale,
        )
        if scale == "linear":
            ax.set_ylim(0, None)
        ax.grid(alpha=0.25)
        ax.legend()
        save(fig, filename)
    curve_rows = [
        dict(model=LABELS[name], time=float(t), rel_l1=float(value))
        for name, curve in plotted.items()
        for t, value in zip(times, curve)
    ]
    with (destination / "rollout_rel_l1.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(curve_rows[0]))
        writer.writeheader()
        writer.writerows(curve_rows)

    statistics = export_one_step_table(
        source,
        destination,
        tuple(name for name in MODEL_NAMES if name in predictions),
    )
    trajectory_path = source / "trajectory.npz"
    manifest = dict(
        source_trajectory=str(trajectory_path.resolve()),
        spatial_time=float(times[index]),
        spatial_index=index,
        spatial_models=[LABELS[name] for name in names],
        rollout_models=[LABELS[name] for name in names],
        rollout_axes={"rollout_rel_l1.pdf": "linear", "rollout_rel_l1_log.pdf": "log y"},
        field_color_limits=[vmin, vmax],
        error_color_limits={LABELS[name]: [0, error_max[name]] for name in names},
        slices=slices,
        one_step_statistics=statistics,
        files=produced,
    )
    (destination / "export_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Exported {len(produced)} separate PDFs under {destination.resolve()}", flush=True)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=HERE / "eval_unet_fno_w43_w64_seed2_T3_out")
    parser.add_argument("--outdir", type=Path, default=None)
    args = parser.parse_args()
    with np.load(args.source / "trajectory.npz", allow_pickle=False) as saved:
        predictions = {name: saved[name] for name in MODEL_NAMES if name in saved}
        export_pdfs(args.source, saved["times"], saved["reference"], predictions, args.outdir)


if __name__ == "__main__":
    main()
