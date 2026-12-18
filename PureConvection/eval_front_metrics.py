"""Export linear-advection front diagnostics from saved trajectories.

    python PureConvection/eval_front_metrics.py --seed 2 --T 6

Computes mean front-position error, 10/90-percent front width, and global L1
error against exact cell averages up to time T.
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

from eval_front_position import exact_cell_averages, locate_front, periodic_difference


HERE = Path(__file__).resolve().parent
METHODS = ("FNO", "LGNO", "WENO-Z")
COLORS = {"FNO": "tab:blue", "LGNO": "tab:orange", "WENO-Z": "tab:green"}


def front_width(u, centers, expected, left_gap, right_gap, measurement, length):
    """Measure unique 10/90-percent crossings in the unwrapped front window."""
    result = dict(
        width_cells=np.nan,
        x10_offset=np.nan,
        x90_offset=np.nan,
        crossings10=0,
        crossings90=0,
        status=measurement["status"],
    )
    if measurement["status"] != "ok":
        return result
    order = np.argsort(periodic_difference(centers, expected, length))
    x = periodic_difference(centers[order], expected, length)
    q = (u[order] - measurement["plateau_left"]) / (
        measurement["plateau_right"] - measurement["plateau_left"]
    )
    dx = length / len(u)
    radius = 0.45 * min(left_gap, right_gap)
    offsets = []
    for level, key in ((0.1, "crossings10"), (0.9, "crossings90")):
        indices = np.flatnonzero((q[:-1] < level) & (q[1:] >= level) & (np.diff(x) <= 1.01 * dx))
        crossings = x[indices] + (level - q[indices]) * np.diff(x)[indices] / np.diff(q)[indices]
        crossings = crossings[abs(crossings) <= radius]
        result[key] = len(crossings)
        offsets.append(crossings)
    if any(len(crossings) == 0 for crossings in offsets):
        result["status"] = "missing_width_crossing"
    elif any(len(crossings) > 1 for crossings in offsets):
        result["status"] = "multiple_width_crossings"
    else:
        x10, x90 = float(offsets[0][0]), float(offsets[1][0])
        x50 = float(periodic_difference(measurement["position"], expected, length))
        if x10 <= x50 <= x90:
            result.update(width_cells=abs(x90 - x10) / dx, x10_offset=x10, x90_offset=x90, status="ok")
        else:
            result["status"] = "width_does_not_bracket_midpoint"
    return result


def write_csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def evaluate(source, outdir, seed, horizon):
    config = json.loads((source / "run_config.json").read_text())
    if config["seed"] != seed or config["ic_type"] != "piecewise_constant":
        raise ValueError("The cache must use the requested seed and piecewise-constant IC")
    dt = float(config["dt"])
    n_steps = round(horizon / dt)
    if horizon <= 0 or n_steps < 1 or not np.isclose(n_steps * dt, horizon, rtol=0, atol=1e-10):
        raise ValueError("T must be a positive multiple of the snapshot time step")
    left, right = map(float, config["domain"])
    length = right - left
    nx = int(config["nx"])
    dx = length / nx
    speed = float(config["c"])
    points = np.asarray(config["partition"], dtype=float)
    values = np.asarray(config["plateau_values"], dtype=float)
    jumps_all = values - np.roll(values, 1)
    nonzero = abs(jumps_all) > 1e-12
    fronts = points[:-1][nonzero]
    jumps = jumps_all[nonzero]
    if len(fronts) < 2:
        raise ValueError("At least two periodic fronts are required")
    np.testing.assert_array_equal(fronts, config["initial_fronts"])
    left_gaps = (fronts - np.roll(fronts, 1)) % length
    right_gaps = (np.roll(fronts, -1) - fronts) % length
    times = np.arange(n_steps + 1, dtype=float) * dt
    keys = {"FNO": "FNO", "LGNO": "LGNO", "WENO-Z": f"WENO{nx}"}
    with np.load(source / "trajectories.npz", allow_pickle=False) as saved:
        if len(saved["times"]) < len(times):
            raise ValueError("The saved trajectory does not cover the requested horizon")
        np.testing.assert_allclose(saved["times"][: len(times)], times, rtol=0, atol=1e-12)
        centers = saved["x"].copy()
        np.testing.assert_allclose(centers, left + (np.arange(nx) + 0.5) * dx, rtol=0, atol=1e-12)
        initial = saved["initial"].copy()
        exact = np.stack([exact_cell_averages(points, values, nx, speed * t) for t in times])
        np.testing.assert_array_equal(exact, saved["exact"][: len(times)])
        positions = (fronts[None, :] + speed * times[:, None] - left) % length + left
        np.testing.assert_array_equal(positions, saved["exact_positions"][: len(times)])
        trajectories = {name: saved[key][: len(times)].copy() for name, key in keys.items()}
    for name, trajectory in trajectories.items():
        if trajectory.shape != (len(times), nx) or not np.isfinite(trajectory).all():
            raise ValueError(f"{name}: expected finite values on the same {nx}-cell grid")
        np.testing.assert_array_equal(trajectory[0], initial)

    front_rows, curve_rows, summary = [], [], []
    metrics = {}
    for name, trajectory in trajectories.items():
        position_error = np.full((len(times), len(fronts)), np.nan)
        width = np.full_like(position_error, np.nan)
        global_l1 = dx * np.sum(abs(trajectory - exact), axis=1)
        for j, t in enumerate(times):
            for s in range(len(fronts)):
                expected = float(positions[j, s])
                measured = locate_front(
                    trajectory[j],
                    centers,
                    expected,
                    np.sign(jumps[s]),
                    left_gaps[s],
                    right_gaps[s],
                    jumps[s],
                    length,
                )
                signed_error = float(periodic_difference(measured["position"], expected, length))
                position_error[j, s] = abs(signed_error) / dx
                measured_width = front_width(
                    trajectory[j],
                    centers,
                    expected,
                    left_gaps[s],
                    right_gaps[s],
                    measured,
                    length,
                )
                width[j, s] = measured_width["width_cells"]
                front_rows.append(
                    dict(
                        method=name,
                        time=float(t),
                        front=s,
                        initial_position=float(fronts[s]),
                        exact_position=expected,
                        measured_position=measured["position"],
                        signed_position_error=signed_error,
                        position_error_cells=position_error[j, s],
                        position_status=measured["status"],
                        plateau_left=measured["plateau_left"],
                        plateau_right=measured["plateau_right"],
                        contrast_ratio=measured["contrast_ratio"],
                        width_cells=width[j, s],
                        x10_offset=measured_width["x10_offset"],
                        x90_offset=measured_width["x90_offset"],
                        crossings10=measured_width["crossings10"],
                        crossings90=measured_width["crossings90"],
                        width_status=measured_width["status"],
                    )
                )
        # Missing fronts remain NaN in the mean.
        metrics[name] = dict(
            front_position_error_cells=position_error.mean(axis=1),
            front_width_cells=width.mean(axis=1),
            global_l1_error=global_l1,
        )
        for j, t in enumerate(times):
            curve_rows.append(
                dict(
                    method=name,
                    time=float(t),
                    **{key: float(curve[j]) for key, curve in metrics[name].items()},
                    total_fronts=len(fronts),
                    valid_positions=int(np.isfinite(position_error[j]).sum()),
                    valid_widths=int(np.isfinite(width[j]).sum()),
                )
            )
        summary.append(
            dict(
                method=name,
                time=float(times[-1]),
                nx=nx,
                dt=dt,
                **{key: float(curve[-1]) for key, curve in metrics[name].items()},
                valid_position_measurements=int(np.isfinite(position_error).sum()),
                valid_width_measurements=int(np.isfinite(width).sum()),
                total_front_measurements=int(position_error.size),
            )
        )

    outdir.mkdir(parents=True, exist_ok=True)
    write_csv(outdir / "front_metrics.csv", front_rows)
    write_csv(outdir / "metric_curves.csv", curve_rows)
    write_csv(outdir / "summary.csv", summary)
    np.savez_compressed(
        outdir / "trajectories.npz",
        times=times,
        x=centers,
        initial=initial,
        exact=exact,
        exact_positions=positions,
        FNO=trajectories["FNO"],
        LGNO=trajectories["LGNO"],
        **{f"WENO{nx}": trajectories["WENO-Z"]},
    )
    plt.rcParams.update(
        {
            "font.size": 12,
            "axes.labelsize": 14,
            "legend.fontsize": 11,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.bbox": None,
        }
    )
    specifications = (
        ("front_position_error_cells", r"$E_{\mathrm{pos}}/\Delta x$", "front_position_error"),
        ("front_width_cells", r"$W_s$", "front_width"),
        ("global_l1_error", r"$\|u_h-u\|_{L^1}$", "global_l1_error"),
    )
    for metric, ylabel, filename in specifications:
        fig, ax = plt.subplots(figsize=(6, 4))
        fig.subplots_adjust(left=0.14, bottom=0.16, right=0.98, top=0.98)
        for name in METHODS:
            ax.plot(times, metrics[name][metric], label=name, color=COLORS[name], lw=1.8)
        ax.set(xlabel="t", ylabel=ylabel, xlim=(0, horizon), ylim=(0, None), yscale="linear")
        ax.yaxis.set_label_coords(-0.11, 0.5)
        ax.grid(alpha=0.25)
        ax.legend()
        for suffix in ("pdf", "png"):
            fig.savefig(outdir / f"{filename}.{suffix}", bbox_inches=None, dpi=180)
        plt.close(fig)
    run = dict(
        seed=seed,
        T=float(horizon),
        n_times=len(times),
        dt=dt,
        nx=nx,
        dx=dx,
        c=speed,
        domain=[left, right],
        initial_fronts=fronts.tolist(),
        methods=list(METHODS),
        source_trajectories=str((source / "trajectories.npz").resolve()),
        checkpoints={
            name: {key: info[key] for key in ("path", "kind", "integrator") if key in info}
            for name, info in config["checkpoints"].items()
        },
        reference="exact periodic translation integrated over coarse cells",
        position_error="abs(periodic shortest distance) / dx",
        width="abs(x_0.9 - x_0.1) / dx",
        global_l1="dx * sum(abs(prediction - exact_cell_average))",
        figures={filename + ".pdf": metric for metric, _, filename in specifications},
    )
    (outdir / "run_config.json").write_text(json.dumps(run, indent=2) + "\n")
    print(
        f"Exported three linear PDFs: seed={seed}, nx={nx}, t=0..{horizon:g}, "
        f"{len(times)} time points, {len(fronts)} fronts",
        flush=True,
    )
    for row in summary:
        print(row, flush=True)
    print(f"Saved under {outdir.resolve()}", flush=True)
    return run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=HERE / "eval_front_position_seed2_T12_out")
    parser.add_argument("--seed", type=int, default=2)
    parser.add_argument("--T", type=float, default=6.0)
    parser.add_argument("--outdir", type=Path, default=None)
    args = parser.parse_args()
    if not np.isfinite(args.T):
        parser.error("T must be finite")
    outdir = args.outdir or HERE / f"eval_front_metrics_seed{args.seed}_T{args.T:g}_out"
    evaluate(args.source, outdir, args.seed, args.T)


if __name__ == "__main__":
    main()
