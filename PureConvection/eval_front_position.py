"""Measure front-position errors in periodic linear advection.

    python eval_front_position.py --seed 2 --T 12

Each front must have a unique half-height crossing in the jump direction
within 45% of the distance to its nearest neighbor. The CSV reports both
the position error and the drift from the initial measured offset.
"""

from __future__ import annotations

import argparse
import csv
import inspect
import json
from pathlib import Path

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from eval import block_average, rollout_hybrid_scalar, solve_linear_advection_weno_ref
from dataset.data import sample_random_ic
from conslaw.checkpoints import compile_if_requested, load_hybrid_step_map_1d


HERE = Path(__file__).resolve().parent
COLORS = {"LGNO": "tab:orange", "FNO": "tab:green", "WENO256": "tab:blue"}


def periodic_difference(a, b, length):
    return (np.asarray(a) - b + 0.5 * length) % length - 0.5 * length


def exact_cell_averages(points, values, nx, shift):
    """Integrate the periodically translated piecewise-constant IC exactly."""
    left, right = points[0], points[-1]
    length = right - left
    edges = np.linspace(left, right, nx + 1)
    cumulative = np.r_[0.0, np.cumsum(np.diff(points) * values)]

    def primitive(x):
        cycles = np.floor((x - left) / length)
        wrapped = (x - left) % length + left
        return cycles * cumulative[-1] + np.interp(wrapped, points, cumulative)

    return np.diff(primitive(edges - shift)) / (length / nx)


def locate_front(u, centers, expected, direction, left_gap, right_gap,
                 original_jump, length, min_contrast=0.1):
    """Return one local half-height crossing, or an explicit failure status."""
    delta = periodic_difference(centers, expected, length)
    order = np.argsort(delta)
    x, y = delta[order], u[order]
    result = dict(position=np.nan, plateau_left=np.nan, plateau_right=np.nan,
                  threshold=np.nan, contrast_ratio=np.nan, crossings=0, status="nonfinite")
    if not np.isfinite(y).all():
        return result
    left = y[(x >= -0.7 * left_gap) & (x <= -0.3 * left_gap)]
    right = y[(x >= 0.3 * right_gap) & (x <= 0.7 * right_gap)]
    if not len(left) or not len(right):
        result["status"] = "insufficient_plateau_cells"
        return result
    lo, hi = float(np.median(left)), float(np.median(right))
    threshold = 0.5 * (lo + hi)
    contrast = direction * (hi - lo) / abs(original_jump)
    result.update(plateau_left=lo, plateau_right=hi, threshold=threshold,
                  contrast_ratio=contrast)
    if contrast < min_contrast:
        result["status"] = "lost_contrast"
        return result
    a = direction * (y[:-1] - threshold)
    b = direction * (y[1:] - threshold)
    indices = np.flatnonzero((a < 0) & (b >= 0))
    radius = 0.45 * min(left_gap, right_gap)
    crossings = []
    dx = length / len(u)
    for i in indices:
        if x[i + 1] - x[i] > 1.01 * dx:
            continue
        offset = x[i] + (threshold - y[i]) * (x[i + 1] - x[i]) / (y[i + 1] - y[i])
        if abs(offset) <= radius:
            crossings.append(offset)
    result["crossings"] = len(crossings)
    if len(crossings) == 1:
        origin = centers[0] - 0.5 * dx
        result.update(position=(expected + crossings[0] - origin) % length + origin, status="ok")
    else:
        result["status"] = "missing_crossing" if not crossings else "multiple_crossings"
    return result


def write_csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_figure(fig, outdir, stem):
    fig.tight_layout()
    for suffix in ("pdf", "png"):
        fig.savefig(outdir / f"{stem}.{suffix}", dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=2)
    ap.add_argument("--T", type=float, default=12.0)
    ap.add_argument("--snapshot_times", type=float, nargs="+", default=[3.0, 6.0, 12.0])
    ap.add_argument("--ckpt", type=Path, default=HERE / "checkpoints/pureconvection_hybrid_flowmap_dt.pt")
    ap.add_argument("--ckpt_fno", type=Path, default=HERE / "checkpoints/pureconvection_fno_flowmap_dt_24.pt")
    ap.add_argument("--nx_low", type=int, default=256)
    ap.add_argument("--upsample", type=int, default=4)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--skip_weno", action="store_true")
    ap.add_argument("--cfl", type=float, default=0.4)
    ap.add_argument("--outdir", type=Path, default=None)
    args = ap.parse_args()
    if not np.isfinite(args.T) or args.T <= 0 or args.nx_low < 16 or args.upsample < 1 or args.threads < 1:
        ap.error("Require finite T > 0, nx_low >= 16, upsample >= 1 and threads >= 1")
    if not np.isfinite(args.cfl) or not 0 < args.cfl <= 1:
        ap.error("Require 0 < cfl <= 1")
    torch.set_num_threads(args.threads)
    torch.set_default_dtype(torch.float64)
    device = torch.device(args.device)

    model, ckpt = load_hybrid_step_map_1d(str(args.ckpt), device=device)
    dt, c = float(ckpt["dt"]), float(ckpt.get("c", 1.0))
    if ckpt.get("bc", "periodic") != "periodic":
        ap.error("This diagnostic requires a periodic checkpoint")
    n_steps = round(args.T / dt)
    if n_steps < 1 or not np.isclose(n_steps * dt, args.T, rtol=0, atol=1e-10):
        ap.error(f"T must be a positive multiple of the checkpoint dt={dt}")
    times = np.arange(n_steps + 1, dtype=np.float64) * dt
    snapshots = sorted({float(t) for t in args.snapshot_times if 0 < t <= args.T} | {args.T})
    if any(not np.isclose(round(t / dt) * dt, t, rtol=0, atol=1e-10) for t in snapshots):
        ap.error("snapshot_times must be multiples of the checkpoint dt")

    u0_func, ic_type = sample_random_ic(np.random.default_rng(args.seed))
    if ic_type != "piecewise_constant":
        ap.error(f"seed {args.seed} selects {ic_type}; use a piecewise-constant seed, e.g. 2")
    # The sampler stores the exact jump locations in the closure.
    partition = inspect.getclosurevars(u0_func).nonlocals
    points, values = np.array(partition["points"]), np.array(partition["vals"])
    length = float(points[-1] - points[0])
    dx = length / args.nx_low
    if not np.isclose(dx, float(ckpt["dx"]), rtol=1e-10, atol=1e-12):
        ap.error("nx_low does not match the checkpoint's physical mesh")
    centers = points[0] + (np.arange(args.nx_low) + 0.5) * dx
    x_hi = np.linspace(points[0], points[-1], args.nx_low * args.upsample, endpoint=False)
    u0 = block_average(np.asarray(u0_func(x_hi), dtype=np.float64), args.upsample)
    jumps = values - np.roll(values, 1)
    nonzero = np.abs(jumps) > 1e-12
    fronts = points[:-1][nonzero]
    jumps = jumps[nonzero]
    if len(fronts) < 2:
        ap.error("At least two nonzero periodic jumps are required")
    left_gaps = (fronts - np.roll(fronts, 1)) % length
    right_gaps = (np.roll(fronts, -1) - fronts) % length
    exact = np.stack([exact_cell_averages(points, values, args.nx_low, c * t) for t in times])
    exact_positions = (fronts[None, :] + c * times[:, None] - points[0]) % length + points[0]

    trajectories = {}
    provenance = {}
    models = [("LGNO", model, ckpt, args.ckpt)]
    if args.ckpt_fno.is_file():
        fno, fno_ckpt = load_hybrid_step_map_1d(str(args.ckpt_fno), device=device)
        if not np.isclose(float(fno_ckpt["dt"]), dt) or not np.isclose(float(fno_ckpt["dx"]), dx):
            ap.error("FNO and LGNO must have the same dt and dx")
        if fno_ckpt.get("bc", "periodic") != "periodic" or not np.isclose(float(fno_ckpt.get("c", c)), c):
            ap.error("FNO must have the same periodic boundary condition and advection speed")
        models.append(("FNO", fno, fno_ckpt, args.ckpt_fno))
    else:
        ap.error(f"FNO checkpoint not found: {args.ckpt_fno}")
    for name, step_model, metadata, path in models:
        print(f"[rollout] {name}: seed={args.seed}, T={args.T}, steps={n_steps}", flush=True)
        step_model = compile_if_requested(step_model, device, no_compile=not args.compile)
        step_dt = dt if metadata.get("integrator") == "u_plus_dt_rhs" else None
        trajectories[name] = rollout_hybrid_scalar(step_model, u0, n_steps, device,
                                                 device.type == "cuda", dt_model=step_dt)
        provenance[name] = dict(
            path=str(path.resolve()),
            kind=metadata.get("kind"),
            integrator=metadata.get("integrator"),
        )
    if not args.skip_weno:
        name = f"WENO{args.nx_low}"
        print(f"[rollout] {name}: same initial array, T={args.T}", flush=True)
        trajectories[name] = solve_linear_advection_weno_ref(u0, times, dx, c=c, cfl=args.cfl)

    rows, summaries, fits = [], [], []
    errors = {}
    relative_l1 = {}
    for name, trajectory in trajectories.items():
        errors[name] = np.full((len(times), len(fronts)), np.nan)
        relative_l1[name] = np.mean(np.abs(trajectory - exact), axis=1) / (np.mean(np.abs(exact), axis=1) + 1e-12)
        initial_errors = np.zeros(len(fronts))
        for j, t in enumerate(times):
            for k, initial_front in enumerate(fronts):
                expected = exact_positions[j, k]
                measurement = locate_front(trajectory[j], centers, expected, np.sign(jumps[k]),
                                           left_gaps[k], right_gaps[k], jumps[k], length)
                error = float(periodic_difference(measurement["position"], expected, length))
                errors[name][j, k] = error
                if j == 0:
                    initial_errors[k] = error
                rows.append(dict(method=name, time=float(t), front=k, initial_front=float(initial_front),
                                 exact_position=float(expected), measured_position=measurement["position"],
                                 signed_error=error, absolute_error=abs(error), error_cells=error / dx,
                                 drift_error=float(periodic_difference(error, initial_errors[k], length)),
                                 plateau_left=measurement["plateau_left"], plateau_right=measurement["plateau_right"],
                                 threshold=measurement["threshold"], contrast_ratio=measurement["contrast_ratio"],
                                 crossings=measurement["crossings"], status=measurement["status"]))
        for horizon in snapshots:
            j = round(horizon / dt)
            valid = np.isfinite(errors[name][j])
            observed = np.abs(errors[name][j, valid])
            finite = np.isfinite(trajectory[j]).all()
            summaries.append(dict(method=name, time=horizon, valid_fronts=int(valid.sum()),
                                  total_fronts=len(fronts),
                                  mean_position_error=float(observed.mean()) if len(observed) else np.nan,
                                  max_position_error_cells=float(observed.max() / dx) if len(observed) else np.nan,
                                  rel_l1=float(relative_l1[name][j]),
                                  mean_drift=float(trajectory[j].mean() - u0.mean()),
                                  overshoot=float(max(0, trajectory[j].max() - values.max())) if finite else np.nan,
                                  undershoot=float(max(0, values.min() - trajectory[j].min())) if finite else np.nan,
                                  valid_measurements_to_time=int(np.isfinite(errors[name][:j + 1]).sum()),
                                  total_measurements_to_time=(j + 1) * len(fronts)))
        for k in range(len(fronts)):
            valid = np.isfinite(errors[name][:, k])
            measured_unwrapped = fronts[k] + c * times[valid] + errors[name][valid, k]
            speed = float(np.polyfit(times[valid], measured_unwrapped, 1)[0]) if valid.sum() >= 2 else np.nan
            fits.append(dict(method=name, front=k, fitted_speed=speed, exact_speed=c,
                             speed_error=speed - c, valid_times=int(valid.sum()), total_times=len(times),
                             fit_note="valid local detections only; inspect coverage before interpreting"))

    outdir = args.outdir or HERE / f"eval_front_position_seed{args.seed}_T{args.T:g}_out"
    outdir.mkdir(parents=True, exist_ok=True)
    write_csv(outdir / "front_positions.csv", rows)
    write_csv(outdir / "summary.csv", summaries)
    write_csv(outdir / "speed_fits.csv", fits)
    np.savez_compressed(outdir / "trajectories.npz", x=centers, times=times, initial=u0,
                        exact=exact, exact_positions=exact_positions, **trajectories)
    config = dict(
        seed=args.seed,
        T=args.T,
        dt=dt,
        c=c,
        nx=args.nx_low,
        upsample=args.upsample,
        domain=points[[0, -1]].tolist(),
        ic_type=ic_type,
        partition=points.tolist(),
        plateau_values=values.tolist(),
        initial_fronts=fronts.tolist(),
        snapshots=snapshots,
        device=str(device),
        compile=args.compile,
        checkpoints=provenance,
        position_definition="unique directional crossing of local plateau midpoint",
        search_radius="0.45 times minimum adjacent exact front spacing",
        contrast_requirement="same direction and at least 10% of initial jump",
        reference="exact periodic translation integrated over coarse cells",
        initial_exact_rel_l1=float(np.mean(abs(u0 - exact[0])) / np.mean(abs(exact[0]))),
    )
    (outdir / "run_config.json").write_text(json.dumps(config, indent=2) + "\n")

    fig, axes = plt.subplots(len(fronts), 1, figsize=(8, 2.8 * len(fronts)), sharex=True, squeeze=False)
    for k, ax in enumerate(axes[:, 0]):
        for name, error in errors.items():
            ax.plot(times, error[:, k] / dx, label=name, color=COLORS.get(name), lw=1.4)
        ax.axhline(0, color="black", lw=0.7)
        ax.set_ylabel(r"Signed position error / $\Delta x$")
        ax.set_title(f"Front {k + 1}: initial x = {fronts[k]:.6f}; gaps indicate unresolved detections")
        ax.grid(alpha=0.25)
        ax.legend()
    axes[-1, 0].set_xlabel("t")
    save_figure(fig, outdir, "front_position_error")

    fig, axes = plt.subplots(len(snapshots), 1, figsize=(9, 2.8 * len(snapshots)), squeeze=False)
    for ax, horizon in zip(axes[:, 0], snapshots):
        j = round(horizon / dt)
        for name, trajectory in trajectories.items():
            ax.plot(centers, trajectory[j], label=name, color=COLORS.get(name), lw=1.3)
        ax.plot(centers, exact[j], "k--", label="Exact cell average", lw=1.4)
        for front in exact_positions[j]:
            ax.axvline(front, color="0.5", ls=":", lw=0.8)
        ax.set_title(f"seed {args.seed}, t = {horizon:g}")
        ax.set_ylabel("u")
        ax.grid(alpha=0.25)
        ax.legend(ncol=4, fontsize=8)
    axes[-1, 0].set_xlabel("x (cell centers)")
    save_figure(fig, outdir, "profiles")
    print("method       T    valid  max |position error| / dx    RelL1", flush=True)
    for row in summaries:
        print(f"{row['method']:10s} {row['time']:5g}   {row['valid_fronts']}/{row['total_fronts']}"
              f"          {row['max_position_error_cells']:12.6g}       {row['rel_l1']:.6g}", flush=True)
    print(f"Saved under {outdir.resolve()}", flush=True)


if __name__ == "__main__":
    main()
