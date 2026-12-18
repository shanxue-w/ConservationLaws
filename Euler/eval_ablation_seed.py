"""Evaluate 1D Euler ablation models on a seeded random initial condition.

    python eval_ablation_seed.py --seed 2 --times 1 5

Uses the grid, IC sampler, periodic reference solver, and snapshot spacing from
eval.py, caching the reference snapshots across checkpoints and horizons.
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from eval import (block_average_euler, enforce_physical_state, make_cell_centered_grid,
                  rollout_hybrid_conserved, sample_eval_ic)
from dataset.data import build_euler_solver
from conslaw.checkpoints import load_hybrid_step_map_1d
from eval_ablation import CASES, error_metrics, failure_flags
from plot_ablation_shocks import COLORS, LABELS, VARIABLES, primitives


HERE = Path(__file__).resolve().parent
REFERENCE_SOLVER_VERSION = 1


def save_reference(path, times, states, key):
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, times=times, states=np.stack(states), key=json.dumps(key, sort_keys=True))
    temporary.replace(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=2)
    ap.add_argument("--times", type=float, nargs="+", default=[1, 5])
    ap.add_argument("--upsample", type=int, default=4)
    ap.add_argument("--cfl", type=float, default=0.4)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--ablation_dir", type=Path, default=HERE / "checkpoints/ablation")
    ap.add_argument("--full_ckpt", type=Path, default=HERE / CASES["C"][1])
    ap.add_argument("--reference_cache", type=Path, default=None,
                    help="Reuse an existing matching reference cache without modifying it; must cover all requested times.")
    ap.add_argument("--outdir", type=Path, default=None)
    args = ap.parse_args()
    if not args.times or any(not np.isfinite(t) or t <= 0 for t in args.times):
        ap.error("times must be finite and positive")
    if args.upsample < 1 or args.threads < 1 or not 0 < args.cfl <= 1:
        ap.error("upsample/threads must be positive, and CFL in (0,1]")
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    outdir = args.outdir or HERE / f"eval_ablation_seed{args.seed}_out"
    outdir.mkdir(parents=True, exist_ok=True)
    model_c, ckpt_c = load_hybrid_step_map_1d(str(args.full_ckpt), device=device)
    nx, dt, dx = int(ckpt_c["nx"]), float(ckpt_c["dt"]), float(ckpt_c["dx"])
    domain = [0., 1.]
    if not np.isclose(dx * nx, 1):
        ap.error("This script matches eval.py's default domain [0,1]")
    bc = ckpt_c.get("solver_bc", ckpt_c.get("bc", "periodic"))
    if bc != "periodic":
        ap.error("These ablations require periodic boundaries")
    if any(not np.isclose(round(t / dt) * dt, t, rtol=0, atol=1e-10) for t in args.times):
        ap.error("times must be multiples of the checkpoint dt")
    horizons = sorted(set(args.times))
    steps = round(max(horizons) / dt)
    times = np.arange(steps + 1) * dt
    x_fine, dx_fine = make_cell_centered_grid(*domain, nx * args.upsample)
    initial_fine, ic_type = sample_eval_ic(x_fine, np.random.default_rng(args.seed), ic_mode="random")
    initial_fine = enforce_physical_state(initial_fine)
    initial = block_average_euler(initial_fine[None], args.upsample)[0]
    trajectories, provenance = {}, {}
    for group, (label, relative_path, color) in CASES.items():
        path = args.full_ckpt if group == "C" else args.ablation_dir / Path(relative_path).name
        model, ckpt = (model_c, ckpt_c) if group == "C" else load_hybrid_step_map_1d(str(path), device=device)
        if ckpt.get("integrator") != "u_plus_dt_rhs" or ckpt.get("bc") != "periodic":
            ap.error(f"{group}: expected periodic dt flow map")
        if not np.isclose(float(ckpt["dt"]), dt) or not np.isclose(float(ckpt["dx"]), dx):
            ap.error(f"{group}: mesh/time-step mismatch")
        if bool(ckpt.get("args", {}).get("zero_mean_rhs", True)) != (group != "D"):
            ap.error(f"{group}: incorrect projection flag")
        print(f"[{group}] seed={args.seed}, {ic_type}, T={times[-1]:g}, {steps} steps", flush=True)
        result = rollout_hybrid_conserved(model, initial, steps, device, device.type == "cuda", dt_model=dt)
        trajectories[group] = result.transpose(0, 2, 1)
        provenance[group] = dict(
            path=str(path.resolve()),
            args=ckpt.get("args", {}),
            selection_metric=ckpt.get("selection_metric", "not saved"),
            checkpoint_epoch=ckpt.get("epoch"),
        )
    np.savez_compressed(
        outdir / "neural_rollouts.npz",
        times=times,
        seed=args.seed,
        initial_fine=initial_fine,
        **trajectories,
    )
    solver = build_euler_solver(bc=bc)
    key = dict(
        solver_version=REFERENCE_SOLVER_VERSION,
        seed=args.seed,
        fine_grid=nx * args.upsample,
        dx_fine=dx_fine,
        dt=dt,
        cfl=args.cfl,
        bc=bc,
        reconstruction="characteristic",
        WENOtype=solver.WENOtype,
        eps=solver.eps,
    )
    cache = args.reference_cache or outdir / "reference_cache.npz"
    if args.reference_cache is not None and not cache.is_file():
        raise FileNotFoundError(f"Reference cache not found: {cache}")
    states = [initial_fine.copy()]
    if cache.exists():
        with np.load(cache, allow_pickle=False) as saved:
            saved_key = json.loads(str(saved["key"]))
            cached_times = saved["times"]
            cached_states = saved["states"]
        saved_version = saved_key.get("solver_version", 1)
        if saved_version != REFERENCE_SOLVER_VERSION or {
            k: saved_key.get(k) for k in key if k != "solver_version"
        } != {k: v for k, v in key.items() if k != "solver_version"}:
            raise ValueError(f"Reference cache settings differ: use a different outdir: {cache}")
        if (
            cached_times.ndim != 1
            or len(cached_times) < 1
            or not np.allclose(cached_times, np.arange(len(cached_times)) * dt, rtol=0, atol=1e-12)
        ):
            raise ValueError("Reference cache time grid is inconsistent")
        if (
            cached_states.dtype != np.float64
            or cached_states.shape != (len(cached_times), 3, nx * args.upsample)
            or not np.isfinite(cached_states).all()
        ):
            raise ValueError("Reference cache array shape, dtype, or values are invalid")
        if not np.array_equal(cached_states[0], initial_fine):
            raise ValueError(f"Reference cache initial state differs: {cache}")
        states = [s.copy() for s in cached_states[: len(times)]]
        print(f"[reference] resumed through t={(len(states) - 1) * dt:g}", flush=True)
    if args.reference_cache is not None and len(states) < len(times):
        raise ValueError(f"External reference cache does not cover T={times[-1]:g}: {cache}")
    print(f"[reference] solver: {solver.WENOtype}, characteristic, nx={len(x_fine)}, CFL={args.cfl}", flush=True)
    for j in range(len(states), len(times)):
        next_state = solver.solve(
            states[-1],
            dx=dx_fine,
            T=float(times[j] - times[j - 1]),
            cfl=args.cfl,
            return_all=False,
        )
        if not np.isfinite(next_state).all():
            raise FloatingPointError(f"Reference nonfinite at t={times[j]:g}")
        states.append(next_state)
        if j % 5 == 0 or j == steps:
            save_reference(cache, times[: j + 1], states, key)
            print(f"[reference] t={times[j]:g}/{times[-1]:g}", flush=True)
    reference = block_average_euler(np.stack(states), args.upsample).transpose(0, 2, 1)
    gamma = 1.4
    summary = []
    initial_scale = np.mean(abs(trajectories["C"][0]), axis=0)
    for horizon in horizons:
        j = round(horizon / dt)
        horizon_dir = outdir / f"T{horizon:g}"
        horizon_dir.mkdir(exist_ok=True)
        np.savez_compressed(
            horizon_dir / "trajectory.npz",
            times=times[: j + 1],
            trajectory_index=-1,
            seed=args.seed,
            ic_type=ic_type,
            reference=reference[: j + 1],
            **{g: values[: j + 1] for g, values in trajectories.items()},
        )
        run = dict(
            seed=args.seed,
            ic_type=ic_type,
            T=horizon,
            device=str(device),
            compile=False,
            metadata=dict(
                domain=domain,
                gamma=gamma,
                nx=nx,
                dx=dx,
                dt=dt,
                upsample=args.upsample,
                reference=f"characteristic {solver.WENOtype} on {nx * args.upsample}, block averaged to {nx}",
                boundary=bc,
            ),
            checkpoints=provenance,
            reference_cache_key=key,
            reference_cache=str(cache.resolve()),
            matching_command=f"python eval.py --eval_mode rollout --plot_one --seed {args.seed} --T {horizon:g}",
        )
        (horizon_dir / "run_config.json").write_text(json.dumps(run, default=str, indent=2) + "\n")
        for group, values in trajectories.items():
            pred = torch.from_numpy(values[j:j + 1])
            target = torch.from_numpy(reference[j:j + 1])
            metric = error_metrics(pred, target, .25)
            flags = failure_flags(torch.from_numpy(values[:j + 1]), gamma)
            bad = flags["nonfinite"] | flags["nonpositive_rho"] | flags["nonpositive_p"]
            first_bad = np.flatnonzero(bad.numpy())
            drift = np.max(abs(np.mean(values[:j + 1], axis=1) - initial.T.mean(axis=0))
                           / np.maximum(initial_scale, 1e-12))
            row = dict(group=group, time=horizon, rel_l1=metric["rel_l1"],
                       rel_l1_rho=metric["rel_l1_rho"], rel_l1_momentum=metric["rel_l1_momentum"],
                       rel_l1_energy=metric["rel_l1_energy"], hf_error=metric["hf_error"],
                       ever_nonphysical=bool(bad.any()), first_nonphysical_time=float(times[first_bad[0]]) if len(first_bad) else "",
                       min_rho=float(np.min(values[:j + 1, :, 0])),
                       min_pressure=float(np.nanmin(primitives(values[:j + 1].reshape(-1, 3), gamma)["pressure"])),
                       max_normalized_mean_drift=float(drift))
            summary.append(row)
            print(f"[T={horizon:g}] {group}: RelL1={row['rel_l1']:.6g}, HF={row['hf_error']:.6g}, "
                  f"nonphysical={row['ever_nonphysical']}, drift={row['max_normalized_mean_drift']:.3e}", flush=True)
        subprocess.run([sys.executable, str(HERE / "plot_ablation_shocks.py"),
                        "--data", str(horizon_dir / "trajectory.npz")], check=True)
    with (outdir / "summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    x = make_cell_centered_grid(*domain, nx)[0]
    fig, axes = plt.subplots(3, len(horizons), figsize=(6 * len(horizons), 8), layout="constrained", squeeze=False)
    for column, horizon in enumerate(horizons):
        j = round(horizon / dt)
        for row, (variable, ylabel) in enumerate(VARIABLES):
            ax = axes[row, column]
            for group in ["C", "B"]:
                ax.plot(x, primitives(trajectories[group][j], gamma)[variable], label=LABELS[group], color=COLORS[group], lw=1.5)
            ax.plot(x, primitives(reference[j], gamma)[variable], "k--", label="WENO reference", lw=1.3)
            ax.set_ylabel(ylabel)
            ax.set_xlabel("x")
            ax.grid(alpha=.2)
            if row == 0:
                ax.set_title(f"seed {args.seed}, T={horizon:g}")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3)
    for extension in ["png", "pdf"]:
        fig.savefig(outdir / f"overview_BC.{extension}", dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved under {outdir.resolve()}", flush=True)


if __name__ == "__main__":
    main()
