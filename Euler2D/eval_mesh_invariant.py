"""Spatial-refinement evaluation of mesh-invariant LGNO on periodic 2D Euler.

    python Euler2D/eval_mesh_invariant.py --device cuda --grids 128 256 512 1024

Evaluates Riemann demos at T=0.5 against the cached WENO512 reference (block-
averaging N>512 predictions to 512 for comparison). Accepts a mesh-invariant
checkpoint or converts a periodic LGNO checkpoint using half its grid as anchor.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
from types import SimpleNamespace
import sys
import time

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from conslaw.checkpoints import load_hybrid_dt_step_2d
from model_mesh_invariant import load_mesh_invariant_checkpoint, make_mesh_invariant, mesh_invariant_config
from model_mesh_invariant_fused import fuse_mesh_invariant
from eval_periodic_neural import make_demo_state, rollout_demo_weno512
from neural_rollout import RIEMANN_DEMO_CONFIGS


def write_csv(path, rows):
    if rows:
        with path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def average_to(state, n):
    """Conservative block average of a (4, Ny, Nx) array."""
    h, w = state.shape[-2:]
    if h % n or w % n:
        raise ValueError(f"Cannot block average {h}x{w} to {n}x{n}")
    return state.reshape(4, n, h // n, n, w // n).mean(axis=(2, 4))


def errors(pred, reference):
    difference = abs(np.asarray(pred, dtype=np.float64) - reference)
    return dict(
        rel_l1=float(difference.mean() / (abs(reference).mean() + 1e-12)),
        **{
            f"{name}_rel_l1": float(difference[c].mean() / (abs(reference[c]).mean() + 1e-12))
            for c, name in enumerate(("rho", "rhou", "rhov", "E"))
        },
    )


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.inference_mode()
def rollout(model, initial, steps, dt, device, *, label=""):
    u = torch.as_tensor(initial, device=device, dtype=torch.float32).permute(1, 2, 0).unsqueeze(0).contiguous()
    initial_mean = u.mean(dim=(1, 2))
    diagnostics, first = [], None
    sync(device)
    started = time.perf_counter()
    for k in range(steps):
        u = model(u, dt)
        if first is None:
            first = u[0].permute(2, 0, 1).cpu().numpy()
        rho, mx, my, energy = u.unbind(-1)
        pressure = 0.4 * (energy - 0.5 * (mx.square() + my.square()) / rho)
        finite = bool(torch.isfinite(u).all())
        diagnostics.append(
            dict(
                step=k + 1,
                time=(k + 1) * dt,
                finite=finite,
                min_rho=float(rho.min()),
                min_pressure=float(pressure.min()),
                nonpositive_rho_cells=int((rho <= 0).sum()),
                nonpositive_pressure_cells=int((pressure <= 0).sum()),
                max_mean_drift=float((u.mean(dim=(1, 2)) - initial_mean).abs().max()),
            )
        )
        if (k + 1) % 10 == 0 or k + 1 == steps or not finite:
            print(
                f"{label}: step={k + 1}/{steps}, min_rho={diagnostics[-1]['min_rho']:.5g}, "
                f"min_p={diagnostics[-1]['min_pressure']:.5g}, finite={finite}",
                flush=True,
            )
        if not finite:
            break
    sync(device)
    elapsed = time.perf_counter() - started
    final = u[0].permute(2, 0, 1).cpu().numpy()
    return final, first, diagnostics, dict(seconds=elapsed, completed_steps=len(diagnostics))


def demo_args(case, nx, args):
    return SimpleNamespace(
        demo=case,
        demo_nx=nx,
        demo_ny=nx,
        demo_split_x=0.5,
        demo_split_y=0.5,
        no_demo_scale=False,
        **{f"demo_state_{key}": None for key in ("ul", "ur", "ll", "lr")},
        weno_cache_dir=str(args.weno_cache_dir),
        recompute_weno=False,
        weno_quiet=True,
        weno_line_batch_size=16,
        weno_cfl=None,
        weno_reconstruction=None,
    )


def save_density_comparison(case, grids, finals, reference, rows, outdir):
    fig, axes = plt.subplots(1, len(grids) + 1, figsize=(3 * (len(grids) + 1), 3), squeeze=False)
    low, high = float(reference[0].min()), float(reference[0].max())
    row_index = 0
    method = "physical_local"
    for col, nx in enumerate(sorted(grids)):
        image = axes[row_index, col].imshow(
            finals[method, nx][0],
            origin="lower",
            extent=(0, 1, 0, 1),
            vmin=low,
            vmax=high,
            cmap="viridis",
        )
        result = next(r for r in rows if r["case"] == case and r["method"] == method and r["nx"] == nx)
        title = f"{method}, N={nx}"
        if not result["reached_T"]:
            title += f"\nfailed at t={result['actual_T']:.2f}"
        axes[row_index, col].set_title(title, fontsize=9)
    axes[row_index, -1].imshow(
        reference[0],
        origin="lower",
        extent=(0, 1, 0, 1),
        vmin=low,
        vmax=high,
        cmap="viridis",
    )
    axes[row_index, -1].set_title("WENO512 reference", fontsize=9)
    fig.subplots_adjust(left=0.05, bottom=0.09, top=0.91, wspace=0.3, hspace=0.4, right=0.88)
    colorbar_ax = fig.add_axes([0.92, 0.18, 0.015, 0.64])
    fig.colorbar(image, cax=colorbar_ax, label="Density")
    for ext in ("pdf", "png"):
        fig.savefig(outdir / f"{case}_density.{ext}", dpi=170)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", type=Path, default=ROOT / "Euler2D/checkpoints/euler2d_hybrid_periodic_dt_hf_fix_1e-3.pt")
    ap.add_argument("--grids", nargs="+", type=int, default=[256, 512, 1024])
    ap.add_argument("--cases", nargs="+", choices=list(RIEMANN_DEMO_CONFIGS), default=["riemann_01"])
    ap.add_argument("--test_path", type=Path, default=ROOT / "Euler2D/dataset/euler2d_quadrant_periodic_test.pt")
    ap.add_argument("--dataset_samples", type=int, default=3)
    ap.add_argument("--seed", type=int, default=2)
    ap.add_argument("--weno_cache_dir", type=Path, default=ROOT / "Euler2D/weno_final_cache")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--outdir", type=Path, default=ROOT / "Euler2D/eval_mesh_invariant_out")
    args = ap.parse_args()
    if args.dataset_samples < 0 or args.threads < 1 or len(set(args.grids)) != len(args.grids):
        ap.error("Require dataset_samples >= 0, threads > 0 and unique grids")
    if any(n < 16 or n % 2 or (n < 512 and 512 % n) or (n > 512 and n % 512) for n in args.grids):
        ap.error("Grids must be even and permit integer cell averaging to/from WENO512")
    torch.set_num_threads(args.threads)
    torch.set_default_dtype(torch.float32)
    torch.manual_seed(0)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device(args.device)
    if device.type == "cuda":
        index = torch.cuda.current_device() if device.index is None else device.index
        free, total = torch.cuda.mem_get_info(index)
        torch.cuda.set_per_process_memory_fraction(0.9 * free / total, index)
    if torch.load(args.ckpt, map_location="cpu", mmap=True, weights_only=False).get("architecture") == "mesh_invariant_lgno":
        model, ckpt = load_mesh_invariant_checkpoint(args.ckpt, device)
    else:
        base, ckpt = load_hybrid_dt_step_2d(str(args.ckpt), device)
        model = make_mesh_invariant(base, (int(ckpt["ny"]), int(ckpt["nx"]))).eval()
        ckpt = dict(ckpt, ndim=2, architecture="mesh_invariant_lgno (converted from pooled LGNO)")
    model = model.float()
    mesh_config = mesh_invariant_config(model)
    if (
        ckpt["ndim"] != 2
        or model.bc != "periodic"
        or tuple(mesh_config["domain_size"]) != (1.0, 1.0)
        or model.in_channels != 4
        or model.out_channels != 4
    ):
        ap.error("This evaluation requires four conserved channels on the unit periodic square")
    ref_shape = tuple(mesh_config["reference_shape"])
    anchor = tuple(mesh_config["anchor_shape"])
    if any(n % a and a % n for n in args.grids for a in anchor):
        ap.error(f"Grids must be integer multiples or divisors of the anchor grid {anchor}")
    model = fuse_mesh_invariant(model)
    dt, steps = float(ckpt["dt"]), round(0.5 / float(ckpt["dt"]))
    if not np.isclose(steps * dt, 0.5):
        ap.error("This Riemann reference uses T=0.5")
    args.outdir.mkdir(parents=True, exist_ok=True)
    dataset_metrics, rows, all_diagnostics, consistency = [], [], [], []
    selected = np.array([], dtype=int)
    if args.dataset_samples:
        dataset = torch.load(args.test_path, map_location="cpu", mmap=True, weights_only=False)
        states, meta = dataset["states"], dataset["meta"]
        if tuple(states.shape[-2:]) != ref_shape or not np.isclose(meta["dt"], dt) or meta["boundary"] != "periodic":
            raise ValueError("Test dataset grid, dt and boundary must match checkpoint")
        selected = np.random.default_rng(args.seed).choice(
            len(states),
            min(args.dataset_samples, len(states)),
            replace=False,
        )
        for idx in selected:
            dataset_steps = states.shape[1] - 1
            final, first, diagnostics, info = rollout(
                model,
                states[int(idx), 0].numpy(),
                dataset_steps,
                dt,
                device,
                label=f"dataset {idx} physical_local",
            )
            dataset_metrics.append(
                dict(
                    sample=int(idx),
                    nx=ref_shape[1],
                    T=dataset_steps * dt,
                    actual_T=info["completed_steps"] * dt,
                    **errors(final, states[int(idx), -1].numpy()),
                    one_step_rel_l1=errors(first, states[int(idx), 1].numpy())["rel_l1"],
                )
            )
        del dataset, states
    method = "physical_local"
    for case in args.cases:
        reference = rollout_demo_weno512(demo_args(case, 512, args), steps=steps, dt=dt)
        finals, firsts = {}, {}
        for nx in sorted(args.grids):
            initial, scale = make_demo_state(demo_args(case, nx, args))
            comparison_n = min(nx, 512)
            ref = average_to(reference, comparison_n)
            final, first, diagnostics, info = rollout(
                model,
                initial,
                steps,
                dt,
                device,
                label=f"{case} {method} N={nx}",
            )
            finals[method, nx], firsts[method, nx] = final, first
            comparison = average_to(final, comparison_n)
            row = dict(
                case=case,
                method=method,
                nx=nx,
                comparison_nx=comparison_n,
                reference_nx=512,
                T=steps * dt,
                **errors(comparison, ref),
                actual_T=info["completed_steps"] * dt,
                reached_T=bool(info["completed_steps"] == steps and np.isfinite(final).all()),
                finite=bool(np.isfinite(final).all()),
                min_rho=min(d["min_rho"] for d in diagnostics),
                min_pressure=min(d["min_pressure"] for d in diagnostics),
                max_mean_drift=max(d["max_mean_drift"] for d in diagnostics),
                first_nonpositive_step=next(
                    (d["step"] for d in diagnostics if d["nonpositive_rho_cells"] or d["nonpositive_pressure_cells"]),
                    0,
                ),
                first_nonfinite_step=next((d["step"] for d in diagnostics if not d["finite"]), 0),
                completed_steps=info["completed_steps"],
                seconds=info["seconds"],
            )
            rows.append(row)
            print(row, flush=True)
            all_diagnostics.extend(dict(case=case, method=method, nx=nx, **d) for d in diagnostics)
            np.savez_compressed(
                args.outdir / f"{case}_{method}_nx{nx}.npz",
                initial=initial,
                first=first,
                final=final,
                reference_weno512=reference,
                comparison_nx=comparison_n,
                dt=dt,
                target_T=steps * dt,
                actual_T=info["completed_steps"] * dt,
                reached_T=row["reached_T"],
                primitive_scale=scale,
            )
            if info["completed_steps"] != steps:
                print(f"WARNING: {case} {method} N={nx} failed before final time", flush=True)
            # Save partial results after each grid finishes.
            write_csv(args.outdir / "summary.csv", rows)
            write_csv(args.outdir / "rollout_diagnostics.csv", all_diagnostics)
        for lo, hi in zip(sorted(args.grids)[:-1], sorted(args.grids)[1:]):
            consistency.append(
                dict(
                    case=case,
                    method=method,
                    coarse_nx=lo,
                    fine_nx=hi,
                    first_rel_l1=errors(average_to(firsts[method, hi], lo), firsts[method, lo])["rel_l1"],
                    final_rel_l1=errors(average_to(finals[method, hi], lo), finals[method, lo])["rel_l1"],
                )
            )
        save_density_comparison(case, args.grids, finals, reference, rows, args.outdir)
    write_csv(args.outdir / "dataset_metrics.csv", dataset_metrics)
    write_csv(args.outdir / "grid_consistency.csv", consistency)
    config = dict(
        checkpoint=str(args.ckpt.resolve()),
        reference_shape=ref_shape,
        grids=args.grids,
        cases=args.cases,
        dataset_indices=selected.tolist(),
        dt=dt,
        T=steps * dt,
        dtype="float32",
        tf32=False,
        architecture=ckpt["architecture"],
        mesh_config=mesh_config,
        training_status=ckpt.get("training_status", "unspecified"),
        device=str(device),
        gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        reference="WENO512 (N>512 predictions block-averaged to 512)",
    )
    (args.outdir / "run_config.json").write_text(json.dumps(config, indent=2) + "\n")
    print("saved physical LGNO evaluation to", args.outdir, flush=True)


if __name__ == "__main__":
    main()
