"""Evaluate 1D Euler ablation checkpoints on test pairs and rollouts.

    python eval_ablation.py --device cuda
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from train import high_freq_error_loss
from conslaw.checkpoints import load_hybrid_step_map_1d
from conslaw.models import count_params
from ablation_labels import MODEL_NAMES


HERE = Path(__file__).resolve().parent
CASES = {
    "A": (MODEL_NAMES["A"], "checkpoints/ablation/A_no_local.pt", "tab:blue"),
    "B": (MODEL_NAMES["B"], "checkpoints/ablation/B_no_hf.pt", "tab:green"),
    "C": (MODEL_NAMES["C"], "checkpoints/euler_hybrid_flowmap_dt.pt", "tab:orange"),
    "D": (MODEL_NAMES["D"], "checkpoints/ablation/D_no_projection.pt", "tab:red"),
}


def raw_pressure(u, gamma):
    return (gamma - 1) * (u[..., 2] - 0.5 * u[..., 1].square() / u[..., 0])


def failure_flags(u, gamma):
    """Flag non-finite states and non-positive density or pressure."""
    pressure = raw_pressure(u, gamma)
    return {
        "nonfinite": ~torch.isfinite(u).all(dim=(-2, -1)) | ~torch.isfinite(pressure).all(dim=-1),
        "nonpositive_rho": (u[..., 0] <= 0).any(dim=-1),
        "nonpositive_p": (pressure <= 0).any(dim=-1),
    }


def error_metrics(pred, target, spec_kfrac):
    errors = (pred - target).abs().sum(dim=(0, 1))
    scales = target.abs().sum(dim=(0, 1))
    relative = errors / scales.clamp_min(1e-12)
    return dict(rel_l1=float(errors.sum() / scales.sum().clamp_min(1e-12)),
                rel_l1_per_channel=float(relative.mean()), rel_l1_rho=float(relative[0]),
                rel_l1_momentum=float(relative[1]), rel_l1_energy=float(relative[2]),
                hf_error=float(high_freq_error_loss(pred, target, spec_kfrac)))


def write_csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test_path", type=Path, default=HERE / "dataset/test_pv.pt")
    ap.add_argument("--full_ckpt", type=Path, default=HERE / CASES["C"][1])
    ap.add_argument("--ablation_dir", type=Path, default=HERE / "checkpoints/ablation")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--plot_index", type=int, default=2, help="test trajectory index to plot")
    ap.add_argument("--spec_kfrac", type=float, default=0.25)
    ap.add_argument("--outdir", type=Path, default=HERE / "eval_ablation_out")
    args = ap.parse_args()
    if args.batch < 1 or args.threads < 1 or not 0 < args.spec_kfrac < 1:
        ap.error("batch/threads must be positive and spec_kfrac in (0,1)")
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    data = torch.load(args.test_path, map_location="cpu", weights_only=True, mmap=True)
    meta = data["meta"]
    dt, dx, nx = float(meta["dt"]), float(meta["dx"]), int(meta["nx"])
    gamma = float(meta.get("gamma", 1.4))
    steps, n_ic = int(meta["n_snaps"]) - 1, int(meta["n_ic"])
    x, y = data["input"], data["output"]
    if meta.get("boundary", meta.get("bc")) != "periodic":
        ap.error("This ablation requires periodic test data")
    if tuple(x.shape) != (n_ic * steps, 3, nx) or x.shape != y.shape:
        ap.error("Test data shape disagrees with trajectory metadata")
    xb, yb = x.reshape(n_ic, steps, 3, nx), y.reshape(n_ic, steps, 3, nx)
    if not torch.equal(xb[:, 1:], yb[:, :-1]):
        ap.error("Test pairs do not form consecutive complete trajectories")
    if not 0 <= args.plot_index < n_ic:
        ap.error(f"plot_index must be in [0,{n_ic})")
    x, y = x.permute(0, 2, 1).contiguous().double(), y.permute(0, 2, 1).contiguous().double()
    truth = torch.cat((xb[:, :1], yb), dim=1).permute(0, 1, 3, 2).contiguous().double()
    initial = truth[:, 0]
    initial_scale = initial.abs().mean(dim=1).clamp_min(1e-12)
    times = np.arange(steps + 1) * dt
    summaries, curves, samples, provenance = [], [], {}, {}
    trajectory_rows = []
    print(f"[data] {len(x)} test pairs, {n_ic} complete trajectories, T={times[-1]:g}, dt={dt}, raw float64", flush=True)
    for group, (label, default_path, color) in CASES.items():
        path = args.full_ckpt if group == "C" else args.ablation_dir / Path(default_path).name
        model, ckpt = load_hybrid_step_map_1d(str(path), device=device)
        model.eval()
        config = ckpt.get("args", {})
        expected_projection = group != "D"
        if bool(config.get("zero_mean_rhs", True)) != expected_projection:
            ap.error(f"{group}: checkpoint projection flag disagrees with the ablation definition")
        if ckpt.get("integrator") != "u_plus_dt_rhs" or ckpt.get("bc") != "periodic":
            ap.error(f"{group}: expected a periodic conserved-variable dt flow map")
        if int(ckpt["nx"]) != nx or not np.isclose(float(ckpt["dx"]), dx) or not np.isclose(float(ckpt["dt"]), dt):
            ap.error(f"{group}: checkpoint mesh/time step does not match test data")
        print(f"[{group}] {label}: one-step and {steps}-step rollout", flush=True)
        one_step = torch.cat([model(x[start:start + args.batch].to(device), dt).cpu()
                              for start in range(0, len(x), args.batch)])
        single = error_metrics(one_step, y, args.spec_kfrac)
        single_failure = failure_flags(one_step, gamma)
        rollout_batches = []
        for start in range(0, n_ic, args.batch):
            state = initial[start:start + args.batch].to(device)
            snapshots = [state.cpu()]
            for _ in range(steps):
                state = model(state, dt)
                snapshots.append(state.cpu())
            rollout_batches.append(torch.stack(snapshots, dim=1))
        rollout = torch.cat(rollout_batches)
        flags = failure_flags(rollout, gamma)
        ever_failed = flags["nonfinite"] | flags["nonpositive_rho"] | flags["nonpositive_p"]
        drift = (rollout.mean(dim=2) - initial.mean(dim=1)[:, None, :]).abs() / initial_scale[:, None, :]
        relative = (rollout - truth).abs().sum(dim=(2, 3)) / truth.abs().sum(dim=(2, 3)).clamp_min(1e-12)
        final = error_metrics(rollout[:, -1], truth[:, -1], args.spec_kfrac)
        row = dict(group=group, label=label, params=count_params(model),
                   test_pairs=len(x), test_trajectories=n_ic, T=float(times[-1]),
                   one_step_rel_l1=single["rel_l1"], one_step_channel_mean_rel_l1=single["rel_l1_per_channel"],
                   one_step_hf_error=single["hf_error"],
                   rollout_rel_l1_aggregate=final["rel_l1"], rollout_rel_l1_mean=float(relative[:, -1].mean()),
                   rollout_rel_l1_std=float(relative[:, -1].std(unbiased=False)),
                   rollout_rel_l1_rho=final["rel_l1_rho"], rollout_rel_l1_momentum=final["rel_l1_momentum"],
                   rollout_rel_l1_energy=final["rel_l1_energy"], rollout_hf_error=final["hf_error"],
                   failed_trajectories=int(ever_failed.any(dim=1).sum()),
                   nonfinite_trajectories=int(flags["nonfinite"].any(dim=1).sum()),
                   nonpositive_rho_trajectories=int(flags["nonpositive_rho"].any(dim=1).sum()),
                   nonpositive_p_trajectories=int(flags["nonpositive_p"].any(dim=1).sum()),
                   one_step_failed_pairs=int((single_failure["nonfinite"] | single_failure["nonpositive_rho"]
                                             | single_failure["nonpositive_p"]).sum()),
                   max_normalized_mean_drift=float(drift.max()),
                   max_rho_mean_drift=float(drift[..., 0].max()),
                   max_momentum_mean_drift=float(drift[..., 1].max()),
                   max_energy_mean_drift=float(drift[..., 2].max()))
        summaries.append(row)
        for j, t in enumerate(times):
            curves.append(dict(group=group, time=float(t), mean_rel_l1=float(relative[:, j].mean()),
                               std_rel_l1=float(relative[:, j].std(unbiased=False)),
                               cumulative_failed_trajectories=int(ever_failed[:, :j + 1].any(dim=1).sum()),
                               max_normalized_mean_drift=float(drift[:, j].max())))
        for i in range(n_ic):
            trajectory_rows.append(dict(group=group, trajectory=i, final_rel_l1=float(relative[i, -1]),
                                        failed=bool(ever_failed[i].any()), max_normalized_mean_drift=float(drift[i].max())))
        samples[group] = rollout[args.plot_index].numpy()
        provenance[group] = dict(
            path=str(path.resolve()),
            args=config,
            selection_metric=ckpt.get("selection_metric", "not saved"),
            checkpoint_epoch=ckpt.get("epoch"),
            ablation=ckpt.get("ablation"),
        )
        print(f"[{group}] one-step={single['rel_l1']:.6g}, rollout mean={row['rollout_rel_l1_mean']:.6g}, "
              f"HF={final['hf_error']:.6g}, failed={row['failed_trajectories']}/{n_ic}, "
              f"mean drift={row['max_normalized_mean_drift']:.3e}", flush=True)

    args.outdir.mkdir(parents=True, exist_ok=True)
    write_csv(args.outdir / "summary.csv", summaries)
    write_csv(args.outdir / "rollout_curves.csv", curves)
    write_csv(args.outdir / "per_trajectory.csv", trajectory_rows)
    np.savez_compressed(args.outdir / "example_trajectory.npz", times=times,
                        trajectory_index=args.plot_index, reference=truth[args.plot_index].numpy(), **samples)
    run = dict(
        test_path=str(args.test_path.resolve()),
        device=str(device),
        dtype="float64",
        compile=False,
        batch=args.batch,
        metadata=meta,
        checkpoints=provenance,
        spec_kfrac=args.spec_kfrac,
        metric="aggregate RelL1 = sum(|err|) / sum(|target|); rollout mean is per-trajectory mean",
        conservation_metric="max |mean(u(t)) - mean(u(0))| / mean(|u(0)|) per channel",
    )
    (args.outdir / "run_config.json").write_text(json.dumps(run, default=str, indent=2) + "\n")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for group, (label, _, color) in CASES.items():
        selected = [r for r in curves if r["group"] == group]
        axes[0].plot(times[1:], [r["mean_rel_l1"] for r in selected[1:]], label=label, color=color)
        axes[1].plot(times, [r["max_normalized_mean_drift"] for r in selected], label=label, color=color)
    axes[0].set_ylabel("Mean per-trajectory relative L1 error")
    axes[0].set_yscale("log")
    axes[1].set_ylabel("Maximum normalized spatial-mean drift")
    axes[1].set_yscale("symlog", linthresh=1e-14)
    for ax in axes:
        ax.set_xlabel("t")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7)
    fig.tight_layout()
    for suffix in ["png", "pdf"]:
        fig.savefig(args.outdir / f"rollout_comparison.{suffix}", dpi=180, bbox_inches="tight")
    plt.close(fig)
    centers = float(meta["domain"][0]) + (np.arange(nx) + 0.5) * dx
    fig, axes = plt.subplots(3, 1, figsize=(9, 8), sharex=True)
    for component, ax in enumerate(axes):
        ax.plot(centers, truth[args.plot_index, -1, :, component], "k--", label="Saved WENO reference", lw=1.6)
        for group, (label, _, color) in CASES.items():
            ax.plot(centers, samples[group][-1, :, component], label=label, color=color, lw=1.1)
        ax.set_ylabel([r"$\rho$", r"$\rho u$", r"$E$"][component])
        ax.grid(alpha=0.25)
    axes[0].legend(ncol=5, fontsize=8)
    axes[0].set_title(f"Test trajectory index {args.plot_index}, T={times[-1]:g}")
    axes[-1].set_xlabel("x")
    fig.tight_layout()
    for suffix in ["png", "pdf"]:
        fig.savefig(args.outdir / f"example_final_state.{suffix}", dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved under {args.outdir.resolve()}", flush=True)


if __name__ == "__main__":
    main()
