"""Shared input and field-plot helpers for neural-only Euler2D rollouts."""

from __future__ import annotations

import argparse
import gc
import os
from pathlib import Path
import sys

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter

SCRIPT_DIR = Path(__file__).resolve().parent
SRC_DIR = str(SCRIPT_DIR.parent / "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

FIELD_LABELS = {
    "rho": r"$\rho$", "u": r"$u$", "v": r"$v$", "p": r"$p$",
    "rhou": r"$\rho u$", "rhov": r"$\rho v$", "E": r"$E$",
}
MODEL_LABELS = {"hybrid": "LGNO", "fno": "FNO", "cnn": "CNN"}
# Quadrant primitives shared by the original primitive and periodic demos.
RIEMANN_DEMO_CONFIGS = {
    "riemann_01": {
        "ul": (0.5197, -0.7259, 0.0, 0.4), "ur": (1.0, 0.0, 0.0, 1.0),
        "ll": (1.0, -0.7259, -0.7259, 1.0), "lr": (0.5197, 0.0, -0.7259, 0.4),
    },
    "riemann_02": {
        "ul": (0.5197, -0.6259, 0.1, 0.4), "ur": (1.0, 0.1, 0.1, 1.0),
        "ll": (0.8, 0.1, 0.1, 0.4), "lr": (0.5197, 0.1, -0.6259, 0.4),
    },
    "riemann_03": {
        "ul": (1.0, -0.6259, 0.1, 1.0), "ur": (0.5197, 0.1, 0.1, 0.4),
        "ll": (0.8, 0.1, 0.1, 1.0), "lr": (1.0, 0.1, -0.6259, 1.0),
    },
    "riemann_04": {
        "ul": (1.0, 0.7276, 0.0, 1.0), "ur": (0.5313, 0.0, 0.0, 0.4),
        "ll": (0.8, 0.0, 0.0, 1.0), "lr": (1.0, 0.0, 0.7276, 1.0),
    },
}


def quadrant_primitive_state(nx: int, ny: int, *, split_x: float, split_y: float,
                             states: dict) -> np.ndarray:
    if nx < 1 or ny < 1:
        raise ValueError("Demo grid sizes must be positive.")
    if not 0 < split_x < 1 or not 0 < split_y < 1:
        raise ValueError("Demo splits must lie strictly inside (0, 1).")
    xx, yy = np.meshgrid((np.arange(nx) + 0.5) / nx, (np.arange(ny) + 0.5) / ny)
    masks = {"ul": (xx < split_x) & (yy > split_y), "ur": (xx >= split_x) & (yy > split_y),
             "ll": (xx < split_x) & (yy <= split_y), "lr": (xx >= split_x) & (yy <= split_y)}
    initial = np.empty((4, ny, nx), dtype=np.float64)
    for key, mask in masks.items():
        values = np.asarray(states[key], dtype=np.float64)
        if not np.isfinite(values).all() or min(values[0], values[3]) <= 0:
            raise ValueError("Demo states require finite values and positive rho,p.")
        initial[:, mask] = values[:, None]
    return initial


def rollout_argparser(*, description: str, ckpt: str, ckpt_fno: str,
                      test_name: str, outdir: str) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--ckpt", default=ckpt)
    ap.add_argument("--ckpt_fno", default=ckpt_fno, help="Use an empty string to skip FNO.")
    ap.add_argument("--hybrid_only", action="store_true", help="Run only the primary --ckpt model.")
    ap.add_argument("--data_dir", default="dataset")
    ap.add_argument("--test_name", default=test_name)
    ap.add_argument("--test_path", default=None)
    ap.add_argument("--n_samples", type=int, default=1, help="Number of trajectories to plot; 0 selects all.")
    ap.add_argument("--sample_seed", type=int, default=None)
    ap.add_argument("--plot_one", action="store_true", help="Select and plot just one trajectory.")
    ap.add_argument("--rollout_steps", type=int, default=0, help="0 uses the available trajectory length.")
    ap.add_argument("--T", type=float, default=None, help="Limit the rollout horizon to t <= T.")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--allow_tf32", action="store_true")
    ap.add_argument("--no_compile", action="store_true")
    ap.add_argument("--shared_color_scale", action="store_true", help="Share field limits across neural models.")
    ap.add_argument("--contour_levels", type=int, default=18)
    ap.add_argument("--outdir", default=str(SCRIPT_DIR / outdir))
    return ap


def resolve_input_path(path: str) -> Path:
    candidate = Path(path).expanduser()
    if candidate.is_file():
        return candidate.resolve()
    if not candidate.is_absolute():
        candidate = SCRIPT_DIR / candidate
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(f"Input file not found: {path}")


def select_indices(n_total: int, n_samples: int, seed: int | None) -> np.ndarray:
    if n_total < 1:
        raise ValueError("The dataset contains no trajectories.")
    if n_samples <= 0 or n_samples >= n_total:
        return np.arange(n_total, dtype=np.int64)
    if seed is None:
        return np.arange(n_samples, dtype=np.int64)
    return np.random.default_rng(seed).choice(n_total, size=n_samples, replace=False)


def load_rollout_inputs(args: argparse.Namespace) -> tuple[torch.Tensor, dict, np.ndarray, int]:
    """Load only selected initial states, using mmap for consolidated test splits."""
    path = resolve_input_path(args.test_path or str(Path(args.data_dir) / args.test_name))
    item = torch.load(path, map_location="cpu", mmap=True)
    n_samples = 1 if args.plot_one else args.n_samples
    if "states" in item:
        states = item["states"]
        if states.ndim == 4:
            states = states.unsqueeze(0)
        if states.ndim != 5 or states.shape[2] != 4:
            raise ValueError(f"Expected states (n_traj, n_snaps, 4, ny, nx), got {tuple(states.shape)}")
        indices = select_indices(int(states.shape[0]), n_samples, args.sample_seed)
        initial = states[:, 0][torch.as_tensor(indices)].to(torch.float32)
        available_steps = int(states.shape[1]) - 1
    else:
        files = item["trajectory_files"]
        indices = select_indices(len(files), n_samples, args.sample_seed)
        inputs, step_counts = [], []
        for idx in indices:
            trajectory = torch.load(path.parent / files[int(idx)], map_location="cpu", mmap=True)["states"]
            if trajectory.ndim == 5 and trajectory.shape[0] == 1:
                trajectory = trajectory[0]
            if trajectory.ndim != 4 or trajectory.shape[1] != 4:
                raise ValueError(f"Expected trajectory (n_snaps, 4, ny, nx), got {tuple(trajectory.shape)}")
            inputs.append(trajectory[0].to(torch.float32))
            step_counts.append(int(trajectory.shape[0]) - 1)
        initial = torch.stack(inputs)
        available_steps = min(step_counts)
    meta = dict(item["meta"])
    print(f"[data] {path}, selected={indices.tolist()}, grid={initial.shape[-1]}x{initial.shape[-2]}")
    return initial, meta, indices, available_steps


def rollout_length(args: argparse.Namespace, dt: float, available_steps: int) -> int:
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("Rollout dt must be finite and positive.")
    if args.rollout_steps < 0:
        raise ValueError("--rollout_steps must be nonnegative.")
    steps = available_steps if args.rollout_steps == 0 else min(args.rollout_steps, available_steps)
    if args.T is not None:
        if not np.isfinite(args.T) or args.T < 0:
            raise ValueError("--T must be finite and nonnegative.")
        steps = min(steps, int(np.floor(args.T / dt + 1e-12)))
    if steps < 1:
        raise ValueError("Need at least one rollout step.")
    return steps


def iter_models(args: argparse.Namespace, device: torch.device, load_model, *, default_fno: str):
    paths = [args.ckpt]
    if not args.hybrid_only and args.ckpt_fno:
        paths.append(args.ckpt_fno)
    seen = set()
    for idx, path in enumerate(paths):
        try:
            resolved = resolve_input_path(path)
        except FileNotFoundError:
            if idx > 0 and path == default_fno:
                print(f"[model] skipping unavailable default FNO checkpoint: {path}")
                continue
            raise
        if resolved in seen:
            continue
        seen.add(resolved)
        model, ckpt = load_model(str(resolved), device, no_compile=args.no_compile)
        kind = str(ckpt.get("kind", "")).lower()
        name = "fno" if "fno" in kind else "cnn" if "cnn" in kind else "hybrid"
        print(f"[model] {MODEL_LABELS[name]}: {resolved}")
        yield name, model
        del model, ckpt
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()


class _OneDecimalScalarFormatter(ScalarFormatter):
    def _set_format(self) -> None:
        self.format = r"$\mathdefault{%1.1f}$" if self._useMathText else "%1.1f"


def save_field_plots(outdir: str, fields_by_model: dict[str, dict[str, dict[str, np.ndarray]]], *,
                     tag: str, shared_color_scale: bool = False, contour_levels: int = 18) -> None:
    if contour_levels < 2:
        raise ValueError("--contour_levels must be at least 2.")
    for group in next(iter(fields_by_model.values())):
        for key in next(iter(fields_by_model.values()))[group]:
            values = [fields[group][key] for fields in fields_by_model.values()]
            limits = (min(float(v.min()) for v in values), max(float(v.max()) for v in values))
            for name, fields in fields_by_model.items():
                field = np.asarray(fields[group][key], dtype=np.float64)
                if not np.isfinite(field).all():
                    raise ValueError(f"Non-finite prediction: {name}, {group}/{key}, {tag}")
                lo, hi = limits if shared_color_scale else (float(field.min()), float(field.max()))
                title = f"{MODEL_LABELS[name]} {FIELD_LABELS[key]}"
                fig, ax = plt.subplots(figsize=(5.2, 4.4))
                im = ax.imshow(field, origin="lower", cmap="turbo", vmin=lo, vmax=hi)
                ax.set_title(title)
                ax.set_xticks([])
                ax.set_yticks([])
                cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
                fmt = _OneDecimalScalarFormatter(useMathText=True)
                fmt.set_powerlimits((-2, 2))
                cbar.formatter = fmt
                cbar.update_ticks()
                fig.tight_layout()
                fig.savefig(Path(outdir) / f"{group}_{key}_{name}_{tag}.pdf", bbox_inches="tight")
                plt.close(fig)

                fig, ax = plt.subplots(figsize=(5.2, 4.4))
                if hi > lo:
                    # Interior levels avoid empty contours at the extrema.
                    levels = np.linspace(lo, hi, contour_levels + 2)[1:-1]
                    ax.contour(field, levels=levels, colors="black", linewidths=0.55)
                ax.set_xlim(0, field.shape[1] - 1)
                ax.set_ylim(0, field.shape[0] - 1)
                ax.set_aspect("equal")
                ax.set_title(title)
                ax.set_xticks([])
                ax.set_yticks([])
                fig.tight_layout()
                fig.savefig(Path(outdir) / f"contour_{group}_{key}_{name}_{tag}.pdf", bbox_inches="tight")
                plt.close(fig)


def run_dataset_rollouts(args: argparse.Namespace, device: torch.device, *, load_model,
                         rollout_step_model, initial_to_model, state_to_fields, default_fno: str) -> None:
    initial, meta, indices, available_steps = load_rollout_inputs(args)
    dt = float(meta["dt"])
    steps = rollout_length(args, dt, available_steps)
    initial = initial_to_model(initial, meta)
    predictions = {int(idx): {} for idx in indices}
    print(f"[rollout] steps={steps}, dt={dt:g}, final_t={steps * dt:g}")
    for name, model in iter_models(args, device, load_model, default_fno=default_fno):
        with torch.inference_mode():
            for idx, u0 in zip(indices, initial):
                pred = rollout_step_model(model, u0, n_steps=steps, dt=dt, device=device,
                                          dtype=torch.float32, pin_memory=device.type == "cuda")
                predictions[int(idx)][name] = state_to_fields(pred[-1], meta)
                print(f"[rollout] {MODEL_LABELS[name]}, sample={int(idx)} complete")
        del model
    for idx, fields in predictions.items():
        sample = f"sample_idx{idx:06d}" if args.sample_seed is None else f"sample_seed{args.sample_seed}_idx{idx:06d}"
        save_field_plots(args.outdir, fields, tag=f"{sample}_steps{steps}",
                         shared_color_scale=args.shared_color_scale, contour_levels=args.contour_levels)
