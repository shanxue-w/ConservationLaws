"""Compare LGNO, FNO (16 and 24 modes) and UNet-FNO (widths 43 and 64) on 2D Burgers.

    python eval_conv_fno.py --eval_mode both --seed 2 --T 3
"""

from __future__ import annotations

import argparse
import csv
import importlib.machinery
import importlib.util
import json
import shutil
import sys
import time
import types
from pathlib import Path

import numpy as np
import torch

from eval import (block_average_2d, rel_l1, rel_linf, rollout_step_model_2d,
                  solve_burgers2d_weno_ref)
from dataset.data import make_periodic_grid, random_fourier_ic2d
from train_conv_fno import ConvFNODtStep2d
from conslaw.checkpoints import load_hybrid_dt_step_2d
from conslaw.eval_reports import (finalize_dataset_error_row, init_dataset_error_stats,
                                 save_rollout_reports, save_test_metrics_csv,
                                 update_dataset_error_stats)
from conslaw.models import count_params


HERE = Path(__file__).resolve().parent
MODEL_FILES = {
    "hybrid": "burgers2d_hybrid_dt_hf_fixed.pt",
    "fno16": "burgers2d_fno_dt_16_hf_fixed.pt",
    "fno": "burgers2d_fno_dt_24_hf_fixed.pt",
    "conv_fno": "burgers2d_conv_fno_dt_hf_fixed.pt",
    "conv_fno64": "burgers2d_conv_fno_dt_hf_fixed_w64.pt",
}
CONV_WIDTHS = {"conv_fno": 43, "conv_fno64": 64}
LABELS = {
    "reference": "WENO-Z",
    "hybrid": "LGNO",
    "fno": "FNO",
    "fno16": "FNO (modes 16)",
    "conv_fno": "UNet-FNO_43",
    "conv_fno64": "UNet-FNO_64",
}


def prepare_planar_import():
    """Allow planar Conv-FNO imports when torch_harmonics is unavailable."""
    if importlib.util.find_spec("torch_harmonics") is not None:
        return False
    name = "neuralop.layers.spherical_convolution"
    if name in sys.modules:
        return False
    module = types.ModuleType(name)
    module.__spec__ = importlib.machinery.ModuleSpec(name, loader=None)

    class UnavailableSphericalConv(torch.nn.Module):
        def __init__(self, *args, **kwargs):
            raise RuntimeError("SphericalConv requires torch_harmonics; only planar SpectralConv is used here.")

    module.SphericalConv = UnavailableSphericalConv
    sys.modules[name] = module
    return True


def load_models(device):
    models, provenance = {}, {}
    for name, filename in MODEL_FILES.items():
        path = HERE / "checkpoints" / filename
        if name in CONV_WIDTHS:
            prepare_planar_import()
            ckpt = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
            if ckpt["model_config"]["hidden_channels"] != CONV_WIDTHS[name]:
                raise ValueError(f"{name}: expected hidden width {CONV_WIDTHS[name]}")
            model = ConvFNODtStep2d(
                ckpt["model_config"],
                ckpt["nx"],
                ckpt["ny"],
                zero_mean_rhs=ckpt["zero_mean_rhs"],
            ).to(device)
            model.load_state_dict(ckpt["model"], strict=True)
            conv = model.backbone.fno_blocks.convs
            if type(conv).__module__ != "neuralop.layers.spectral_convolution":
                raise TypeError("Expected planar neuralop.layers.spectral_convolution.SpectralConv")
        else:
            model, ckpt = load_hybrid_dt_step_2d(str(path), device=device)
        if (int(ckpt["nx"]), int(ckpt["ny"])) != (128, 128) or not np.isclose(ckpt["dt"], 0.05):
            raise ValueError(f"{name}: checkpoint grid/time step differs from eval.py defaults")
        model.eval()
        models[name] = model
        provenance[name] = dict(
            path=str(path),
            params=count_params(model),
            checkpoint_epoch=ckpt.get("epoch"),
            config=ckpt.get("args", ckpt.get("model_config")),
            train_config=ckpt.get("train_config"),
        )
        print(f"[model] {LABELS[name]}: {provenance[name]['params']:,} parameters", flush=True)
    ratio = provenance["conv_fno"]["params"] / provenance["hybrid"]["params"]
    if not 0.95 < ratio < 1.05:
        raise ValueError(f"Conv-FNO/LGNO capacity ratio {ratio:g} is not within 5%")
    return models, provenance


def write_csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_config(path, args, provenance, **extra):
    config = dict(
        status="complete",
        arguments={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        checkpoints=provenance,
        torch=torch.__version__,
        dtype="float64 (Conv-FNO internal FFT buffer: complex64)",
        device=args.device,
        compile=False,
        **extra,
    )
    path.write_text(json.dumps(config, indent=2) + "\n")


def previous_config(args, provenance, mode):
    """Validate recorded config before reusing previous results."""
    if args.reuse_from is None:
        return None
    path = args.reuse_from / f"run_config_{mode}.json"
    previous = json.loads(path.read_text())
    if previous["status"] != "complete" or previous["torch"] != torch.__version__:
        raise ValueError("Previous evaluation is incomplete or uses a different PyTorch version")
    for name in previous["checkpoints"]:
        if name not in provenance:
            raise ValueError(f"{name}: previous model is missing from the current evaluation")
    return previous


@torch.inference_mode()
def test_models(args, models, provenance, device):
    path = HERE / "dataset/test_pv_noavg.pt"
    data = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    inputs, targets = data["input"], data["output"]
    dt = float(data["meta"]["dt"])
    if tuple(inputs.shape[1:]) != (128, 128) or not np.isclose(dt, 0.05):
        raise ValueError("Test data do not match the saved checkpoints")
    previous = previous_config(args, provenance, "test")
    reusable = {}
    if previous is not None:
        if previous["test_samples"] != len(inputs):
            raise ValueError("Previous statistics use a different test dataset")
        with (args.reuse_from / "test_metrics.csv").open() as handle:
            reusable = {row["model"]: row for row in csv.DictReader(handle)}
        if set(reusable) != set(previous["checkpoints"]):
            raise ValueError("Previous test rows disagree with their checkpoint list")
    rows = []
    for name, model in models.items():
        if name in reusable:
            rows.append(reusable[name])
            print(f"[test] {LABELS[name]}: reused saved test statistics", flush=True)
            continue
        stats = init_dataset_error_stats()
        started = time.perf_counter()
        batches = (len(inputs) + args.test_batch - 1) // args.test_batch
        for j, start in enumerate(range(0, len(inputs), args.test_batch), 1):
            state = inputs[start : start + args.test_batch].unsqueeze(-1).to(device=device, dtype=torch.float64)
            dt_b = torch.full((len(state),), dt, device=device, dtype=torch.float64)
            pred = model(state, dt_b).cpu().numpy()
            if not np.isfinite(pred).all():
                raise FloatingPointError(f"{name}: nonfinite one-step prediction in batch {j}")
            target = targets[start : start + args.test_batch].unsqueeze(-1).double().numpy()
            update_dataset_error_stats(stats, pred, target)
            if j == 1 or j == batches or j % max(1, batches // 10) == 0:
                print(f"[test] {name}: {j}/{batches} batches ({time.perf_counter() - started:.1f}s)", flush=True)
        row = finalize_dataset_error_row(name, stats)
        rows.append(row)
        print(
            f"[test result] {name}: RelL1={row['rel_l1_mean']:.8g} +/- {row['rel_l1_std']:.8g}; "
            f"RelLinf={row['rel_linf_mean']:.8g}",
            flush=True,
        )
    save_test_metrics_csv(args.outdir, rows)
    write_csv(
        args.outdir / "parameter_counts.csv",
        [dict(model=name, label=LABELS[name], params=p["params"]) for name, p in provenance.items()],
    )
    write_config(
        args.outdir / "run_config_test.json",
        args,
        provenance,
        test_path=str(path),
        test_samples=len(inputs),
        metadata=data["meta"],
        reused_models=list(reusable),
        metric="per-sample L1/Linf mean and population std",
    )


def shared_reference(args):
    settings = dict(
        seed=args.seed,
        T=args.T,
        nx=128,
        ny=128,
        upsample=4,
        dt=0.05,
        cfl=0.4,
        kmax=4,
        decay=1.5,
        amp_min=0.4,
        amp_max=1.0,
        use_numba=args.use_numba,
    )
    xx, yy, dx, dy = make_periodic_grid(512, 512)
    initial = random_fourier_ic2d(
        xx,
        yy,
        kmax=4,
        amp_range=(0.4, 1.0),
        decay=1.5,
        rng=np.random.default_rng(args.seed),
    )
    key = dict(settings=settings)
    cache_name = "reference_numba_cache.npz" if args.use_numba else "reference_cache.npz"
    destination = args.outdir / cache_name
    cache = destination
    if not cache.exists() and args.reuse_from is not None and (args.reuse_from / cache_name).exists():
        cache = args.reuse_from / cache_name
    times = np.arange(0.0, args.T + 1e-12, 0.05)
    if cache.exists():
        with np.load(cache, allow_pickle=False) as saved:
            if json.loads(str(saved["key"]))["settings"] != settings:
                raise ValueError("Reference cache settings differ; use a new output directory")
            np.testing.assert_array_equal(saved["times"], times)
            np.testing.assert_array_equal(saved["initial_fine"], initial)
            reference = saved["reference"].copy()
        print("[reference] reused cached WENO reference", flush=True)
    else:
        print(
            f"[reference] WENO-Z, backend={'numba' if args.use_numba else 'numpy'}, 512x512 -> 128x128",
            flush=True,
        )
        started = time.perf_counter()
        fine = solve_burgers2d_weno_ref(initial, times, dx, dy, cfl=0.4, use_numba=args.use_numba, verbose=False)
        reference = block_average_2d(fine, 4)
        np.savez_compressed(
            cache,
            times=times,
            reference=reference,
            initial_fine=initial,
            key=json.dumps(key, sort_keys=True),
            seconds=time.perf_counter() - started,
        )
    if not np.isfinite(reference).all():
        raise FloatingPointError("Nonfinite WENO reference")
    if cache != destination:
        shutil.copy2(cache, destination)
        cache = destination
    return times, reference, key, cache


def plot_trajectory(args, times, reference, predictions):
    from export_conv_fno_pdfs import export_pdfs

    manifest = export_pdfs(
        args.outdir,
        times,
        reference,
        predictions,
        args.outdir / f"individual_pdfs_T{args.T:g}",
    )
    trajectory_path = args.outdir / "trajectory.npz"
    (args.outdir / "run_config_plot.json").write_text(
        json.dumps(
            dict(
                source_trajectory=str(trajectory_path),
                seed=args.seed,
                T=args.T,
            ),
            indent=2,
        )
        + "\n"
    )
    return manifest


@torch.inference_mode()
def rollout_models(args, models, provenance, device):
    times, reference, key, cache = shared_reference(args)
    previous = previous_config(args, provenance, "rollout")
    reusable = {}
    if previous is not None:
        if previous["reference_key"]["settings"] != key["settings"]:
            raise ValueError("Previous rollout uses different reference settings")
        source = args.reuse_from / "trajectory.npz"
        with np.load(source, allow_pickle=False) as saved:
            np.testing.assert_array_equal(saved["times"], times)
            np.testing.assert_array_equal(saved["reference"], reference)
            if int(saved["seed"]) != args.seed:
                raise ValueError("Previous trajectory seed differs")
            reusable = {name: saved[name].copy() for name in previous["checkpoints"]}
    metrics = {}
    trajectories = {}
    for name, model in models.items():
        if name in reusable:
            pred = reusable[name]
            print(f"[rollout] {LABELS[name]}: reused saved trajectory", flush=True)
        else:
            print(f"[rollout] {LABELS[name]}: {len(times) - 1} steps", flush=True)
            pred = rollout_step_model_2d(model, reference[0], len(times) - 1, 0.05, device, pin_memory=False)
        if not np.isfinite(pred).all():
            raise FloatingPointError(f"{name}: nonfinite rollout")
        np.testing.assert_array_equal(pred[0], reference[0])
        trajectories[name] = pred
        l1 = np.asarray([rel_l1(a, b) for a, b in zip(pred, reference)])[None]
        linf = np.asarray([rel_linf(a, b) for a, b in zip(pred, reference)])[None]
        metrics[name] = dict(l1=l1, linf=linf)
        print(f"[rollout result] {name}: T={args.T:g}, RelL1={l1[0, -1]:.8g}, RelLinf={linf[0, -1]:.8g}", flush=True)
    np.savez_compressed(
        args.outdir / "trajectory.npz",
        times=times,
        reference=reference,
        seed=args.seed,
        **trajectories,
    )
    save_rollout_reports(args.outdir, times, metrics)
    write_config(
        args.outdir / "run_config_rollout.json",
        args,
        provenance,
        reused_models=list(reusable),
        matching_command=f"python eval.py --eval_mode rollout --plot_one --seed {args.seed} --T {args.T:g}",
        reference_cache=str(cache),
        reference_key=key,
    )
    plot_trajectory(args, times, reference, trajectories)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--eval_mode", choices=("both", "test", "rollout", "plot"), default="both")
    ap.add_argument("--seed", type=int, default=2)
    ap.add_argument("--T", type=float, default=3.0)
    ap.add_argument("--test_batch", type=int, default=8)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--use_numba", action="store_true", help="Use numba-accelerated WENO backend from eval.py.")
    ap.add_argument(
        "--reuse_from",
        type=Path,
        default=None,
        help="Reuse test statistics, trajectories, and reference cache from an earlier run.",
    )
    ap.add_argument("--outdir", type=Path, default=HERE / "eval_unet_fno_w43_w64_seed2_T3_out")
    args = ap.parse_args()
    if args.test_batch < 1 or args.threads < 1 or args.T <= 0 or not np.isclose(round(args.T / 0.05) * 0.05, args.T):
        ap.error("Require positive batch/threads and a positive horizon divisible by dt=0.05")
    args.outdir.mkdir(parents=True, exist_ok=True)
    if args.reuse_from is not None and args.outdir.resolve() == args.reuse_from.resolve():
        ap.error("Reuse source and output directory must differ")
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(args.threads)
    if args.eval_mode == "plot":
        trajectory_path = args.outdir / "trajectory.npz"
        with np.load(trajectory_path, allow_pickle=False) as z:
            if int(z["seed"]) != args.seed or not np.isclose(z["times"][-1], args.T):
                ap.error("Plot settings differ from the saved trajectory")
            plot_trajectory(
                args,
                z["times"],
                z["reference"],
                {name: z[name] for name in MODEL_FILES if name in z},
            )
        return
    models, provenance = load_models(torch.device(args.device))
    if args.eval_mode in ("test", "both"):
        test_models(args, models, provenance, torch.device(args.device))
    if args.eval_mode in ("rollout", "both"):
        rollout_models(args, models, provenance, torch.device(args.device))


if __name__ == "__main__":
    main()
