"""Compute relative L1 errors and plot the 1D Euler ablation results.

    python Euler/supplement_ablation_reports.py --device cpu --threads 4
    python Euler/supplement_ablation_reports.py --plot_only
    python Euler/supplement_ablation_reports.py --device cpu --fno64_ckpt Euler/checkpoints/euler_fno_flowmap_dt_16.pt

With --fno64_ckpt, the script combines the FNO-64 errors with the saved
results and writes the reports to standard_metrics_fno64/.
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

from eval import rel_l1, rel_linf
from eval_ablation import CASES
from ablation_labels import FNO64_COLOR, MODEL_NAMES, PLOT_ORDER_WITH_FNO64
from conslaw.checkpoints import load_hybrid_step_map_1d
from conslaw.eval_reports import dataset_error_row, save_rollout_reports, save_test_metrics_csv
from conslaw.models import FNODtStep1d, count_params


HERE = Path(__file__).resolve().parent
PLOT_INFO = dict(plot="relative L1, linear axes, mean +/- std across trajectories")
REPORT_NAMES = {**MODEL_NAMES, "FNO-64": "FNO-64"}
CHECKPOINT_KEYS = ("path", "args", "selection_metric", "checkpoint_epoch", "ablation", "params", "device", "dtype", "batch")


REPORT_CONFIG_KEYS = (
    "source_run_config",
    "source_trajectory",
    "source_metrics",
    "checkpoints",
    "fno64_checkpoint",
    "device",
    "dtype",
    "batch",
    "n_samples",
    "metric",
    "reduction",
    "display_group_mapping",
    "plot",
    "plot_script",
)


def _clean_checkpoint_record(record):
    return {k: v for k, v in record.items() if k in CHECKPOINT_KEYS}


def _clean_checkpoints(records):
    return {group: _clean_checkpoint_record(info) for group, info in records.items()}


def _clean_report_config(record):
    cleaned = {}
    for key in REPORT_CONFIG_KEYS:
        if key not in record:
            continue
        value = record[key]
        if key == "checkpoints" and isinstance(value, dict):
            cleaned[key] = _clean_checkpoints(value)
        elif key == "fno64_checkpoint" and isinstance(value, dict):
            cleaned[key] = _clean_checkpoint_record(value)
        else:
            cleaned[key] = value
    return cleaned


def trajectory_errors(pred, target):
    """Compute errors at each time step for each trajectory."""
    error = np.abs(pred - target)
    scale = np.abs(target)
    return {
        "l1": error.mean(axis=(-2, -1)) / (scale.mean(axis=(-2, -1)) + 1e-12),
        "linf": error.max(axis=(-2, -1)) / (scale.max(axis=(-2, -1)) + 1e-12),
    }


def plot_l1(outdir, times, metrics):
    plt.rcParams.update(
        {
            "font.size": 12,
            "axes.labelsize": 14,
            "legend.fontsize": 11,
            "pdf.fonttype": 42,
            "savefig.bbox": None,
        }
    )
    fig, ax = plt.subplots(figsize=(6, 4))
    fig.subplots_adjust(left=0.16, bottom=0.16, right=0.97, top=0.96)
    for group in PLOT_ORDER_WITH_FNO64:
        if group not in metrics:
            continue
        values = metrics[group]["l1"]
        mean, std = values.mean(axis=0), values.std(axis=0)
        color, linestyle = (FNO64_COLOR, "--") if group == "FNO-64" else (CASES[group][2], "-")
        ax.plot(times, mean, label=REPORT_NAMES[group], color=color, linestyle=linestyle, lw=1.8)
        if len(values) > 1:
            ax.fill_between(times, np.maximum(mean - std, 0), mean + std, color=color, alpha=0.12)
    ax.set(xlabel="t", ylabel=r"Relative $L^1$ error", xlim=(0, float(times[-1])), ylim=(0, None))
    ax.yaxis.set_label_coords(-0.13, 0.5)
    ax.grid(alpha=0.25)
    ax.legend()
    for extension in ("pdf", "png"):
        fig.savefig(outdir / f"error_curves.{extension}", dpi=180, bbox_inches=None)
    plt.close(fig)


def save_reports(outdir, times, metrics, provenance):
    outdir.mkdir(parents=True, exist_ok=True)
    save_rollout_reports(outdir, times, metrics)
    np.savez_compressed(
        outdir / "metrics.npz",
        times=times,
        **{f"{group}_{key}": values for group, errors in metrics.items() for key, values in errors.items()},
    )
    plot_l1(outdir, times, metrics)
    cleaned = _clean_report_config(provenance)
    cleaned.update(
        metric="mean(|err|) / (mean(|ref|) + 1e-12); max(|err|) / (max(|ref|) + 1e-12)",
        reduction="mean and population std across trajectories",
        display_group_mapping={group: REPORT_NAMES[group] for group in metrics},
        **PLOT_INFO,
    )
    (outdir / "run_config.json").write_text(json.dumps(cleaned, indent=2) + "\n")


def load_metrics(directory):
    with np.load(directory / "metrics.npz", allow_pickle=False) as saved:
        groups = (*CASES, "FNO-64") if "FNO-64_l1" in saved else CASES
        return saved["times"], {
            group: {"l1": saved[f"{group}_l1"], "linf": saved[f"{group}_linf"]}
            for group in groups
        }


def predict_batches(model, inputs, dt, batch, device):
    return torch.cat([model(inputs[start:start + batch].to(device), dt).cpu()
                      for start in range(0, len(inputs), batch)]).numpy()


def rollout_batches(model, initial, steps, dt, batch, device):
    batches = []
    for start in range(0, len(initial), batch):
        state = initial[start:start + batch].to(device)
        snapshots = [state.cpu()]
        for _ in range(steps):
            state = model(state, dt)
            snapshots.append(state.cpu())
        batches.append(torch.stack(snapshots, dim=1))
    return torch.cat(batches).numpy()


def add_fno64_reports(args, device, config, inputs, targets, truth, times):
    path = args.fno64_ckpt.resolve()
    model, checkpoint = load_hybrid_step_map_1d(str(path), device=device)
    model.eval()
    settings = checkpoint["args"]
    baseline = config["checkpoints"]["A"]["args"]
    if (not isinstance(model, FNODtStep1d)
            or settings["width"] != 64
            or (settings["modes"], settings["n_layers"]) != (16, 4)
            or any(settings[key] != baseline[key] for key in ("spec_mu", "spec_kfrac", "zero_mean_rhs"))):
        raise ValueError("Expected a width-64 FNO with 16 modes, four layers, and the FNO-80 penalty and projection settings")
    metadata = config["metadata"]
    dt = float(metadata["dt"])
    if (checkpoint["bc"] != "periodic" or int(checkpoint["nx"]) != int(metadata["nx"])
            or not np.isclose(checkpoint["dt"], dt) or not np.isclose(checkpoint["dx"], metadata["dx"])):
        raise ValueError("FNO-64 checkpoint mesh, boundary, or time step differs from the test data")

    provenance = dict(
        path=str(path),
        args=settings,
        params=count_params(model),
        device=str(device),
        dtype="float64",
        batch=args.batch,
    )
    cached = args.test_outdir / "standard_metrics"
    saved_times, metrics = load_metrics(cached)
    np.testing.assert_allclose(saved_times, times, rtol=0, atol=1e-12)
    if not set(CASES).issubset(metrics):
        raise ValueError("Saved test metrics are missing required ablation groups")
    for group in CASES:
        for key in ("l1", "linf"):
            if metrics[group][key].shape != (len(truth), len(times)):
                raise ValueError(f"Saved test {key} metric shape mismatch for group {group}")
    report_config = json.loads((cached / "run_config.json").read_text())
    if _clean_checkpoints(report_config.get("checkpoints", {})) != _clean_checkpoints(config["checkpoints"]):
        raise ValueError("Saved test statistics use different checkpoint configurations")
    example_path = args.test_outdir / "example_trajectory.npz"
    if example_path.is_file():
        with np.load(example_path, allow_pickle=False) as saved:
            example_idx = int(saved["trajectory_index"])
            if not np.allclose(saved["times"], times, rtol=0, atol=1e-12):
                raise ValueError("Saved example trajectory time grid does not match test data")
            if not np.array_equal(saved["reference"], truth[example_idx].numpy()):
                raise ValueError("Test dataset differs from the saved ablation reference trajectory")
            for group in CASES:
                expected_ex = trajectory_errors(saved[group][None], saved["reference"][None])
                np.testing.assert_allclose(metrics[group]["l1"][example_idx], expected_ex["l1"][0], rtol=1e-12, atol=1e-13)
                np.testing.assert_allclose(metrics[group]["linf"][example_idx], expected_ex["linf"][0], rtol=1e-12, atol=1e-13)
    summary_path = args.test_outdir / "summary.csv"
    if summary_path.is_file():
        with summary_path.open() as handle:
            previous_summary = {row["group"]: row for row in csv.DictReader(handle)}
        for group in CASES:
            np.testing.assert_allclose(
                metrics[group]["l1"][:, -1].mean(),
                float(previous_summary[group]["rollout_rel_l1_mean"]),
                rtol=1e-10,
                atol=1e-13,
            )
    with (cached / "test_metrics.csv").open() as handle:
        test_rows = list(csv.DictReader(handle))
    if {row["model"] for row in test_rows} < set(CASES) or any(int(row["n_samples"]) != len(inputs) for row in test_rows):
        raise ValueError("Saved one-step test_metrics.csv does not match the test dataset")
    predictions = predict_batches(model, inputs, dt, args.batch, device)
    row = dataset_error_row("FNO-64", predictions, targets)
    test_rows.insert(0, row)
    rollout = rollout_batches(model, truth[:, 0], len(times) - 1, dt, args.batch, device)
    metrics["FNO-64"] = trajectory_errors(rollout, truth.numpy())
    outdir = args.test_outdir / "standard_metrics_fno64"
    save_reports(
        outdir,
        times,
        metrics,
        {
            **_clean_report_config(report_config),
            "checkpoints": {**_clean_checkpoints(report_config["checkpoints"]), "FNO-64": provenance},
            "source_metrics": str((cached / "metrics.npz").resolve()),
        },
    )
    save_test_metrics_csv(outdir, test_rows)
    print(
        f"[FNO-64] {provenance['params']:,} parameters, one-step RelL1="
        f"{row['rel_l1_mean']:.6g} +/- {row['rel_l1_std']:.6g}",
        flush=True,
    )

    for horizon in args.times:
        source = args.seed_outdir / f"T{horizon:g}" / "trajectory.npz"
        cached = source.parent / "standard_metrics"
        saved_times, metrics = load_metrics(cached)
        report_config = json.loads((cached / "run_config.json").read_text())
        with np.load(source, allow_pickle=False) as saved:
            times = saved["times"]
            reference = saved["reference"][None]
            initial = torch.from_numpy(saved["A"][None, 0])
            expected_seed_metrics = {
                group: trajectory_errors(saved[group][None], reference)
                for group in CASES
            }
        np.testing.assert_allclose(saved_times, times, rtol=0, atol=1e-12)
        np.testing.assert_allclose(times, np.arange(len(times)) * dt, rtol=0, atol=1e-12)
        for group in CASES:
            np.testing.assert_allclose(metrics[group]["l1"], expected_seed_metrics[group]["l1"], rtol=1e-12, atol=1e-13)
            np.testing.assert_allclose(metrics[group]["linf"], expected_seed_metrics[group]["linf"], rtol=1e-12, atol=1e-13)
        rollout = rollout_batches(model, initial, len(times) - 1, dt, args.batch, device)
        metrics["FNO-64"] = trajectory_errors(rollout, reference)
        outdir = source.parent / "standard_metrics_fno64"
        save_reports(
            outdir,
            times,
            metrics,
            {
                **_clean_report_config(report_config),
                "fno64_checkpoint": provenance,
                "source_metrics": str((cached / "metrics.npz").resolve()),
            },
        )
        np.savez_compressed(outdir / "fno64_rollout.npz", times=times, states=rollout[0])
        print(f"[FNO-64] seed trajectory T={horizon:g}: RelL1={metrics['FNO-64']['l1'][0, -1]:.6g}", flush=True)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--test_outdir", type=Path, default=HERE / "eval_ablation_val_loss_out")
    ap.add_argument("--seed_outdir", type=Path, default=HERE / "eval_ablation_val_loss_seed2_out")
    ap.add_argument("--times", type=float, nargs="+", default=[1, 5])
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--plot_only", action="store_true", help="Redraw saved L1 arrays without inference.")
    ap.add_argument("--fno64_ckpt", type=Path,
                    help="Add FNO-64 to saved reports, or select those reports with --plot_only.")
    args = ap.parse_args()
    if args.batch < 1 or args.threads < 1:
        ap.error("batch and threads must be positive")
    if args.plot_only:
        report_dir = "standard_metrics_fno64" if args.fno64_ckpt else "standard_metrics"
        directories = [args.test_outdir / report_dir] + [
            args.seed_outdir / f"T{horizon:g}" / report_dir for horizon in args.times]
        for directory in directories:
            times, metrics = load_metrics(directory)
            plot_l1(directory, times, metrics)
            config_path = directory / "run_config.json"
            config = _clean_report_config(json.loads(config_path.read_text()))
            config.update(PLOT_INFO)
            config["display_group_mapping"] = {group: REPORT_NAMES[group] for group in metrics}
            config["plot_script"] = str(Path(__file__).resolve())
            config_path.write_text(json.dumps(config, indent=2) + "\n")
            print(f"Saved L1-only plot with model names: {directory}", flush=True)
        return
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    config_path = args.test_outdir / "run_config.json"
    config = json.loads(config_path.read_text())
    data_path = Path(config["test_path"])
    data = torch.load(data_path, map_location="cpu", weights_only=True, mmap=True)
    meta = data["meta"]
    expected_meta = config.get("metadata", {})
    for key in ("n_ic", "n_snaps", "nx", "dx", "dt", "gamma", "boundary"):
        if key in expected_meta and meta.get(key) != expected_meta.get(key):
            raise ValueError(f"Test dataset metadata differs from evaluation config: {key}")
    n_ic, steps, nx = int(meta["n_ic"]), int(meta["n_snaps"]) - 1, int(meta["nx"])
    dt = float(meta["dt"])
    x, y = data["input"], data["output"]
    if x.shape != y.shape or tuple(x.shape) != (n_ic * steps, 3, nx):
        raise ValueError("Unexpected test data dimensions")
    xb, yb = x.reshape(n_ic, steps, 3, nx), y.reshape(n_ic, steps, 3, nx)
    if not torch.equal(xb[:, 1:], yb[:, :-1]):
        raise ValueError("Test pairs do not form complete consecutive trajectories")
    inputs = x.permute(0, 2, 1).contiguous().double()
    targets = y.permute(0, 2, 1).contiguous().double().numpy()
    truth = torch.cat((xb[:, :1], yb), dim=1).permute(0, 1, 3, 2).contiguous().double()
    times = np.arange(steps + 1) * dt
    if args.fno64_ckpt:
        add_fno64_reports(args, device, config, inputs, targets, truth, times)
        return
    with (args.test_outdir / "summary.csv").open() as handle:
        previous = {row["group"]: row for row in csv.DictReader(handle)}

    test_rows, metrics = [], {}
    for group in CASES:
        path = Path(config["checkpoints"][group]["path"])
        model, _ = load_hybrid_step_map_1d(str(path), device=device)
        model.eval()
        pred = predict_batches(model, inputs, dt, args.batch, device)
        aggregate = np.abs(pred - targets).sum() / np.abs(targets).sum()
        np.testing.assert_allclose(aggregate, float(previous[group]["one_step_rel_l1"]), rtol=1e-10, atol=1e-13)
        test_rows.append(dataset_error_row(group, pred, targets))
        rollout = rollout_batches(model, truth[:, 0], steps, dt, args.batch, device)
        metrics[group] = trajectory_errors(rollout, truth.numpy())
        np.testing.assert_allclose(
            metrics[group]["l1"][:, -1].mean(),
            float(previous[group]["rollout_rel_l1_mean"]),
            rtol=1e-10,
            atol=1e-13,
        )
        print(
            f"[{group}] one-step mean RelL1={test_rows[-1]['rel_l1_mean']:.6g}, "
            f"RelLinf={test_rows[-1]['rel_linf_mean']:.6g}",
            flush=True,
        )

    outdir = args.test_outdir / "standard_metrics"
    save_reports(
        outdir,
        times,
        metrics,
        dict(
            source_run_config=str(config_path.resolve()),
            checkpoints=_clean_checkpoints(config["checkpoints"]),
            device=str(device),
            dtype="float64",
            batch=args.batch,
        ),
    )
    save_test_metrics_csv(outdir, test_rows)

    for horizon in args.times:
        source = args.seed_outdir / f"T{horizon:g}" / "trajectory.npz"
        with np.load(source, allow_pickle=False) as saved:
            times = saved["times"]
            reference = saved["reference"][None]
            seed_metrics = {group: trajectory_errors(saved[group][None], reference) for group in CASES}
            for group in CASES:
                np.testing.assert_allclose(
                    seed_metrics[group]["l1"][0, -1],
                    rel_l1(saved[group][-1], saved["reference"][-1]),
                    rtol=1e-14,
                )
                np.testing.assert_allclose(
                    seed_metrics[group]["linf"][0, -1],
                    rel_linf(saved[group][-1], saved["reference"][-1]),
                    rtol=1e-14,
                )
        save_reports(
            source.parent / "standard_metrics",
            times,
            seed_metrics,
            dict(
                source_trajectory=str(source.resolve()),
                source_run_config=str((source.parent / "run_config.json").resolve()),
                n_samples=1,
            ),
        )
        print(f"[seed] T={horizon:g}: saved L1/Linf curves from existing trajectories", flush=True)
    print(f"Saved test statistics: {outdir}", flush=True)


if __name__ == "__main__":
    main()
