"""Train periodic 1D Euler component ablations.

A: FNO-80, spec_mu=0.1, zero-mean projection enabled.
B: LGNO-64, spec_mu=0.0, zero-mean projection enabled.
D: LGNO-64, spec_mu=0.1, zero-mean projection disabled.
All cases use 4 layers, 16 Fourier modes, float64, and the conserved-variable
dataset, reusing the loss and validation functions from train.py.

Usage:
    python Euler/ablation.py
    python Euler/ablation.py --cases no_hf
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch.utils.data import DataLoader, TensorDataset

_EULER_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_EULER_DIR))

from train import evaluate, total_loss_batch
from conslaw.models import (
    FNODtStep1d,
    HybridDtStep1d,
    count_params,
    maybe_torch_compile,
    state_dict_for_ckpt,
)


@dataclass(frozen=True)
class Case:
    group: str
    architecture: str
    width: int
    spec_mu: float
    zero_mean_rhs: bool


CASES = {
    "no_local": Case("A", "fno", 80, 0.1, True),
    "no_hf": Case("B", "lgno", 64, 0.0, True),
    "no_projection": Case("D", "lgno", 64, 0.1, False),
}


def seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_pairs(path: Path, n_pairs: int, seed: int):
    data = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    meta = data["meta"]
    if meta.get("boundary", meta.get("bc")) != "periodic":
        raise ValueError(f"{path}: this ablation requires periodic data")
    if int(meta["nx"]) != 256 or not math.isclose(float(meta["dt"]), 0.05):
        raise ValueError(f"{path}: expected nx=256 and dt=0.05")
    u0, u1 = data["input"], data["output"]
    if u0.shape != u1.shape or u0.ndim != 3 or tuple(u0.shape[1:]) != (3, 256):
        raise ValueError(f"{path}: expected matching (pairs, 3, 256) tensors")
    if "dt" in data and not torch.allclose(
        data["dt"], torch.full_like(data["dt"], 0.05)
    ):
        raise ValueError(f"{path}: variable-dt pairs are not supported")

    steps = int(meta["n_snaps"]) - 1
    n_ic = int(meta["n_ic"])
    if steps <= 0 or len(u0) != n_ic * steps:
        raise ValueError(f"{path}: inconsistent trajectory metadata")
    if n_pairs <= 0 or n_pairs > len(u0) or n_pairs % steps:
        raise ValueError(
            f"{path}: pair count must be a positive multiple of {steps}, "
            f"at most {len(u0)}"
        )
    generator = torch.Generator().manual_seed(seed)
    trajectories = torch.randperm(n_ic, generator=generator)[: n_pairs // steps].sort().values
    indices = (trajectories[:, None] * steps + torch.arange(steps)[None, :]).flatten()
    x, y = u0[indices], u1[indices]
    # Confirm that adjacent pairs in each selected block are one trajectory.
    x_blocks, y_blocks = x.reshape(-1, steps, 3, 256), y.reshape(-1, steps, 3, 256)
    if not torch.equal(x_blocks[:, 1:], y_blocks[:, :-1]):
        raise ValueError(f"{path}: consecutive pairs do not form complete trajectories")
    dataset = TensorDataset(
        x.permute(0, 2, 1).contiguous().to(torch.float64),
        y.permute(0, 2, 1).contiguous().to(torch.float64),
    )
    return dataset, meta, indices


def build_model(case: Case, dx: float):
    common = dict(width=case.width, n_layers=4, modes=16, bc="periodic",
                  zero_mean_rhs=case.zero_mean_rhs)
    if case.architecture == "fno":
        return FNODtStep1d(**common, in_channels=3, out_channels=3)
    return HybridDtStep1d(**common, mr_kernel=5, n_cons=3, dx=dx)


@torch.no_grad()
def validate(model, loader, device, dt: float, spec_mu: float, spec_kfrac: float):
    return evaluate(
        model, loader, device, spec_mu=spec_mu, spec_kfrac=spec_kfrac,
        pred_spec_mu=0.0, lap_mu=0.0, pin_memory=device.type == "cuda",
        model_bc="periodic", dt=dt, integrator="dt",
    )


def train_case(name, case, args, train_data, val_data, meta, train_indices, val_indices):
    seed_everything(args.seed)
    device = torch.device(args.device)
    model = build_model(case, float(meta["dx"])).to(device=device, dtype=torch.float64)
    n_params = count_params(model)
    model = maybe_torch_compile(model, device, no_compile=not args.compile)
    loader_args = dict(batch_size=args.batch, num_workers=args.num_workers,
                       pin_memory=device.type == "cuda", persistent_workers=args.num_workers > 0)
    train_loader = DataLoader(
        train_data, shuffle=True, drop_last=True,
        generator=torch.Generator().manual_seed(args.seed), **loader_args,
    )
    val_loader = DataLoader(val_data, shuffle=False, **loader_args)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    dt = float(meta["dt"])
    best = math.inf
    best_epoch = 0
    started = time.perf_counter()
    checkpoint_path = args.save_dir / f"{case.group}_{name}.pt"
    log_path = args.save_dir / f"{case.group}_{name}.csv"
    print(f"[{case.group}] {name}: params={n_params}, width={case.width}, "
          f"spec_mu={case.spec_mu}, zero_mean_rhs={case.zero_mean_rhs}", flush=True)

    fields = ["epoch", "lr", "train_loss", "train_rel_l1", "train_spec",
              "val_loss", "val_rel_l1", "val_spec", "val_spec_w", "elapsed_s"]
    with log_path.open("w", newline="") as log_file:
        writer = csv.DictWriter(log_file, fieldnames=fields)
        writer.writeheader()
        for epoch in range(1, args.epochs + 1):
            model.train()
            totals = torch.zeros(3, device=device, dtype=torch.float64)
            n_seen = 0
            lr = optimizer.param_groups[0]["lr"]
            for u0, u1 in train_loader:
                u0 = u0.to(device, non_blocking=device.type == "cuda")
                u1 = u1.to(device, non_blocking=device.type == "cuda")
                pred = model(u0, dt)
                loss, rel, spec, _, _ = total_loss_batch(
                    pred, u1, case.spec_mu, args.spec_kfrac, 0.0, 0.0, "periodic",
                )
                if not torch.isfinite(loss):
                    raise RuntimeError(f"{name}: non-finite loss at epoch {epoch}")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                totals += torch.stack((loss.detach(), rel.detach(), spec.detach())) * len(u0)
                n_seen += len(u0)
            train_loss, train_rel, train_spec = (totals / n_seen).tolist()
            vm = validate(model, val_loader, device, dt, case.spec_mu, args.spec_kfrac)
            if not all(math.isfinite(value) for value in vm.values()):
                raise RuntimeError(f"{name}: non-finite validation metric at epoch {epoch}")
            scheduler.step()
            row = dict(epoch=epoch, lr=lr, train_loss=train_loss, train_rel_l1=train_rel,
                       train_spec=train_spec, elapsed_s=time.perf_counter() - started)
            row.update(val_loss=vm["loss"], val_rel_l1=vm["rel_l1"],
                       val_spec=vm["spec"], val_spec_w=vm["spec_w"])
            writer.writerow(row)
            log_file.flush()

            improved = vm["loss"] < best
            if improved:
                best, best_epoch = vm["loss"], epoch
                checkpoint_args = {
                    **vars(args), "data_dir": str(args.data_dir), "save_dir": str(args.save_dir),
                    "save": str(checkpoint_path), "width": case.width, "n_layers": 4,
                    "modes": 16, "mr_kernel": 5, "n_cons": 3, "integrator": "dt",
                    "spec_mu": case.spec_mu, "pred_spec_mu": 0.0, "lap_mu": 0.0,
                    "zero_mean_rhs": case.zero_mean_rhs,
                    "no_zero_mean_rhs": not case.zero_mean_rhs,
                    "project_outflow_rhs": True, "fno_padding": 2, "spectral_pad": 4,
                }
                torch.save({
                    "model": state_dict_for_ckpt(model), "args": checkpoint_args,
                    "kind": "euler_fno_baseline_dt" if case.architecture == "fno" else "euler_hybrid_dt",
                    "dt": dt, "dx": float(meta["dx"]), "nx": int(meta["nx"]),
                    "bc": "periodic", "solver_bc": "periodic", "state_rep": "conserved",
                    "integrator": "u_plus_dt_rhs", "ablation": {"name": name, **asdict(case)},
                    "epoch": epoch, "selection_metric": "validation_total_loss",
                    "validation": vm, "params": n_params,
                    "train_indices": train_indices, "val_indices": val_indices,
                    "data_meta": {k: v for k, v in meta.items() if k != "ic_types"},
                }, checkpoint_path)
            print(f"[{case.group}] {epoch}/{args.epochs}: train={train_loss:.6e} "
                  f"val_loss={vm['loss']:.6e} val_rel_l1={vm['rel_l1']:.6e} val_spec={vm['spec']:.6e}"
                  f"{' [best]' if improved else ''}", flush=True)

    summary = dict(name=name, **asdict(case), params=n_params, epochs=args.epochs,
                   best_epoch=best_epoch, best_val_loss=best,
                   selection_metric="validation_total_loss",
                   checkpoint=str(checkpoint_path), elapsed_s=time.perf_counter() - started)
    (args.save_dir / f"{case.group}_{name}.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[{case.group}] completed; best epoch={best_epoch}, checkpoint={checkpoint_path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cases", nargs="+", choices=tuple(CASES), default=list(CASES))
    parser.add_argument("--data_dir", type=Path, default=_EULER_DIR / "dataset")
    parser.add_argument("--save_dir", type=Path, default=_EULER_DIR / "checkpoints" / "ablation")
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--n_train", type=int, default=10000)
    parser.add_argument("--n_val", type=int, default=2000)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--spec_kfrac", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--compile", action="store_true", help="Enable the existing torch.compile helper")
    parser.add_argument("--overwrite", action="store_true", help="Replace outputs of selected ablations")
    args = parser.parse_args()
    if args.epochs <= 0 or args.batch <= 0 or args.n_train < args.batch or args.lr <= 0:
        parser.error("epochs/batch/lr must be positive and n_train must be at least batch")
    if args.num_workers < 0 or not 0.0 < args.spec_kfrac < 1.0:
        parser.error("num_workers must be nonnegative and spec_kfrac must lie in (0, 1)")
    if len(set(args.cases)) != len(args.cases):
        parser.error("each ablation case may only be requested once")
    args.data_dir, args.save_dir = args.data_dir.resolve(), args.save_dir.resolve()
    for name in args.cases:
        for suffix in ("pt", "csv", "json"):
            output = args.save_dir / f"{CASES[name].group}_{name}.{suffix}"
            if output.exists() and not args.overwrite:
                parser.error(f"output already exists: {output}; choose another save_dir or --overwrite")
    if torch.device(args.device).type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
    train_data, meta, train_indices = load_pairs(args.data_dir / "train_pv.pt", args.n_train, args.seed)
    val_data, val_meta, val_indices = load_pairs(args.data_dir / "val_pv.pt", args.n_val, args.seed)
    for key in ("nx", "dx", "dt", "gamma", "domain"):
        if meta.get(key) != val_meta.get(key):
            raise ValueError(f"train/validation metadata differ: {key}")
    args.save_dir.mkdir(parents=True, exist_ok=True)
    print(f"[data] train={len(train_data)}, val={len(val_data)}, N=256, dt=0.05, "
          f"float64, seed={args.seed}, device={args.device}", flush=True)
    for name in args.cases:
        train_case(name, CASES[name], args, train_data, val_data, meta, train_indices, val_indices)


if __name__ == "__main__":
    main()
