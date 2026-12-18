"""Train Conv-FNO on periodic Burgers2D one-step pairs."""

from __future__ import annotations

import argparse
import csv
import importlib
import importlib.machinery
from pathlib import Path
import random
import sys
import types

import torch
from torch import nn

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent
_AUTHOR_REPO = _ROOT / "third_party" / "Conv-FNO"
sys.path.insert(0, str(_ROOT))

from Burgers2D.train import evaluate, make_u_pair_loader, total_loss_batch


def author_modules(repo: Path):
    repo = Path(repo).resolve()
    if not (repo / "neuralop" / "models" / "fno.py").is_file():
        raise FileNotFoundError(f"Conv-FNO source not found in {repo}; clone cyliu111/Conv-FNO there.")
    # Load only the FNO modules to avoid unrelated dataset/DISCO imports.
    for name in ("neuralop", "neuralop.models", "neuralop.layers", "neuralop.datasets"):
        package_dir = repo / name.replace(".", "/")
        if name in sys.modules:
            if str(package_dir) not in getattr(sys.modules[name], "__path__", []):
                raise RuntimeError(f"{name} is already imported from another neuralop installation.")
            continue
        package = types.ModuleType(name)
        package.__path__ = [str(package_dir)]
        package.__package__ = name
        package.__spec__ = importlib.machinery.ModuleSpec(name, loader=None, is_package=True)
        package.__spec__.submodule_search_locations = package.__path__
        sys.modules[name] = package
    try:
        fno = importlib.import_module("neuralop.models.fno")
        positional = importlib.import_module("neuralop.datasets.positional_encoding")
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            f"Missing Conv-FNO dependency: {exc.name}. Install with: "
            "python -m pip install tensorly tensorly-torch opt-einsum pyyaml wandb torch-harmonics==0.6.5"
        ) from exc
    return fno.FNO2d, positional.append_2d_grid_positional_encoding


class ConvFNODtStep2d(nn.Module):
    def __init__(self, model_config, nx, ny, repo=_AUTHOR_REPO, zero_mean_rhs=True):
        super().__init__()
        if nx % 8 or ny % 8:
            raise ValueError("Conv-FNO U-Net requires grid sizes divisible by 8.")
        fno2d, append_grid = author_modules(repo)
        default_dtype = torch.get_default_dtype()
        try:
            torch.set_default_dtype(torch.float32)
            self.backbone = fno2d(**model_config).double()
        finally:
            torch.set_default_dtype(default_dtype)
        grid = append_grid(torch.zeros(1, 1, ny, nx, dtype=torch.float64))[:, 1:]
        self.register_buffer("grid", grid.double(), persistent=False)
        self.zero_mean_rhs = bool(zero_mean_rhs)

    def forward(self, u, dt):
        features = torch.cat((u.permute(0, 3, 1, 2), self.grid.expand(u.shape[0], -1, -1, -1)), dim=1)
        rhs = self.backbone(features).permute(0, 2, 3, 1)
        if self.zero_mean_rhs:
            rhs = rhs - rhs.mean(dim=(1, 2), keepdim=True)
        return u + dt.reshape(-1, 1, 1, 1) * rhs


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo", type=Path, default=_AUTHOR_REPO)
    ap.add_argument("--data_dir", type=Path, default=_HERE / "dataset")
    ap.add_argument("--hidden_channels", type=int, default=43)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--train_samples", type=int, default=10000)
    ap.add_argument("--val_samples", type=int, default=2000)
    ap.add_argument("--num_workers", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--spec_mu", type=float, default=0.001)
    ap.add_argument("--spec_kfrac", type=float, default=0.25)
    ap.add_argument("--lap_mu", type=float, default=0.0)
    ap.add_argument("--grad_clip", type=float, default=1.0)
    ap.add_argument("--save", type=Path, default=_HERE / "checkpoints" / "burgers2d_conv_fno_dt.pt")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    if args.epochs <= 0 or args.batch <= 0 or args.train_samples < args.batch or args.val_samples <= 0:
        ap.error("Require epochs > 0, batch > 0, train_samples >= batch and val_samples > 0.")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        ap.error("CUDA is unavailable in this Python environment.")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cudnn.benchmark = True
    torch.set_default_dtype(torch.float64)

    try:
        import yaml
    except ModuleNotFoundError as exc:
        raise RuntimeError("Install PyYAML with: python -m pip install pyyaml") from exc
    model_config = yaml.safe_load((args.repo / "configurations" / "navier_stokes.yaml").read_text())["model"]
    model_config.pop("save_path", None)
    model_config.pop("rank", None)
    model_config.update(hidden_channels=args.hidden_channels, factorization=None)
    pin_memory = device.type == "cuda"
    train_loader, val_loader, dt, dx, dy, nx, ny, split_info, meta = make_u_pair_loader(
        str(args.data_dir), args.batch,
        train_samples=args.train_samples, val_samples=args.val_samples,
        num_workers=args.num_workers, pin_memory=pin_memory,
        persistent_workers=args.num_workers > 0,
    )
    if meta.get("boundary", "periodic") != "periodic":
        raise ValueError("This training entry requires periodic Burgers2D data.")
    for loader in (train_loader, val_loader):
        loader.dataset.tensors = tuple(t.to(dtype=torch.float64) for t in loader.dataset.tensors)
    train_loader.sampler.generator = torch.Generator().manual_seed(args.seed)
    model = ConvFNODtStep2d(model_config, nx, ny, args.repo).to(device)
    n_params = sum(p.numel() * (2 if p.is_complex() else 1) for p in model.parameters() if p.requires_grad)
    print(f"[data] grid={ny}x{nx}, dt={dt}, train={split_info['n_train']}, val={split_info['n_val']}")
    print(f"[model] Conv-FNO (FNO2d + UNet2d), hidden_channels={args.hidden_channels}, factorization=None, params={n_params}")
    print("[dtype] model/input/output=float64, original spectral output buffer=complex64")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    args.save.parent.mkdir(parents=True, exist_ok=True)
    train_config = {key: getattr(args, key) for key in (
        "epochs", "batch", "train_samples", "val_samples", "seed", "lr", "weight_decay",
        "spec_mu", "spec_kfrac", "lap_mu", "grad_clip",
    )}
    best = float("inf")
    fields = ("epoch", "lr", "train_loss", "val_loss", "val_l1", "val_spec", "val_lap")
    with args.save.with_suffix(".csv").open("w", newline="") as log:
        writer = csv.DictWriter(log, fieldnames=fields)
        writer.writeheader()
        for ep in range(1, args.epochs + 1):
            model.train()
            tr_tot = 0.0
            for nb, (u0, u1) in enumerate(train_loader, 1):
                u0 = u0.to(device, non_blocking=pin_memory)
                u1 = u1.to(device, non_blocking=pin_memory)
                dt_b = torch.full((u0.shape[0],), dt, device=device, dtype=torch.float64)
                opt.zero_grad(set_to_none=True)
                loss, _, _, _ = total_loss_batch(model(u0, dt_b), u1, args.spec_mu, args.spec_kfrac, args.lap_mu)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite training loss at epoch {ep}, batch {nb}.")
                loss.backward()
                if args.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip, error_if_nonfinite=True)
                opt.step()
                tr_tot += loss.item()
                print(f"\rep={ep} batch={nb}/{len(train_loader)} loss={loss.item():.3e}", end="", flush=True)
            print()
            vm = evaluate(model, val_loader, dt, device, args.spec_mu, args.spec_kfrac, args.lap_mu, pin_memory)
            if not all(torch.isfinite(torch.tensor(value)) for value in vm.values()):
                raise FloatingPointError(f"Non-finite validation loss at epoch {ep}.")
            tr_mean = tr_tot / len(train_loader)
            writer.writerow(dict(zip(fields, (ep, opt.param_groups[0]["lr"], tr_mean,
                                               vm["loss"], vm["loss_u"], vm["loss_spec"], vm["loss_lap"]))))
            log.flush()
            print(f"ep {ep}: tr={tr_mean:.3e} v={vm['loss']:.3e} vu={vm['loss_u']:.3e} vsp={vm['spec_w']:.3e}")
            sched.step()
            if vm["loss"] < best:
                best = vm["loss"]
                torch.save({
                    "kind": "burgers2d_conv_fno_dt", "model": model.state_dict(),
                    "model_config": model_config, "train_config": train_config,
                    "dt": dt, "dx": dx, "dy": dy, "nx": nx, "ny": ny,
                    "zero_mean_rhs": model.zero_mean_rhs, "dtype": "float64",
                    "epoch": ep, "val_loss": best,
                }, args.save)
                print(f"  [best] -> {args.save}")


if __name__ == "__main__":
    main()
