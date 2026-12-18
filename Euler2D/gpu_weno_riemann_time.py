"""GPU-oriented PyTorch WENO-Z timing for 2D Euler Riemann demos.

This is intentionally local to ``Euler2D`` and independent from the existing
CPU/NumPy WENO reference path.  It implements component-wise FD-WENO-Z with
global local-Lax-Friedrichs flux splitting, periodic boundaries, and SSPRK3
time stepping for conserved states shaped ``(4, ny, nx)``.
"""

from __future__ import annotations

import argparse
import csv
import os
import time
from pathlib import Path
from typing import Iterable

import torch


GAMMA = 1.4
RHO_FLOOR = 1e-10
P_FLOOR = 1e-12
DEFAULT_OUTDIR = "eval_euler2d_gpu_weno_time_out"
METHOD_NAME = "torch_weno_z"

RIEMANN_DEMO_CONFIGS: dict[str, dict[str, object]] = {
    "riemann_01": {
        "description": "Configuration 2; primitive states are rho,u,v,p.",
        "split_x": 0.5,
        "split_y": 0.5,
        "states": {
            "ul": (0.5197, -0.7259, 0.0, 0.4),
            "ur": (1.0, 0.0, 0.0, 1.0),
            "ll": (1.0, -0.7259, -0.7259, 1.0),
            "lr": (0.5197, 0.0, -0.7259, 0.4),
        },
    },
    "riemann_02": {
        "description": "Configuration 7; primitive states are rho,u,v,p.",
        "split_x": 0.5,
        "split_y": 0.5,
        "states": {
            "ul": (0.5197, -0.6259, 0.1, 0.4),
            "ur": (1.0, 0.1, 0.1, 1.0),
            "ll": (0.8, 0.1, 0.1, 0.4),
            "lr": (0.5197, 0.1, -0.6259, 0.4),
        },
    },
    "riemann_03": {
        "description": "Configuration 8; primitive states are rho,u,v,p.",
        "split_x": 0.5,
        "split_y": 0.5,
        "states": {
            "ul": (1.0, -0.6259, 0.1, 1.0),
            "ur": (0.5197, 0.1, 0.1, 0.4),
            "ll": (0.8, 0.1, 0.1, 1.0),
            "lr": (1.0, 0.1, -0.6259, 1.0),
        },
    },
    "riemann_04": {
        "description": "Configuration 12; primitive states are rho,u,v,p.",
        "split_x": 0.5,
        "split_y": 0.5,
        "states": {
            "ul": (1.0, 0.7276, 0.0, 1.0),
            "ur": (0.5313, 0.0, 0.0, 0.4),
            "ll": (0.8, 0.0, 0.0, 1.0),
            "lr": (1.0, 0.0, 0.7276, 1.0),
        },
    },
}


def constant_primitive_state(
    *,
    nx: int,
    ny: int,
    rho: float,
    u: float,
    v: float,
    p: float,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    prim = torch.empty((4, int(ny), int(nx)), device=device, dtype=dtype)
    prim[0].fill_(float(rho))
    prim[1].fill_(float(u))
    prim[2].fill_(float(v))
    prim[3].fill_(float(p))
    return prim


def primitive_to_conserved(prim: torch.Tensor, gamma: float = GAMMA) -> torch.Tensor:
    rho = prim[0].clamp_min(RHO_FLOOR)
    u = prim[1]
    v = prim[2]
    p = prim[3].clamp_min(P_FLOOR)
    mx = rho * u
    my = rho * v
    energy = p / (float(gamma) - 1.0) + 0.5 * rho * (u * u + v * v)
    return torch.stack((rho, mx, my, energy), dim=0)


def conserved_to_primitive(cons: torch.Tensor, gamma: float = GAMMA) -> torch.Tensor:
    rho = cons[0].clamp_min(RHO_FLOOR)
    mx = cons[1]
    my = cons[2]
    energy = cons[3]
    u = mx / rho
    v = my / rho
    p = (float(gamma) - 1.0) * (energy - 0.5 * (mx * mx + my * my) / rho)
    return torch.stack((rho, u, v, p), dim=0)


def enforce_physical(cons: torch.Tensor, gamma: float = GAMMA) -> torch.Tensor:
    prim = conserved_to_primitive(cons, gamma=gamma)
    prim = prim.clone()
    prim[0].clamp_(min=RHO_FLOOR)
    prim[3].clamp_(min=P_FLOOR)
    return primitive_to_conserved(prim, gamma=gamma)


def pressure(cons: torch.Tensor, gamma: float = GAMMA) -> torch.Tensor:
    rho = cons[0].clamp_min(RHO_FLOOR)
    mx = cons[1]
    my = cons[2]
    energy = cons[3]
    return ((float(gamma) - 1.0) * (energy - 0.5 * (mx * mx + my * my) / rho)).clamp_min(P_FLOOR)


def euler_flux_x(cons: torch.Tensor, gamma: float = GAMMA) -> torch.Tensor:
    rho = cons[0].clamp_min(RHO_FLOOR)
    mx = cons[1]
    my = cons[2]
    energy = cons[3]
    u = mx / rho
    v = my / rho
    p = pressure(cons, gamma=gamma)
    return torch.stack((mx, mx * u + p, mx * v, (energy + p) * u), dim=0)


def euler_flux_y(cons: torch.Tensor, gamma: float = GAMMA) -> torch.Tensor:
    rho = cons[0].clamp_min(RHO_FLOOR)
    mx = cons[1]
    my = cons[2]
    energy = cons[3]
    u = mx / rho
    v = my / rho
    p = pressure(cons, gamma=gamma)
    return torch.stack((my, mx * v, my * v + p, (energy + p) * v), dim=0)


def max_signal_speeds(cons: torch.Tensor, gamma: float = GAMMA) -> tuple[torch.Tensor, torch.Tensor]:
    prim = conserved_to_primitive(cons, gamma=gamma)
    rho = prim[0].clamp_min(RHO_FLOOR)
    u = prim[1]
    v = prim[2]
    p = prim[3].clamp_min(P_FLOOR)
    sound = torch.sqrt(torch.clamp(float(gamma) * p / rho, min=1e-30))
    return torch.max(torch.abs(u) + sound), torch.max(torch.abs(v) + sound)


def _weno_z_left(v: torch.Tensor, *, dim: int, eps: float = 1e-12) -> torch.Tensor:
    vm2 = torch.roll(v, shifts=2, dims=dim)
    vm1 = torch.roll(v, shifts=1, dims=dim)
    v0 = v
    vp1 = torch.roll(v, shifts=-1, dims=dim)
    vp2 = torch.roll(v, shifts=-2, dims=dim)

    q0 = (2.0 * vm2 - 7.0 * vm1 + 11.0 * v0) / 6.0
    q1 = (-vm1 + 5.0 * v0 + 2.0 * vp1) / 6.0
    q2 = (2.0 * v0 + 5.0 * vp1 - vp2) / 6.0

    beta0 = (13.0 / 12.0) * (vm2 - 2.0 * vm1 + v0).square() + 0.25 * (
        vm2 - 4.0 * vm1 + 3.0 * v0
    ).square()
    beta1 = (13.0 / 12.0) * (vm1 - 2.0 * v0 + vp1).square() + 0.25 * (vm1 - vp1).square()
    beta2 = (13.0 / 12.0) * (v0 - 2.0 * vp1 + vp2).square() + 0.25 * (
        3.0 * v0 - 4.0 * vp1 + vp2
    ).square()

    tau5 = torch.abs(beta0 - beta2)
    a0 = 0.1 * (1.0 + (tau5 / (beta0 + eps)).square())
    a1 = 0.6 * (1.0 + (tau5 / (beta1 + eps)).square())
    a2 = 0.3 * (1.0 + (tau5 / (beta2 + eps)).square())
    asum = a0 + a1 + a2
    return (a0 * q0 + a1 * q1 + a2 * q2) / asum


def _weno_z_right(v: torch.Tensor, *, dim: int, eps: float = 1e-12) -> torch.Tensor:
    vp3 = torch.roll(v, shifts=-3, dims=dim)
    vp2 = torch.roll(v, shifts=-2, dims=dim)
    vp1 = torch.roll(v, shifts=-1, dims=dim)
    v0 = v
    vm1 = torch.roll(v, shifts=1, dims=dim)

    q0 = (2.0 * vp3 - 7.0 * vp2 + 11.0 * vp1) / 6.0
    q1 = (-vp2 + 5.0 * vp1 + 2.0 * v0) / 6.0
    q2 = (2.0 * vp1 + 5.0 * v0 - vm1) / 6.0

    beta0 = (13.0 / 12.0) * (vp3 - 2.0 * vp2 + vp1).square() + 0.25 * (
        vp3 - 4.0 * vp2 + 3.0 * vp1
    ).square()
    beta1 = (13.0 / 12.0) * (vp2 - 2.0 * vp1 + v0).square() + 0.25 * (vp2 - v0).square()
    beta2 = (13.0 / 12.0) * (vp1 - 2.0 * v0 + vm1).square() + 0.25 * (
        3.0 * vp1 - 4.0 * v0 + vm1
    ).square()

    tau5 = torch.abs(beta0 - beta2)
    a0 = 0.1 * (1.0 + (tau5 / (beta0 + eps)).square())
    a1 = 0.6 * (1.0 + (tau5 / (beta1 + eps)).square())
    a2 = 0.3 * (1.0 + (tau5 / (beta2 + eps)).square())
    asum = a0 + a1 + a2
    return (a0 * q0 + a1 * q1 + a2 * q2) / asum


def _flux_derivative(
    cons: torch.Tensor,
    *,
    flux: torch.Tensor,
    alpha: torch.Tensor,
    spacing: float,
    dim: int,
) -> torch.Tensor:
    f_plus = 0.5 * (flux + alpha * cons)
    f_minus = 0.5 * (flux - alpha * cons)
    interface_flux = _weno_z_left(f_plus, dim=dim) + _weno_z_right(f_minus, dim=dim)
    return (interface_flux - torch.roll(interface_flux, shifts=1, dims=dim)) / float(spacing)


def euler_rhs(cons: torch.Tensor, *, dx: float, dy: float, gamma: float = GAMMA) -> torch.Tensor:
    ax, ay = max_signal_speeds(cons, gamma=gamma)
    dfdx = _flux_derivative(
        cons,
        flux=euler_flux_x(cons, gamma=gamma),
        alpha=ax,
        spacing=dx,
        dim=-1,
    )
    dgdy = _flux_derivative(
        cons,
        flux=euler_flux_y(cons, gamma=gamma),
        alpha=ay,
        spacing=dy,
        dim=-2,
    )
    return -(dfdx + dgdy)


def compute_cfl_dt(cons: torch.Tensor, *, dx: float, dy: float, cfl: float, gamma: float = GAMMA) -> float:
    ax, ay = max_signal_speeds(cons, gamma=gamma)
    denom = ax / float(dx) + ay / float(dy)
    denom_f = float(denom.detach().cpu())
    if denom_f <= 1e-30:
        raise RuntimeError("CFL denominator is zero; cannot compute time step.")
    return float(cfl) / denom_f


def ssprk3_step(cons: torch.Tensor, *, dt: float, dx: float, dy: float, gamma: float = GAMMA) -> torch.Tensor:
    k1 = euler_rhs(cons, dx=dx, dy=dy, gamma=gamma)
    u1 = enforce_physical(cons + float(dt) * k1, gamma=gamma)
    k2 = euler_rhs(u1, dx=dx, dy=dy, gamma=gamma)
    u2 = enforce_physical(0.75 * cons + 0.25 * (u1 + float(dt) * k2), gamma=gamma)
    k3 = euler_rhs(u2, dx=dx, dy=dy, gamma=gamma)
    return enforce_physical((1.0 / 3.0) * cons + (2.0 / 3.0) * (u2 + float(dt) * k3), gamma=gamma)


def solve_final(
    u0: torch.Tensor,
    *,
    dx: float,
    dy: float,
    final_time: float,
    cfl: float,
    gamma: float = GAMMA,
    max_substeps: int = 1_000_000,
) -> tuple[torch.Tensor, int]:
    if final_time < 0.0:
        raise ValueError("final_time must be non-negative.")
    if final_time == 0.0:
        return u0.clone(), 0
    cons = enforce_physical(u0, gamma=gamma)
    t_now = 0.0
    n_substeps = 0
    while t_now < float(final_time) - 1e-15:
        dt = min(compute_cfl_dt(cons, dx=dx, dy=dy, cfl=cfl, gamma=gamma), float(final_time) - t_now)
        if dt <= 0.0:
            raise RuntimeError(f"Non-positive dt={dt} at t={t_now}.")
        cons = ssprk3_step(cons, dt=dt, dx=dx, dy=dy, gamma=gamma)
        if not torch.isfinite(cons).all():
            raise FloatingPointError(f"Non-finite state after substep {n_substeps + 1}.")
        t_now += dt
        n_substeps += 1
        if n_substeps > int(max_substeps):
            raise RuntimeError(f"Exceeded max_substeps={max_substeps}.")
    return cons, n_substeps


def make_riemann_state(
    case: str,
    *,
    nx: int,
    ny: int,
    device: torch.device,
    dtype: torch.dtype,
    gamma: float = GAMMA,
) -> torch.Tensor:
    if case not in RIEMANN_DEMO_CONFIGS:
        raise KeyError(f"Unknown Riemann case {case!r}. Choices: {sorted(RIEMANN_DEMO_CONFIGS)}")
    config = RIEMANN_DEMO_CONFIGS[case]
    split_x = float(config["split_x"])
    split_y = float(config["split_y"])
    states = config["states"]
    if not isinstance(states, dict):
        raise TypeError(f"Invalid states for {case}.")

    x = (torch.arange(int(nx), device=device, dtype=dtype) + 0.5) / float(nx)
    y = (torch.arange(int(ny), device=device, dtype=dtype) + 0.5) / float(ny)
    xx = x[None, :].expand(int(ny), int(nx))
    yy = y[:, None].expand(int(ny), int(nx))

    prim = torch.empty((4, int(ny), int(nx)), device=device, dtype=dtype)
    masks = {
        "ul": (xx < split_x) & (yy > split_y),
        "ur": (xx >= split_x) & (yy > split_y),
        "ll": (xx < split_x) & (yy <= split_y),
        "lr": (xx >= split_x) & (yy <= split_y),
    }
    for key, mask in masks.items():
        rho_q, u_q, v_q, p_q = states[key]
        prim[0][mask] = float(rho_q)
        prim[1][mask] = float(u_q)
        prim[2][mask] = float(v_q)
        prim[3][mask] = float(p_q)
    return primitive_to_conserved(prim, gamma=gamma)


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _device_name(device: torch.device) -> str:
    if device.type == "cuda":
        return torch.cuda.get_device_name(device)
    return "cpu"


def _dtype_name(dtype: torch.dtype) -> str:
    if dtype == torch.float64:
        return "float64"
    if dtype == torch.float32:
        return "float32"
    return str(dtype).replace("torch.", "")


def _time_one_case(
    case: str,
    *,
    nx: int,
    ny: int,
    final_time: float,
    cfl: float,
    device: torch.device,
    dtype: torch.dtype,
    gamma: float,
    warmup: bool,
) -> dict[str, object]:
    dx = 1.0 / float(nx)
    dy = 1.0 / float(ny)
    u0 = make_riemann_state(case, nx=nx, ny=ny, device=device, dtype=dtype, gamma=gamma)
    if warmup:
        warmup_time = min(float(final_time), compute_cfl_dt(u0, dx=dx, dy=dy, cfl=cfl, gamma=gamma))
        if warmup_time > 0.0:
            solve_final(u0, dx=dx, dy=dy, final_time=warmup_time, cfl=cfl, gamma=gamma)

    _sync(device)
    t0 = time.perf_counter()
    final_state, n_substeps = solve_final(u0, dx=dx, dy=dy, final_time=final_time, cfl=cfl, gamma=gamma)
    _sync(device)
    seconds = time.perf_counter() - t0

    prim_final = conserved_to_primitive(final_state, gamma=gamma)
    return {
        "case": case,
        "method": METHOD_NAME,
        "device": str(device),
        "device_name": _device_name(device),
        "dtype": _dtype_name(dtype),
        "nx": int(nx),
        "ny": int(ny),
        "final_time": float(final_time),
        "cfl": float(cfl),
        "n_substeps": int(n_substeps),
        "seconds": float(seconds),
        "seconds_per_substep": float(seconds / max(n_substeps, 1)),
        "rho_min": float(torch.min(prim_final[0]).detach().cpu()),
        "rho_max": float(torch.max(prim_final[0]).detach().cpu()),
        "p_min": float(torch.min(prim_final[3]).detach().cpu()),
        "p_max": float(torch.max(prim_final[3]).detach().cpu()),
    }


def _write_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_runtime_csvs(outdir: Path, rows: list[dict[str, object]]) -> None:
    per_case_fields = [
        "case",
        "method",
        "device",
        "device_name",
        "dtype",
        "nx",
        "ny",
        "final_time",
        "cfl",
        "n_substeps",
        "seconds",
        "seconds_per_substep",
        "rho_min",
        "rho_max",
        "p_min",
        "p_max",
    ]
    _write_csv(outdir / "runtime_per_case.csv", rows, per_case_fields)
    if not rows:
        return
    seconds = torch.tensor([float(row["seconds"]) for row in rows], dtype=torch.float64)
    substeps = torch.tensor([float(row["n_substeps"]) for row in rows], dtype=torch.float64)
    summary = [
        {
            "method": METHOD_NAME,
            "n_cases": len(rows),
            "device": rows[0]["device"],
            "device_name": rows[0]["device_name"],
            "dtype": rows[0]["dtype"],
            "nx": rows[0]["nx"],
            "ny": rows[0]["ny"],
            "final_time": rows[0]["final_time"],
            "cfl": rows[0]["cfl"],
            "total_seconds": float(torch.sum(seconds)),
            "mean_seconds": float(torch.mean(seconds)),
            "std_seconds": float(torch.std(seconds, unbiased=False)),
            "mean_substeps": float(torch.mean(substeps)),
            "torch_version": torch.__version__,
        }
    ]
    _write_csv(
        outdir / "runtime_summary.csv",
        summary,
        [
            "method",
            "n_cases",
            "device",
            "device_name",
            "dtype",
            "nx",
            "ny",
            "final_time",
            "cfl",
            "total_seconds",
            "mean_seconds",
            "std_seconds",
            "mean_substeps",
            "torch_version",
        ],
    )


def run_riemann_timings(
    *,
    cases: Iterable[str],
    nx: int,
    ny: int,
    final_time: float,
    cfl: float,
    device: torch.device,
    dtype: torch.dtype,
    outdir: str | os.PathLike[str],
    gamma: float = GAMMA,
    warmup: bool = True,
) -> list[dict[str, object]]:
    if int(nx) < 6 or int(ny) < 6:
        raise ValueError("nx and ny must both be at least 6 for WENO5.")
    if float(cfl) <= 0.0:
        raise ValueError("cfl must be positive.")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA device was requested but torch.cuda.is_available() is false.")
    rows: list[dict[str, object]] = []
    with torch.no_grad():
        for case in cases:
            row = _time_one_case(
                str(case),
                nx=int(nx),
                ny=int(ny),
                final_time=float(final_time),
                cfl=float(cfl),
                device=device,
                dtype=dtype,
                gamma=float(gamma),
                warmup=bool(warmup),
            )
            rows.append(row)
            print(
                f"[time] {row['case']}: {row['seconds']:.6f} s, "
                f"substeps={row['n_substeps']}, "
                f"seconds/substep={row['seconds_per_substep']:.6e}, "
                f"rho=[{row['rho_min']:.4e},{row['rho_max']:.4e}], "
                f"p=[{row['p_min']:.4e},{row['p_max']:.4e}]",
                flush=True,
            )
    outdir_path = Path(outdir)
    write_runtime_csvs(outdir_path, rows)
    print(f"[time] wrote {outdir_path / 'runtime_per_case.csv'}")
    print(f"[time] wrote {outdir_path / 'runtime_summary.csv'}")
    return rows


def parse_dtype(name: str) -> torch.dtype:
    key = str(name).lower()
    if key in {"float32", "fp32"}:
        return torch.float32
    if key in {"float64", "fp64", "double"}:
        return torch.float64
    raise ValueError(f"Unsupported dtype {name!r}; use float32 or float64.")


def build_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cases", nargs="+", default=["riemann_01", "riemann_02", "riemann_03", "riemann_04"])
    ap.add_argument("--list_cases", action="store_true")
    ap.add_argument("--nx", type=int, default=128)
    ap.add_argument("--ny", type=int, default=128)
    ap.add_argument("--final_time", type=float, default=0.02)
    ap.add_argument("--cfl", type=float, default=0.4)
    ap.add_argument("--gamma", type=float, default=GAMMA)
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--dtype", type=str, default="float32", choices=("float32", "float64"))
    ap.add_argument("--outdir", type=str, default=DEFAULT_OUTDIR)
    ap.add_argument("--skip_warmup", action="store_true")
    return ap


def main() -> None:
    args = build_argparser().parse_args()
    if args.list_cases:
        for name, config in sorted(RIEMANN_DEMO_CONFIGS.items()):
            print(f"{name}: {config['description']}")
        return

    unknown = sorted(set(args.cases) - set(RIEMANN_DEMO_CONFIGS))
    if unknown:
        raise ValueError(f"Unknown case(s): {unknown}. Choices: {sorted(RIEMANN_DEMO_CONFIGS)}")

    device = torch.device(args.device)
    dtype = parse_dtype(args.dtype)
    print(
        f"[config] method={METHOD_NAME}, device={device}, device_name={_device_name(device)}, "
        f"dtype={_dtype_name(dtype)}, grid={int(args.ny)}x{int(args.nx)}, "
        f"final_time={float(args.final_time):g}, cfl={float(args.cfl):g}, cases={args.cases}",
        flush=True,
    )
    run_riemann_timings(
        cases=args.cases,
        nx=int(args.nx),
        ny=int(args.ny),
        final_time=float(args.final_time),
        cfl=float(args.cfl),
        device=device,
        dtype=dtype,
        outdir=args.outdir,
        gamma=float(args.gamma),
        warmup=not bool(args.skip_warmup),
    )


if __name__ == "__main__":
    main()
