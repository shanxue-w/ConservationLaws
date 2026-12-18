"""Optimize a full 256-cell Burgers initial state through LGNO or WENO-Z."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from eval import build_burgers_solver, load_hybrid_step_map_1d, plt
from conslaw.solver import downsample_cell_average


HERE = Path(__file__).resolve().parent


def entropy_cells(u0, edges, time):
    """Exact Hopf-Lax minimization for piecewise-constant periodic data."""
    dx = 1 / u0.size
    periods = max(1, int(np.ceil(time * np.max(np.abs(u0)))))
    extended = np.tile(u0, 2 * periods + 1)
    left = edges[0] - periods + dx * np.arange(extended.size)
    primitive_left = dx * np.r_[0.0, np.cumsum(extended[:-1])]
    x = edges[:, None]
    # The objective is a convex quadratic on each initial cell.
    feet = np.clip(x - time * extended, left, left + dx)
    action = primitive_left + extended * (feet - left) + (x - feet) ** 2 / (2 * time)
    return np.diff(np.min(action, axis=1)) / dx


def rel_l1(actual, target):
    return float(np.sum(np.abs(actual - target)) / np.sum(np.abs(target)))


def differentiable_weno(intervals, dx, cfl, eps):
    sys.path.insert(0, str(HERE.parent))
    from Euler.weno_autograd import reconstruct_left

    def rhs(u):
        extended = torch.cat((u[-3:], u, u[:3]))
        flux = 0.5 * extended * extended
        alpha_u = extended.abs() * extended
        positive = 0.5 * (flux + alpha_u)
        negative = 0.5 * (flux - alpha_u)
        stencils = torch.stack((positive[:-1].unfold(0, 5, 1),
                                negative[1:].unfold(0, 5, 1).flip(-1)))
        interface = reconstruct_left(stencils, eps=eps).sum(0)
        return -(interface[1:] - interface[:-1]) / dx

    def rollout(u):
        for interval in intervals:
            elapsed = u.new_zeros(())
            while elapsed < interval - 1e-15:
                dt = torch.minimum(cfl * dx / u.abs().amax().clamp_min(1e-14), interval - elapsed)
                first = u + dt * rhs(u)
                second = 0.75 * u + 0.25 * (first + dt * rhs(first))
                u = (1 / 3) * u + (2 / 3) * (second + dt * rhs(second))
                elapsed = elapsed + dt
        return u

    return rollout


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--method", choices=("lgno", "weno"), default="lgno")
    parser.add_argument("--misfit", choices=("l2", "l1"), default="l2")
    parser.add_argument("--no-filter", action="store_true", help="Use the terminal residual directly in the loss.")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    suffix = ("_weno" if args.method == "weno" else "") + ("_l1" if args.misfit == "l1" else "")
    if args.no_filter:
        suffix += "_unfiltered"
    out = args.out or HERE / f"eval_inverse_sine{suffix}_out"
    method_label = "LGNO" if args.method == "lgno" else "WENO-Z"
    device = torch.device(args.device)
    torch.set_num_threads(4)

    dataset = torch.load(HERE / "dataset/train_pv.pt", map_location="cpu", weights_only=True)
    grid = dataset["meta"]
    del dataset
    n, nf, factor = (grid[key] for key in ("nx", "nx_fine", "upsample"))
    dx, dt, time = (grid[key] for key in ("dx", "dt", "T"))
    assert (n, nf, factor) == (256, 1024, 4)
    assert grid["domain"] == [0.0, 1.0] and grid["boundary"] == "periodic"
    steps = round(time / dt)
    assert np.isclose(steps * dt, time)

    def tensor(values):
        return torch.as_tensor(values, dtype=torch.float64, device=device)

    if args.method == "lgno":
        checkpoint = HERE / "checkpoints/burgers_hybrid_flowmap_dt.pt"
        model, config = load_hybrid_step_map_1d(str(checkpoint), device=device)
        model.eval().requires_grad_(False)
        assert config["nx"] == n and np.isclose(config["dt"], dt)
        step_dt = tensor([dt])

        def rollout(initial):
            state = initial.reshape(1, n, 1)
            for _ in range(steps):
                state = model(state, step_dt)
            return state.reshape(n)

        method_config = {"checkpoint": str(checkpoint), "steps": steps}
    else:
        solver = build_burgers_solver()
        intervals = np.diff(np.arange(steps + 1) * dt)
        cfl = grid["cfl"]
        rollout = differentiable_weno(intervals, dx, cfl, solver.eps)

        def numpy_weno(u):
            count = 0
            for interval in intervals:
                path = solver.solve(u, dx, T=interval, cfl=cfl, return_all=True)
                u = path[-1]
                count += len(path) - 1
            return u, count

        method_config = {
            "cfl": cfl, "weno_eps": solver.eps,
            "scheme": "Scalar FD-WENO-Z local LF, SSPRK3, with differentiated adaptive CFL",
        }

    def restrict(fine):
        return downsample_cell_average(fine, factor)

    def physical_rollout(coarse):
        return entropy_cells(np.repeat(coarse, factor), fine_edges, time)

    fine_x = np.arange(nf) / nf
    fine_edges = (np.arange(nf + 1) - 0.5) / nf
    edges = fine_edges[::factor]
    x = 0.5 * (edges[:-1] + edges[1:])
    true_amplitude, true_shift = 0.6, 0.3
    prior_amplitude, prior_shift = 0.48, 0.36
    true_initial_fine = true_amplitude * np.sin(2 * np.pi * (fine_x - true_shift))
    true_initial = restrict(true_initial_fine)
    prior = restrict(prior_amplitude * np.sin(2 * np.pi * (fine_x - prior_shift)))
    target_fine = entropy_cells(true_initial_fine, fine_edges, time)
    target = restrict(target_fine)

    sigma, regularization = (0.0 if args.no_filter else 3 * dx), 1e-5
    kernel = None
    if sigma > 0.0:
        kernel = torch.exp(-0.5 * (2 * torch.pi * sigma * torch.fft.rfftfreq(n, dx, device=device)) ** 2)
    target_tensor, prior_tensor = tensor(target), tensor(prior)

    def terminal_residual(state):
        residual = state - target_tensor
        if kernel is None:
            return residual
        return torch.fft.irfft(kernel * torch.fft.rfft(residual), n=n)

    misfit_scale = 1.0
    if args.misfit == "l1":
        with torch.no_grad():
            residual = terminal_residual(rollout(prior_tensor))
            # Match the starting data loss before adding the same H1 penalty.
            misfit_scale = float(0.5 * residual.square().mean() / residual.abs().mean())

    def mismatch(state):
        residual = terminal_residual(state)
        if args.misfit == "l1":
            return misfit_scale * residual.abs().mean()
        return 0.5 * residual.square().mean()

    def objective(initial, state):
        difference = initial - prior_tensor
        derivative = (torch.roll(difference, -1) - difference) / dx
        penalty = 0.5 * regularization * (difference.square().mean() + derivative.square().mean())
        return mismatch(state) + penalty

    initial = prior_tensor.clone().requires_grad_()
    optimizer = torch.optim.LBFGS([initial], max_iter=10, max_eval=18, line_search_fn="strong_wolfe",
                                  tolerance_grad=1e-10, tolerance_change=1e-13)

    def closure():
        optimizer.zero_grad(set_to_none=True)
        loss = objective(initial, rollout(initial))
        loss.backward()
        return loss

    @torch.no_grad()
    def snapshot():
        state = rollout(initial)
        return (
            optimizer.state[initial].get("n_iter", 0),
            optimizer.state[initial].get("func_evals", 0),
            float(objective(initial, state)),
            float(mismatch(state)),
            state.cpu().numpy(),
        )

    history = []
    before = snapshot()
    history.append(before[:4])
    print(f"{method_label} initial objective {before[2]:.8e}", flush=True)
    cuda_memory = None
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        cuda_memory = {
            "allocator": torch.cuda.get_allocator_backend(),
            "baseline_allocated_bytes": torch.cuda.memory_allocated(device),
            "baseline_reserved_bytes": torch.cuda.memory_reserved(device),
        }
    started = perf_counter()
    for _ in range(10):
        optimizer.step(closure)
        after = snapshot()
        history.append(after[:4])
        print(f"L-BFGS {after[0]:3d}  objective {after[2]:.8e}  mismatch {after[3]:.8e}", flush=True)
        if abs(history[-2][2] - after[2]) < 1e-13:
            break
    if cuda_memory is not None:
        torch.cuda.synchronize(device)
        cuda_memory.update(
            peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
            peak_reserved_bytes=torch.cuda.max_memory_reserved(device),
        )
    seconds = perf_counter() - started
    optimized_initial = initial.detach().cpu().numpy()
    if args.method == "weno":
        for u, expected, name in [(prior, before[4], "initial"), (optimized_initial, after[4], "optimized")]:
            native_terminal, count = numpy_weno(u)
            np.testing.assert_allclose(expected, native_terminal, rtol=0, atol=5e-12)
            method_config[f"steps_{name}"] = count
    initial_terminal_fine = physical_rollout(prior)
    optimized_terminal_fine = physical_rollout(optimized_initial)
    physical_before, physical_after = restrict(initial_terminal_fine), restrict(optimized_terminal_fine)
    for input_state, fine_terminal in [(true_initial_fine, target_fine),
                                       (prior, initial_terminal_fine),
                                       (optimized_initial, optimized_terminal_fine)]:
        np.testing.assert_allclose(fine_terminal.mean(), input_state.mean(), atol=2e-13)
    assert np.isfinite(optimized_initial).all() and after[2] < before[2]

    mismatch_key = "terminal_mismatch" if args.no_filter else "smoothed_mismatch"
    report = {
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
        "method": method_label, **method_config,
        "dtype": "float64", "control_size": n, "reference_size": nf,
        "reference": "Periodic Hopf-Lax on 1024 piecewise-constant fine cells, block-averaged to 256",
        "validation_lift": "Conservative piecewise-constant repetition of each optimized cell into four fine cells",
        "initial_family": "amplitude * sin(2*pi*(x-shift))",
        "truth_amplitude": true_amplitude, "truth_shift": true_shift,
        "prior_amplitude": prior_amplitude, "prior_shift": prior_shift,
        "T": time, "dt": dt, "sigma": sigma, "lambda": regularization,
        "terminal_filter": "identity" if args.no_filter else "periodic Gaussian",
        "misfit": args.misfit, "misfit_scale": misfit_scale,
        "optimizer": "L-BFGS with strong Wolfe", "optimization_seconds": seconds,
        "optimizer_iterations": after[0], "optimizer_evaluations": after[1],
        "optimization_cuda_memory": cuda_memory,
        f"{args.method}_objective": [before[2], after[2]],
        f"{args.method}_{mismatch_key}": [before[3], after[3]],
        f"physical_{mismatch_key}": [float(mismatch(tensor(u))) for u in (physical_before, physical_after)],
        f"{args.method}_terminal_rel_l1": [rel_l1(u, target) for u in (before[4], after[4])],
        "physical_terminal_rel_l1": [rel_l1(u, target) for u in (physical_before, physical_after)],
        "initial_rel_l1": [rel_l1(u, true_initial) for u in (prior, optimized_initial)],
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    np.savez_compressed(
        out / "results.npz", x=x, edges=edges, fine_edges=fine_edges, fine_x=fine_x,
        true_initial_fine=true_initial_fine, true_initial=true_initial, prior=prior,
        optimized_initial=optimized_initial, target=target, target_fine=target_fine,
        initial_terminal_fine=initial_terminal_fine, optimized_terminal_fine=optimized_terminal_fine,
        physical_before=physical_before, physical_after=physical_after,
        history=np.array(history),
        **{f"{args.method}_before": before[4], f"{args.method}_after": after[4]},
    )

    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    ax = axes[0, 0]
    for curve, label, color in [(true_initial, "Target initial", "black"), (prior, "Initial guess", "0.6"),
                                (optimized_initial, "Optimized initial", "C0")]:
        ax.plot(x, curve, label=label, color=color)
    ax.set_title("Initial state")
    for ax in (axes[0, 1], axes[1, 0]):
        for curve, label, color, style in [
            (target, "Target, 1024 \u2192 256", "black", "-"),
            (physical_before, "Physical before", "0.6", ":"),
            (physical_after, "Physical after, 1024 \u2192 256", "C2", "--"),
            (after[4], f"{method_label} after", "C0", ":"),
        ]:
            ax.stairs(curve, edges, label=label, color=color, ls=style, baseline=None)
    axes[0, 1].set_title(f"Terminal state at T = {time:g}")
    shock = (true_shift + 0.5) % 1.0
    axes[1, 0].set(xlim=(shock - 0.025, shock + 0.025), title="Shock detail")
    ax = axes[1, 1]
    iteration, _, losses, misfits = np.array(history).T
    ax.semilogy(iteration, losses, "o-", label="Total objective")
    misfit_label = "Terminal mismatch" if args.no_filter else "Smoothed terminal mismatch"
    ax.semilogy(iteration, misfits, "s--", label=misfit_label)
    ax.set(xlabel="L-BFGS iteration", title=f"Optimization through {method_label}")
    for axis in axes.flat:
        axis.grid(alpha=0.2)
        axis.legend(fontsize=8)
    for axis in (axes[0, 0], axes[0, 1], axes[1, 0]):
        axis.set_xlabel("x")
    for suffix in ("png", "pdf"):
        fig.savefig(out / f"inverse_initial.{suffix}", dpi=175)
    plt.close(fig)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
