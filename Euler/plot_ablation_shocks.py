"""Plot 1D Euler ablation profiles from a saved trajectory.

    python plot_ablation_shocks.py

Plots density, momentum, and energy in one row (or primitive variables with
--variables primitive). Pass --fno64_rollout to include saved FNO-64 states.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ablation_labels import FNO64_COLOR, MODEL_NAMES, PLOT_ORDER, PLOT_ORDER_WITH_FNO64


HERE = Path(__file__).resolve().parent
LABELS = {"reference": "Ref", **MODEL_NAMES, "FNO-64": "FNO-64"}
COLORS = {"reference": "black", "A": "tab:blue", "B": "tab:green", "C": "tab:orange", "D": "tab:red",
          "FNO-64": FNO64_COLOR}
VARIABLES = [("density", r"$\rho$"), ("velocity", r"$u$"), ("pressure", r"$p$")]
CONSERVED_VARIABLES = [("density", r"$\rho$"), ("momentum", r"$\rho u$"), ("energy", r"$E$")]


def reference_label(metadata):
    name = str(metadata.get("reference", ""))
    if "WENO-JS" in name:
        return "WENO-JS"
    return "WENO-Z" if "WENO-Z" in name or "WENOZ" in name else "WENO"


def primitives(state, gamma):
    rho, momentum, energy = state.T
    with np.errstate(divide="ignore", invalid="ignore"):
        velocity = momentum / rho
        pressure = (gamma - 1) * (energy - 0.5 * momentum**2 / rho)
    return dict(density=rho, velocity=velocity, pressure=pressure)


def save_figure(fig, outdir, name):
    for extension in ["png", "pdf"]:
        fig.savefig(outdir / f"{name}.{extension}", dpi=190, bbox_inches="tight")
    plt.close(fig)


def style_axis(ax, ylabel):
    ax.set_xlabel("x")
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.22)
    ax.tick_params(labelsize=9)
    ax.ticklabel_format(axis="both", style="plain", useOffset=False)


def draw_profile(ax, x, data, variable, groups):
    for group in groups:
        ax.plot(x, data[group][variable], color=COLORS[group], label=LABELS[group],
                linestyle="--" if group in ("reference", "FNO-64") else "-", lw=1.6 if group in ("B", "C") else 1.1,
                alpha=1 if group in ("reference", "B", "C") else 0.7,
                zorder=5 if group == "reference" else 3)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=HERE / "eval_ablation_out/example_trajectory.npz")
    ap.add_argument("--time", type=float, default=None)
    ap.add_argument("--variables", choices=("conserved", "primitive"), default="conserved")
    ap.add_argument("--fno64_rollout", type=Path, default=None)
    ap.add_argument("--outdir", type=Path, default=None)
    args = ap.parse_args()
    z = np.load(args.data, allow_pickle=False)
    times = z["times"]
    j = len(times) - 1 if args.time is None else int(np.argmin(abs(times - args.time)))
    if args.time is not None and not np.isclose(times[j], args.time, atol=1e-10, rtol=0):
        ap.error("Requested time is not in the saved trajectory")
    config_path = args.data.parent / "run_config.json"
    run_config = json.loads(config_path.read_text())
    meta = run_config["metadata"]
    gamma = float(meta.get("gamma", 1.4))
    left, right = map(float, meta["domain"])
    nx = z["reference"].shape[1]
    dx = (right - left) / nx
    x = left + (np.arange(nx) + 0.5) * dx
    variables = CONSERVED_VARIABLES if args.variables == "conserved" else VARIABLES
    order = PLOT_ORDER
    states = {group: z[group][j] for group in (*order, "reference")}
    if args.fno64_rollout:
        with np.load(args.fno64_rollout, allow_pickle=False) as saved:
            rollout = saved["states"]
            if (
                not np.array_equal(saved["times"], times)
                or rollout.shape != z["reference"].shape
                or not np.array_equal(rollout[0], z["A"][0])
            ):
                ap.error("FNO-64 rollout does not match the saved ablation trajectory")
            states["FNO-64"] = rollout[j]
        order = PLOT_ORDER_WITH_FNO64
    if args.variables == "conserved":
        data = {group: dict(zip((variable for variable, _ in variables), state.T))
                for group, state in states.items()}
    else:
        data = {group: primitives(state, gamma) for group, state in states.items()}
    trajectory = int(z["trajectory_index"])
    trajectory_label = f"random IC, seed {int(z['seed'])}" if "seed" in z else f"test trajectory {trajectory}"
    outdir = args.outdir or args.data.parent / "shock_details"
    outdir.mkdir(parents=True, exist_ok=True)

    for name, groups in [("shock_details_all", [*order, "reference"]),
                         ("shock_details_BC", ["C", "B", "reference"])]:
        fig, axes = plt.subplots(1, 3, figsize=(12, 3.3), layout="constrained")
        for ax, (variable, ylabel) in zip(axes, variables):
            draw_profile(ax, x, data, variable, groups)
            style_axis(ax, ylabel)
            ax.set_xlim(left, right)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside lower center", ncol=len(groups), frameon=False)
        save_figure(fig, outdir, name)
    config = dict(
        source=str(args.data.resolve()),
        trajectory_index=trajectory,
        time=float(times[j]),
        gamma=gamma,
        dx=dx,
        trajectory_label=trajectory_label,
        layout=[1, 3],
        state_variables=args.variables,
        variables=[variable for variable, _ in variables],
        zoom=False,
        display_group_mapping={group: LABELS[group] for group in order},
        reference=meta.get("reference"),
        reference_display_label=LABELS["reference"],
    )
    if args.fno64_rollout:
        config["fno64_rollout"] = str(args.fno64_rollout.resolve())
    (outdir / "plot_config.json").write_text(json.dumps(config, indent=2) + "\n")
    print(json.dumps(config, indent=2), flush=True)
    print(f"Saved under {outdir.resolve()}", flush=True)


if __name__ == "__main__":
    main()
