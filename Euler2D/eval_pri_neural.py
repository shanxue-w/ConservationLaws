"""Plot primitive Euler2D rollouts against dataset or cached WENO references.

Dataset samples compare against both the saved reference and model-grid WENO.
Riemann demos use an outflow WENO512 reference with density/pressure and
integer velocity rescaling, and fixed contour limits at t=0.25 from
pri_contour_presets.py.

Usage:
    python Euler2D/eval_pri_neural.py --rollout_steps 40 --sample_seed 4
    python Euler2D/eval_pri_neural.py --demo riemann_01 --rollout_steps 25
    python Euler2D/eval_pri_neural.py --allow_tf32 --eval_mode test
"""

from __future__ import annotations

from neural_rollout import (
    RIEMANN_DEMO_CONFIGS as DEMO_CONFIGS,
    iter_models, load_rollout_inputs, quadrant_primitive_state, resolve_input_path,
    rollout_argparser, rollout_length, select_indices,
)

import argparse
import os
import numpy as np
import torch

from common_pri import (
    DEFAULT_TEST_NAME, PRIMITIVE_CHANNELS, configure_runtime,
    conserved_to_primitive_numpy, conserved_to_primitive_tensor, load_primitive_dt_step_2d,
    primitive_to_conserved_numpy, rollout_step_model,
)
from eval_periodic_neural import DEFAULT_WENO_CACHE_DIR, load_reference_frames, rollout_weno_cached
from pri_contour_presets import LEGACY_PRI_RIEMANN_IDS, legacy_pri_contour_limits

DEFAULT_HYBRID_CKPT = "checkpoints/euler2d_hybrid_pri_outflow_1e-2_dt_hf_fix_backup1.pt"
DEFAULT_FNO_CKPT = "checkpoints/euler2d_fno_pri_dt_24_hf_fix_1e-3.pt"
WENO_DEMO_SIZE = 512


def fit_demo_model_scales(states: dict, requested_velocity_scale: int = 0,
                          max_velocity_scale: int = 4) -> tuple[float, int]:
    """Preserve eval_pri's density/pressure and integer velocity scaling."""
    values = np.asarray(list(states.values()), dtype=np.float64)
    if not np.isfinite(values).all() or np.min(values[:, [0, 3]]) <= 0:
        raise ValueError("Demo states require finite values and positive rho,p.")
    if requested_velocity_scale < 0 or max_velocity_scale < 1:
        raise ValueError("Demo velocity scale must be nonnegative; its maximum must be positive.")
    # Training ranges and inner margins from dataset.data / eval_pri.py.
    rho_lo, rho_hi = 0.08 * 1.1, 1.0 * 0.9
    p_lo, p_hi = 0.04 * 1.1, 0.5 * 0.9
    uv_hi = 0.5 * 0.9
    rho_min, p_min = values[:, [0, 3]].min(axis=0)
    rho_max, p_max = values[:, [0, 3]].max(axis=0)
    candidates = [requested_velocity_scale] if requested_velocity_scale else range(1, max_velocity_scale + 1)
    best = None
    for k in candidates:
        lower = max(rho_lo / rho_min, p_lo * k * k / p_min)
        upper = min(rho_hi / rho_max, p_hi * k * k / p_max)
        scale = min(max(1.0, lower), upper) if lower <= upper else np.sqrt(lower * upper)
        violation = max(rho_lo / (rho_min * scale), rho_max * scale / rho_hi,
                        p_lo / (p_min * scale / k**2), p_max * scale / k**2 / p_hi,
                        float(np.abs(values[:, 1:3]).max()) / k / uv_hi, 1.0)
        candidate = (violation, k, float(scale))
        if best is None or candidate < best:
            best = candidate
    _, k, scale = best
    return scale, k


def state_to_fields(state: np.ndarray, meta: dict) -> dict[str, dict[str, np.ndarray]]:
    return {"primitive": {key: np.asarray(state[i], dtype=np.float64)
                          for i, key in enumerate(PRIMITIVE_CHANNELS)}}


def save_primitive_plots(args, reference: np.ndarray, predictions: dict[str, np.ndarray], *,
                         tag: str, reference_name: str = "ref",
                         contour_limits: dict[str, tuple[float, float]] | None = None) -> None:
    from eval_pri import (
        error_math_label, field_limits, field_math_label, merged_field_limit, save_error_comparison_panel,
        save_field_comparison_panel, save_single_contour, save_single_field,
    )
    from eval_periodic import save_state_panel
    from eval_periodic_time import save_contour_comparison_panel

    final_states = {reference_name: reference, **predictions}
    fields = {name: state_to_fields(state, {})["primitive"]
              for name, state in final_states.items()}
    for name, values in fields.items():
        for key, field in values.items():
            if not np.isfinite(field).all():
                raise ValueError(f"Non-finite field: {name}, primitive/{key}, {tag}")
    ref_fields = fields[reference_name]
    pred_fields = {name: values for name, values in fields.items() if name != reference_name}
    line_limits = {key: contour_limits[key] if contour_limits is not None
                   else merged_field_limit(fields, key) for key in PRIMITIVE_CHANNELS}
    shared_limits = None
    if args.share_ref_colorbar:
        shared_limits = field_limits(ref_fields)
    elif args.shared_color_scale:
        shared_limits = {key: merged_field_limit(fields, key) for key in PRIMITIVE_CHANNELS}

    for name, values in fields.items():
        save_state_panel(os.path.join(args.outdir, f"primitive_{name}_{tag}.pdf"),
                         values, limits=shared_limits)
    for key in PRIMITIVE_CHANNELS:
        color_limits = shared_limits[key] if shared_limits is not None else None
        save_field_comparison_panel(
            os.path.join(args.outdir, f"primitive_{key}_compare_{tag}.pdf"),
            fields, key=key, limits=color_limits,
        )
        save_contour_comparison_panel(
            os.path.join(args.outdir, f"contour_primitive_{key}_compare_{tag}.pdf"),
            fields, key=key, levels=args.contour_levels, limits=line_limits[key],
        )
        save_error_comparison_panel(
            os.path.join(args.outdir, f"error_{key}_compare_{tag}.pdf"),
            ref_fields, pred_fields, key=key, shared_color_scale=args.shared_color_scale,
        )
        error_vmax = None
        if args.shared_color_scale and pred_fields:
            error_vmax = max(max(float(np.abs(values[key] - ref_fields[key]).max()), 1e-12)
                             for values in pred_fields.values())
        for name, values in fields.items():
            lo, hi = color_limits if color_limits is not None else (None, None)
            save_single_field(
                os.path.join(args.outdir, f"primitive_{key}_{name}_{tag}.pdf"),
                values[key], label=field_math_label(key), vmin=lo, vmax=hi,
            )
            save_single_contour(
                os.path.join(args.outdir, f"contour_primitive_{key}_{name}_{tag}.pdf"),
                values[key], limits=line_limits[key], levels=args.contour_levels,
            )
            if name != reference_name:
                error = np.abs(values[key] - ref_fields[key])
                save_single_field(
                    os.path.join(args.outdir, f"error_{key}_{name}_{tag}.pdf"), error,
                    label=error_math_label(key), vmin=0.0,
                    vmax=error_vmax if error_vmax is not None else max(float(error.max()), 1e-12),
                )


def run_dataset(args, device: torch.device) -> None:
    from dataset import data

    if args.n_samples is None:
        args = argparse.Namespace(**{**vars(args), "n_samples": 1})
    initial, meta, indices, available_steps = load_rollout_inputs(args)
    dt = float(meta["dt"])
    steps = rollout_length(args, dt, available_steps)
    gamma = float(meta.get("gamma", 1.4))
    references = load_reference_frames(args, indices, steps)
    initial_primitive = conserved_to_primitive_tensor(initial, gamma=gamma)
    predictions = {int(idx): {} for idx in indices}
    print(f"[rollout-pri] steps={steps}, dt={dt:g}, final_t={steps * dt:g}, reference=saved dataset")
    for name, model in iter_models(args, device, load_primitive_dt_step_2d, default_fno=DEFAULT_FNO_CKPT):
        with torch.inference_mode():
            for idx, u0 in zip(indices, initial_primitive):
                pred = rollout_step_model(model, u0, n_steps=steps, dt=dt, device=device,
                                          dtype=torch.float32, pin_memory=device.type == "cuda")
                predictions[int(idx)][name] = pred[-1]
        del model
    for idx, u0 in zip(indices, initial_primitive):
        idx = int(idx)
        ny, nx = u0.shape[-2:]
            # Convert float32 primitives back to float64 conserved state for WENO.
        coarse = rollout_weno_cached(
            args, primitive_to_conserved_numpy(u0.cpu().numpy(), gamma=gamma),
            label=f"pri_sample_idx{idx:06d}", steps=steps, dt=dt,
            dx=float(meta.get("dx", 1.0 / nx)), dy=float(meta.get("dy", 1.0 / ny)),
            gamma=gamma, boundary=str(meta.get("boundary", "outflow")),
            cfl=float(meta.get("cfl", 0.4) if args.weno_cfl is None else args.weno_cfl),
            reconstruction=args.weno_reconstruction or str(meta.get("reconstruction", "component")),
            solver_module=data,
        )
        grid_label = str(nx) if nx == ny else f"{nx}x{ny}"
        preds = {f"weno{grid_label}": conserved_to_primitive_numpy(coarse, gamma=gamma),
                 **predictions[idx]}
        sample = f"sample_idx{idx:06d}" if args.sample_seed is None else f"sample_seed{args.sample_seed}_idx{idx:06d}"
        save_primitive_plots(
            args, conserved_to_primitive_numpy(references[idx], gamma=gamma), preds,
            tag=f"{sample}_steps{steps}",
        )


def iter_test_batches(item: dict, path, indices: np.ndarray, *, gamma: float, batch_size: int):
    """Read adjacent conserved frames and yield the original BHWC primitive pairs."""
    for idx in indices:
        if "states" in item:
            saved = item["states"]
            trajectory = saved[int(idx)] if saved.ndim == 5 else saved
        else:
            trajectory = torch.load(path.parent / item["trajectory_files"][int(idx)],
                                    map_location="cpu", mmap=True)["states"]
            if trajectory.ndim == 5 and trajectory.shape[0] == 1:
                trajectory = trajectory[0]
        if trajectory.ndim != 4 or trajectory.shape[1] != 4:
            raise ValueError(f"Expected trajectory (n_snaps, 4, ny, nx), got {tuple(trajectory.shape)}")
        if trajectory.shape[0] < 2:
            raise ValueError("Need at least two snapshots for one-step test evaluation.")
        for start in range(0, trajectory.shape[0] - 1, batch_size):
            stop = min(start + batch_size, trajectory.shape[0] - 1)
            initial = conserved_to_primitive_tensor(trajectory[start:stop].to(torch.float32), gamma=gamma)
            target = conserved_to_primitive_tensor(trajectory[start + 1:stop + 1].to(torch.float32), gamma=gamma)
            yield initial.permute(0, 2, 3, 1).contiguous(), target.permute(0, 2, 3, 1).contiguous()


def run_test(args, device: torch.device) -> None:
    from conslaw.eval_reports import (
        finalize_dataset_error_row, init_dataset_error_stats, save_test_metrics_csv,
        save_test_metrics_summary_csv, update_dataset_error_stats,
    )

    path = resolve_input_path(args.test_path or os.path.join(args.data_dir, args.test_name))
    item = torch.load(path, map_location="cpu", mmap=True)
    if "states" in item:
        states = item["states"]
        if states.ndim not in (4, 5):
            raise ValueError(f"Expected states with four or five dimensions, got {tuple(states.shape)}")
        total = int(states.shape[0]) if states.ndim == 5 else 1
    else:
        total = len(item["trajectory_files"])
    indices = select_indices(total, 0 if args.n_samples is None else args.n_samples, args.sample_seed)
    dt = float(item["meta"]["dt"])
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("Test dt must be finite and positive.")
    gamma = float(item["meta"].get("gamma", 1.4))
    print(f"[test-pri] {path}, trajectories={len(indices)}/{total}, selected={indices.tolist()}, dt={dt:g}")
    pin_memory = device.type == "cuda"
    rows = []
    for name, model in iter_models(args, device, load_primitive_dt_step_2d, default_fno=DEFAULT_FNO_CKPT):
        stats = init_dataset_error_stats()
        model.eval()
        pairs = 0
        with torch.inference_mode():
            for batch_idx, (initial, target) in enumerate(iter_test_batches(
                    item, path, indices, gamma=gamma, batch_size=args.test_batch), start=1):
                if pin_memory:
                    initial = initial.pin_memory()
                initial = initial.to(device=device, dtype=torch.float32, non_blocking=pin_memory)
                dt_batch = torch.full((initial.shape[0],), dt, device=device, dtype=torch.float32)
                pred = model(initial, dt_batch)
                update_dataset_error_stats(stats, pred.detach().cpu().numpy(), target.numpy())
                pairs += int(initial.shape[0])
                if batch_idx % 100 == 0:
                    print(f"[test-pri] {name}: evaluated {pairs} one-step pairs", flush=True)
        rows.append(finalize_dataset_error_row(name, stats))
        print(f"[test-pri] {name}: one-step pairs={pairs}", flush=True)
        del model
    metrics_path = save_test_metrics_csv(args.outdir, rows)
    summary_path = save_test_metrics_summary_csv(args.outdir, rows)
    print(f"[test-pri] saved csv: {metrics_path}, {summary_path}")


def rollout_demo_weno512(args, *, steps: int, dt: float, states: dict,
                          rhop_scale: float) -> np.ndarray:
    from dataset import data

    primitive = quadrant_primitive_state(
        WENO_DEMO_SIZE, WENO_DEMO_SIZE, split_x=args.demo_split_x,
        split_y=args.demo_split_y, states=states,
    )
    # Evolve WENO with unscaled velocities; integer velocity scaling applies only to neural models.
    primitive[[0, 3]] *= rhop_scale
    initial = primitive_to_conserved_numpy(primitive, gamma=1.4)
    final = rollout_weno_cached(
        args, initial, label=f"pri_{args.demo}", steps=steps, dt=dt,
        dx=1.0 / WENO_DEMO_SIZE, dy=1.0 / WENO_DEMO_SIZE, gamma=1.4, boundary="outflow",
        cfl=0.45 if args.weno_cfl is None else args.weno_cfl,
        reconstruction=args.weno_reconstruction or "component", solver_module=data,
        single_interval=True,
    )
    # Average conserved channels first, then recover physical primitives.
    coarse = data.downsample_conserved2d(final, WENO_DEMO_SIZE // args.demo_ny,
                                       WENO_DEMO_SIZE // args.demo_nx)
    reference = conserved_to_primitive_numpy(coarse, gamma=1.4)
    reference[[0, 3]] /= rhop_scale
    return reference


def run_demo(args, device: torch.device) -> None:
    nx, ny = args.demo_nx, args.demo_ny
    if nx != 256 or ny != 256:
        raise ValueError("Primitive demo checkpoints use the 256x256 model grid.")
    dt = args.demo_frame_dt
    if not np.isfinite(dt) or dt <= 0 or not np.isfinite(args.demo_T) or args.demo_T <= 0:
        raise ValueError("--demo_frame_dt and --demo_T must be finite and positive.")
    available_steps = args.rollout_steps or int(round(args.demo_T / dt))
    steps = rollout_length(args, dt, available_steps)
    states = {key: tuple(getattr(args, f"demo_state_{key}") or fallback)
              for key, fallback in DEMO_CONFIGS[args.demo].items()}
    scale, k = (1.0, 1) if args.no_demo_scale else fit_demo_model_scales(
        states, args.demo_model_velocity_scale, args.demo_model_velocity_scale_max,
    )
    forward_scale = np.array([scale, 1.0 / k, 1.0 / k, scale / k**2])
    initial = quadrant_primitive_state(nx, ny, split_x=args.demo_split_x,
                                       split_y=args.demo_split_y, states=states)
    initial = (initial * forward_scale[:, None, None]).astype(np.float32)
    print(f"[demo] {args.demo}, steps={steps}, dt={dt:g}, final_t={steps * dt:g}, "
          f"rhop_scale={scale:g}, velocity_scale={k}, internal_steps={steps * k}")
    predictions = {}
    for name, model in iter_models(args, device, load_primitive_dt_step_2d, default_fno=DEFAULT_FNO_CKPT):
        with torch.inference_mode():
            pred = rollout_step_model(model, torch.from_numpy(initial), n_steps=steps * k, dt=dt,
                                      device=device, dtype=torch.float32, pin_memory=device.type == "cuda")
        # Invert both symmetries before plotting the original physical variables.
        final = pred[-1].astype(np.float64) / forward_scale[:, None, None]
        predictions[name] = final
        del model
    reference = rollout_demo_weno512(args, steps=steps, dt=dt, states=states, rhop_scale=scale)
    contour_limits = legacy_pri_contour_limits(args.demo, steps * dt)
    if contour_limits is None:
        contour_limits = {key: (float(reference[i].min()), float(reference[i].max()))
                          for i, key in enumerate(PRIMITIVE_CHANNELS)}
        print(f"[contour-pri] no old preset at t={steps * dt:g}; using WENO512 reference ranges")
    else:
        print(f"[contour-pri] old {LEGACY_PRI_RIEMANN_IDS[args.demo]} -> {args.demo}, "
              f"t={steps * dt:g}, levels={args.contour_levels}")
    save_primitive_plots(args, reference, predictions, tag=f"demo_{args.demo}_steps{steps}",
                         reference_name="weno512", contour_limits=contour_limits)


def build_argparser():
    ap = rollout_argparser(
        description=__doc__, ckpt=DEFAULT_HYBRID_CKPT, ckpt_fno=DEFAULT_FNO_CKPT,
        test_name=DEFAULT_TEST_NAME, outdir="eval_euler2d_pri_neural_out",
    )
    ap.add_argument("--eval_mode", choices=("rollout", "test", "both"), default="rollout",
                    help="Plot rollouts, evaluate one-step test errors, or run both.")
    ap.add_argument("--test_batch", type=int, default=8, help="One-step test batch size.")
    ap.set_defaults(n_samples=None)
    ap.epilog = "Without --n_samples, rollout plots one trajectory and test evaluates the entire split."
    ap.add_argument("--demo", "--demo_riemann", dest="demo", choices=sorted(DEMO_CONFIGS), default=None)
    ap.add_argument("--demo_nx", type=int, default=256)
    ap.add_argument("--demo_ny", type=int, default=256)
    ap.add_argument("--demo_frame_dt", type=float, default=1e-2)
    ap.add_argument("--demo_T", type=float, default=0.5)
    ap.add_argument("--demo_split_x", type=float, default=0.5)
    ap.add_argument("--demo_split_y", type=float, default=0.5)
    ap.add_argument("--no_demo_scale", action="store_true")
    ap.add_argument("--demo_model_velocity_scale", type=int, default=0)
    ap.add_argument("--demo_model_velocity_scale_max", type=int, default=4)
    ap.add_argument("--share_ref_colorbar", action="store_true",
                    help="Use the saved-data or WENO512 reference limits for field colormaps.")
    ap.add_argument("--weno_cfl", type=float, default=None,
                    help="WENO CFL; defaults to dataset metadata or 0.45 for Riemann demos.")
    ap.add_argument("--weno_reconstruction", choices=("component", "characteristic"), default=None,
                    help="Defaults to dataset metadata or component reconstruction for demos.")
    ap.add_argument("--weno_line_batch_size", type=int, default=16)
    ap.add_argument("--weno_quiet", action="store_true", help="Disable WENO substep logging.")
    ap.add_argument("--weno_cache_dir", default=DEFAULT_WENO_CACHE_DIR,
                    help="Directory for reusable native WENO final states, independent of --outdir.")
    ap.add_argument("--recompute_weno", action="store_true", help="Recompute and replace matching WENO caches.")
    for quadrant in ("ul", "ur", "ll", "lr"):
        ap.add_argument(f"--demo_state_{quadrant}", type=float, nargs=4, metavar=("RHO", "U", "V", "P"))
    return ap


def main() -> None:
    args = build_argparser().parse_args()
    if args.test_batch < 1:
        raise ValueError("--test_batch must be positive.")
    if args.demo and args.eval_mode != "rollout":
        raise ValueError("--demo requires --eval_mode rollout; test evaluates saved dataset frames.")
    if args.contour_levels < 2:
        raise ValueError("--contour_levels must be at least 2.")
    if args.share_ref_colorbar and args.shared_color_scale:
        raise ValueError("Use only one of --share_ref_colorbar and --shared_color_scale.")
    if args.weno_cfl is not None and (not np.isfinite(args.weno_cfl) or args.weno_cfl <= 0):
        raise ValueError("--weno_cfl must be finite and positive.")
    os.makedirs(args.outdir, exist_ok=True)
    device = torch.device(args.device)
    configure_runtime(device, allow_tf32=args.allow_tf32)
    if args.demo:
        run_demo(args, device)
    else:
        if args.eval_mode in ("rollout", "both"):
            run_dataset(args, device)
        if args.eval_mode in ("test", "both"):
            run_test(args, device)
    print(f"Saved outputs to: {args.outdir}")


if __name__ == "__main__":
    main()
