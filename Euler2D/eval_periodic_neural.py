"""Plot Euler2D periodic rollouts against dataset or WENO512 references.

Uses the panel, colorbar, and error-map layout from eval_periodic.py, with
fixed Riemann contour limits from periodic_contour_presets.py. Dataset samples
compare against both the saved reference and model-grid WENO; Riemann demos use
a cached WENO512 reference.

Usage:
    python Euler2D/eval_periodic_neural.py --rollout_steps 50 --sample_seed 2
    python Euler2D/eval_periodic_neural.py --demo riemann_01 --rollout_steps 50
"""

from __future__ import annotations

from neural_rollout import (
    RIEMANN_DEMO_CONFIGS, iter_models, load_rollout_inputs, quadrant_primitive_state,
    resolve_input_path, rollout_argparser, rollout_length,
)

import fcntl
import json
import os
from pathlib import Path
import re
import tempfile
from zipfile import BadZipFile
import numpy as np
import torch

from conslaw.checkpoints import compile_if_requested, load_hybrid_dt_step_2d
from common_periodic import DEFAULT_TEST_NAME, configure_runtime, rollout_step_model
from periodic_contour_presets import LEGACY_RIEMANN_IDS, legacy_riemann_contour_limits

DEFAULT_HYBRID_CKPT = "checkpoints/euler2d_hybrid_periodic_dt_hf_fix_1e-3.pt"
DEFAULT_FNO_CKPT = "checkpoints/euler2d_fno_periodic_dt_hf_fix_1e-3.pt"
WENO_DEMO_SIZE = 512
WENO_CACHE_SOLVER_VERSION = 1
DEFAULT_WENO_CACHE_DIR = str(Path(__file__).resolve().parent / "weno_final_cache")


def load_model(path: str, device: torch.device, *, no_compile: bool):
    model, ckpt = load_hybrid_dt_step_2d(path, device=device)
    return compile_if_requested(model, device, no_compile=no_compile), ckpt


def state_to_fields(state: np.ndarray, meta: dict) -> dict[str, dict[str, np.ndarray]]:
    rho, rhou, rhov, energy = np.asarray(state, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        u, v = rhou / rho, rhov / rho
        pressure = (float(meta.get("gamma", 1.4)) - 1.0) * (energy - 0.5 * (rhou**2 + rhov**2) / rho)
    return {
        "conserved": {"rho": rho, "rhou": rhou, "rhov": rhov, "E": energy},
        "primitive": {"rho": rho, "u": u, "v": v, "p": pressure},
    }


def fit_riemann_demo_rhop_scale(states: dict) -> float:
    """Use the same rho,p ranges and scaling as eval_periodic_time.py."""
    values = np.asarray(list(states.values()), dtype=np.float64)
    if not np.isfinite(values).all() or np.min(values[:, [0, 3]]) <= 0:
        raise ValueError("Demo states require finite values and positive rho,p.")
    rho_min, p_min = values[:, [0, 3]].min(axis=0)
    rho_max, p_max = values[:, [0, 3]].max(axis=0)
    lower = max(0.08 / rho_min, 0.08 / p_min)
    upper = min(1.0 / rho_max, 1.0 / p_max)
    if lower <= 1.0 <= upper:
        return 1.0
    if upper < 1.0:
        return float(upper)
    if lower > 1.0:
        return float(lower)
    return float(np.sqrt(lower * upper))


def make_demo_state(args, *, nx: int | None = None, ny: int | None = None) -> tuple[np.ndarray, float]:
    nx = args.demo_nx if nx is None else nx
    ny = args.demo_ny if ny is None else ny
    if nx < 1 or ny < 1:
        raise ValueError("Demo grid sizes must be positive.")
    states = {key: tuple(getattr(args, f"demo_state_{key}") or fallback)
              for key, fallback in RIEMANN_DEMO_CONFIGS[args.demo].items()}
    scale = 1.0 if args.no_demo_scale else fit_riemann_demo_rhop_scale(states)
    rho, u, v, p = quadrant_primitive_state(
        nx, ny, split_x=args.demo_split_x, split_y=args.demo_split_y, states=states,
    )
    rho, p = rho * scale, p * scale
    # Periodic checkpoints advance conserved variables, with no velocity rescaling.
    energy = p / (1.4 - 1.0) + 0.5 * rho * (u * u + v * v)
    return np.stack((rho, rho * u, rho * v, energy)), scale


def save_periodic_plots(args, reference: np.ndarray, predictions: dict[str, np.ndarray], *,
                        gamma: float, tag: str, reference_name: str = "ref",
                        contour_limits: dict[str, tuple[float, float]] | None = None) -> None:
    from eval_periodic import field_math_label, save_error_map, save_single_field, save_state_panel
    from eval_periodic_time import (
        merged_field_limit, save_contour_comparison_panel, save_single_contour,
    )

    final_states = {reference_name: reference, **predictions}
    fields = {name: state_to_fields(state, {"gamma": gamma}) for name, state in final_states.items()}
    for name, groups in fields.items():
        for group, values in groups.items():
            for key, field in values.items():
                if not np.isfinite(field).all():
                    raise ValueError(f"Non-finite field: {name}, {group}/{key}, {tag}")

    for group in ("conserved", "primitive"):
        fields_by_model = {name: groups[group] for name, groups in fields.items()}
        ref_fields = fields_by_model[reference_name]
        line_limits = {key: contour_limits[key] if contour_limits is not None
                       else merged_field_limit(fields_by_model, key) for key in ref_fields}
        shared_limits = None
        if args.share_ref_colorbar:
            shared_limits = {key: (float(value.min()), float(value.max()))
                             for key, value in ref_fields.items()}
        elif args.shared_color_scale:
            shared_limits = {key: merged_field_limit(fields_by_model, key) for key in ref_fields}

        for name, values in fields_by_model.items():
            save_state_panel(os.path.join(args.outdir, f"{group}_{name}_{tag}.pdf"),
                             values, limits=shared_limits)
            for key, field in values.items():
                lo, hi = shared_limits[key] if shared_limits is not None else (None, None)
                save_single_field(os.path.join(args.outdir, f"{group}_{key}_{name}_{tag}.pdf"),
                                  field, label=field_math_label(key), vmin=lo, vmax=hi)
                save_single_contour(
                    os.path.join(args.outdir, f"contour_{group}_{key}_{name}_{tag}.pdf"),
                    field, limits=line_limits[key], levels=args.contour_levels,
                )
                if name != reference_name:
                    file_key = "cons_rho" if group == "conserved" and key == "rho" else key
                    save_error_map(os.path.join(args.outdir, f"error_{file_key}_{name}_{tag}.pdf"),
                                   np.abs(field - ref_fields[key]), key=key)
        for key in ref_fields:
            save_contour_comparison_panel(
                os.path.join(args.outdir, f"contour_{group}_{key}_compare_{tag}.pdf"),
                fields_by_model, key=key, levels=args.contour_levels, limits=line_limits[key],
            )


def _weno_cache_candidates(cache_dir: Path, stem: str) -> list[Path]:
    primary = cache_dir / f"{stem}.npz"
    variants = []
    if cache_dir.is_dir():
        for path in cache_dir.glob(f"{stem}_v*.npz"):
            match = re.fullmatch(rf"{re.escape(stem)}_v([0-9]+)", path.stem)
            if match is not None:
                variants.append((int(match.group(1)), path))
    variants.sort()
    return [primary, *(path for _, path in variants)]


def _next_weno_cache_path(cache_dir: Path, stem: str) -> Path:
    primary = cache_dir / f"{stem}.npz"
    if not primary.exists():
        return primary
    idx = 2
    while (cache_dir / f"{stem}_v{idx}.npz").exists():
        idx += 1
    return cache_dir / f"{stem}_v{idx}.npz"


def load_weno_final_cache(
    path: Path,
    metadata: dict,
    initial_state: np.ndarray,
    *,
    nx: int,
    ny: int,
) -> tuple[np.ndarray | None, str]:
    if not path.is_file():
        return None, "missing"
    try:
        with np.load(path, allow_pickle=False) as saved:
            saved_meta = json.loads(str(saved["metadata"].item()))
            if "initial_state" not in saved or "final_state" not in saved:
                raise ValueError("missing cache arrays")
            saved_initial = saved["initial_state"]
            final = saved["final_state"]
            if (
                saved_initial.shape != (4, ny, nx)
                or saved_initial.dtype != np.float64
                or final.shape != (4, ny, nx)
                or final.dtype != np.float64
                or not np.isfinite(final).all()
            ):
                raise ValueError("invalid cache array shape or dtype")
            if saved_meta != metadata or not np.array_equal(saved_initial, initial_state):
                return None, "mismatch"
    except (OSError, ValueError, TypeError, KeyError, EOFError, BadZipFile):
        print(f"[weno cache] invalid: {path}", flush=True)
        return None, "invalid"
    print(f"[weno cache] hit: {path}; skipping rollout", flush=True)
    return final.copy(), "hit"


def save_weno_final_cache(
    path: Path,
    initial_state: np.ndarray,
    final: np.ndarray,
    metadata_json: str,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=path.parent,
            prefix=f".{path.stem}_",
            suffix=".tmp",
            delete=False,
        ) as temporary:
            temporary_path = Path(temporary.name)
            np.savez_compressed(
                temporary,
                initial_state=initial_state,
                final_state=final,
                metadata=np.array(metadata_json),
            )
            temporary.flush()
            os.fsync(temporary.fileno())
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
    print(f"[weno cache] saved: {path}", flush=True)


def rollout_weno_cached(
    args,
    initial: np.ndarray,
    *,
    label: str,
    steps: int,
    dt: float,
    dx: float,
    dy: float,
    gamma: float,
    boundary: str,
    cfl: float,
    reconstruction: str,
    solver_module=None,
    single_interval: bool = False,
) -> np.ndarray:
    if solver_module is None:
        from dataset import data_periodic as solver_module

    final = np.asarray(initial, dtype=np.float64)
    if final.ndim != 3 or final.shape[0] != 4 or not np.isfinite(final).all():
        raise ValueError("WENO initial state must be a finite array with shape (4, ny, nx).")
    initial_state = np.array(final, dtype=np.float64, copy=True)
    ny, nx = final.shape[1:]
    metadata = {
        "format_version": 2,
        "solver_version": WENO_CACHE_SOLVER_VERSION,
        "nx": nx,
        "ny": ny,
        "gamma": float(gamma),
        "boundary": boundary,
        "steps": int(steps),
        "frame_dt": float(dt),
        "cfl": float(cfl),
        "reconstruction": reconstruction,
        "WENOtype": "WENO-Z",
        "dtype": "float64",
        "line_batch_size": int(args.weno_line_batch_size),
    }
    if dx != 1.0 / nx or dy != 1.0 / ny:
        metadata.update(dx=float(dx), dy=float(dy))
    if single_interval:
        metadata["snapshot_dt"] = float(steps * dt)
    metadata_json = json.dumps(metadata, sort_keys=True, separators=(",", ":"), allow_nan=False)
    grid_label = str(nx) if nx == ny else f"{nx}x{ny}"
    cache_dir = Path(args.weno_cache_dir).expanduser().resolve()
    stem = f"{label}_weno{grid_label}_steps{steps}"

    matched_path = None
    for candidate in _weno_cache_candidates(cache_dir, stem):
        cached, status = load_weno_final_cache(candidate, metadata, initial_state, nx=nx, ny=ny)
        if status == "hit":
            if not args.recompute_weno:
                return cached
            matched_path = candidate
            break

    reason = "forced recomputation" if args.recompute_weno else "miss"
    print(f"[weno cache] {reason}: {cache_dir / f'{stem}.npz'}", flush=True)
    solver = solver_module.build_euler2d_solver(
        gamma=gamma,
        bc=boundary,
        reconstruction=reconstruction,
        WENOtype="WENO-Z",
        verbose=not args.weno_quiet,
        line_batch_size=args.weno_line_batch_size,
    )
    print(f"[weno{grid_label}] grid={nx}x{ny}, steps={steps}, dt={dt:g}, final_t={steps * dt:g}", flush=True)
    # Advance one snapshot interval at a time to bound peak memory.
    snapshot_dt = steps * dt if single_interval else dt
    for step in range(1 if single_interval else steps):
        final = solver.solve_snapshots(
            final,
            dx,
            dy,
            dt_snap=snapshot_dt,
            n_snaps=2,
            cfl=cfl,
            log_ic_state=step == 0,
            time_offset=step * snapshot_dt,
        )[-1]
    if final.shape != (4, ny, nx) or not np.isfinite(final).all():
        raise ValueError(f"Invalid WENO final state on grid {nx}x{ny}; cache was not saved.")
    cache_dir.mkdir(parents=True, exist_ok=True)
    lock_path = cache_dir / f".{stem}.lock"
    with lock_path.open("a+") as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        target_path = matched_path
        invalid_path = None
        if target_path is None:
            for candidate in _weno_cache_candidates(cache_dir, stem):
                _, status = load_weno_final_cache(candidate, metadata, initial_state, nx=nx, ny=ny)
                if status == "hit":
                    target_path = candidate
                    break
                if status == "invalid" and invalid_path is None:
                    invalid_path = candidate
        path = target_path or invalid_path or _next_weno_cache_path(cache_dir, stem)
        save_weno_final_cache(path, initial_state, final, metadata_json)
    return final


def rollout_demo_weno512(args, *, steps: int, dt: float) -> np.ndarray:
    from dataset.data_periodic import downsample_conserved2d, enforce_physical_euler2d

    initial, scale = make_demo_state(args, nx=WENO_DEMO_SIZE, ny=WENO_DEMO_SIZE)
    # Match eval_periodic_time's float32 initial state followed by float64 WENO.
    initial = enforce_physical_euler2d(initial.astype(np.float32).astype(np.float64), gamma=1.4)
    final = rollout_weno_cached(
        args, initial, label=args.demo, steps=steps, dt=dt, gamma=1.4, boundary="periodic",
        dx=1.0 / WENO_DEMO_SIZE, dy=1.0 / WENO_DEMO_SIZE,
        cfl=0.45 if args.weno_cfl is None else args.weno_cfl,
        reconstruction=args.weno_reconstruction or "component",
    )
    # Average conserved channels before converting to primitive fields, matching
    # the WENO512 reference used by eval_periodic_time's plots and error maps.
    final = downsample_conserved2d(final, WENO_DEMO_SIZE // args.demo_ny,
                                  WENO_DEMO_SIZE // args.demo_nx)
    return final / scale


def load_reference_frames(args, indices: np.ndarray, steps: int) -> dict[int, np.ndarray]:
    path = resolve_input_path(args.test_path or os.path.join(args.data_dir, args.test_name))
    item = torch.load(path, map_location="cpu", mmap=True)
    frames = {}
    for idx in indices:
        if "states" in item:
            states = item["states"]
            state = states[int(idx), steps] if states.ndim == 5 else states[steps]
        else:
            trajectory = torch.load(path.parent / item["trajectory_files"][int(idx)],
                                    map_location="cpu", mmap=True)["states"]
            state = trajectory[0, steps] if trajectory.ndim == 5 else trajectory[steps]
        frames[int(idx)] = state.numpy().astype(np.float64)
    return frames


def run_dataset(args, device: torch.device) -> None:
    initial, meta, indices, available_steps = load_rollout_inputs(args)
    dt = float(meta["dt"])
    steps = rollout_length(args, dt, available_steps)
    references = load_reference_frames(args, indices, steps)
    gamma = float(meta.get("gamma", 1.4))
    cfl = float(meta.get("cfl", 0.4) if args.weno_cfl is None else args.weno_cfl)
    reconstruction = args.weno_reconstruction or str(meta.get("reconstruction", "component"))
    predictions = {int(idx): {} for idx in indices}
    print(f"[rollout] steps={steps}, dt={dt:g}, final_t={steps * dt:g}, reference=saved dataset")
    for name, model in iter_models(args, device, load_model, default_fno=DEFAULT_FNO_CKPT):
        with torch.inference_mode():
            for idx, u0 in zip(indices, initial):
                pred = rollout_step_model(model, u0, n_steps=steps, dt=dt, device=device,
                                          dtype=torch.float32, pin_memory=device.type == "cuda")
                predictions[int(idx)][name] = pred[-1]
        del model
    for idx, u0 in zip(indices, initial):
        idx = int(idx)
        ny, nx = u0.shape[-2:]
        coarse = rollout_weno_cached(
            args, u0.cpu().numpy(), label=f"sample_idx{idx:06d}", steps=steps, dt=dt,
            dx=float(meta.get("dx", 1.0 / nx)), dy=float(meta.get("dy", 1.0 / ny)),
            gamma=gamma, boundary=str(meta.get("boundary", "periodic")),
            cfl=cfl, reconstruction=reconstruction,
        )
        grid_label = str(nx) if nx == ny else f"{nx}x{ny}"
        preds = {f"weno{grid_label}": coarse, **predictions[idx]}
        sample = f"sample_idx{idx:06d}" if args.sample_seed is None else f"sample_seed{args.sample_seed}_idx{idx:06d}"
        save_periodic_plots(args, references[idx], preds, gamma=gamma,
                            tag=f"{sample}_steps{steps}")


def run_demo(args, device: torch.device) -> None:
    dt = args.demo_frame_dt
    if not np.isfinite(args.demo_T) or args.demo_T <= 0:
        raise ValueError("--demo_T must be finite and positive.")
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("--demo_frame_dt must be finite and positive.")
    steps = rollout_length(args, dt, int(round(args.demo_T / dt)))
    initial, scale = make_demo_state(args)
    if WENO_DEMO_SIZE % args.demo_nx or WENO_DEMO_SIZE % args.demo_ny:
        raise ValueError("Demo model grid dimensions must divide the 512x512 WENO reference grid.")
    u0 = torch.from_numpy(initial.astype(np.float32))
    demo_label = args.demo
    print(f"[demo] periodic {demo_label}, grid={args.demo_nx}x{args.demo_ny}, "
          f"steps={steps}, dt={dt:g}, final_t={steps * dt:g}, rhop_scale={scale:g}")
    predictions = {}
    for name, model in iter_models(args, device, load_model, default_fno=DEFAULT_FNO_CKPT):
        with torch.inference_mode():
            pred = rollout_step_model(model, u0, n_steps=steps, dt=dt, device=device,
                                      dtype=torch.float32, pin_memory=device.type == "cuda")
        # A common rho,p scaling multiplies every conserved channel by scale.
        predictions[name] = pred[-1].astype(np.float64) / scale
        del model
    reference = rollout_demo_weno512(args, steps=steps, dt=dt)
    contour_limits = legacy_riemann_contour_limits(args.demo, steps * dt)
    if contour_limits is None:
        groups = state_to_fields(reference, {"gamma": 1.4})
        contour_limits = {key: (float(field.min()), float(field.max()))
                          for fields in groups.values() for key, field in fields.items()}
        print(f"[contour] no old preset at t={steps * dt:g}; using WENO512 reference ranges")
    else:
        print(f"[contour] old {LEGACY_RIEMANN_IDS[args.demo]} -> {args.demo}, t={steps * dt:g}, "
              f"levels={args.contour_levels}")
    save_periodic_plots(args, reference, predictions, gamma=1.4,
                        tag=f"demo_{demo_label}_steps{steps}", reference_name="weno512",
                        contour_limits=contour_limits)


def build_argparser():
    ap = rollout_argparser(
        description=__doc__, ckpt=DEFAULT_HYBRID_CKPT, ckpt_fno=DEFAULT_FNO_CKPT,
        test_name=DEFAULT_TEST_NAME, outdir="eval_euler2d_periodic_neural_out",
    )
    ap.add_argument("--demo", "--demo_riemann", dest="demo", choices=sorted(RIEMANN_DEMO_CONFIGS))
    ap.add_argument("--demo_nx", type=int, default=256)
    ap.add_argument("--demo_ny", type=int, default=256)
    ap.add_argument("--demo_frame_dt", type=float, default=1e-2)
    ap.add_argument("--demo_T", type=float, default=1.0)
    ap.add_argument("--demo_split_x", type=float, default=0.5)
    ap.add_argument("--demo_split_y", type=float, default=0.5)
    ap.add_argument("--no_demo_scale", action="store_true")
    ap.add_argument("--share_ref_colorbar", action="store_true",
                    help="Use the saved-data or WENO512 reference limits for field colormaps.")
    ap.add_argument("--weno_cfl", type=float, default=None,
                    help="WENO CFL; defaults to dataset metadata or 0.45 for Riemann demos.")
    ap.add_argument("--weno_reconstruction", choices=("component", "characteristic"), default=None,
                    help="Defaults to dataset metadata or component reconstruction for Riemann demos.")
    ap.add_argument("--weno_line_batch_size", type=int, default=16)
    ap.add_argument("--weno_quiet", action="store_true", help="Disable WENO substep logging.")
    ap.add_argument("--weno_cache_dir", default=DEFAULT_WENO_CACHE_DIR,
                    help="Directory for reusable native WENO final states (independent of --outdir).")
    ap.add_argument("--recompute_weno", action="store_true", help="Recompute and replace matching WENO caches.")
    for quadrant in ("ul", "ur", "ll", "lr"):
        ap.add_argument(f"--demo_state_{quadrant}", type=float, nargs=4, metavar=("RHO", "U", "V", "P"))
    return ap


def main() -> None:
    args = build_argparser().parse_args()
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
        run_dataset(args, device)
    print(f"Saved outputs to: {args.outdir}")


if __name__ == "__main__":
    main()
