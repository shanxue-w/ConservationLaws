"""Benchmark compiled periodic 2D Euler LGNO, FNO, and WENO-Z runtime (B=1).

    python benchmark_lgno_weno_time.py --T 0.4 --repeats 3

Times fused, torch.compile(mode='max-autotune') LGNO/FNO rollouts alongside
compiled WENO-Z across precisions, and reports final conserved relative L1
error against a cached refined FP64 WENO-Z reference.
"""

import argparse
import gc
import math
from pathlib import Path
import statistics
import time

import torch
import torch._inductor.config as inductor_config
import gpu_weno_riemann_time as weno
from profile_lgno import (build_model, is_oom, layout_optimization,
                          rollout, set_tf32, write_csv)
from conslaw.checkpoints import load_hybrid_dt_step_2d
from conslaw.fused import fuse_fno_dt_step_2d


def reference_state(args, nx, ny, device):
    factor = args.reference_factor
    fine_nx, fine_ny = nx * factor, ny * factor
    config = dict(nx=fine_nx, ny=fine_ny, case=args.case, final_time=args.T,
                  cfl=args.cfl, gamma=1.4, boundary="periodic", precision="float64",
                  solver="gpu_weno_riemann_time")
    path = args.reference_cache or args.outdir / "reference_weno_fp64.pt"
    cached = torch.load(path, map_location="cpu") if path.is_file() else None
    if cached is not None and cached.get("config") == config:
        fine = cached["final"]
        print(f"[reference] cache hit: {path}", flush=True)
    else:
        if args.reference_cache is not None and cached is not None:
            raise ValueError("Reference cache settings differ; use a matching cache or another outdir.")
        print(f"[reference] FP64 WENO-Z, {fine_nx}x{fine_ny}, T={args.T} (outside timing)", flush=True)
        initial = weno.make_riemann_state(args.case, nx=fine_nx, ny=fine_ny,
                                          device=device, dtype=torch.float64)
        fine, count = weno.solve_final(initial, dx=1 / fine_nx, dy=1 / fine_ny,
                                       final_time=args.T, cfl=args.cfl)
        fine = fine.cpu()
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(dict(config=config, final=fine, updates=count), path)
    if fine.dtype != torch.float64 or fine.shape != (4, fine_ny, fine_nx) or not torch.isfinite(fine).all():
        raise ValueError("Invalid FP64 WENO reference.")
    reference = fine.reshape(4, ny, factor, nx, factor).mean(dim=(2, 4))
    initial_fine = weno.make_riemann_state(args.case, nx=fine_nx, ny=fine_ny,
                                          device=torch.device("cpu"), dtype=torch.float64)
    initial_coarse = weno.make_riemann_state(args.case, nx=nx, ny=ny,
                                            device=torch.device("cpu"), dtype=torch.float64)
    torch.testing.assert_close(initial_fine.reshape(4, ny, factor, nx, factor).mean(dim=(2, 4)),
                               initial_coarse, rtol=0, atol=1e-14)
    return reference, path


def time_configuration(args, method, precision, nx, ny, dt, steps, device, reference):
    dtype = torch.float64 if precision == "fp64" else torch.float32
    tf32 = precision == "tf32"
    set_tf32(tf32)
    layout = layout_optimization(str(dtype).split(".")[-1], tf32, args.layout_default)
    inductor_config.layout_optimization = layout
    print(f"[compile-start] {method} {precision}, mode={args.compile_mode}, "
          f"layout_optimization={layout}, conv_backends={inductor_config.max_autotune_conv_backends}",
          flush=True)
    original_rhs = weno.euler_rhs
    try:
        u0 = weno.make_riemann_state(args.case, nx=nx, ny=ny, device=device, dtype=dtype)
        if method in ("LGNO", "FNO"):
            if method == "LGNO":
                model = build_model(args, "fused", dtype, True, device)
            else:
                model, saved = load_hybrid_dt_step_2d(str(args.ckpt_fno), device="cpu")
                if (saved.get("bc", saved.get("args", {}).get("bc")) != "periodic"
                        or int(saved["nx"]) != nx or int(saved["ny"]) != ny
                        or not math.isclose(float(saved["dt"]), dt)
                        or not math.isclose(float(saved["dx"]), 1 / nx)
                        or not math.isclose(float(saved["dy"]), 1 / ny)):
                    raise ValueError("FNO must match the periodic LGNO grid and dt.")
                model = fuse_fno_dt_step_2d(model.to(device=device, dtype=dtype).eval())
                torch.compiler.reset()
                model = torch.compile(model, mode=args.compile_mode, fullgraph=False, dynamic=False)
            u0 = u0.permute(1, 2, 0).unsqueeze(0).contiguous()
            dt_tensor = torch.full((1,), dt, device=device, dtype=dtype)

            def evolve(warmup=False):
                count = min(steps, 5) if warmup else steps
                return rollout(model, u0, dt_tensor, count, True), count
        else:
            compiled_rhs = torch.compile(original_rhs, mode=args.compile_mode,
                                         fullgraph=True, dynamic=False)

            def marked_rhs(*positional, **keywords):
                torch.compiler.cudagraph_mark_step_begin()
                return compiled_rhs(*positional, **keywords)

            weno.euler_rhs = marked_rhs

            def evolve(warmup=False):
                return weno.solve_final(u0, dx=1 / nx, dy=1 / ny, cfl=args.cfl,
                                        final_time=min(args.T, 0.002) if warmup else args.T)

        torch.cuda.synchronize(device)
        print(f"[warmup-start] {method} {precision}", flush=True)
        start = time.perf_counter()
        evolve(warmup=True)
        torch.cuda.synchronize(device)
        warmup_seconds = time.perf_counter() - start
        print(f"[warmup] {method} {precision}: {warmup_seconds:.3f}s", flush=True)
        torch.cuda.reset_peak_memory_stats(device)
        durations, counts = [], []
        for repeat in range(args.repeats):
            torch.cuda.synchronize(device)
            start = time.perf_counter()
            final, count = evolve()
            torch.cuda.synchronize(device)
            durations.append(time.perf_counter() - start)
            counts.append(count)
            print(f"[time] {method} {precision}, {repeat + 1}/{args.repeats}: "
                  f"sample={durations[-1]:.6f}s", flush=True)
        if not torch.isfinite(final).all().item():
            raise FloatingPointError(f"Non-finite output: {method} {precision}")
        prediction = final[0].permute(2, 0, 1) if method in ("LGNO", "FNO") else final
        prediction = prediction.detach().cpu().double()
        if prediction.shape != reference.shape:
            raise ValueError("Prediction/reference conserved-state shapes differ.")
        rel_l1 = float((prediction - reference).abs().sum() / reference.abs().sum().clamp_min(1e-30))
        print(f"[accuracy] {method} {precision}: conserved rel L1={rel_l1:.6e}", flush=True)
        return (durations, counts, warmup_seconds, torch.cuda.max_memory_allocated(device) / 2**20,
                layout, rel_l1)
    finally:
        weno.euler_rhs = original_rhs


@torch.inference_mode()
def main():
    root = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--T", type=float, default=0.4)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--neural_precisions", "--lgno_precisions", nargs="+", choices=("tf32", "fp32", "fp64"),
                    help="Precision modes for both LGNO and FNO.",
                    default=["tf32", "fp32", "fp64"])
    ap.add_argument("--weno_precisions", nargs="+", choices=("fp32", "fp64"), default=["fp32", "fp64"])
    ap.add_argument("--methods", nargs="+", choices=("LGNO", "FNO", "WENO-Z"), default=["LGNO", "FNO", "WENO-Z"])
    ap.add_argument("--case", choices=weno.RIEMANN_DEMO_CONFIGS, default="riemann_01")
    ap.add_argument("--cfl", type=float, default=0.4)
    ap.add_argument("--ckpt", type=Path, default=root / "checkpoints/euler2d_hybrid_periodic_dt_hf_fix_1e-3.pt")
    ap.add_argument("--ckpt_fno", type=Path, default=root / "checkpoints/euler2d_fno_periodic_dt_hf_fix_1e-3.pt")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--conv_backends", default=None, help="Same override as profile_lgno.py, e.g. ATEN.")
    ap.add_argument("--reference_factor", type=int, default=2, help="FP64 reference grid refinement factor.")
    ap.add_argument("--reference_cache", type=Path, default=None, help="Reuse a matching FP64 reference cache.")
    ap.add_argument("--outdir", type=Path, default=root / "lgno_weno_time_out")
    args = ap.parse_args()
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("An accessible CUDA GPU is required.")
    if (not math.isfinite(args.T) or not math.isfinite(args.cfl)
            or min(args.T, args.cfl, args.repeats) <= 0):
        ap.error("T, CFL and repeats must be finite and positive.")
    if args.reference_factor < 2:
        ap.error("reference_factor must be at least 2.")
    if device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    torch.cuda.set_device(device)
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = True
    args.compile_mode = "max-autotune"
    args.layout_default = inductor_config.layout_optimization
    if args.conv_backends is not None:
        inductor_config.max_autotune_conv_backends = args.conv_backends
    saved = torch.load(args.ckpt, map_location="cpu", mmap=True)
    if saved.get("bc", saved.get("args", {}).get("bc")) != "periodic":
        raise ValueError("A periodic LGNO checkpoint is required.")
    nx, ny, dt = int(saved["nx"]), int(saved["ny"]), float(saved["dt"])
    del saved
    steps = round(args.T / dt)
    if steps < 1 or not math.isclose(steps * dt, args.T, rel_tol=0, abs_tol=1e-10):
        ap.error("T must be a positive multiple of checkpoint dt.")
    args.outdir.mkdir(parents=True, exist_ok=True)
    gpu = torch.cuda.get_device_name(device)
    print(f"[config] {gpu}, {nx}x{ny}, T={args.T}, B=1, repeats={args.repeats}; "
          f"LGNO/FNO=fused+compiled, compile_mode={args.compile_mode}", flush=True)
    print(f"[environment] torch={torch.__version__}, CUDA={torch.version.cuda}, "
          f"cuDNN={torch.backends.cudnn.version()}, SMs={torch.cuda.get_device_properties(device).multi_processor_count}",
          flush=True)
    set_tf32(False)
    reference, reference_path = reference_state(args, nx, ny, device)
    configurations = [(method, p) for method in ("LGNO", "FNO") for p in args.neural_precisions]
    configurations += [("WENO-Z", p) for p in args.weno_precisions]
    summaries, raw = [], []
    for method, precision in configurations:
        if method not in args.methods:
            continue
        neural = method in ("LGNO", "FNO")
        checkpoint = args.ckpt if method == "LGNO" else args.ckpt_fno
        row = dict(method=method, precision=precision, batch=1, status="ok", gpu=gpu,
                   tensor_dtype="float64" if precision == "fp64" else "float32",
                   torch_version=str(torch.__version__), nx=nx, ny=ny, final_time=args.T,
                   case=args.case, cfl=args.cfl, neural_dt=dt if neural else "",
                   checkpoint=str(checkpoint.resolve()) if neural else "",
                   implementation="fused" if neural else "",
                   compiled_scope="model" if neural else "RHS", compile_mode=args.compile_mode,
                   cuda_graphs=True,
                   cfl_mode="" if neural else "adaptive",
                   conv_backends=inductor_config.max_autotune_conv_backends,
                   tf32=precision == "tf32", repeats=args.repeats, layout_optimization="",
                   reference_nx=nx * args.reference_factor, reference_ny=ny * args.reference_factor,
                   reference_cache=str(reference_path.resolve()), rel_l1_conserved="",
                   mean_seconds_per_sample="",
                   std_seconds_per_sample="", mean_updates="", warmup_seconds="", peak_MiB="", error="")
        try:
            durations, counts, warmup, peak, layout, rel_l1 = time_configuration(
                args, method, precision, nx, ny, dt, steps, device, reference)
            row.update(mean_seconds_per_sample=statistics.mean(durations),
                       std_seconds_per_sample=statistics.pstdev(durations),
                       mean_updates=statistics.mean(counts), warmup_seconds=warmup,
                       peak_MiB=peak, layout_optimization=layout, rel_l1_conserved=rel_l1)
            raw.extend(dict(method=method, precision=precision, repeat=i + 1,
                            seconds_per_sample=seconds,
                            updates=counts[i]) for i, seconds in enumerate(durations))
        except Exception as exc:
            if not is_oom(exc):
                raise
            row.update(status="OOM", error=str(exc).splitlines()[0])
            print(f"[OOM] {method} {precision}", flush=True)
        finally:
            torch.compiler.reset()
            gc.collect()
            torch.cuda.empty_cache()
        summaries.append(row)
        write_csv(args.outdir / "timings.csv", summaries)
        write_csv(args.outdir / "repeats.csv", raw)
    inductor_config.layout_optimization = args.layout_default
    set_tf32(False)
    print(f"Saved {args.outdir / 'timings.csv'}", flush=True)


if __name__ == "__main__":
    main()
