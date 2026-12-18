"""Profile periodic Euler2D LGNO inference on GPU (reference vs fused).

Times rollouts and records per-kernel / per-op GPU times across batch sizes,
precisions, TF32, and eager/compiled modes, along with cuFFT and convolution
microbenchmarks. Writes <outdir>/report.md, CSV tables, and optional traces.
"""

from __future__ import annotations

import argparse
import csv
import gc
import math
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

import torch
import torch._inductor.config as inductor_config
import torch.nn.functional as F
from torch.autograd import DeviceType
from torch.profiler import ProfilerActivity, profile

SCRIPT_DIR = Path(__file__).resolve().parent
SRC_DIR = SCRIPT_DIR.parent / "src"
sys.path.insert(0, str(SRC_DIR))

from conslaw.checkpoints import load_hybrid_dt_step_2d
from conslaw.fused import fuse_hybrid_dt_step_2d
from gpu_weno_riemann_time import make_riemann_state


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def set_tf32(enabled: bool) -> None:
    torch.set_float32_matmul_precision("high" if enabled else "highest")
    torch.backends.cuda.matmul.allow_tf32 = enabled
    torch.backends.cudnn.allow_tf32 = enabled


def layout_optimization(precision: str, tf32: bool, default: bool) -> bool:
    """
    Inductor's layout optimization runs convolutions channels-last. In FP32 without TF32
    that keeps cuDNN off its FFT algorithm for the LGNO's 7x7 convolutions (about 2x
    slower at batch 1 and 10x at batch 64 on A100), so compile those runs in NCHW.
    """
    return default and not (precision == "float32" and not tf32)


def md_table(rows: list[dict]) -> str:
    if not rows:
        return "_none_\n"
    keys = list(rows[0])
    lines = ["| " + " | ".join(keys) + " |", "|" + "---|" * len(keys)]
    for row in rows:
        lines.append("| " + " | ".join(str(row[k]).replace("|", "\\|") for k in keys) + " |")
    return "\n".join(lines) + "\n"


def environment(device: torch.device) -> dict:
    props = torch.cuda.get_device_properties(device)
    try:
        smi = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version,clocks.max.sm,power.limit,persistence_mode",
             "--format=csv,noheader"], capture_output=True, text=True, timeout=10).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        smi = "unavailable"
    try:
        import triton
        triton_version = triton.__version__
    except ImportError:
        triton_version = "none"
    env = {
        "gpu": props.name,
        "compute_capability": f"{props.major}.{props.minor}",
        "sm_count": props.multi_processor_count,
        "memory_GiB": round(props.total_memory / 2**30, 1),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "triton": triton_version,
        "nvidia_smi(driver,max_sm_clock,power_limit,persistence)": smi,
    }
    return env


def build_model(args, impl: str, dtype: torch.dtype, compiled: bool, device: torch.device):
    model, saved = load_hybrid_dt_step_2d(str(args.ckpt), device="cpu")
    if saved.get("bc", saved.get("args", {}).get("bc")) != "periodic":
        raise ValueError("Use a periodic Euler2D LGNO checkpoint.")
    model = model.to(device=device, dtype=dtype).eval()
    if impl == "fused":
        model = fuse_hybrid_dt_step_2d(model)
    if compiled:
        torch.compiler.reset()
        model = torch.compile(model, mode=args.compile_mode, fullgraph=False, dynamic=False)
    return model


def initial_batch(cases: list[str], batch: int, nx: int, ny: int, device: torch.device,
                  dtype: torch.dtype) -> torch.Tensor:
    """Return (B, Ny, Nx, 4) batch starting from cases[i % len(cases)]."""
    states = {case: make_riemann_state(case, nx=nx, ny=ny, device=device, dtype=dtype).permute(1, 2, 0)
              for case in cases[:batch]}
    return torch.stack([states[cases[i % len(cases)]] for i in range(batch)]).contiguous()


def is_oom(exc: BaseException) -> bool:
    text = str(exc)
    return isinstance(exc, torch.cuda.OutOfMemoryError) or "out of memory" in text or "CUFFT_ALLOC_FAILED" in text


def rollout(model, u0: torch.Tensor, dt: torch.Tensor, steps: int, compiled: bool) -> torch.Tensor:
    state = u0.clone()
    for _ in range(steps):
        if compiled:
            torch.compiler.cudagraph_mark_step_begin()
        state = model(state, dt).clone()
    return state


def short(name: str, limit: int = 140) -> str:
    return name if len(name) <= limit else name[:limit] + "..."


def is_annotation(event) -> bool:
    """Filter GPU-side wrapper annotations (e.g. Inductor CompiledFxGraph ranges)."""
    return getattr(event, "is_user_annotation", False) or event.key.startswith("## ")


def self_gpu_us(event) -> float:
    """Self GPU time in microseconds (self_cuda_time_total before PyTorch 2.4)."""
    return getattr(event, "self_device_time_total", None) or getattr(event, "self_cuda_time_total", 0.0)


def profile_tables(prof, steps: int, label: str, top_kernels: int, top_ops: int):
    events = prof.key_averages()
    kernels = sorted((e for e in events if e.device_type == DeviceType.CUDA and self_gpu_us(e) > 0
                      and not is_annotation(e)), key=lambda e: -self_gpu_us(e))
    ops = sorted((e for e in events if e.device_type == DeviceType.CPU and self_gpu_us(e) > 0),
                 key=lambda e: -self_gpu_us(e))
    total = sum(self_gpu_us(e) for e in kernels)
    kernel_rows = [dict(config=label, rank=i + 1, ms_per_step=round(self_gpu_us(e) / steps / 1e3, 4),
                        pct=round(100 * self_gpu_us(e) / total, 2), calls_per_step=e.count / steps,
                        kernel=short(e.key))
                   for i, e in enumerate(kernels[:top_kernels])]
    op_rows = [dict(config=label, rank=i + 1, ms_per_step=round(self_gpu_us(e) / steps / 1e3, 4),
                    pct=round(100 * self_gpu_us(e) / total, 2), calls_per_step=e.count / steps,
                    op=short(e.key))
               for i, e in enumerate(ops[:top_ops])]
    return total / steps / 1e3, kernel_rows, op_rows


def relative_l1(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.double(), b.double()
    return float((a - b).abs().sum() / b.abs().sum().clamp_min(1e-300))


def time_fn(fn, repeats: int = 20) -> float:
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(repeats):
        fn()
    torch.cuda.synchronize()
    return 1e3 * (time.perf_counter() - start) / repeats


def cufft_batch_check(device: torch.device) -> list[dict]:
    """Compare FP32 vs FP64 irfftn on a 256x256 non-Hermitian ky=0 low-mode spectrum."""
    H = W = 256
    m = 24
    rows = []
    for batch in (1, 8, 16, 32, 64, 128, 256):
        gen = torch.Generator(device=device).manual_seed(0)
        spec = torch.zeros(batch, H, W // 2 + 1, dtype=torch.complex128, device=device)
        spec[:, :m, :m] = torch.randn(batch, m, m, dtype=torch.complex128, device=device, generator=gen)
        spec[:, -m:, :m] = torch.randn(batch, m, m, dtype=torch.complex128, device=device, generator=gen)
        y64 = torch.fft.irfftn(spec, s=(H, W))
        y32 = torch.fft.irfftn(spec.to(torch.complex64), s=(H, W)).double()
        nyquist = torch.fft.rfft2(y32)[..., -1].abs().square().sum() / torch.fft.rfft2(y32).abs().square().sum()
        rows.append(dict(batch=batch, fp32_vs_fp64_max_rel=f"{float((y32 - y64).abs().max() / y64.abs().max()):.1e}",
                         fp32_nyquist_energy_fraction=f"{float(nyquist):.1e}"))
    return rows


def tiled_fft_conv(x: torch.Tensor, w_hat: torch.Tensor, tile: int, k: int) -> torch.Tensor:
    """Circular k x k cross-correlation (no bias) via overlap-save FFT on tile x tile blocks."""
    B, C, H, W = x.shape
    p = k // 2
    valid = tile - k + 1
    nh, nw = -(-H // valid), -(-W // valid)
    xp = F.pad(x, (p, (nw - 1) * valid + tile - W - p, p, (nh - 1) * valid + tile - H - p), mode="circular")
    tiles = xp.unfold(2, tile, valid).unfold(3, tile, valid)
    nf = tile * (tile // 2 + 1)
    xf = torch.fft.rfft2(tiles).permute(4, 5, 1, 0, 2, 3).reshape(nf, C, B * nh * nw)
    yf = torch.matmul(w_hat, xf)
    Co = yf.shape[1]
    yf = yf.reshape(tile, tile // 2 + 1, Co, B, nh, nw).permute(3, 2, 4, 5, 0, 1)
    y = torch.fft.irfft2(yf, s=(tile, tile))[..., k - 1:, k - 1:]
    return y.permute(0, 1, 2, 4, 3, 5).reshape(B, Co, nh * valid, nw * valid)[..., :H, :W]


def tiled_fft_weight(w: torch.Tensor, tile: int) -> torch.Tensor:
    Co, C, k, _ = w.shape
    padded = w.new_zeros(Co, C, tile, tile)
    padded[:, :, :k, :k] = w.flip(-1, -2)
    return torch.fft.rfft2(padded).permute(2, 3, 0, 1).reshape(tile * (tile // 2 + 1), Co, C).contiguous()


def conv_microbenchmarks(device: torch.device, width: int, kernel: int, n: int) -> list[dict]:
    """1x1 and k x k circular convolutions as in one LGNO layer, against an FP64 cuDNN result."""
    rows = []
    gen = torch.Generator(device=device).manual_seed(0)
    one_by_one = ((width, width), (width, 2 * width), (2 * width, width), (4 * width, width))
    x1 = {cin: torch.randn(1, cin, n, n, device=device, dtype=torch.float64, generator=gen) for cin, _ in one_by_one}
    w1 = {s: torch.randn(s[1], s[0], 1, 1, device=device, dtype=torch.float64, generator=gen) / math.sqrt(s[0])
          for s in one_by_one}
    xk = torch.randn(1, width, n // 2, n // 2, device=device, dtype=torch.float64, generator=gen)
    wk = torch.randn(width, width, kernel, kernel, device=device, dtype=torch.float64, generator=gen) / (kernel * math.sqrt(width))
    pad = kernel // 2
    for precision, tf32 in (("float32", False), ("float32", True), ("float64", False)):
        set_tf32(tf32)
        dtype = getattr(torch, precision)
        tag = f"{precision}, TF32 {'on' if tf32 else 'off'}"
        for cin, cout in one_by_one:
            x64, w64 = x1[cin], w1[(cin, cout)]
            ref = F.conv2d(x64, w64)
            x, w = x64.to(dtype), w64.to(dtype)
            xcl = x.contiguous(memory_format=torch.channels_last)
            wcl = w.contiguous(memory_format=torch.channels_last)
            wm = w.flatten(1)
            variants = {
                "cuDNN NCHW": lambda: F.conv2d(x, w),
                "cuDNN channels_last": lambda: F.conv2d(xcl, wcl),
                "matmul": lambda: torch.matmul(wm, x.reshape(1, cin, -1)).reshape(1, cout, n, n),
            }
            for name, fn in variants.items():
                err = float((fn().double() - ref).abs().max() / ref.abs().max())
                rows.append(dict(precision=tag, op=f"1x1 {cin}->{cout} @ {n}^2", variant=name,
                                 ms=round(time_fn(fn), 4), max_rel_err_vs_fp64=f"{err:.1e}"))
        ref = F.conv2d(F.pad(xk, (pad,) * 4, mode="circular"), wk)
        x, w = xk.to(dtype), wk.to(dtype)
        xcl = x.contiguous(memory_format=torch.channels_last)
        wcl = w.contiguous(memory_format=torch.channels_last)
        variants = {
            "cuDNN NCHW": lambda: F.conv2d(F.pad(x, (pad,) * 4, mode="circular"), w),
            "cuDNN channels_last": lambda: F.conv2d(
                F.pad(xcl, (pad,) * 4, mode="circular").contiguous(memory_format=torch.channels_last), wcl),
        }
        for tile in (32, 40):
            w_hat = tiled_fft_weight(wk, tile).to(torch.complex64 if dtype == torch.float32 else torch.complex128)
            variants[f"tiled FFT T={tile}"] = (lambda w_hat=w_hat, tile=tile: tiled_fft_conv(x, w_hat, tile, kernel))
        for name, fn in variants.items():
            err = float((fn().double() - ref).abs().max() / ref.abs().max())
            rows.append(dict(precision=tag, op=f"{kernel}x{kernel} circular {width}->{width} @ {n // 2}^2",
                             variant=name, ms=round(time_fn(fn), 4), max_rel_err_vs_fp64=f"{err:.1e}"))
    set_tf32(False)
    return rows


def run_config(args, impl: str, precision: str, tf32_mode: str, execution: str, batch: int,
               shape: tuple[int, int, float], device: torch.device, outdir: Path):
    """Time and profile one configuration; returns its timing row, kernel/op rows and final state."""
    nx, ny, dt_value = shape
    label = f"{impl} {precision} TF32-{tf32_mode} {execution} B={batch}"
    dtype = getattr(torch, precision)
    compiled = execution == "compiled"
    set_tf32(tf32_mode == "on")
    layout_opt = layout_optimization(precision, tf32_mode == "on", args.layout_default)
    inductor_config.layout_optimization = layout_opt
    model = build_model(args, impl, dtype, compiled, device)
    u0 = initial_batch(args.cases, batch, nx, ny, device, dtype)
    dt = torch.full((batch,), dt_value, device=device, dtype=dtype)

    print(f"[warmup] {label}", flush=True)
    torch.cuda.synchronize()
    start = time.perf_counter()
    rollout(model, u0, dt, min(args.steps, 5), compiled)
    torch.cuda.synchronize()
    warmup_s = time.perf_counter() - start

    torch.cuda.reset_peak_memory_stats(device)
    seconds = []
    for _ in range(args.repeats):
        torch.cuda.synchronize()
        start = time.perf_counter()
        final = rollout(model, u0, dt, args.steps, compiled)
        torch.cuda.synchronize()
        seconds.append(time.perf_counter() - start)
    if not torch.isfinite(final).all():
        raise RuntimeError(f"Non-finite output for {label}.")
    wall_ms = 1e3 * statistics.median(seconds) / args.steps
    peak_mib = torch.cuda.max_memory_allocated(device) / 2**20

    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        rollout(model, u0, dt, args.profile_steps, compiled)
        torch.cuda.synchronize()
    if args.trace:
        prof.export_chrome_trace(str(outdir / f"trace_{label.replace(' ', '_').replace('=', '')}.json"))
    gpu_ms, kernels, ops = profile_tables(prof, args.profile_steps, label, args.top_kernels, args.top_ops)
    row = dict(impl=impl, batch=batch, precision=precision, tf32=tf32_mode, execution=execution,
               layout_optimization=layout_opt if compiled else "", status="ok", wall_ms_per_step=round(wall_ms, 3),
               ms_per_sample_step=round(wall_ms / batch, 4), gpu_kernel_ms_per_step=round(gpu_ms, 3),
               gpu_busy_pct=round(100 * gpu_ms / wall_ms, 1), peak_MiB=round(peak_mib), warmup_s=round(warmup_s, 1))
    print(f"[time] {label}: {wall_ms:.3f} ms/step wall, "
          f"{wall_ms / batch:.4f} ms/sample-step, {gpu_ms:.3f} ms/step GPU kernels, peak {peak_mib:.0f} MiB",
          flush=True)
    return row, kernels, ops, final.cpu()


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--ckpt", type=Path,
                        default=SCRIPT_DIR / "checkpoints/euler2d_hybrid_periodic_dt_hf_fix_1e-3.pt")
    parser.add_argument("--cases", nargs="+", default=["riemann_01", "riemann_02", "riemann_03", "riemann_04"],
                        help="Batch entry i starts from cases[i % len(cases)]; batch 1 uses the first.")
    parser.add_argument("--batch_sizes", nargs="+", type=int, default=[1])
    parser.add_argument("--steps", type=int, default=40, help="Rollout length for timing (40 x dt=0.01 is T=0.4).")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--profile_steps", type=int, default=5)
    parser.add_argument("--impls", nargs="+", choices=("reference", "fused"), default=["reference", "fused"])
    parser.add_argument("--conv_backends", default=None,
                        help="Override torch._inductor.config.max_autotune_conv_backends (e.g. ATEN).")
    parser.add_argument("--precisions", nargs="+", choices=("float32", "float64"), default=["float32", "float64"])
    parser.add_argument("--tf32", nargs="+", choices=("off", "on"), default=["off", "on"])
    parser.add_argument("--execution", nargs="+", choices=("eager", "compiled"), default=["eager", "compiled"])
    parser.add_argument("--compile_mode", default="max-autotune",
                        choices=("default", "reduce-overhead", "max-autotune", "max-autotune-no-cudagraphs"))
    parser.add_argument("--top_kernels", type=int, default=25)
    parser.add_argument("--top_ops", type=int, default=15)
    parser.add_argument("--trace", action="store_true", help="Also save a Chrome trace per configuration.")
    parser.add_argument("--skip_micro", action="store_true", help="Skip cuFFT and convolution microbenchmarks.")
    parser.add_argument("--outdir", type=Path, default=None,
                        help="Default: Euler2D/profile_lgno_out/<gpu name>.")
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("This profiler requires an accessible CUDA GPU.")
    if min(args.steps, args.repeats, args.profile_steps, *args.batch_sizes) <= 0:
        raise ValueError("steps, repeats, profile_steps, and batch sizes must be positive.")

    if args.conv_backends is not None:
        inductor_config.max_autotune_conv_backends = args.conv_backends
    args.conv_backends = inductor_config.max_autotune_conv_backends
    args.layout_default = inductor_config.layout_optimization
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = True
    env = environment(device)
    env["inductor max_autotune_conv_backends"] = args.conv_backends
    outdir = args.outdir or SCRIPT_DIR / "profile_lgno_out" / re.sub(r"[^A-Za-z0-9]+", "_", env["gpu"]).strip("_")
    outdir.mkdir(parents=True, exist_ok=True)
    print(f"[config] {env['gpu']}, SMs={env['sm_count']}, torch={env['torch']}, cuda={env['cuda']}, "
          f"cudnn={env['cudnn']}, outdir={outdir}", flush=True)

    _, saved = load_hybrid_dt_step_2d(str(args.ckpt), device="cpu")
    nx, ny, dt_value = int(saved["nx"]), int(saved["ny"]), float(saved["dt"])
    config = saved["args"]
    timing_rows, kernel_rows, op_rows, equivalence_rows = [], [], [], []
    floor_finals: dict[str, torch.Tensor] = {}
    for batch in args.batch_sizes:
        for precision in args.precisions:
            for tf32_mode in (args.tf32 if precision == "float32" else ["off"]):
                for execution in args.execution:
                    group: dict[str, torch.Tensor] = {}
                    for impl in args.impls:
                        try:
                            row, kernels, ops, final = run_config(args, impl, precision, tf32_mode, execution, batch,
                                                                  (nx, ny, dt_value), device, outdir)
                            group[impl] = final
                            kernel_rows += kernels
                            op_rows += ops
                        except Exception as exc:
                            if not is_oom(exc):
                                raise
                            print(f"[oom] {impl} {precision} TF32-{tf32_mode} {execution} B={batch}: "
                                  f"{str(exc).strip().splitlines()[0][:200]}", flush=True)
                            row = dict(impl=impl, batch=batch, precision=precision, tf32=tf32_mode,
                                       execution=execution, layout_optimization="", status="OOM", wall_ms_per_step="", ms_per_sample_step="",
                                       gpu_kernel_ms_per_step="", gpu_busy_pct="", peak_MiB="", warmup_s="")
                        finally:
                            torch.compiler.reset()
                            gc.collect()
                            torch.cuda.empty_cache()
                        timing_rows.append(row)
                        write_csv(outdir / "timings.csv", timing_rows)
                        write_csv(outdir / "kernels.csv", kernel_rows)
                        write_csv(outdir / "ops.csv", op_rows)
                    ref = group.get("reference")
                    for impl, final in group.items():
                        if impl == "reference" or ref is None:
                            continue
                        equivalence_rows.append(dict(
                            impl=impl, batch=batch, precision=precision, tf32=tf32_mode, execution=execution,
                            relL1_vs_reference=f"{relative_l1(final, ref):.2e}",
                            max_abs_diff=f"{float((final.double() - ref.double()).abs().max()):.2e}"))
                    if batch == args.batch_sizes[0] and tf32_mode == "off" and execution == "eager" and ref is not None:
                        floor_finals[precision] = ref
    set_tf32(False)
    floor = {}
    if {"float32", "float64"} <= floor_finals.keys():
        floor[f"relL1(reference FP32, reference FP64), eager, B={args.batch_sizes[0]}"] = (
            f"{relative_l1(floor_finals['float32'], floor_finals['float64']):.2e}")

    cufft_rows, micro_rows = [], []
    if not args.skip_micro:
        print("[micro] cuFFT batch check and convolution microbenchmarks", flush=True)
        cufft_rows = cufft_batch_check(device)
        micro_rows = conv_microbenchmarks(device, int(config.get("width", 64)),
                                          int(config.get("mr_kernel", 7)), nx)
        write_csv(outdir / "cufft_batch.csv", cufft_rows)
        write_csv(outdir / "conv_micro.csv", micro_rows)

    report = [f"# LGNO profile: {env['gpu']}\n",
              f"Checkpoint `{args.ckpt.name}`, grid {ny}x{nx}, batch sizes {args.batch_sizes} (entry i starts "
              f"from {args.cases}[i % {len(args.cases)}]), dt={dt_value}, {args.steps}-step rollouts "
              f"(median of {args.repeats}), {args.profile_steps} profiled steps, compile mode "
              f"`{args.compile_mode}`, Inductor conv backends `{args.conv_backends}`, Inductor layout "
              f"optimization off for FP32 without TF32 (default `{args.layout_default}` otherwise), "
              f"width={config.get('width')}, layers={config.get('n_layers')}, "
              f"modes={config.get('modes')}, mr_kernel={config.get('mr_kernel')}.\n",
              "## Environment\n", md_table([{"key": k, "value": v} for k, v in env.items()]),
              "## Timing\n",
              "`gpu_kernel_ms_per_step` is summed kernel time over the profiled steps. A `gpu_busy_pct` near "
              "100 means the GPU is the bottleneck; well below 100 means CPU or launch overhead dominates.\n",
              md_table(timing_rows),
              "## Fused vs reference (final state)\n", md_table(equivalence_rows),
              md_table([{"key": k, "value": v} for k, v in floor.items()]) if floor else "",
              "## cuFFT FP32 vs FP64 irfftn by batch size\n", md_table(cufft_rows),
              "## Convolution microbenchmarks\n", md_table(micro_rows),
              "## Top GPU kernels per configuration\n"]
    for row in timing_rows:
        if row["status"] != "ok":
            continue
        label = f"{row['impl']} {row['precision']} TF32-{row['tf32']} {row['execution']} B={row['batch']}"
        report.append(f"### {label}\n")
        report.append(md_table([{k: v for k, v in r.items() if k != "config"} for r in kernel_rows if r["config"] == label]))
        ops = [{k: v for k, v in r.items() if k != "config"} for r in op_rows if r["config"] == label]
        report.append(f"Top ops (self GPU time; kernels replayed inside CUDA graphs have no op):\n\n{md_table(ops)}")
    (outdir / "report.md").write_text("\n".join(report))
    print(f"[saved] {outdir / 'report.md'}", flush=True)


if __name__ == "__main__":
    main()
