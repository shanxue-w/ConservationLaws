"""Fused inference rewrite of periodic mesh-invariant LGNO (1D and 2D).

fuse_mesh_invariant takes a periodic model from model_mesh_invariant.make_mesh_invariant
and returns a module with the same forward(u, dt) interface, keeping hidden
states in channel-first layout, folding the residual into channel matmuls,
applying F_y on the anchor grid before interpolation, and using
RealSpectralConv2dModeMajor in 2D. Fused weights are detached buffers computed
in float64 and cast to the model dtype; train the unfused model.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from conslaw.models import (
    HybridBackbone1d, HybridBackbone2d, HybridDtStep1d, HybridDtStep2d, PeriodicRhs1d,
    PeriodicRhs2d, RealSpectralConv2dModeMajor, _broadcast_dt_1d, explicit_euler_dt_step,
    zero_mean_q, zero_mean_rhs_2d,
)
from model_mesh_invariant import _PhysicalLocalOp1d, _PhysicalLocalOp2d, from_anchor


def _mat(conv: nn.Module) -> torch.Tensor:
    return conv.weight.detach().to(torch.float64).flatten(1)


def _vec(conv: nn.Module) -> torch.Tensor:
    return conv.bias.detach().to(torch.float64)


class _FusedMeshLayer(nn.Module):
    """One trunk layer of a mesh-invariant hybrid backbone on channel-first tensors."""

    def __init__(self, backbone: nn.Module, t: int, ndim: int):
        super().__init__()
        spec_op = backbone.spec_ops[t]
        self.local = backbone.mr_local_ops[t]
        width = backbone.width
        ref = spec_op.w.weight
        spec = spec_op.spec
        if ndim == 1:
            self.spec = spec
        else:
            self.spec = RealSpectralConv2dModeMajor(
                spec.in_channels, spec.out_channels, spec.modes1, spec.modes2, pad=spec.pad
            ).to(device=ref.device, dtype=ref.dtype)
            self.spec.load_state_dict(spec.state_dict())
        mix_h, mix_g, mix_l, mix_c = _mat(backbone.mix[t]).split(width, dim=1)
        fuse_h, fuse_y = _mat(self.local.fuse).split(width, dim=1)
        eye = torch.eye(width, dtype=torch.float64, device=ref.device)

        def keep(name: str, tensor: torch.Tensor) -> None:
            if tensor.dim() == 1:
                tensor = tensor[:, None]
            self.register_buffer(name, tensor.to(dtype=ref.dtype).contiguous())

        keep("res_w", eye + mix_h)
        keep("res_b", _vec(backbone.mix[t]))
        keep("lin_w", _mat(spec_op.w))
        keep("lin_b", _vec(spec_op.w))
        keep("gate_g_w", _mat(backbone.w_g[t]))
        keep("gate_g_b", _vec(backbone.w_g[t]))
        keep("mix_g_w", mix_g)
        keep("fuse_h_w", fuse_h)
        keep("fuse_b", _vec(self.local.fuse))
        keep("fuse_y_w", fuse_y)
        keep("gate_l_w", _mat(backbone.w_l[t]))
        keep("gate_l_b", _vec(backbone.w_l[t]))
        keep("mix_l_w", mix_l)
        keep("mix_c_w", mix_c)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        B, C = h.shape[:2]
        x = h.reshape(B, C, -1)

        def into(out: torch.Tensor, weight: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
            return out.baddbmm_(weight.expand(B, -1, -1), value)

        # Residual and h-mix: (I + M_h) h + b.
        out = torch.matmul(self.res_w, x).add_(self.res_b)
        # Global branch g = silu(spec(h) + W h + b), consumed by its gate and its mix.
        g = into(self.spec(h).reshape(B, C, -1), self.lin_w, x).add_(self.lin_b)
        F.silu(g, inplace=True)
        gate = torch.matmul(self.gate_g_w, g).add_(self.gate_g_b)
        into(out, self.mix_g_w, g)
        del g
        # Local branch l = silu(F_h h + F_y P(anchor features) + b).
        y = self.local.anchor_features(h)
        y = torch.matmul(self.fuse_y_w, y.reshape(B, C, -1)).reshape(y.shape)
        lfeat = into(from_anchor(y, h.shape[2:]).reshape(B, C, -1), self.fuse_h_w, x).add_(self.fuse_b)
        del y
        F.silu(lfeat, inplace=True)
        into(out, self.mix_l_w, lfeat)
        gate.mul_(torch.matmul(self.gate_l_w, lfeat).add_(self.gate_l_b))
        del lfeat
        return into(out, self.mix_c_w, gate).reshape(h.shape)


class _FusedMeshTrunk(nn.Module):
    ndim: int

    def __init__(self, model: nn.Module):
        super().__init__()
        step, trunk, projector, local = (
            (HybridDtStep1d, HybridBackbone1d, PeriodicRhs1d, _PhysicalLocalOp1d) if self.ndim == 1
            else (HybridDtStep2d, HybridBackbone2d, PeriodicRhs2d, _PhysicalLocalOp2d))
        backbone = getattr(model, "backbone", None)
        if not isinstance(model, step) or model.bc != "periodic" or type(backbone) is not trunk:
            raise ValueError(f"Fused mesh-invariant LGNO supports periodic HybridDtStep{self.ndim}d "
                             f"with the standard backbone only.")
        if any(type(op) is not local for op in backbone.mr_local_ops):
            raise ValueError("Expected mesh-invariant local branches; convert with make_mesh_invariant first.")
        if type(model.rhs_projector) is not projector or type(model).evolve is not step.evolve:
            raise ValueError("Fused mesh-invariant LGNO expects the periodic mean projection and explicit Euler.")
        self.zero_mean_rhs = model.zero_mean_rhs
        self.lift = backbone.lift
        self.layers = nn.ModuleList(_FusedMeshLayer(backbone, t, self.ndim) for t in range(backbone.n_layers))
        self.head = backbone.head

    def tilde_rhs(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.lift(x))
        for layer in self.layers:
            h = layer(h)
        return self.head(h)


class FusedMeshInvariantDtStep1d(_FusedMeshTrunk):
    """Fused inference copy of a periodic mesh-invariant HybridDtStep1d."""
    ndim = 1

    def __init__(self, model: HybridDtStep1d):
        super().__init__(model)
        self.n_cons = model.n_cons

    def forward(self, u: torch.Tensor, dt: torch.Tensor) -> torch.Tensor:
        if u.dim() != 3 or u.size(-1) != self.n_cons:
            raise ValueError(f"Expected u (B, N, {self.n_cons}), got {tuple(u.shape)}")
        rhs = self.tilde_rhs(u.transpose(1, 2).contiguous()).transpose(1, 2)
        if self.zero_mean_rhs:
            rhs = zero_mean_q(rhs)
        return u + _broadcast_dt_1d(dt, u) * rhs


class FusedMeshInvariantDtStep2d(_FusedMeshTrunk):
    """Fused inference copy of a periodic mesh-invariant HybridDtStep2d."""
    ndim = 2

    def __init__(self, model: HybridDtStep2d):
        super().__init__(model)
        self.in_channels = model.in_channels

    def forward(self, u: torch.Tensor, dt: torch.Tensor) -> torch.Tensor:
        if u.dim() != 4 or u.size(-1) != self.in_channels:
            raise ValueError(f"Expected u (B, Ny, Nx, {self.in_channels}), got {tuple(u.shape)}")
        rhs = self.tilde_rhs(u.permute(0, 3, 1, 2).contiguous()).permute(0, 2, 3, 1)
        if self.zero_mean_rhs:
            rhs = zero_mean_rhs_2d(rhs)
        return explicit_euler_dt_step(u, dt, rhs)


def fuse_mesh_invariant(model: nn.Module) -> FusedMeshInvariantDtStep1d | FusedMeshInvariantDtStep2d:
    """Fused inference copy of a periodic mesh-invariant LGNO on its current device and dtype."""
    model = getattr(model, "_orig_mod", model)
    cls = FusedMeshInvariantDtStep1d if isinstance(model, HybridDtStep1d) else FusedMeshInvariantDtStep2d
    return cls(model).eval()


class CUDAGraphStep:
    """Replay model(u, dt) as a single CUDA graph for a fixed shape, dtype, and device.

    The output is a static buffer overwritten on the next call (clone to keep it;
    passing it back as the next input is safe). Call set_dt to update dt in place.
    Capture and replay run without autograd.
    """

    def __init__(self, model: nn.Module, example: torch.Tensor, dt, *, warmup: int = 3):
        self.input = example.detach().clone()
        self.dt = torch.as_tensor(dt, dtype=example.dtype, device=example.device).clone()
        with torch.inference_mode():
            stream = torch.cuda.Stream(example.device)
            stream.wait_stream(torch.cuda.current_stream(example.device))
            with torch.cuda.stream(stream):
                for _ in range(warmup):
                    model(self.input, self.dt)
            torch.cuda.current_stream(example.device).wait_stream(stream)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self.output = model(self.input, self.dt)

    def set_dt(self, dt) -> None:
        self.dt.copy_(torch.as_tensor(dt, dtype=self.dt.dtype))

    def __call__(self, u: torch.Tensor) -> torch.Tensor:
        self.input.copy_(u)
        self.graph.replay()
        return self.output
