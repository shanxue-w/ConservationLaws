"""Fused inference for periodic 2D LGNO and FNO.

Both models use NCHW activations and mode-major spectral weights. LGNO
combines pointwise maps that share an input and folds the residual into
the mixing weights. The local pointwise projection commutes with bilinear
interpolation, so it runs at half resolution.

Fused weights are computed in float64 and cast to the model dtype.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from conslaw.models import (
    FNO2d,
    FNODtStep2d,
    HybridBackbone2d,
    HybridDtStep2d,
    PeriodicRhs2d,
    RealSpectralConv2dModeMajor,
    explicit_euler_dt_step,
    zero_mean_rhs_2d,
)


def _mat(conv: nn.Conv2d) -> torch.Tensor:
    return conv.weight.detach().to(torch.float64).flatten(1)


def _vec(conv: nn.Conv2d) -> torch.Tensor:
    return conv.bias.detach().to(torch.float64)


class _FusedHybridLayer2d(nn.Module):
    """One trunk layer of HybridBackbone2d on (B, C, Ny, Nx)."""

    def __init__(self, backbone: HybridBackbone2d, t: int):
        super().__init__()
        spec_op = backbone.spec_ops[t]
        mr = backbone.mr_local_ops[t]
        width = backbone.width
        ref = spec_op.w.weight
        spec = spec_op.spec
        self.spec = RealSpectralConv2dModeMajor(
            spec.in_channels, spec.out_channels, spec.modes1, spec.modes2, pad=spec.pad
        ).to(device=ref.device, dtype=ref.dtype)
        self.spec.load_state_dict(spec.state_dict())
        self.conv_low = mr.conv_low
        self.conv_low2 = mr.conv_low2
        mix_h, mix_g, mix_l, mix_c = _mat(backbone.mix[t]).split(width, dim=1)
        fuse_h, fuse_y = _mat(mr.fuse).split(width, dim=1)
        eye = torch.eye(width, dtype=torch.float64, device=ref.device)
        zero = torch.zeros(width, dtype=torch.float64, device=ref.device)

        def keep(name: str, tensor: torch.Tensor) -> None:
            if tensor.dim() == 2:
                tensor = tensor[:, :, None, None]
            self.register_buffer(name, tensor.to(dtype=ref.dtype).contiguous())

        # h -> [spectral 1x1, fuse on h, residual + mix on h]
        keep("h_w", torch.cat([_mat(spec_op.w), fuse_h, eye + mix_h]))
        keep("h_b", torch.cat([_vec(spec_op.w), _vec(mr.fuse), _vec(backbone.mix[t])]))
        keep("y_w", fuse_y)
        # g -> [gate, mix on g], l -> [gate, mix on l], c -> mix on c
        keep("g_w", torch.cat([_mat(backbone.w_g[t]), mix_g]))
        keep("g_b", torch.cat([_vec(backbone.w_g[t]), zero]))
        keep("l_w", torch.cat([_mat(backbone.w_l[t]), mix_l]))
        keep("l_b", torch.cat([_vec(backbone.w_l[t]), zero]))
        keep("c_w", mix_c)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        width = h.shape[1]
        H, W = h.shape[-2:]
        if H % 2 != 0 or W % 2 != 0:
            raise ValueError(f"MRLocal2d needs even H,W; got ({H}, {W})")
        lin, fuse_h, res = F.conv2d(h, self.h_w, self.h_b).split(width, dim=1)
        g = F.silu(self.spec(h) + lin)
        y = F.avg_pool2d(h, kernel_size=2, stride=2)
        y = F.silu(self.conv_low2(F.silu(self.conv_low(y))))
        y = F.interpolate(F.conv2d(y, self.y_w), size=(H, W), mode="bilinear", align_corners=False)
        lfeat = F.silu(fuse_h + y)
        g_gate, g_mix = F.conv2d(g, self.g_w, self.g_b).split(width, dim=1)
        l_gate, l_mix = F.conv2d(lfeat, self.l_w, self.l_b).split(width, dim=1)
        return res + g_mix + l_mix + F.conv2d(g_gate * l_gate, self.c_w)


class FusedHybridDtStep2dPeriodic(nn.Module):
    """Fused inference copy of a periodic HybridDtStep2d; build with fuse_hybrid_dt_step_2d."""

    def __init__(self, model: HybridDtStep2d):
        super().__init__()
        backbone = model.backbone
        if model.bc != "periodic" or type(backbone) is not HybridBackbone2d:
            raise ValueError("Fused LGNO supports the periodic HybridBackbone2d only.")
        if type(model.rhs_projector) is not PeriodicRhs2d or type(model).evolve is not HybridDtStep2d.evolve:
            raise ValueError("Fused LGNO expects PeriodicRhs2d and explicit Euler.")
        self.in_channels = model.in_channels
        self.zero_mean_rhs = model.zero_mean_rhs
        self.lift = backbone.lift
        self.layers = nn.ModuleList(_FusedHybridLayer2d(backbone, t) for t in range(backbone.n_layers))
        self.head = backbone.head

    def forward(self, u: torch.Tensor, dt: torch.Tensor) -> torch.Tensor:
        if u.dim() != 4 or u.size(-1) != self.in_channels:
            raise ValueError(f"Expected u (B, Ny, Nx, {self.in_channels}), got {tuple(u.shape)}")
        h = F.silu(self.lift(u.permute(0, 3, 1, 2).contiguous()))
        for layer in self.layers:
            h = layer(h)
        rhs = self.head(h).permute(0, 2, 3, 1)
        if self.zero_mean_rhs:
            rhs = zero_mean_rhs_2d(rhs)
        return explicit_euler_dt_step(u, dt, rhs)


def fuse_hybrid_dt_step_2d(model: nn.Module) -> FusedHybridDtStep2dPeriodic:
    """Return a fused inference copy of a periodic HybridDtStep2d on its current device/dtype."""
    return FusedHybridDtStep2dPeriodic(getattr(model, "_orig_mod", model)).eval()


def _pointwise_linear(layer: nn.Linear) -> nn.Conv2d:
    """Same pointwise affine map on NCHW tensors, reusing the saved weights."""
    conv = nn.Conv2d(layer.in_features, layer.out_features, 1, bias=layer.bias is not None,
                     device=layer.weight.device, dtype=layer.weight.dtype)
    with torch.no_grad():
        conv.weight.copy_(layer.weight[:, :, None, None])
        if layer.bias is not None:
            conv.bias.copy_(layer.bias)
    return conv


class FusedFNODtStep2dPeriodic(nn.Module):
    """Periodic FNO inference rewrite; the trained map is preserved up to rounding."""

    def __init__(self, model: FNODtStep2d):
        super().__init__()
        if type(model) is not FNODtStep2d or model.fno.bc != "periodic":
            raise ValueError("Fused FNO supports periodic FNODtStep2d only.")
        fno = model.fno
        self.in_channels = model.in_channels
        self.zero_mean_rhs = model.zero_mean_rhs
        self.last_activation = fno.last_activation
        self.lift = _pointwise_linear(fno.fc0)
        self.head1 = _pointwise_linear(fno.fc1)
        self.head2 = _pointwise_linear(fno.fc2)
        self.ws = fno.ws
        self.convs = nn.ModuleList()
        for original in fno.convs:
            parameter = original.weights1_r
            spectral = RealSpectralConv2dModeMajor(
                original.in_channels, original.out_channels, original.modes1,
                original.modes2, pad=original.pad).to(device=parameter.device, dtype=parameter.dtype)
            spectral.load_state_dict(original.state_dict(), strict=True)
            self.convs.append(spectral)

    def forward(self, u: torch.Tensor, dt: torch.Tensor) -> torch.Tensor:
        if u.dim() != 4 or u.size(-1) != self.in_channels:
            raise ValueError(f"Expected u (B, Ny, Nx, {self.in_channels}), got {tuple(u.shape)}")
        grid = FNO2d.get_grid(u.shape, u.device, u.dtype, "periodic")
        h = torch.cat((u.permute(0, 3, 1, 2), grid.permute(0, 3, 1, 2)), dim=1).contiguous()
        h = self.lift(h)
        for i, (spectral, pointwise) in enumerate(zip(self.convs, self.ws)):
            h = spectral(h) + pointwise(h)
            if i != len(self.convs) - 1 or self.last_activation:
                h = F.silu(h)
        rhs = self.head2(F.silu(self.head1(h))).permute(0, 2, 3, 1)
        if self.zero_mean_rhs:
            rhs = zero_mean_rhs_2d(rhs)
        return explicit_euler_dt_step(u, dt, rhs)


def fuse_fno_dt_step_2d(model: nn.Module) -> FusedFNODtStep2dPeriodic:
    """Fused inference copy of a periodic FNO on its current device and dtype."""
    return FusedFNODtStep2dPeriodic(getattr(model, "_orig_mod", model)).eval()
