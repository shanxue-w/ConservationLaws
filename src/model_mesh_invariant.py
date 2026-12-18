"""LGNO with local convolutions on a fixed anchor grid.

Each grid dimension must be an integer multiple or divisor of the anchor
size. Transfers use block averages for coarsening and linear or bilinear
interpolation for refinement. By default the anchor has half the training
resolution along each axis.

    base, saved = load_hybrid_dt_step_2d("lgno.pt")
    model = make_mesh_invariant(base, (256, 256))  # 128 x 128 anchor
    prediction = model(state_1024, dt)
"""

from __future__ import annotations

import copy
import math
from numbers import Integral, Real

import torch
from torch import nn
from torch.nn import functional as F

from conslaw.models import (
    HybridDtStep1d, HybridDtStep2d, OutflowAffineLearnedQ1d,
    OutflowAffineLearnedRhs2d, _MRLocalOp1d, _MRLocalOp2d, _MRLocalOp2dOutflow,
)

_CONFIG_KEYS = frozenset(("reference_shape", "anchor_shape", "domain_size", "bc"))


def _shape(value, ndim, name="reference_shape", minimum=2):
    value = (value,) * ndim if isinstance(value, Integral) else tuple(value)
    if len(value) != ndim or any(not isinstance(n, Integral) or n < minimum for n in value):
        raise ValueError(f"{name} must contain {ndim} integer cell counts >= {minimum}")
    return tuple(int(n) for n in value)


def _domain(value, ndim):
    value = (value,) * ndim if isinstance(value, Real) else tuple(value)
    if len(value) != ndim or any(not math.isfinite(float(n)) or n <= 0 for n in value):
        raise ValueError(f"domain_size must contain {ndim} finite positive lengths")
    return tuple(float(n) for n in value)


def _boundary(bc):
    if bc not in ("periodic", "outflow"):
        raise ValueError("bc must be 'periodic' or 'outflow'")
    return bc


def check_grid(shape, anchor):
    """Reject grids that are neither integer multiples nor divisors of the anchor."""
    shape = tuple(int(n) for n in shape)
    if len(shape) != len(anchor) or any(n % a and a % n for n, a in zip(shape, anchor)):
        raise ValueError(f"Grid {shape} must be an integer multiple or divisor of anchor_shape {tuple(anchor)} on every axis")
    return shape


def _pool(x, factors):
    return (F.avg_pool1d if x.ndim == 3 else F.avg_pool2d)(x, factors)


def _resize(x, shape):
    return F.interpolate(x, size=shape, mode="linear" if x.ndim == 3 else "bilinear", align_corners=False)


def to_anchor(x, anchor):
    """(B, C, *grid) -> (B, C, *anchor): block averages, or interpolation on coarser axes."""
    shape = check_grid(x.shape[2:], anchor)
    factors = tuple(max(1, n // a) for n, a in zip(shape, anchor))
    if any(f > 1 for f in factors):
        x = _pool(x, factors)
    if tuple(x.shape[2:]) != tuple(anchor):
        x = _resize(x, tuple(anchor))
    return x


def from_anchor(y, shape):
    """(B, C, *anchor) -> (B, C, *shape): interpolation, or block averages on coarser axes."""
    shape = tuple(shape)
    factors = tuple(max(1, a // n) for n, a in zip(shape, y.shape[2:]))
    if any(f > 1 for f in factors):
        y = _pool(y, factors)
    if tuple(y.shape[2:]) != shape:
        y = _resize(y, shape)
    return y


class _PhysicalLocalOp(nn.Module):
    ndim: int

    def __init__(self, original, reference_shape, *, anchor_shape=None, domain_size=1.0, bc=None):
        super().__init__()
        conv_type = nn.Conv1d if self.ndim == 1 else nn.Conv2d
        convs = (original.conv_low, original.conv_low2)
        bc = _boundary(bc or ("periodic" if convs[0].padding_mode == "circular" else "outflow"))
        mode = "circular" if bc == "periodic" else "replicate"
        for conv in convs:
            if (not isinstance(conv, conv_type) or conv.padding_mode != mode
                    or conv.groups != 1 or conv.stride != (1,) * self.ndim
                    or conv.dilation != (1,) * self.ndim
                    or any(k % 2 != 1 for k in conv.kernel_size)
                    or conv.padding != tuple(k // 2 for k in conv.kernel_size)):
                raise ValueError("Expected odd, full-channel, unit-stride convolutions with matching boundary padding")
        self.conv_low, self.conv_low2, self.fuse = original.conv_low, original.conv_low2, original.fuse
        reference = _shape(reference_shape, self.ndim)
        if anchor_shape is None:
            if any(n % 2 for n in reference):
                raise ValueError("Pass anchor_shape explicitly for an odd reference_shape")
            anchor_shape = tuple(n // 2 for n in reference)
        self._configure(reference_shape=reference, anchor_shape=anchor_shape, domain_size=domain_size, bc=bc)
        self.train(original.training)

    def _configure(self, *, reference_shape, anchor_shape, domain_size, bc):
        # Below the kernel width, periodic taps would alias onto one another.
        anchor = _shape(anchor_shape, self.ndim, "anchor_shape", max(self.conv_low.kernel_size))
        reference = _shape(reference_shape, self.ndim)
        if any(n % a and a % n for n, a in zip(reference, anchor)):
            raise ValueError(f"reference_shape {reference} must be an integer multiple or divisor "
                             f"of anchor_shape {anchor}")
        self.reference_shape, self.anchor_shape = reference, anchor
        self.domain_size = _domain(domain_size, self.ndim)
        self.bc = _boundary(bc)

    def get_extra_state(self):
        return dict(reference_shape=self.reference_shape, anchor_shape=self.anchor_shape,
                    domain_size=self.domain_size, bc=self.bc)

    def set_extra_state(self, state):
        if not isinstance(state, dict) or set(state) != _CONFIG_KEYS:
            raise ValueError("Expected anchor-grid mesh-invariant settings; reconstruction-based "
                             "(offset/limiter) layers are not compatible with this model")
        if state["bc"] != self.bc:
            raise ValueError("Saved and model boundary conditions differ")
        self._configure(**state)

    @property
    def physical_spacing(self):
        """Distance between neighboring taps, domain_size / anchor_shape per axis."""
        return tuple(L / a for L, a in zip(self.domain_size, self.anchor_shape))

    def anchor_features(self, x):
        """silu(K2(silu(K1(R x)))) on the anchor grid, for channel-first x."""
        y = to_anchor(x, self.anchor_shape).contiguous()
        return F.silu(self.conv_low2(F.silu(self.conv_low(y))))


class _PhysicalLocalOp1d(_PhysicalLocalOp):
    ndim = 1

    def forward(self, h):
        x = h.transpose(1, 2)
        y = from_anchor(self.anchor_features(x), x.shape[2:])
        return self.fuse(torch.cat((x, y), dim=1)).transpose(1, 2)


class _PhysicalLocalOp2d(_PhysicalLocalOp):
    ndim = 2

    def forward(self, h):
        x = h.permute(0, 3, 1, 2)
        y = from_anchor(self.anchor_features(x), x.shape[2:])
        return self.fuse(torch.cat((x, y), dim=1)).permute(0, 2, 3, 1)


class _PhysicalSpectralPad(nn.Module):
    """Keep the zero-extended spectral domain fixed in physical coordinates."""

    def __init__(self, operator, reference_shape):
        super().__init__()
        self.reference_shape = tuple(reference_shape)
        self.reference_padding = int(operator.pad)
        self.operator = operator
        self.operator.pad = 0
        self.train(operator.training)

    @property
    def modes1(self):
        return self.operator.modes1

    @property
    def modes2(self):
        return self.operator.modes2

    def padding_for(self, shape):
        return tuple(math.ceil(self.reference_padding * n / ref)
                     for n, ref in zip(shape, self.reference_shape))

    def get_extra_state(self):
        return dict(reference_shape=self.reference_shape, reference_padding=self.reference_padding)

    def set_extra_state(self, state):
        self.reference_shape = tuple(state["reference_shape"])
        self.reference_padding = int(state["reference_padding"])

    def forward(self, x):
        shape = x.shape[2:]
        pads = self.padding_for(shape)
        extended = F.pad(x, tuple(p for size in reversed(pads) for p in (size, size)))
        result = self.operator(extended)
        return result[(slice(None), slice(None)) + tuple(slice(p, p + n) for p, n in zip(pads, shape))]


class _PhysicalOutflowQ1d(OutflowAffineLearnedQ1d):
    """Use the physical domain length in the learned boundary-flux budget."""

    def __init__(self, original, length):
        nn.Module.__init__(self)
        self.n_cons = original.n_cons
        self.flux_head = original.flux_head
        self.register_buffer("domain_length", original.cell_dx.new_tensor(length))
        self.train(original.training)

    def forward(self, tilde_q, *, h, n_cells, u_ref=None):
        del n_cells, u_ref
        left, right = self.flux_head(h.mean(dim=1)).chunk(2, dim=-1)
        q = tilde_q - tilde_q.mean(dim=1, keepdim=True)
        q = q + (right - left).unsqueeze(1) / self.domain_length.to(tilde_q)
        return {"q": q, "F_L": left, "F_R": right}


class _PhysicalOutflowRhs2d(OutflowAffineLearnedRhs2d):
    """Keep x/y flux normalization independent of execution cell counts."""

    def __init__(self, original, domain):
        nn.Module.__init__(self)
        self.out_channels = original.out_channels
        self.flux_head = original.flux_head
        self.register_buffer("domain_lengths", original.cell_dx.new_tensor(domain))
        self.train(original.training)

    def forward(self, tilde_rhs, *, h, nx, ny, zero_mean_rhs=True, u_ref=None):
        del nx, ny, u_ref
        if not zero_mean_rhs:
            return {"rhs": tilde_rhs}
        west, east, south, north = self.flux_head(h.mean(dim=(1, 2))).chunk(4, dim=-1)
        ly, lx = self.domain_lengths.to(tilde_rhs).unbind()
        budget = (east - west) / lx + (north - south) / ly
        rhs = tilde_rhs - tilde_rhs.mean(dim=(1, 2), keepdim=True) + budget[:, None, None, :]
        return {"rhs": rhs, "F_w": west, "F_e": east, "F_s": south, "F_n": north}


def make_mesh_invariant(model: nn.Module, reference_shape, *, anchor_shape=None,
                        domain_size=1.0, bc=None, inplace=False):
    """Move standard LGNO local branches onto a fixed anchor grid.

    anchor_shape defaults to half of reference_shape, matching a pooled LGNO
    on the reference grid. Create an optimizer after wrapping. Outflow uses
    replicate padding on the anchor grid; fixed-cell learned ghost encoders
    are rejected.
    """
    if any(isinstance(m, _PhysicalLocalOp) for m in model.modules()):
        raise ValueError("Model already uses mesh-invariant local branches")
    if any(isinstance(m, _MRLocalOp2dOutflow) for m in model.modules()):
        raise ValueError("Fixed-cell learned ghost encoders are unsupported; use the standard outflow backbone")
    branches = [(name, m) for name, m in model.named_modules() if type(m) in (_MRLocalOp1d, _MRLocalOp2d)]
    if not branches:
        raise ValueError("No standard LGNO local branches found")
    inferred = getattr(model, "bc", None) or (
        "periodic" if branches[0][1].conv_low.padding_mode == "circular" else "outflow")
    bc = _boundary(bc or inferred)
    if any(getattr(m, "bc", bc) != bc for m in model.modules()):
        raise ValueError("Model and physical local boundary conditions must match")
    ndim = 1 if type(branches[0][1]) is _MRLocalOp1d else 2
    reference_shape = _shape(reference_shape, ndim)
    domain = _domain(domain_size, ndim)
    options = dict(anchor_shape=anchor_shape, domain_size=domain, bc=bc)
    replacements = []
    target = model if inplace else copy.deepcopy(model)
    for name, _ in branches:
        original = target.get_submodule(name)
        cls = _PhysicalLocalOp1d if type(original) is _MRLocalOp1d else _PhysicalLocalOp2d
        replacements.append((name, cls(original, reference_shape, **options)))
    if bc == "outflow":
        for module in list(target.modules()):
            spec = getattr(module, "spec", None)
            if spec is not None and hasattr(spec, "pad"):
                module.spec = _PhysicalSpectralPad(spec, reference_shape)
            projector = getattr(module, "rhs_projector", None)
            if isinstance(projector, OutflowAffineLearnedQ1d):
                module.rhs_projector = _PhysicalOutflowQ1d(projector, domain[0])
            elif isinstance(projector, OutflowAffineLearnedRhs2d):
                module.rhs_projector = _PhysicalOutflowRhs2d(projector, domain)
    for name, replacement in replacements:
        if not name:
            return replacement
        parent, _, child = name.rpartition(".")
        setattr(target.get_submodule(parent), child, replacement)
    return target


def mesh_invariant_config(model):
    """Keyword arguments of make_mesh_invariant, including reference_shape."""
    for module in model.modules():
        if isinstance(module, _PhysicalLocalOp):
            return module.get_extra_state()
    raise ValueError("Model has no mesh-invariant local branches")


def mesh_invariant_checkpoint(model, *, dt, **metadata):
    """Package the weights and anchor-grid settings for load_mesh_invariant_checkpoint."""
    if not math.isfinite(dt) or dt <= 0:
        raise ValueError("dt must be finite and positive")
    if not isinstance(model, (HybridDtStep1d, HybridDtStep2d)):
        raise ValueError("Checkpoint export requires a HybridDtStep1d/2d model")
    mesh = mesh_invariant_config(model)
    local = model.backbone.mr_local_ops[0]
    conv = local.conv_low
    spec = model.backbone.spec_ops[0].spec
    config = dict(width=conv.in_channels, n_layers=len(model.backbone.mr_local_ops),
                  mr_kernel=conv.kernel_size[0], bc=model.bc, zero_mean_rhs=model.zero_mean_rhs,
                  project_outflow_rhs=isinstance(model.rhs_projector, (OutflowAffineLearnedQ1d,
                                                                     OutflowAffineLearnedRhs2d)),
                  spectral_pad=spec.reference_padding if isinstance(spec, _PhysicalSpectralPad) else spec.pad,
                  dx=mesh["domain_size"][-1] / mesh["reference_shape"][-1])
    if local.ndim == 1:
        config.update(n_cons=model.n_cons, modes=spec.modes1)
    else:
        config.update(in_channels=model.in_channels, out_channels=model.out_channels,
                      modes1=spec.modes1, modes2=spec.modes2,
                      dy=mesh["domain_size"][0] / mesh["reference_shape"][0])
    state = {key: value.detach().cpu().clone() if isinstance(value, torch.Tensor) else copy.deepcopy(value)
             for key, value in model.state_dict().items()}
    reserved = {"architecture", "ndim", "dtype", "model_config", "mesh_config", "model", "dt"}
    if reserved.intersection(metadata):
        raise ValueError("Metadata must not overwrite checkpoint architecture or model fields")
    return dict(metadata, architecture="mesh_invariant_lgno", ndim=local.ndim,
                dtype=str(conv.weight.dtype).removeprefix("torch."), dt=float(dt),
                model_config=config, mesh_config=mesh, model=state)


def load_mesh_invariant_checkpoint(path, device="cpu"):
    """Load a mesh-invariant checkpoint with its anchor and boundary configuration."""
    saved = torch.load(path, map_location="cpu", weights_only=False)
    if saved.get("architecture") != "mesh_invariant_lgno":
        raise ValueError("Expected a mesh-invariant checkpoint")
    if set(saved.get("mesh_config", ())) != _CONFIG_KEYS:
        raise ValueError("Checkpoint uses the former reconstruction-based (offset/limiter) layers, "
                         "which are not compatible with the anchor-grid model")
    ndim = saved["ndim"]
    if ndim not in (1, 2):
        raise ValueError("Checkpoint ndim must be 1 or 2")
    dtype = getattr(torch, saved["dtype"], None)
    if dtype not in (torch.float32, torch.float64):
        raise ValueError("Checkpoint dtype must be float32 or float64")
    cls = HybridDtStep1d if ndim == 1 else HybridDtStep2d
    original = cls(**saved["model_config"]).to(device=device, dtype=dtype)
    model = make_mesh_invariant(original, inplace=True, **saved["mesh_config"])
    model.load_state_dict(saved["model"], strict=True)
    return model.eval(), saved


class MeshInvariantHybridDtStep1d(HybridDtStep1d):
    def __init__(self, *args, reference_shape, mesh_options=None, **kwargs):
        super().__init__(*args, **kwargs)
        make_mesh_invariant(self, reference_shape, inplace=True, **(mesh_options or {}))


class MeshInvariantHybridDtStep2d(HybridDtStep2d):
    def __init__(self, *args, reference_shape, mesh_options=None, **kwargs):
        super().__init__(*args, **kwargs)
        make_mesh_invariant(self, reference_shape, inplace=True, **(mesh_options or {}))
