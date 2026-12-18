"""Differentiable PyTorch counterpart of the 1D Euler characteristic FD-WENO-Z solver.

Operates on periodic three-component states of shape (3, N) with local-LF
interface speeds, Roe characteristic projection, eps=1e-20, and fixed-step
SSPRK3. Checkpointed reverse-mode differentiation recomputes short step blocks
to bound memory usage.
"""

from __future__ import annotations

import time
import torch

GAMMA = 1.4


def primitives(u):
    rho = u[0].clamp_min(1e-8)
    velocity = u[1] / rho
    pressure = ((GAMMA - 1) * (u[2] - 0.5 * u[1] * velocity)).clamp_min(1e-12)
    return rho, velocity, pressure


def flux(u):
    rho, velocity, pressure = primitives(u)
    return torch.stack((u[1], u[1] * velocity + pressure, (u[2] + pressure) * velocity))


def wave_speed(u):
    rho, velocity, pressure = primitives(u)
    return velocity.abs() + torch.sqrt(GAMMA * pressure / rho)


def characteristics(left, right):
    rl, vl, pl = primitives(left)
    rr, vr, pr = primitives(right)
    hl, hr = (left[2] + pl) / rl, (right[2] + pr) / rr
    sl, sr = torch.sqrt(rl), torch.sqrt(rr)
    denom = (sl + sr).clamp_min(1e-14)
    velocity = (sl * vl + sr * vr) / denom
    enthalpy = (sl * hl + sr * hr) / denom
    csq = ((GAMMA - 1) * (enthalpy - 0.5 * velocity.square())).clamp_min(1e-12)
    sound, beta = torch.sqrt(csq), (GAMMA - 1) / csq
    ones = torch.ones_like(velocity)
    R = torch.stack((torch.stack((ones, ones, ones), -1),
                     torch.stack((velocity - sound, velocity, velocity + sound), -1),
                     torch.stack((enthalpy - velocity * sound, 0.5 * velocity.square(),
                                  enthalpy + velocity * sound), -1)), -2)
    L = torch.stack((
        torch.stack((0.25 * beta * velocity.square() + 0.5 * velocity / sound,
                     -0.5 * beta * velocity - 0.5 / sound, 0.5 * beta), -1),
        torch.stack((1 - 0.5 * beta * velocity.square(), beta * velocity, -beta), -1),
        torch.stack((0.25 * beta * velocity.square() - 0.5 * velocity / sound,
                     -0.5 * beta * velocity + 0.5 / sound, 0.5 * beta), -1)), -2)
    alpha = torch.stack(((velocity - sound).abs(), velocity.abs(), (velocity + sound).abs())).amax(0)
    return L, R, alpha


def reconstruct_left(v, eps=1e-20):
    a, b, c, d, e = v.unbind(-1)
    q0 = a / 3 - 7 * b / 6 + 11 * c / 6
    q1 = -b / 6 + 5 * c / 6 + d / 3
    q2 = c / 3 + 5 * d / 6 - e / 6
    beta0 = (13 / 12) * (a - 2 * b + c).square() + 0.25 * (a - 4 * b + 3 * c).square()
    beta1 = (13 / 12) * (b - 2 * c + d).square() + 0.25 * (b - d).square()
    beta2 = (13 / 12) * (c - 2 * d + e).square() + 0.25 * (3 * c - 4 * d + e).square()
    tau = (beta0 - beta2).abs()
    w0 = 0.1 * (1 + (tau / (eps + beta0)).square())
    w1 = 0.6 * (1 + (tau / (eps + beta1)).square())
    w2 = 0.3 * (1 + (tau / (eps + beta2)).square())
    total = w0 + w1 + w2
    return (w0 / total) * q0 + (w1 / total) * q1 + (w2 / total) * q2


def rhs(u):
    n = u.shape[-1]
    extended = torch.cat((u[:, -3:], u, u[:, :3]), -1)
    states = extended.unfold(-1, 6, 1)
    fluxes = flux(extended).unfold(-1, 6, 1)
    alpha = wave_speed(extended).unfold(-1, 6, 1).amax(-1)
    L, R, char_speed = characteristics(extended[:, 2:n + 3], extended[:, 3:n + 4])
    alpha = torch.maximum(alpha, char_speed)
    plus = 0.5 * (fluxes[..., :5] + alpha[None, :, None] * states[..., :5])
    minus = 0.5 * (fluxes[..., 1:] - alpha[None, :, None] * states[..., 1:])
    gp, gm = L @ plus.transpose(0, 1), L @ minus.transpose(0, 1)
    reconstructed = reconstruct_left(gp) + reconstruct_left(gm.flip(-1))
    interface_flux = (R @ reconstructed[..., None]).squeeze(-1).T
    return -n * (interface_flux[:, 1:] - interface_flux[:, :-1])


def step(u, dt):
    first = u + dt * rhs(u)
    second = 0.75 * u + 0.25 * (first + dt * rhs(first))
    return u / 3 + (2 / 3) * (second + dt * rhs(second))


def advance(u, dt, steps):
    for _ in range(steps):
        u = step(u, dt)
    return u


def checkpointed_adjoint(u0, dt, steps, objective, block_size=16):
    """Compute terminal state, objective value, and gradient w.r.t. u0 via block checkpointing."""
    starts, counts = [], []
    started = time.perf_counter()
    with torch.no_grad():
        state = u0.detach().clone()
        for offset in range(0, steps, block_size):
            starts.append(state)
            count = min(block_size, steps - offset)
            counts.append(count)
            state = advance(state, dt, count)
    forward_seconds = time.perf_counter() - started
    terminal = state.detach().requires_grad_(True)
    value = objective(terminal)
    lam = torch.autograd.grad(value, terminal)[0].detach()
    for start, count in zip(reversed(starts), reversed(counts)):
        initial = start.detach().requires_grad_(True)
        final = advance(initial, dt, count)
        lam = torch.autograd.grad(final, initial, grad_outputs=lam)[0].detach()
    total_seconds = time.perf_counter() - started
    return state.detach(), lam, float(value.detach()), dict(
        forward_seconds=forward_seconds, backward_recompute_seconds=total_seconds - forward_seconds,
        total_seconds=total_seconds, steps=steps, dt=dt, checkpoint_block=block_size)
