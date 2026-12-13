"""Hinge-parallel variant of the fused Metal kernels of src/train/hinge_mps.py (phase 3, small grids).

hinge_mps.hinge_fwd / hinge_bwd_x run one thread per grid point and loop over all H hidden units. On the phase 3
grids (8 x 8 to 32 x 32, batch 8: 512 to 8,192 points) with H = 21k to 82k hinges per block, that leaves most of the
GPU idle and every thread latency-bound. Here each thread handles one grid point and one of G contiguous slices of
the hidden units (G chosen so that N x G is about 64k threads); the G partial sums are then added in PyTorch. Same
function and same parameters (the module's own tensors), different float32 summation order only; the parameter
gradient kernel hinge_bwd_p (already parallel over hidden units) is reused unchanged from hinge_mps.
"""

from __future__ import annotations

import math

import torch

from src.train import hinge_mps

SRC = r"""
#include <metal_stdlib>
using namespace metal;
#define BLK 32
kernel void hinge_fwd_split(device const float* x, device const float* W, device const float* b,
                            device const float* C, device float* P, constant uint& N, constant uint& H,
                            constant uint& S, uint2 pos [[thread_position_in_grid]]) {
  uint n = pos.x, g = pos.y;
  if (n >= N) return;
  float x0 = x[2*n], x1 = x[2*n+1];
  float y0 = 0.0f, y1 = 0.0f;
  uint ja = g * S, jb = min(ja + S, H);
  for (uint j0 = ja; j0 < jb; j0 += BLK) {
    float s0 = 0.0f, s1 = 0.0f;
    uint je = min(j0 + BLK, jb);
    for (uint j = j0; j < je; j++) {
      float p = max(W[2*j] * x0 + W[2*j+1] * x1 + b[j], 0.0f);
      s0 += C[j] * p; s1 += C[H+j] * p;
    }
    y0 += s0; y1 += s1;
  }
  P[2*(g*N + n)] = y0; P[2*(g*N + n)+1] = y1;
}
kernel void hinge_bwd_x_split(device const float* x, device const float* gy, device const float* W,
                              device const float* b, device const float* C, device float* P, constant uint& N,
                              constant uint& H, constant uint& S, uint2 pos [[thread_position_in_grid]]) {
  uint n = pos.x, g = pos.y;
  if (n >= N) return;
  float x0 = x[2*n], x1 = x[2*n+1], g0 = gy[2*n], g1 = gy[2*n+1];
  float r0 = 0.0f, r1 = 0.0f;
  uint ja = g * S, jb = min(ja + S, H);
  for (uint j0 = ja; j0 < jb; j0 += BLK) {
    float s0 = 0.0f, s1 = 0.0f;
    uint je = min(j0 + BLK, jb);
    for (uint j = j0; j < je; j++) {
      float p = W[2*j] * x0 + W[2*j+1] * x1 + b[j];
      float a = (p > 0.0f) ? (C[j] * g0 + C[H+j] * g1) : 0.0f;
      s0 += a * W[2*j]; s1 += a * W[2*j+1];
    }
    r0 += s0; r1 += s1;
  }
  P[2*(g*N + n)] = r0; P[2*(g*N + n)+1] = r1;
}
"""

_LIB = None
TARGET_THREADS = 65536
MIN_SLICE = 256          # at least this many hidden units per thread


def lib():
    global _LIB
    if _LIB is None:
        _LIB = torch.mps.compile_shader(SRC)
    return _LIB


def slices(n: int, h: int) -> tuple[int, int]:
    g = max(1, min(math.ceil(TARGET_THREADS / n), h // MIN_SLICE))
    s = math.ceil(h / g)
    return math.ceil(h / s), s


class _HingeSplit(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, W, b, C, c0):
        n, h = x.shape[0], W.shape[0]
        g, s = slices(n, h)
        P = torch.empty(g, n, 2, device=x.device, dtype=x.dtype)
        lib().hinge_fwd_split(x, W, b, C, P, n, h, s, threads=(n, g), group_size=(min(256, n), 1))
        ctx.save_for_backward(x, W, b, C)
        return P.sum(0) + c0

    @staticmethod
    def backward(ctx, gy):
        x, W, b, C = ctx.saved_tensors
        gy = gy.contiguous()
        n, h = x.shape[0], W.shape[0]
        g, s = slices(n, h)
        Px = torch.empty(g, n, 2, device=x.device, dtype=x.dtype)
        lib().hinge_bwd_x_split(x, gy, W, b, C, Px, n, h, s, threads=(n, g), group_size=(min(256, n), 1))
        k = (n + hinge_mps.CHUNK - 1) // hinge_mps.CHUNK
        P = torch.empty(k, 5, h, device=x.device, dtype=x.dtype)
        hinge_mps.lib().hinge_bwd_p(x, gy, W, b, C, P, n, h, hinge_mps.CHUNK, threads=(h, k),
                                    group_size=(hinge_mps.GROUP, 1))
        S = P.sum(0)
        return Px.sum(0), S[2:4].t().contiguous(), S[4].contiguous(), S[0:2].contiguous(), gy.sum(0)


def hinge(x, W, b, C, c0):
    return _HingeSplit.apply(x.contiguous(), W.contiguous(), b.contiguous(), C.contiguous(), c0)


def fused_step(net, x: torch.Tensor) -> torch.Tensor:
    """Same function as GrayScottNet.forward (and hinge_mps.fused_step), hinge-parallel kernels."""
    bsz, _, ny, nx = x.shape
    p = x.permute(0, 2, 3, 1).reshape(-1, 2)
    r = hinge(p, net.sq.weight[:, :, 0, 0], net.sq.bias, net.mix.weight[:, :, 0, 0], net.mix.bias)
    r = hinge(r, net.prod.weight[:, :, 0, 0], net.prod.bias, net.out.weight[:, :, 0, 0], net.out.bias)
    return x + net.lin(x) + r.reshape(bsz, ny, nx, 2).permute(0, 3, 1, 2)


def self_test(net, x: torch.Tensor, n_sub: int = 10) -> dict:
    """As hinge_mps.self_test, for the hinge-parallel kernels: forward after n_sub sub-steps and all gradients of an
    MSE loss against a fixed random target, relative to the plain PyTorch module."""
    torch.manual_seed(0)
    tgt = torch.rand(x.shape, device=x.device)
    res = []
    for fn in (net, lambda z: fused_step(net, z)):
        net.zero_grad(set_to_none=True)
        z = x
        for _ in range(n_sub):
            z = fn(z)
        loss = torch.mean((z - tgt) ** 2)
        loss.backward()
        res.append((z.detach(), float(loss.detach()), [p.grad.detach().clone() for p in net.parameters()]))
    net.zero_grad(set_to_none=True)
    (z1, l1, g1), (z2, l2, g2) = res
    names = [n for n, _ in net.named_parameters()]
    return {"impl": "hinge_mps_split", "n_sub": n_sub, "fwd_max_abs_diff": float((z1 - z2).abs().max()),
            "fwd_rel_diff": float((z1 - z2).norm() / z1.norm()), "loss": [l1, l2],
            "grad_rel_diff": {n: float((a - b).norm() / (a.norm() + 1e-30)) for n, a, b in zip(names, g1, g2)}}
