"""Fused Metal kernels for the hinge blocks of GrayScottNet (training-speed implementation, same function).

GrayScottNet's reaction branch is two blocks of the form  y = C relu(W x + b) + c0  with x, y in R^2 per grid point
and H hidden channels (sq/mix: H = 8,499; prod/out: H = 12,954). PyTorch executes each block as two 1x1 convolutions
and materialises the (N, H) hidden activations (about 350 MB per sample per sub-step at 64 x 64), which makes the
step memory-bound (measured on the M2 Pro: about 42-49 ms per sample and sub-step for forward + backward with
per-sub-step checkpointing). The kernels below loop over the hidden channels in registers instead, so no hidden
activation is ever stored:

  hinge_fwd    one thread per grid point: y = sum_j C[:, j] relu(W[j] . x + b[j])        (blocked accumulation)
  hinge_bwd_x  one thread per grid point: gx = sum_j [W[j] . x + b[j] > 0] (C[:, j] . gy) W[j]
  hinge_bwd_p  one thread per (hidden j, chunk of points): partial sums of the parameter gradients
               gC[:, j] = sum_n gy_n relu(p_jn), gW[j] = sum_n [p_jn > 0] (C[:, j] . gy_n) x_n, gb[j] likewise

The parameters are the module's own tensors (net.sq.weight etc.), so autograd, the optimizer and the saved
state_dict are unchanged; `fused_step(net, x)` equals `net(x)` up to float32 summation order (checked by
`self_test`: forward and every parameter gradient against PyTorch autograd). The pre-activations are recomputed in
the backward kernels (cheap: 2 inputs per hidden unit). Accumulation over hidden units is blocked (32 terms per
partial sum) to keep the float32 rounding of the long sums small. MPS only.
"""

from __future__ import annotations

import torch

SRC = r"""
#include <metal_stdlib>
using namespace metal;
#define BLK 32
kernel void hinge_fwd(device const float* x, device const float* W, device const float* b, device const float* C,
                      device float* y, constant uint& N, constant uint& H, uint n [[thread_position_in_grid]]) {
  if (n >= N) return;
  float x0 = x[2*n], x1 = x[2*n+1];
  float y0 = 0.0f, y1 = 0.0f;
  for (uint j0 = 0; j0 < H; j0 += BLK) {
    float s0 = 0.0f, s1 = 0.0f;
    uint je = min(j0 + BLK, H);
    for (uint j = j0; j < je; j++) {
      float p = max(W[2*j] * x0 + W[2*j+1] * x1 + b[j], 0.0f);
      s0 += C[j] * p; s1 += C[H+j] * p;
    }
    y0 += s0; y1 += s1;
  }
  y[2*n] = y0; y[2*n+1] = y1;
}
kernel void hinge_bwd_x(device const float* x, device const float* gy, device const float* W, device const float* b,
                        device const float* C, device float* gx, constant uint& N, constant uint& H,
                        uint n [[thread_position_in_grid]]) {
  if (n >= N) return;
  float x0 = x[2*n], x1 = x[2*n+1], g0 = gy[2*n], g1 = gy[2*n+1];
  float r0 = 0.0f, r1 = 0.0f;
  for (uint j0 = 0; j0 < H; j0 += BLK) {
    float s0 = 0.0f, s1 = 0.0f;
    uint je = min(j0 + BLK, H);
    for (uint j = j0; j < je; j++) {
      float p = W[2*j] * x0 + W[2*j+1] * x1 + b[j];
      float a = (p > 0.0f) ? (C[j] * g0 + C[H+j] * g1) : 0.0f;
      s0 += a * W[2*j]; s1 += a * W[2*j+1];
    }
    r0 += s0; r1 += s1;
  }
  gx[2*n] = r0; gx[2*n+1] = r1;
}
kernel void hinge_bwd_p(device const float* x, device const float* gy, device const float* W, device const float* b,
                        device const float* C, device float* P, constant uint& N, constant uint& H, constant uint& CH,
                        uint2 pos [[thread_position_in_grid]]) {
  uint j = pos.x, k = pos.y;
  if (j >= H) return;
  float w0 = W[2*j], w1 = W[2*j+1], bj = b[j], c0 = C[j], c1 = C[H+j];
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f;
  uint ne = min((k + 1) * CH, N);
  for (uint n = k * CH; n < ne; n++) {
    float x0 = x[2*n], x1 = x[2*n+1];
    float p = w0 * x0 + w1 * x1 + bj;
    if (p > 0.0f) {
      float g0 = gy[2*n], g1 = gy[2*n+1];
      a0 += g0 * p; a1 += g1 * p;
      float a = c0 * g0 + c1 * g1;
      a2 += a * x0; a3 += a * x1; a4 += a;
    }
  }
  P[(k*5+0)*H + j] = a0; P[(k*5+1)*H + j] = a1; P[(k*5+2)*H + j] = a2; P[(k*5+3)*H + j] = a3; P[(k*5+4)*H + j] = a4;
}
"""

_LIB = None
CHUNK = 256        # grid points per partial sum in hinge_bwd_p
GROUP = 256


def lib():
    global _LIB
    if _LIB is None:
        _LIB = torch.mps.compile_shader(SRC)
    return _LIB


class _Hinge(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, W, b, C, c0):
        n, h = x.shape[0], W.shape[0]
        y = torch.empty_like(x)
        lib().hinge_fwd(x, W, b, C, y, n, h, threads=n, group_size=GROUP)
        ctx.save_for_backward(x, W, b, C)
        return y + c0

    @staticmethod
    def backward(ctx, gy):
        x, W, b, C = ctx.saved_tensors
        gy = gy.contiguous()
        n, h = x.shape[0], W.shape[0]
        gx = torch.empty_like(x)
        lib().hinge_bwd_x(x, gy, W, b, C, gx, n, h, threads=n, group_size=GROUP)
        k = (n + CHUNK - 1) // CHUNK
        P = torch.empty(k, 5, h, device=x.device, dtype=x.dtype)
        lib().hinge_bwd_p(x, gy, W, b, C, P, n, h, CHUNK, threads=(h, k), group_size=(GROUP, 1))
        S = P.sum(0)
        return gx, S[2:4].t().contiguous(), S[4].contiguous(), S[0:2].contiguous(), gy.sum(0)


def hinge(x, W, b, C, c0):
    """y = C relu(W x + b) + c0 for x: (N, 2), W: (H, 2), b: (H,), C: (2, H), c0: (2,). float32 on MPS."""
    return _Hinge.apply(x.contiguous(), W.contiguous(), b.contiguous(), C.contiguous(), c0)


def fused_step(net, x: torch.Tensor) -> torch.Tensor:
    """Same function as GrayScottNet.forward: x + lin(x) + out(relu(prod(mix(relu(sq(x))))))."""
    bsz, _, ny, nx = x.shape
    p = x.permute(0, 2, 3, 1).reshape(-1, 2)
    r = hinge(p, net.sq.weight[:, :, 0, 0], net.sq.bias, net.mix.weight[:, :, 0, 0], net.mix.bias)
    r = hinge(r, net.prod.weight[:, :, 0, 0], net.prod.bias, net.out.weight[:, :, 0, 0], net.out.bias)
    return x + net.lin(x) + r.reshape(bsz, ny, nx, 2).permute(0, 3, 1, 2)


def self_test(net, x: torch.Tensor, n_sub: int = 10) -> dict:
    """Fused vs PyTorch modules on the given net and input: forward after n_sub sub-steps and all gradients of an
    MSE loss against a fixed random target (relative max / norm differences)."""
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
    return {"n_sub": n_sub, "fwd_max_abs_diff": float((z1 - z2).abs().max()),
            "fwd_rel_diff": float((z1 - z2).norm() / z1.norm()), "loss": [l1, l2],
            "grad_rel_diff": {n: float((a - b).norm() / (a.norm() + 1e-30)) for n, a, b in zip(names, g1, g2)}}
