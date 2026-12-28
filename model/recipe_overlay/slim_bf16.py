# SPDX-License-Identifier: Apache-2.0
"""Lossless 12-bit storage for BF16 projection weights, read by a Triton decode GEMV.

Each BF16 weight keeps its sign and 7 mantissa bits in one byte (``lo``). Its 8-bit exponent becomes
a 4-bit offset from a per-matrix ``base`` (``hi``, two offsets per byte). Within each 128-column
block, the low nibbles hold columns 0-63 and the high nibbles hold columns 64-127. Weights whose
exponent falls outside ``[base, base + 15]`` are stored with offset 0, and an exact CSR list keeps
their true value beside the value the planes decode to. The kernel adds ``x * (true - decoded)`` as
two FP32 products, so the dot product uses the original weights. ``reconstruct_slim_bf16``
returns the original bits.

Both planes are stored in ``tile_rows``-row groups, block-major inside each group, so every 128-column
step of the GEMV reads one contiguous chunk per plane. On GB10 this cut the 18432 x 3072 GDP projection
from 465 to 430 us and the 262144 x 3072 head from 5.47 to 5.14 ms at 4 activation rows.

Graphs with at most ``MAX_SLIM_ROWS`` activation rows read only the planes (75% of the BF16 bytes).
Larger graphs, including 32-row verify graphs and prefill, keep the original BF16 tensor and b12x's
projection: on GB10 the slim kernel lost to b12x at 32 rows. The kernel stores in the output's dtype,
so a vocabulary head writes FP32 logits from the same FP32 accumulator.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import triton
import triton.language as tl
from torch.fx.experimental.proxy_tensor import get_proxy_mode

from ignition.preparation.rebuild_manifest import weight_container
from ignition.preparation.tensor_metadata import record_numeric_tensor
from ignition.preparation.triton import launch_triton, prepare_triton

BLOCK = 128
MAX_SLIM_ROWS = 16
# Rows per contiguous plane group; also the kernel's BN. Matrices with fewer or indivisible rows use 16.
TILE_ROWS = 64
# (num_warps, num_stages, loop unroll) for up to 16 rows, from a GB10 sweep on 18432 x 3072.
SCHEDULE = (8, 2, 1)
# Vocabulary heads (N >= VOCAB_ROWS), from a GB10 sweep on the 262144 x 3072 LM head.
VOCAB_ROWS = 65536
VOCAB_SCHEDULE = (16, 2, 2)
# Rows encoded per pass; bounds the INT32 temporaries for a 262144-row head to about 1 GiB.
ENCODE_ROWS = 16384


@weight_container(("bf16", "lo", "hi", "row_ptr", "col", "true_values", "coded_values"))
@dataclass(frozen=True)
class SlimBF16Weight:
    bf16: torch.Tensor
    lo: torch.Tensor
    hi: torch.Tensor
    row_ptr: torch.Tensor
    col: torch.Tensor
    true_values: torch.Tensor
    coded_values: torch.Tensor
    base: int
    max_row_outliers: int
    tile_rows: int

    @property
    def shape(self):
        return self.bf16.shape

    @property
    def out_features(self):
        return int(self.bf16.shape[0])

    @property
    def in_features(self):
        return int(self.bf16.shape[1])


def _store(tensor, allocate):
    if allocate is None:
        return tensor
    out = allocate(tuple(tensor.shape), tensor.dtype, tensor.device)
    out.copy_(tensor)
    return out


def encode_slim_bf16(weight: torch.Tensor, *, allocate=None) -> SlimBF16Weight:
    """Encode a contiguous ``[N, K]`` BF16 weight (``K % 128 == 0``); ``allocate`` makes final storage."""
    if weight.dtype is not torch.bfloat16 or weight.dim() != 2 or not weight.is_contiguous():
        raise ValueError('slim BF16 encoding needs a contiguous 2-D BF16 weight')
    n, k = weight.shape
    if k % BLOCK:
        raise ValueError(f'slim BF16 encoding needs K divisible by {BLOCK}, got {k}')
    tile = TILE_ROWS if n % TILE_ROWS == 0 else 16
    if n % tile:
        raise ValueError(f'slim BF16 encoding needs N divisible by 16, got {n}')
    device = weight.device
    histogram = torch.zeros(256, dtype=torch.int64, device=device)
    for start in range(0, n, ENCODE_ROWS):
        exponent = (weight[start:start + ENCODE_ROWS].view(torch.int16).to(torch.int32) >> 7) & 0xFF
        histogram += torch.bincount(exponent.flatten(), minlength=256)
    base = int(histogram.unfold(0, 16, 1).sum(1).argmax())

    def plane(shape):
        if allocate is None:
            return torch.empty(shape, dtype=torch.uint8, device=device)
        return allocate(shape, torch.uint8, device)

    lo, hi = plane((n, k)), plane((n, k // 2))
    counts = torch.zeros(n, dtype=torch.int64, device=device)
    cols, true_parts, coded_parts = [], [], []
    for start in range(0, n, ENCODE_ROWS):
        chunk = weight[start:start + ENCODE_ROWS]
        rows_here = chunk.shape[0]
        bits = chunk.view(torch.int16).to(torch.int32) & 0xFFFF
        exponent = (bits >> 7) & 0xFF
        in_window = (exponent >= base) & (exponent <= base + 15)
        offset = torch.where(in_window, exponent - base, torch.zeros_like(exponent))
        groups = rows_here // tile
        lo.view(-1)[start * k:(start + rows_here) * k].view(groups, k // BLOCK, tile, BLOCK).copy_(
            (((bits >> 8) & 0x80) | (bits & 0x7F)).to(torch.uint8).view(groups, tile, k // BLOCK, BLOCK).transpose(1, 2))
        pairs = offset.view(rows_here, k // BLOCK, 2, BLOCK // 2)
        packed = (pairs[:, :, 0] | (pairs[:, :, 1] << 4)).to(torch.uint8)
        hi.view(-1)[start * k // 2:(start + rows_here) * k // 2].view(groups, k // BLOCK, tile, BLOCK // 2).copy_(
            packed.view(groups, tile, k // BLOCK, BLOCK // 2).transpose(1, 2))
        rows, col = torch.nonzero(~in_window, as_tuple=True)
        if rows.numel():
            counts[start:start + rows_here] = torch.bincount(rows, minlength=rows_here)
            cols.append(col.to(torch.int32))
            true_parts.append(chunk[rows, col])
            coded_parts.append(((((bits >> 8) & 0x80) << 8) | (base << 7) | (bits & 0x7F))[rows, col]
                               .to(torch.int16).view(torch.bfloat16))
        del bits, exponent, in_window, offset, pairs, packed
    row_ptr = torch.zeros(n + 1, dtype=torch.int32, device=device)
    row_ptr[1:] = torch.cumsum(counts, 0)
    # Keep every plane non-empty so the kernel's masked loads always have a valid base address.
    col = torch.cat(cols) if cols else torch.zeros(1, dtype=torch.int32, device=device)
    true_values = torch.cat(true_parts) if cols else torch.zeros(1, dtype=torch.bfloat16, device=device)
    coded_values = torch.cat(coded_parts) if cols else torch.zeros(1, dtype=torch.bfloat16, device=device)
    small = [_store(t.contiguous(), allocate) for t in (row_ptr, col, true_values, coded_values)]
    planes = [lo, hi, *small]
    for tensor in planes:
        record_numeric_tensor(tensor)
    return SlimBF16Weight(weight, *planes, base=base, max_row_outliers=int(counts.max()) if n else 0,
                          tile_rows=tile)


def reconstruct_slim_bf16(weight: SlimBF16Weight) -> torch.Tensor:
    """Rebuild the original BF16 tensor from the planes and outliers alone."""
    n, k = weight.shape
    t = weight.tile_rows
    lo = weight.lo.view(n // t, k // BLOCK, t, BLOCK).transpose(1, 2).reshape(n, k).to(torch.int32)
    packed = weight.hi.view(n // t, k // BLOCK, t, BLOCK // 2).transpose(1, 2).reshape(n, k // BLOCK, BLOCK // 2)
    packed = packed.to(torch.int32)
    offset = torch.stack((packed & 15, packed >> 4), 2).reshape(n, k)
    bits = ((lo & 0x80) << 8) | ((offset + weight.base) << 7) | (lo & 0x7F)
    out = bits.to(torch.int16).view(torch.bfloat16).clone()
    counts = (weight.row_ptr[1:] - weight.row_ptr[:-1]).long()
    total = int(counts.sum())
    if total:
        rows = torch.repeat_interleave(torch.arange(n, device=out.device), counts)
        out[rows, weight.col[:total].long()] = weight.true_values[:total]
    return out


@triton.jit
def _slim_gemv(X, LO, HI, ROW_PTR, COL, TRUE, CODED, OUT, M, N, K: tl.constexpr, BASE: tl.constexpr,
               BM: tl.constexpr, BN: tl.constexpr, MAX_OUTLIERS: tl.constexpr, UNROLL: tl.constexpr):
    # BN equals the weight's tile_rows, so every program owns one contiguous plane group.
    pid = tl.program_id(0)
    rn = pid * BN + tl.arange(0, BN)
    rl = tl.arange(0, BN)
    rm = tl.arange(0, BM)
    half = tl.arange(0, 64)
    n_mask = rn < N
    m_mask = rm < M
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    lo_group = LO + pid * (K // 128) * BN * 128
    hi_group = HI + pid * (K // 128) * BN * 64
    for kb in tl.range(0, K // 128, loop_unroll_factor=UNROLL):
        k0 = kb * 128
        lo_tile = lo_group + kb * BN * 128 + rl[:, None] * 128
        lo_a = tl.load(lo_tile + half[None, :]).to(tl.int32)
        lo_b = tl.load(lo_tile + 64 + half[None, :]).to(tl.int32)
        packed = tl.load(hi_group + kb * BN * 64 + rl[:, None] * 64 + half[None, :]).to(tl.int32)
        w_a = (((lo_a & 0x80) << 8) | (((packed & 15) + BASE) << 7) | (lo_a & 0x7F)).to(tl.int16).to(tl.bfloat16, bitcast=True)
        w_b = (((lo_b & 0x80) << 8) | (((packed >> 4) + BASE) << 7) | (lo_b & 0x7F)).to(tl.int16).to(tl.bfloat16, bitcast=True)
        x_a = tl.load(X + rm[:, None] * K + k0 + half[None, :], mask=m_mask[:, None], other=0.0)
        x_b = tl.load(X + rm[:, None] * K + k0 + 64 + half[None, :], mask=m_mask[:, None], other=0.0)
        acc = tl.dot(x_a, tl.trans(w_a), acc)
        acc = tl.dot(x_b, tl.trans(w_b), acc)
    start = tl.load(ROW_PTR + rn, mask=n_mask, other=0)
    count = tl.load(ROW_PTR + rn + 1, mask=n_mask, other=0) - start
    for j in range(0, MAX_OUTLIERS):
        present = j < count
        column = tl.load(COL + start + j, mask=present, other=0)
        true = tl.load(TRUE + start + j, mask=present, other=0.0).to(tl.float32)
        coded = tl.load(CODED + start + j, mask=present, other=0.0).to(tl.float32)
        x = tl.load(X + rm[:, None] * K + column[None, :], mask=m_mask[:, None] & present[None, :], other=0.0).to(tl.float32)
        acc += x * true[None, :]
        acc -= x * coded[None, :]
    tl.store(OUT + rm[:, None] * N + rn[None, :], acc.to(OUT.dtype.element_ty), mask=m_mask[:, None] & n_mask[None, :])


def slim_schedule(rows: int, n: int, k: int, weight: SlimBF16Weight):
    warps, stages, unroll = VOCAB_SCHEDULE if n >= VOCAB_ROWS else SCHEDULE
    bn = weight.tile_rows
    options = dict(K=k, BASE=weight.base, BM=16, BN=bn, MAX_OUTLIERS=weight.max_row_outliers, UNROLL=unroll,
                   num_warps=warps, num_stages=stages)
    return (n // bn, 1, 1), options


class SlimProjection:
    """Small-row BF16 projection reading slim planes; larger graphs keep b12x's BF16 projection."""

    def __init__(self, source, weight: SlimBF16Weight, output, *, session, name):
        from .linear import UnquantizedProjection

        self.name = name
        self.rows = source.numel() // source.shape[-1]
        self.fallback = None
        self.output = output
        if self.rows > MAX_SLIM_ROWS or source.dtype is not torch.bfloat16 or not source.is_contiguous():
            self.fallback = UnquantizedProjection(source, weight.bf16, output, session=session, name=name)
            return
        self.weight = weight
        self.n, self.k = weight.shape
        if source.shape[-1] != self.k:
            raise ValueError(f'{name}: source width {source.shape[-1]} does not match weight K {self.k}')
        self.grid, self.options = slim_schedule(self.rows, self.n, self.k, weight)
        self._program = None

    @property
    def plan(self):
        return None if self.fallback is None else self.fallback.plan

    def functional(self, *, session, release_weight=False):
        if self.fallback is not None:
            self.fallback.functional(session=session, release_weight=release_weight)
            return self
        if self.output is not None:
            self.output_layout = (tuple(self.output.shape), self.output.stride(), self.output.dtype)
            self.output = None
        return self

    def __getstate__(self):
        state = dict(self.__dict__)
        state.pop('_program', None)
        return state

    def __call__(self, source, output=None, *, weight=None):
        if self.fallback is not None:
            return self.fallback(source, output, weight=weight)
        if weight is not None:
            raise ValueError(f'{self.name}: slim projections use their bound weight')
        if output is None:
            output = self.output
        if output is None:
            shape, stride, dtype = self.output_layout
            output = torch.empty_strided(shape, stride, dtype=dtype, device=source.device)
        w = self.weight
        args = (source, w.lo, w.hi, w.row_ptr, w.col, w.true_values, w.coded_values, output, self.rows, self.n)
        if torch.compiler.is_compiling() or get_proxy_mode() is not None:
            launch_triton(_slim_gemv, None, args, self.grid, **self.options)
            return output
        if self._program is None:
            if source.is_cuda and torch.cuda.is_current_stream_capturing():
                raise RuntimeError(f'{self.name}: slim GEMV cannot compile during CUDA graph capture')
            self._program = prepare_triton(_slim_gemv, args, self.grid, **self.options).compiled
        launch_triton(_slim_gemv, self._program, args, self.grid, **self.options)
        return output
