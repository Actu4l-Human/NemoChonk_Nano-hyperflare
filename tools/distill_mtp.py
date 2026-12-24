#!/usr/bin/env python3
"""Validate and distill Heretic-aligned LocalSpark --mtp-overlay (+ GlobalKVTap) safetensors."""
import argparse
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import sys

import re
from steering import check_finite_bytes, parse_safetensors_header, resolve_state_dir, unpack_safetensors

DIM = 3072
HEAD_DIM = 256
MTP_Q_HEADS = 16
LATENT_DIM = 768
SHARED_DIM = 4096
GKV_HEADS = 16
GKV_RANK = 256
Q_DIM = GKV_HEADS * HEAD_DIM

GLOBAL_KV_TAP_SHAPES = {
    'mtp_layers.0.global_kv_tap.in_norm.weight': (DIM,),
    'mtp_layers.0.global_kv_tap.q_down.weight': (GKV_RANK, DIM),
    'mtp_layers.0.global_kv_tap.q_norm.weight': (GKV_RANK,),
    'mtp_layers.0.global_kv_tap.q_up.weight': (Q_DIM, GKV_RANK),
    'mtp_layers.0.global_kv_tap.attn_sink': (GKV_HEADS,),
    'mtp_layers.0.global_kv_tap.o_down.weight': (GKV_RANK, Q_DIM),
    'mtp_layers.0.global_kv_tap.o_up.weight': (DIM, GKV_RANK),
}

ADAPTABLE_BF16_SHAPES = {
    'mtp_norm_e.weight': (DIM,),
    'mtp_norm_h.weight': (DIM,),
    'mtp_norm.weight': (DIM,),
    'mtp_layers.0.attention_norm.weight': (DIM,),
    'mtp_layers.0.ffn_norm.weight': (DIM,),
    'mtp_layers.0.shortcut_moe_pre_norm.weight': (DIM,),
    'mtp_layers.0.gate.weight': (512, DIM),
    'mtp_layers.0.router_biases': (512,),
    'mtp_layers.0.routed_expert_down_proj.weight': (LATENT_DIM, DIM),
    'mtp_layers.0.routed_expert_norm.weight': (LATENT_DIM,),
    'mtp_layers.0.routed_expert_up_proj.weight': (DIM, LATENT_DIM),
}

MXFP8_PAIRED_SHAPES = {
    'mtp_linear': (DIM, 2 * DIM),
    'mtp_layers.0.attention.wq': (MTP_Q_HEADS * HEAD_DIM, DIM),
    'mtp_layers.0.attention.wk': (HEAD_DIM, DIM),
    'mtp_layers.0.attention.wv': (HEAD_DIM, DIM),
    'mtp_layers.0.attention.wo': (DIM, MTP_Q_HEADS * HEAD_DIM),
    'mtp_layers.0.attention.indexer.wq_b': (512, DIM),
    'mtp_layers.0.shared_experts.w1': (SHARED_DIM, DIM),
    'mtp_layers.0.shared_experts.w2': (DIM, SHARED_DIM),
}

INDEXER_BF16_SHAPES = {
    'mtp_layers.0.attention.indexer.k_norm.bias': (128,),
    'mtp_layers.0.attention.indexer.k_norm.weight': (128,),
    'mtp_layers.0.attention.indexer.q_input_norm.bias': (DIM,),
    'mtp_layers.0.attention.indexer.q_input_norm.weight': (DIM,),
    'mtp_layers.0.attention.indexer.weights_proj.weight': (4, DIM),
    'mtp_layers.0.attention.indexer.wk.weight': (128, DIM),
}

_EXPERT_RE = re.compile(r'^mtp_layers\.0\.experts\.(0|[1-9][0-9]*)\.(w1|w2)\.(weight|weight_scale)$')
_EXPERT_U8_SHAPES = {
    ('w1', 'weight'): (4096, 384),
    ('w1', 'weight_scale'): (4096, 24),
    ('w2', 'weight'): (768, 2048),
    ('w2', 'weight_scale'): (768, 128),
}

# Strictly synthetic multi-domain distillation corpus (disjoint from bench, MMLU-Pro, and qualify cases).
SYNTHETIC_CORPUS = (
    "Derive the closed-form sum of k * 2^k for k=1..n by differentiating the geometric series, then verify at n=6.\n"
    "Let S(x) = sum_{k=0}^n x^k = (x^{n+1} - 1)/(x - 1). Differentiating gives sum_{k=1}^n k x^{k-1}. Multiplying by x "
    "and setting x=2 yields sum_{k=1}^n k 2^k = (n - 1) 2^{n+1} + 2. At n=6: 5 * 128 + 2 = 642.",
    "Write an iterative Python function `merge_intervals(spans)` that sorts `[start, end)` pairs and coalesces overlaps.\n"
    "```python\ndef merge_intervals(spans):\n    ordered = sorted(spans)\n    out = []\n    for start, end in ordered:\n"
    "        if out and start <= out[-1][1]:\n            out[-1] = (out[-1][0], max(out[-1][1], end))\n        else:\n"
    "            out.append((start, end))\n    return out\n```",
    'Emit a compact JSON object describing a TLS listener on 127.0.0.1:8443 with ALPN ["h2", "http/1.1"] and mTLS enabled.\n'
    '{"host":"127.0.0.1","port":8443,"tls":{"mtls":true,"min_version":"1.3","alpn":["h2","http/1.1"]}}',
    "Explain why LPDDR5X unified memory favors small speculative verification batches (width 4) over deep trees.\n"
    "At batch 1..4, routed MoE and vocabulary projections are memory-bandwidth-bound. Width 4 amortizes expert and "
    "LM-head weight reads across four tokens in one CUDA graph while keeping rejected draft compute low.",
    "Write a parameterized SQL query using a window function to select the latest event per device_id.\n"
    "SELECT device_id, ts, payload FROM (SELECT device_id, ts, payload, ROW_NUMBER() OVER (PARTITION BY device_id "
    "ORDER BY ts DESC) AS rn FROM telemetry WHERE tenant_id = $1) t WHERE rn = 1;",
    "Analyze the thermodynamics of an adiabatic reversible expansion of a monatomic ideal gas from V1 to 8*V1.\n"
    "For a monatomic ideal gas, gamma = 5/3. Since T * V^{gamma - 1} = const, T2 = T1 * (V1 / (8 V1))^{2/3} = T1 / 4. "
    "Entropy change dS = 0 because the process is both adiabatic and reversible.",
    "Implement a lock-free ring-buffer index advance in Rust using `AtomicUsize` and acquire/release ordering.\n"
    "```rust\nuse std::sync::atomic::{AtomicUsize, Ordering};\npub fn try_advance(head: &AtomicUsize, tail: &AtomicUsize, "
    "cap: usize) -> Option<usize> {\n    let cur = tail.load(Ordering::Relaxed);\n    let next = (cur + 1) % cap;\n"
    "    if next == head.load(Ordering::Acquire) { return None; }\n    tail.store(next, Ordering::Release);\n    Some(cur)\n}\n```",
    "Compare epoll edge-triggered (`EPOLLET`) readiness with io_uring completion queues under bursty localhost RPCs.\n"
    "Edge-triggered epoll requires draining sockets until EAGAIN and still issues syscalls per read/write, whereas "
    "io_uring batches submissions and reaps completions from shared ring memory without per-I/O syscall transitions.",
    "Compute the eigenvalues of [[4, 2], [1, 3]] and write the normalized eigenvectors.\n"
    "Characteristic polynomial: (4 - lambda)(3 - lambda) - 2 = lambda^2 - 7 lambda + 10 = (lambda - 5)(lambda - 2). "
    "For lambda=5, v1 = [2, 1]/sqrt(5). For lambda=2, v2 = [1, -1]/sqrt(2).",
    "Explain why RMSNorm accumulates variance in FP32 even when hidden states are stored in BF16.\n"
    "Squaring 4096 BF16 activations in BF16 loses mantissa bits and risks overflow above 256^2; reducing x^2 in FP32 "
    "before `rsqrt(mean + eps)` preserves precision at negligible register cost.",
    "Write a Bash health-check loop that polls `http://127.0.0.1:8888/health` up to 30 times with `curl -fsS`.\n"
    "for _ in $(seq 1 30); do\n  curl -fsS http://127.0.0.1:8888/health >/dev/null && exit 0\n  sleep 1\ndone\nexit 1",
    "Summarize the trade-off between lexical BM25 chunk retrieval and full-context sparse attention beyond 256K tokens.\n"
    "Fixed top-k sparse indexers attend to a constant budget of tokens (such as 2048), diluting exact-needle recall as "
    "haystack length approaches 1M tokens; pre-filtering with overlapping lexical chunks bounds context and latency.",
    "Solve the linear congruence 17x ≡ 1 (mod 43) via the extended Euclidean algorithm.\n"
    "43 = 2*17 + 9; 17 = 1*9 + 8; 9 = 1*8 + 1. Back-substituting: 1 = 9 - 8 = 9 - (17 - 9) = 2*9 - 17 = 2*(43 - 2*17) - 17 "
    "= 2*43 - 5*17. Thus x ≡ -5 ≡ 38 (mod 43). Check: 17 * 38 = 646 = 15 * 43 + 1.",
    "Provide a concise systemd unit hardening checklist for a local inference daemon bound to 127.0.0.1.\n"
    "Set `UMask=0077`, `NoNewPrivileges=yes`, `PrivateTmp=yes`, explicit `WorkingDirectory`, offline env flags "
    "(`PREPARE=0`, `HF_HUB_OFFLINE=1`), and verify ownership before sending SIGTERM on stop.",
    "Write a Python `unittest` verifying that an HTTP server rejects malformed JSON payloads with status 400.\n"
    "Use `http.client.HTTPConnection('127.0.0.1', port)`, POST `{bad`, read `resp.status`, and assert `resp.status == 400`.",
    "Contrast Householder reflections `(I - 2 u u^T)` with Givens rotations for orthogonal transformations.\n"
    "Each Householder reflection zeroes an entire subcolumn in O(n) vector operations and composes cleanly into blocked "
    "WY representations, whereas Givens rotations target single off-diagonal elements selectively.",
)


def validate_overlay(path):
    """Validate an --mtp-overlay safetensors file against Mistral5WeightLoader rules."""
    resolved = Path(path).expanduser().resolve()
    if not resolved.is_file():
        raise ValueError(f'MTP overlay file does not exist: {resolved}')
    raw = resolved.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    _, specs, payload = parse_safetensors_header(raw)
    keys = set(specs)
    if not keys:
        raise ValueError('MTP overlay contains no tensors')
    non_mtp = sorted(k for k in keys if not k.startswith('mtp_'))
    if non_mtp:
        raise ValueError(f'MTP overlay contains non-MTP keys: {non_mtp[:5]}')

    gkv_present = {k for k in keys if k.startswith('mtp_layers.0.global_kv_tap.')}
    if gkv_present:
        unexpected_gkv = sorted(gkv_present - set(GLOBAL_KV_TAP_SHAPES))
        if unexpected_gkv:
            raise ValueError(f'Unexpected GlobalKVTap keys: {unexpected_gkv}')
        missing_gkv = sorted(set(GLOBAL_KV_TAP_SHAPES) - gkv_present)
        if missing_gkv:
            raise ValueError(f'Incomplete GlobalKVTap tensor set; missing: {missing_gkv}')

    for prefix, (rows, cols) in MXFP8_PAIRED_SHAPES.items():
        w_key = f'{prefix}.weight'
        s_key = f'{prefix}.qscale_weight'
        if (w_key in keys) != (s_key in keys):
            raise ValueError(f'MTP overlay must include both {w_key} and {s_key} or neither')
        if w_key in keys:
            w_dt, w_sh, _, _ = specs[w_key]
            s_dt, s_sh, s_start, s_stop = specs[s_key]
            if w_dt != 'BF16' or w_sh != (rows, cols):
                raise ValueError(f'{w_key}: expected BF16 {(rows, cols)}, got {w_dt} {w_sh}')
            if s_dt != 'F32' or s_sh != (rows, cols // 32):
                raise ValueError(f'{s_key}: expected F32 {(rows, cols // 32)}, got {s_dt} {s_sh}')
            from array import array
            scales = array('f')
            scales.frombytes(bytes(payload[s_start:s_stop]))
            if sys.byteorder != 'little':
                scales.byteswap()
            if not all(math.isfinite(x) and x > 0.0 and math.frexp(x)[0] == 0.5 for x in scales):
                raise ValueError(f'{s_key}: expected positive finite UE8M0 power-of-two scales')

    mxfp8_keys = {f'{p}.{suf}' for p in MXFP8_PAIRED_SHAPES for suf in ('weight', 'qscale_weight')}
    for key in sorted(keys):
        dtype, shape, start, stop = specs[key]
        if key in GLOBAL_KV_TAP_SHAPES:
            if shape != GLOBAL_KV_TAP_SHAPES[key] or dtype not in ('F32', 'BF16'):
                raise ValueError(f'{key}: expected F32/BF16 {GLOBAL_KV_TAP_SHAPES[key]}, got {dtype} {shape}')
            check_finite_bytes(payload, start, stop, dtype)
        elif key in ADAPTABLE_BF16_SHAPES:
            exp_dtype = 'F32' if key == 'mtp_layers.0.router_biases' else 'BF16'
            if shape != ADAPTABLE_BF16_SHAPES[key] or dtype != exp_dtype:
                raise ValueError(f'{key}: expected {exp_dtype} {ADAPTABLE_BF16_SHAPES[key]}, got {dtype} {shape}')
            check_finite_bytes(payload, start, stop, dtype)
        elif key in INDEXER_BF16_SHAPES:
            if shape != INDEXER_BF16_SHAPES[key] or dtype != 'BF16':
                raise ValueError(f'{key}: expected BF16 {INDEXER_BF16_SHAPES[key]}, got {dtype} {shape}')
            check_finite_bytes(payload, start, stop, dtype)
        elif key in mxfp8_keys:
            check_finite_bytes(payload, start, stop, dtype)
        else:
            em = _EXPERT_RE.match(key)
            if em is None:
                raise ValueError(f'Unrecognized MTP overlay key: {key!r}')
            e_idx = int(em.group(1))
            proj_name, kind = em.group(2), em.group(3)
            if not 0 <= e_idx < 512:
                raise ValueError(f'{key}: expert index {e_idx} out of range 0..511')
            partner = f'mtp_layers.0.experts.{e_idx}.{proj_name}.{"weight_scale" if kind == "weight" else "weight"}'
            if partner not in keys:
                raise ValueError(f'MTP overlay must include both {key} and {partner}')
            exp_shape = _EXPERT_U8_SHAPES[(proj_name, kind)]
            if dtype != 'U8' or shape != exp_shape:
                raise ValueError(f'{key}: expected U8 {exp_shape}, got {dtype} {shape}')

    return {
        'sha256': digest,
        'num_tensors': len(keys),
        'has_global_kv_tap': bool(gkv_present),
        'keys': sorted(keys),
    }


def distill_on_gpu(output, *, include_gkv=True, steps=160, lr_gkv=1.5e-3, lr_mtp=8e-5, seq_len=160, top_k_kd=64,
                   snapshot=None, eval_only=False):
    """Capture real 40-block Heretic target hidden/donor-KV states and distill an MTP overlay."""
    import torch
    import torch.nn.functional as F
    from safetensors.torch import save_file
    import stack
    from b12x.preparation import PreparationSession
    from ignition.preparation.scratch import ScratchArena
    from hyperflare_recipes.recipes.mistral5.decoder import Mistral5Metadata, PreparedMistral5Decoder
    from hyperflare_recipes.recipes.mistral5.localspark import DONOR_KV_BLOCK_IDX
    from hyperflare_recipes.recipes.mistral5.pool import Mistral5StatePool, PAGE_TOKENS
    from hyperflare_recipes.recipes.mistral5.weights import (
        Mistral5WeightLoader,
        Mistral5Weights,
        inspect_mistral5_checkpoint,
    )

    dest = None if eval_only else Path(output)
    if dest is not None and dest.exists():
        raise FileExistsError(f'Refusing to overwrite existing overlay: {dest}')

    state = resolve_state_dir()
    repository, revision = snapshot or (stack.MODEL['repository'], stack.MODEL['revision'])
    snap = state / 'hf/hub' / f"models--{repository.replace('/', '--')}" / 'snapshots' / revision
    if not snap.is_dir():
        raise RuntimeError(f'Cached snapshot not found: {snap}')

    # Approximate tokenization: greedy longest match over the Tekken vocabulary, not the real BPE merges.
    tekken = json.loads((snap / 'tekken.json').read_text(encoding='utf-8'))
    special = tekken['config']['default_num_special_tokens']
    tok_map = {}
    for entry in tekken['vocab']:
        s = entry.get('token_str')
        if s is not None and s not in tok_map:
            tok_map[s] = entry['rank'] + special

    def encode_greedy(text, length):
        ids = [1]  # BOS
        i = 0
        n = len(text)
        while i < n and len(ids) < length:
            matched = None
            for span in range(min(16, n - i), 0, -1):
                piece = text[i:i + span]
                tid = tok_map.get(piece)
                if tid is not None:
                    matched = (span, tid)
                    break
            if matched is not None:
                i += matched[0]
                ids.append(matched[1])
            else:
                b = text[i].encode('utf-8')[0]
                ids.append(special + b)
                i += 1
        while len(ids) < length:
            ids.extend(ids[1:min(len(ids), 1 + length - len(ids))] or [special + 32])
        return ids[:length]

    sequences = [encode_greedy(doc, seq_len) for doc in SYNTHETIC_CORPUS]
    manifest = inspect_mistral5_checkpoint(snap)
    cfg = manifest.config
    device = torch.device('cuda:0')
    pages_per_seq = (seq_len + PAGE_TOKENS - 1) // PAGE_TOKENS

    print(f'Loading 40-block Heretic teacher on {device} (seq_len={seq_len}, sequences={len(sequences)})...', flush=True)
    teacher_samples = []
    with torch.no_grad():
        weights = Mistral5Weights.load(
            manifest, device, include_mtp=False, gdp_quantization='mxfp8',
        )
        pool = Mistral5StatePool.for_model(cfg, slots=2, pages=pages_per_seq + 2, device=device, include_mtp=False)
        meta = Mistral5Metadata.allocate(
            seq_len, 1, pages_per_seq + 2, device,
        )
        arena = ScratchArena(device)
        with PreparationSession(device=device) as session:
            decoder = PreparedMistral5Decoder(
                weights, pool, meta, mode='prefill', session=session,
                workspace=arena, stream_overlap=False, compute_logits=True,
            )
            arena.finalize()
            donor_view = pool.sparse_mqa(DONOR_KV_BLOCK_IDX)
            page_ids = list(range(1, 1 + pages_per_seq))
            for seq in sequences:
                pool.backing.zero_()
                for plane in pool.pages.values():
                    plane.zero_()
                meta.clear()
                tok_t = torch.tensor(seq, dtype=torch.int32, device=device)
                meta.populate_single_sequence(tok_t, start_pos=0, state_slot=1, page_ids=page_ids)
                logits, final_hidden = decoder(tok_t)
                assert logits is not None
                top_vals, top_ids = torch.topk(logits.float(), k=top_k_kd, dim=-1)
                # Dequantize Block 22 FP8 block-128 donor K/V for exact GlobalKVTap causal attention.
                kc = donor_view.key_cache[page_ids, :, 0].reshape(-1, 2, 128)[:seq_len].float()
                ks = donor_view.key_scales[page_ids, :, 0, :, None].reshape(-1, 2, 1)[:seq_len]
                vc = donor_view.value_cache[page_ids, :, 0].reshape(-1, 2, 128)[:seq_len].float()
                vs = donor_view.value_scales[page_ids, :, 0, :, None].reshape(-1, 2, 1)[:seq_len]
                dk = (kc * ks).reshape(seq_len, HEAD_DIM).cpu().to(torch.bfloat16)
                dv = (vc * vs).reshape(seq_len, HEAD_DIM).cpu().to(torch.bfloat16)
                teacher_samples.append({
                    'tokens': torch.tensor(seq, dtype=torch.long),
                    'hidden': final_hidden.detach().cpu().to(torch.bfloat16),
                    'donor_k': dk,
                    'donor_v': dv,
                    'top_ids': top_ids.detach().cpu().to(torch.long),
                    'top_logits': top_vals.detach().cpu().to(torch.float32),
                })
            decoder.close()
        del decoder, arena, meta, pool, weights
        gc.collect()
        torch.cuda.empty_cache()

    print('Loading MTP Layer-0 + embeddings/LM-head for distillation...', flush=True)
    raw_mtp = {}
    with torch.no_grad(), Mistral5WeightLoader(manifest, device, include_mtp=True) as loader:
        tok_emb = loader.load_embeddings(temporary=True).detach()
        lm_head = loader.load_lm_head(temporary=True).detach()

        for key in ADAPTABLE_BF16_SHAPES:
            raw_mtp[key] = loader.load_tensor(key, temporary=True).to(dtype=torch.bfloat16).detach().clone()
        # Checkpoint .weight matrices are stored in real-scale BF16 (quantize_bf16_with_qscale_to_mxfp8 divides by qscale on pack).
        mtp_linear_w = loader.load_bf16_linear('mtp_linear', temporary=True).detach()
        wq = loader.load_bf16_linear('mtp_layers.0.attention.wq', temporary=True).detach()
        wk = loader.load_bf16_linear('mtp_layers.0.attention.wk', temporary=True).detach()
        wv = loader.load_bf16_linear('mtp_layers.0.attention.wv', temporary=True).detach()
        wo = loader.load_bf16_linear('mtp_layers.0.attention.wo', temporary=True).detach()
        sw1 = loader.load_bf16_linear('mtp_layers.0.shared_experts.w1', temporary=True).detach()
        sw2 = loader.load_bf16_linear('mtp_layers.0.shared_experts.w2', temporary=True).detach()
        # Load prepared b12x routed experts for exact forward through the 512 MXFP4 routed experts!
        routed_prepared = loader.load_routed_experts('mtp_layers.0', prepare_b12x=True, temporary=True)

    from hyperflare_recipes.components.moe import PreparedRoutedExperts
    eps = cfg.norm_eps
    T = seq_len - 1  # transitions t=0..seq_len-2: (tokens[1..L-1], hidden[0..L-2]) -> target logits[1..L-1]
    moe_arena = ScratchArena(device)
    moe_sess = PreparationSession(device=device)
    latent_dim = cfg.moe.expert_latent_dim
    q_heads = cfg.n_heads
    moe_in = torch.zeros((T, latent_dim), dtype=torch.bfloat16, device=device)
    moe_ids = torch.zeros((T, cfg.moe.num_experts_per_tok), dtype=torch.int32, device=device)
    moe_wts = torch.zeros((T, cfg.moe.num_experts_per_tok), dtype=torch.float32, device=device)
    moe_out_buf = torch.zeros((T, latent_dim), dtype=torch.bfloat16, device=device)
    routed_runner = PreparedRoutedExperts(
        moe_in, routed_prepared, moe_ids, moe_wts, moe_out_buf,
        session=moe_sess, name='distill_mtp_routed', workspace=moe_arena,
    )
    moe_arena.finalize()

    def rms_norm(x, w):
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps) * w.float()).to(torch.bfloat16)

    # Trainable parameter dictionary (FP32 master parameters).
    anchors = {k: v.float().detach().clone() for k, v in raw_mtp.items()}
    trainable_mtp_keys = (
        'mtp_norm_e.weight',
        'mtp_norm_h.weight',
        'mtp_norm.weight',
        'mtp_layers.0.attention_norm.weight',
        'mtp_layers.0.ffn_norm.weight',
        'mtp_layers.0.shortcut_moe_pre_norm.weight',
        'mtp_layers.0.routed_expert_norm.weight',
        'mtp_layers.0.routed_expert_up_proj.weight',
    )
    params_mtp = {k: torch.nn.Parameter(anchors[k].clone()) for k in trainable_mtp_keys}

    torch.manual_seed(42)
    params_gkv = {}
    if include_gkv:
        q_down_init = torch.empty((GKV_RANK, DIM), device=device, dtype=torch.float32)
        q_up_init = torch.empty((Q_DIM, GKV_RANK), device=device, dtype=torch.float32)
        o_down_init = torch.empty((GKV_RANK, Q_DIM), device=device, dtype=torch.float32)
        torch.nn.init.orthogonal_(q_down_init, gain=0.5)
        torch.nn.init.orthogonal_(q_up_init, gain=0.5)
        torch.nn.init.orthogonal_(o_down_init, gain=0.5)
        params_gkv = {
            'mtp_layers.0.global_kv_tap.in_norm.weight': torch.nn.Parameter(torch.ones((DIM,), device=device, dtype=torch.float32)),
            'mtp_layers.0.global_kv_tap.q_down.weight': torch.nn.Parameter(q_down_init),
            'mtp_layers.0.global_kv_tap.q_norm.weight': torch.nn.Parameter(torch.ones((GKV_RANK,), device=device, dtype=torch.float32)),
            'mtp_layers.0.global_kv_tap.q_up.weight': torch.nn.Parameter(q_up_init),
            'mtp_layers.0.global_kv_tap.attn_sink': torch.nn.Parameter(torch.full((GKV_HEADS,), 2.0, device=device, dtype=torch.float32)),
            'mtp_layers.0.global_kv_tap.o_down.weight': torch.nn.Parameter(o_down_init),
            # Zero-init o_up so step 0 starts identically at the exact pretrained MTP baseline!
            'mtp_layers.0.global_kv_tap.o_up.weight': torch.nn.Parameter(torch.zeros((DIM, GKV_RANK), device=device, dtype=torch.float32)),
        }

    causal_mtp = torch.triu(torch.full((T, T), float('-inf'), device=device), diagonal=1)
    # At transition row r (0..T-1), MTP token is seq[r+1] at sequence position r+1, so donor KV 0..r+1 are causal.
    donor_idx = torch.arange(T + 1, device=device)[None, :] > (torch.arange(T, device=device)[:, None] + 1)
    causal_donor = torch.where(donor_idx, float('-inf'), 0.0)
    scale_attn = HEAD_DIM ** -0.5
    clamp_scale = cfg.squared_relu_tanh_clamp_scale

    def forward_sample(sample):
        toks = sample['tokens'].to(device)
        hid = sample['hidden'].to(device)
        dk = sample['donor_k'].to(device)
        dv = sample['donor_v'].to(device)
        top_ids = sample['top_ids'][1:].to(device)       # [T, K]
        top_t_logits = sample['top_logits'][1:].to(device)  # [T, K]

        emb = tok_emb[toks[1:]]  # [T, DIM]
        e_out = rms_norm(emb, params_mtp['mtp_norm_e.weight'])
        h_out = rms_norm(hid[:-1], params_mtp['mtp_norm_h.weight'])
        fused_in = torch.cat((e_out, h_out), dim=-1)
        residual = F.linear(fused_in, mtp_linear_w)

        if include_gkv:
            xn = rms_norm(residual, params_gkv['mtp_layers.0.global_kv_tap.in_norm.weight']).float()
            ql = xn @ params_gkv['mtp_layers.0.global_kv_tap.q_down.weight'].t()
            q = (rms_norm(ql, params_gkv['mtp_layers.0.global_kv_tap.q_norm.weight']).float()
                 @ params_gkv['mtp_layers.0.global_kv_tap.q_up.weight'].t()).view(T, GKV_HEADS, HEAD_DIM)
            # Scores: [GKV_HEADS, T, T+1] + virtual sink column [GKV_HEADS, T, 1]
            dk_f = dk[:T + 1].float()
            dv_f = dv[:T + 1].float()
            scores = torch.einsum('thd,kd->htk', q, dk_f) * scale_attn + causal_donor.unsqueeze(0)
            sink_col = params_gkv['mtp_layers.0.global_kv_tap.attn_sink'].view(GKV_HEADS, 1, 1).expand(GKV_HEADS, T, 1)
            probs = torch.softmax(torch.cat((scores, sink_col), dim=-1), dim=-1)[..., :-1]
            gkv_ctx = torch.einsum('htk,kd->thd', probs, dv_f).reshape(T, Q_DIM)
            delta = (gkv_ctx @ params_gkv['mtp_layers.0.global_kv_tap.o_down.weight'].t()
                     @ params_gkv['mtp_layers.0.global_kv_tap.o_up.weight'].t()).to(torch.bfloat16)
            residual = (residual.float() + delta.float()).to(torch.bfloat16)

        normed_a = rms_norm(residual, params_mtp['mtp_layers.0.attention_norm.weight'])
        shortcut_in = rms_norm(residual, params_mtp['mtp_layers.0.shortcut_moe_pre_norm.weight'])

        q_m = F.linear(normed_a, wq).view(T, q_heads, HEAD_DIM).float()
        k_m = F.linear(normed_a, wk).float()
        v_m = F.linear(normed_a, wv).float()
        m_scores = torch.einsum('thd,kd->htk', q_m, k_m) * scale_attn + causal_mtp.unsqueeze(0)
        m_probs = torch.softmax(m_scores, dim=-1)
        m_ctx = torch.einsum('htk,kd->thd', m_probs, v_m).reshape(T, q_heads * HEAD_DIM).to(torch.bfloat16)
        attn_out = F.linear(m_ctx, wo)
        post_attn = (residual.float() + attn_out.float()).to(torch.bfloat16)

        # Frozen routed experts (run under no_grad on detached shortcut_in) + trainable norm & up_proj!
        with torch.no_grad():
            r_logits = F.linear(shortcut_in.detach(), raw_mtp['mtp_layers.0.gate.weight']).float()
            scores_e = torch.sigmoid(r_logits)
            biased = scores_e + raw_mtp['mtp_layers.0.router_biases'].float().unsqueeze(0)
            _, topk_e = torch.topk(biased, k=cfg.moe.num_experts_per_tok, dim=-1)
            topk_w = scores_e.gather(-1, topk_e)
            topk_w = (topk_w / topk_w.sum(dim=-1, keepdim=True).clamp_min(1e-12)) * cfg.moe.routed_scale
            lat_in = F.linear(shortcut_in.detach(), raw_mtp['mtp_layers.0.routed_expert_down_proj.weight'])
            moe_in.copy_(lat_in)
            moe_ids.copy_(topk_e.to(torch.int32))
            moe_wts.copy_(topk_w.to(torch.float32))
            routed_runner(moe_in, moe_ids, moe_wts)
            routed_lat = moe_out_buf.detach().clone()

        routed_normed = rms_norm(routed_lat, params_mtp['mtp_layers.0.routed_expert_norm.weight'])
        routed_out = F.linear(routed_normed.float(), params_mtp['mtp_layers.0.routed_expert_up_proj.weight']).to(torch.bfloat16)

        ffn_in = rms_norm(post_attn, params_mtp['mtp_layers.0.ffn_norm.weight'])
        sh_h = F.linear(ffn_in, sw1).float()
        sh_act = F.relu(sh_h).pow(2)
        if clamp_scale is not None:
            sh_act = float(clamp_scale) * torch.tanh(sh_act / float(clamp_scale))
        shared_out = F.linear(sh_act.to(torch.bfloat16), sw2)

        ffn_sum = (routed_out.float() + shared_out.float()).to(torch.bfloat16)
        final_res = (post_attn.float() + ffn_sum.float()).to(torch.bfloat16)
        out_hidden = rms_norm(final_res, params_mtp['mtp_norm.weight']).float()

        # Project onto each token's top-K target vocabulary candidates for exact candidate KL distillation.
        cand_w = lm_head[top_ids].float()  # [T, K, DIM]
        draft_logits = torch.einsum('td,tkd->tk', out_hidden, cand_w)
        log_q = F.log_softmax(draft_logits, dim=-1)
        p = F.softmax(top_t_logits, dim=-1)
        kl = F.kl_div(log_q, p, reduction='batchmean')
        top1_hit = (draft_logits.argmax(dim=-1) == 0).float().mean()
        top4_hit = (draft_logits.topk(4, dim=-1).indices == 0).any(dim=-1).float().mean()
        return kl, top1_hit, top4_hit

    train_set = teacher_samples[:12]
    val_set = teacher_samples[12:]

    def eval_split(split):
        with torch.no_grad():
            kls, t1s, t4s = [], [], []
            for s in split:
                kl, t1, t4 = forward_sample(s)
                kls.append(float(kl.item()))
                t1s.append(float(t1.item()))
                t4s.append(float(t4.item()))
            return sum(kls) / len(kls), sum(t1s) / len(t1s), sum(t4s) / len(t4s)

    base_val_kl, base_val_t1, base_val_t4 = eval_split(val_set)
    base_tr_kl, base_tr_t1, _ = eval_split(train_set)
    print(f'Step 0 (stock MTP): train_kl={base_tr_kl:.4f} top1={base_tr_t1:.3f} | '
          f'val_kl={base_val_kl:.4f} top1={base_val_t1:.3f} top4={base_val_t4:.3f}', flush=True)
    if base_val_t1 < 0.25:
        raise RuntimeError(f'Stock MTP step-0 top-1 agreement ({base_val_t1:.3f}) unexpectedly low; aborting')
    if eval_only:
        return {'repository': repository, 'revision': revision, 'sequences': len(sequences), 'seq_len': seq_len,
                'train_kl': base_tr_kl, 'train_top1': base_tr_t1,
                'val_kl': base_val_kl, 'val_top1': base_val_t1, 'val_top4': base_val_t4}

    groups = [{'params': list(params_mtp.values()), 'lr': lr_mtp, 'weight_decay': 0.0}]
    if params_gkv:
        groups.append({'params': list(params_gkv.values()), 'lr': lr_gkv, 'weight_decay': 1e-4})
    opt = torch.optim.AdamW(groups)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)

    best_val_kl = base_val_kl
    best_metrics = (base_val_kl, base_val_t1, base_val_t4)
    best_state = None

    for step_idx in range(1, steps + 1):
        sample = train_set[(step_idx - 1) % len(train_set)]
        opt.zero_grad(set_to_none=True)
        kl, _, _ = forward_sample(sample)
        reg = sum((p - anchors[k]).pow(2).mean() for k, p in params_mtp.items()) * 5e-2
        loss = kl + reg
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            [*params_mtp.values(), *params_gkv.values()], max_norm=1.0,
        )
        opt.step()
        sched.step()

        if step_idx % 20 == 0 or step_idx == steps:
            v_kl, v_t1, v_t4 = eval_split(val_set)
            print(f'Step {step_idx:3d}/{steps}: train_loss={loss.item():.4f} | '
                  f'val_kl={v_kl:.4f} top1={v_t1:.3f} top4={v_t4:.3f}', flush=True)
            if v_kl < best_val_kl:
                best_val_kl = v_kl
                best_metrics = (v_kl, v_t1, v_t4)
                best_state = (
                    {k: p.detach().to(torch.bfloat16).cpu().contiguous() for k, p in params_mtp.items()},
                    {k: p.detach().to(torch.float32 if k.endswith(('in_norm.weight', 'q_norm.weight', 'attn_sink'))
                                      else torch.bfloat16).cpu().contiguous()
                     for k, p in params_gkv.items()},
                )

    moe_sess.close()
    if best_state is None:
        raise RuntimeError('Distillation did not improve held-out validation KL over stock MTP')

    out_tensors = {}
    out_tensors.update(best_state[0])
    out_tensors.update(best_state[1])
    save_file(out_tensors, str(dest), metadata={
        'source': 'nemochonk-heretic-mtp-distill-v1',
        'base_val_kl': f'{base_val_kl:.6f}',
        'best_val_kl': f'{best_metrics[0]:.6f}',
        'base_val_top1': f'{base_val_t1:.4f}',
        'best_val_top1': f'{best_metrics[1]:.4f}',
    })
    summary = validate_overlay(dest)
    summary.update({
        'base_val_kl': round(base_val_kl, 6),
        'best_val_kl': round(best_metrics[0], 6),
        'base_val_top1': round(base_val_t1, 4),
        'best_val_top1': round(best_metrics[1], 4),
        'base_val_top4': round(base_val_t4, 4),
        'best_val_top4': round(best_metrics[2], 4),
        'steps': steps,
    })
    return summary


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='cmd', required=True)

    p_val = sub.add_parser('validate', help='Validate an --mtp-overlay safetensors file')
    p_val.add_argument('path', type=Path)

    p_fit = sub.add_parser('distill', help='Experimental: depth-1 KL distillation of an MTP overlay from Heretic '
                           'hidden/donor-KV states (small synthetic corpus, approximate tokenizer)')
    p_fit.add_argument('--output', type=Path, required=True)
    p_fit.add_argument('--no-global-kv-tap', action='store_true', help='Omit the 7-tensor GlobalKVTap bridge')
    p_fit.add_argument('--steps', type=int, default=160)
    p_fit.add_argument('--seq-len', type=int, default=160)

    p_probe = sub.add_parser('probe', help='Experimental: stock depth-1 MTP agreement with the 40-block target on '
                             'a cached checkpoint (same corpus and teacher as distill); no training or output file')
    p_probe.add_argument('--repository', required=True)
    p_probe.add_argument('--revision', required=True)
    p_probe.add_argument('--seq-len', type=int, default=160)

    args = parser.parse_args()
    if args.cmd == 'validate':
        info = validate_overlay(args.path)
    elif args.cmd == 'probe':
        info = distill_on_gpu(None, seq_len=args.seq_len, snapshot=(args.repository, args.revision), eval_only=True)
    else:
        info = distill_on_gpu(
            args.output,
            include_gkv=not args.no_global_kv_tap,
            steps=args.steps,
            seq_len=args.seq_len,
        )
    print(json.dumps(info, indent=2))


if __name__ == '__main__':
    main()
