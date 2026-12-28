#!/usr/bin/env python3
"""Regenerate NemoChonk's static recipe patches from the pinned hyperflare-recipes checkout.

Every patch comes from exact single-match source transforms (formerly tools/recipe_patches.py and
tools/export.py), generated with ``git diff`` on top of the patches it needs. Then every exporter
variant is applied with ``git apply`` to a clean checkout and compared byte for byte with the same
transforms applied directly. Nothing is written unless every variant reproduces.

    python3 model/scripts/build_recipe_patches.py RECIPES           # rewrite model/patches/nemochonk-recipes-*.patch
    python3 model/scripts/build_recipe_patches.py RECIPES --check   # exit 1 when a committed patch is stale

RECIPES is a local-inference-lab/hyperflare-recipes clone that contains the pinned commit
(model/stack.json releases[latest].recipes, or --revision). It is only read.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

MODEL = Path(__file__).resolve().parents[1]
PACKAGE = 'hyperflare_recipes'

# Patch name -> the patches it is generated on top of, in application order.
PATCHES: dict[str, tuple[str, ...]] = {
    'heretic': (),
    'gb10': ('heretic',),
    'slim': ('heretic', 'gb10'),
    'greedy': ('heretic',),
}
# Exporter variant -> patches in application order (model/stack.json exporter.variants).
VARIANTS: dict[str, tuple[str, ...]] = {
    'base': ('heretic',),
    'gb10': ('heretic', 'gb10'),
    'gb10-slim': ('heretic', 'gb10', 'slim'),
    'greedy': ('heretic', 'greedy'),
    'gb10-greedy': ('heretic', 'gb10', 'greedy'),
    'gb10-slim-greedy': ('heretic', 'gb10', 'slim', 'greedy'),
}

GREEDY_PATCH: tuple[str, str, str] = (
    'recipes/mistral5/recipe.py',
    '    sampling_defaults=SamplingDefaults(\n        temperature=1.0,\n        top_p=1.0,\n        top_k=-1,',
    '    sampling_defaults=SamplingDefaults(\n        temperature=1.0,\n        top_p=1.0,\n        top_k=1,',
)

GB10_PATCHES: tuple[tuple[str, str, str], ...] = (
    (
        'components/vocabulary.py',
        '    def __init__(self, source, weight, local_output, output, *, runtime, session,\n'
        '                 coordinator, name, activation_mode="a16", buffers=None, row_indices=None, workspace=None, gather=True,\n'
        '                 plan_override=None):',
        '    def __init__(self, source, weight, local_output, output, *, runtime, session,\n'
        '                 coordinator, name, activation_mode="a16", buffers=None, row_indices=None, workspace=None, gather=True,\n'
        '                 rounded=None, plan_override=None):',
    ),
    (
        'components/vocabulary.py',
        '            if local_output.dtype == torch.float32:\n'
        '                self.projection = WidenedQuantizedProjection(source, weight, local_output,\n'
        '                    session=session, name=f"{name}.projection", activation_mode=activation_mode, workspace=workspace,\n'
        '                    plan_override=plan_override)',
        '            if local_output.dtype == torch.float32:\n'
        '                self.projection = WidenedQuantizedProjection(source, weight, local_output,\n'
        '                    session=session, name=f"{name}.projection", activation_mode=activation_mode, workspace=workspace,\n'
        '                    rounded=rounded, plan_override=plan_override)',
    ),
    (
        'recipes/mistral5/decoder.py',
        '    moe: LatentMoEScratch\n'
        '    overlay_slab: torch.Tensor | None = None',
        '    moe: LatentMoEScratch\n'
        '    overlay_slab: torch.Tensor | None = None\n'
        '    local_logits_rounded: torch.Tensor | None = None',
    ),
    (
        'recipes/mistral5/decoder.py',
        '        allocate_tiered_prefill_acc: bool = False,\n'
        '        dedicated_selected_positions: bool = False,\n'
        '    ) -> DecoderScratch:',
        '        allocate_tiered_prefill_acc: bool = False,\n'
        '        dedicated_selected_positions: bool = False,\n'
        '        allocate_logits_rounded: bool = False,\n'
        '    ) -> DecoderScratch:',
    ),
    (
        'recipes/mistral5/decoder.py',
        '        local_logits: torch.Tensor | None = None\n'
        '        logits: torch.Tensor | None = None\n'
        '        if compute_logits:\n'
        '            logits_dtype = torch.float32 if config.unemb_logits_in_fp32 else torch.bfloat16\n'
        '            local_vocab = config.vocab_size // world_size\n'
        '            local_logits = torch.zeros((eff_logit_rows, local_vocab), dtype=logits_dtype, device=device)',
        '        local_logits: torch.Tensor | None = None\n'
        '        local_logits_rounded: torch.Tensor | None = None\n'
        '        logits: torch.Tensor | None = None\n'
        '        if compute_logits:\n'
        '            logits_dtype = torch.float32 if config.unemb_logits_in_fp32 else torch.bfloat16\n'
        '            local_vocab = config.vocab_size // world_size\n'
        '            local_logits = torch.zeros((eff_logit_rows, local_vocab), dtype=logits_dtype, device=device)\n'
        '            if allocate_logits_rounded and logits_dtype == torch.float32:\n'
        '                local_logits_rounded = torch.zeros((eff_logit_rows, local_vocab), dtype=torch.bfloat16, device=device)',
    ),
    (
        'recipes/mistral5/decoder.py',
        '                allocate_tiered_prefill_acc=allocate_tiered_prefill_acc,\n'
        '            ),\n'
        '            overlay_slab=slab,\n'
        '        )',
        '                allocate_tiered_prefill_acc=allocate_tiered_prefill_acc,\n'
        '            ),\n'
        '            overlay_slab=slab,\n'
        '            local_logits_rounded=local_logits_rounded,\n'
        '        )',
    ),
    (
        'recipes/mistral5/decoder.py',
        '        if eff_logit_rows is None:\n'
        '            local_logits = self.local_logits\n'
        '            logits = local_logits if not gather_logits else self.logits\n'
        '        else:\n'
        '            local_logits = None if self.local_logits is None else self.local_logits[:eff_logit_rows]',
        '        if eff_logit_rows is None:\n'
        '            local_logits = self.local_logits\n'
        '            local_logits_rounded = self.local_logits_rounded\n'
        '            logits = local_logits if not gather_logits else self.logits\n'
        '        else:\n'
        '            local_logits = None if self.local_logits is None else self.local_logits[:eff_logit_rows]\n'
        '            local_logits_rounded = (\n'
        '                None if self.local_logits_rounded is None else self.local_logits_rounded[:eff_logit_rows]\n'
        '            )',
    ),
    (
        'recipes/mistral5/decoder.py',
        '            moe=self.moe.rows(tokens),\n'
        '            overlay_slab=self.overlay_slab,\n'
        '        )',
        '            moe=self.moe.rows(tokens),\n'
        '            overlay_slab=self.overlay_slab,\n'
        '            local_logits_rounded=local_logits_rounded,\n'
        '        )',
    ),
    (
        'recipes/mistral5/decoder.py',
        'def _decoder_moe_reserve_sms(\n'
        '    *,\n'
        '    stream_overlap: bool,\n'
        '    mode: str,\n'
        '    device: torch.device,\n'
        '    collective_sms: int,\n'
        ') -> int:\n'
        '    """Return SMs reserved from overlapped routed MoE for collectives and concurrent mixers."""\n'
        '    if stream_overlap and mode not in ("prefill", "mixed") and device.type == "cuda":\n'
        '        sm_count = int(torch.cuda.get_device_properties(device).multi_processor_count)\n'
        '        return max(collective_sms, max(4, sm_count // 4))\n'
        '    return collective_sms',
        'def _decoder_moe_reserve_sms(\n'
        '    *,\n'
        '    stream_overlap: bool,\n'
        '    mode: str,\n'
        '    device: torch.device,\n'
        '    collective_sms: int,\n'
        '    sm121_full_moe: bool = False,\n'
        ') -> int:\n'
        '    """Return SMs reserved from overlapped routed MoE for collectives and concurrent mixers."""\n'
        '    if stream_overlap and mode not in ("prefill", "mixed") and device.type == "cuda":\n'
        '        if sm121_full_moe and torch.cuda.get_device_capability(device) == (12, 1):\n'
        '            return collective_sms\n'
        '        sm_count = int(torch.cuda.get_device_properties(device).multi_processor_count)\n'
        '        return max(collective_sms, max(4, sm_count // 4))\n'
        '    return collective_sms',
    ),
    (
        'recipes/mistral5/decoder.py',
        '            else _decoder_moe_reserve_sms(\n'
        '                stream_overlap=self.stream_overlap,\n'
        '                mode=self.mode,\n'
        '                device=self.device,\n'
        '                collective_sms=collective_sms,\n'
        '            )',
        '            else _decoder_moe_reserve_sms(\n'
        '                stream_overlap=self.stream_overlap,\n'
        '                mode=self.mode,\n'
        '                device=self.device,\n'
        '                collective_sms=collective_sms,\n'
        '                sm121_full_moe=getattr(weights, "sm121_full_moe", False),\n'
        '            )',
    ),
    (
        'recipes/mistral5/decoder.py',
        '                allocate_tiered_prefill_acc=decoder_needs_tiered_prefill_acc(weights, self.tokens, mode=mode),\n'
        '                dedicated_selected_positions=pool.include_donor_indices,\n'
        '            )',
        '                allocate_tiered_prefill_acc=decoder_needs_tiered_prefill_acc(weights, self.tokens, mode=mode),\n'
        '                dedicated_selected_positions=pool.include_donor_indices,\n'
        '                allocate_logits_rounded=not isinstance(weights.lm_head, torch.Tensor),\n'
        '            )',
    ),
    (
        'recipes/mistral5/decoder.py',
        '            self.lm_head = PreparedVocabularyProjection(\n'
        '                self.scratch.selected_hidden,\n'
        '                weights.lm_head,\n'
        '                self.scratch.local_logits,\n'
        '                self.scratch.logits,\n'
        '                runtime=vocab_rt if gather else None,\n'
        '                session=session,\n'
        '                coordinator=coordinator,\n'
        '                name=f"{name}.lm_head",\n'
        '                gather=gather,\n'
        '            )',
        '            self.lm_head = PreparedVocabularyProjection(\n'
        '                self.scratch.selected_hidden,\n'
        '                weights.lm_head,\n'
        '                self.scratch.local_logits,\n'
        '                self.scratch.logits,\n'
        '                runtime=vocab_rt if gather else None,\n'
        '                session=session,\n'
        '                coordinator=coordinator,\n'
        '                name=f"{name}.lm_head",\n'
        '                workspace=workspace,\n'
        '                rounded=self.scratch.local_logits_rounded,\n'
        '                gather=gather,\n'
        '            )',
    ),
    (
        'recipes/mistral5/mtp.py',
        '        self.logits_rounded: torch.Tensor | None = None\n'
        '        if lm_head is not None:\n'
        '            local_vocab = _lm_head_out_features(lm_head)\n'
        '            logits_dtype = torch.float32 if config.unemb_logits_in_fp32 else torch.bfloat16\n'
        '            self.logits = torch.zeros((rows, local_vocab), dtype=logits_dtype, device=device)\n'
        '            from hyperflare_recipes.components.bf12_csr import (\n'
        '                BF12CSRProjection,\n'
        '                is_bf12_csr_weight,\n'
        '            )\n'
        '\n'
        '            if isinstance(lm_head, torch.Tensor):\n'
        '                self.lm_head_proj: (\n'
        '                    UnquantizedProjection\n'
        '                    | BF12CSRProjection\n'
        '                    | QuantizedProjection\n'
        '                    | WidenedQuantizedProjection\n'
        '                    | None\n'
        '                ) = UnquantizedProjection(\n'
        '                    self.output_hidden,\n'
        '                    lm_head,\n'
        '                    self.logits,\n'
        '                    session=session,\n'
        '                    name=f"{name}.lm_head",\n'
        '                )\n'
        '            elif is_bf12_csr_weight(lm_head):\n'
        '                self.lm_head_proj = BF12CSRProjection(\n'
        '                    self.output_hidden,\n'
        '                    lm_head,\n'
        '                    self.logits,\n'
        '                    session=session,\n'
        '                    name=f"{name}.lm_head",\n'
        '                )\n'
        '            elif logits_dtype == torch.float32:\n'
        '                self.logits_rounded = torch.zeros((rows, local_vocab), dtype=torch.bfloat16, device=device)\n'
        '                self.lm_head_proj = WidenedQuantizedProjection(\n'
        '                    self.output_hidden,\n'
        '                    lm_head,\n'
        '                    self.logits,\n'
        '                    session=session,\n'
        '                    name=f"{name}.lm_head",\n'
        '                    activation_mode="a16",\n'
        '                    workspace=workspace,\n'
        '                    rounded=self.logits_rounded,\n'
        '                )\n'
        '            else:\n'
        '                self.lm_head_proj = QuantizedProjection(\n'
        '                    self.output_hidden,\n'
        '                    lm_head,\n'
        '                    self.logits,\n'
        '                    session=session,\n'
        '                    name=f"{name}.lm_head",\n'
        '                    activation_mode="a16",\n'
        '                    workspace=workspace,\n'
        '                )',
        '        self.logits_rounded: torch.Tensor | None = None\n'
        '        self.logits_shortlist: int | None = None\n'
        '        if lm_head is not None:\n'
        '            local_vocab = _lm_head_out_features(lm_head)\n'
        '            full_vocab = config.local_vocab_size(shard)\n'
        '            if not 0 < local_vocab <= full_vocab:\n'
        '                raise ValueError(f"MTP draft vocabulary {local_vocab} must lie in (0, {full_vocab}]")\n'
        '            logits_dtype = torch.float32 if config.unemb_logits_in_fp32 else torch.bfloat16\n'
        '            self.logits = torch.zeros((rows, full_vocab), dtype=logits_dtype, device=device)\n'
        '            proj_out = self.logits if local_vocab == full_vocab else self.logits[:, :local_vocab]\n'
        '            if local_vocab < full_vocab:\n'
        '                self.logits_shortlist = local_vocab\n'
        '            from hyperflare_recipes.components.bf12_csr import (\n'
        '                BF12CSRProjection,\n'
        '                is_bf12_csr_weight,\n'
        '            )\n'
        '\n'
        '            if isinstance(lm_head, torch.Tensor):\n'
        '                self.lm_head_proj: (\n'
        '                    UnquantizedProjection\n'
        '                    | BF12CSRProjection\n'
        '                    | QuantizedProjection\n'
        '                    | WidenedQuantizedProjection\n'
        '                    | None\n'
        '                ) = UnquantizedProjection(\n'
        '                    self.output_hidden,\n'
        '                    lm_head,\n'
        '                    proj_out,\n'
        '                    session=session,\n'
        '                    name=f"{name}.lm_head",\n'
        '                )\n'
        '            elif is_bf12_csr_weight(lm_head):\n'
        '                self.lm_head_proj = BF12CSRProjection(\n'
        '                    self.output_hidden,\n'
        '                    lm_head,\n'
        '                    proj_out,\n'
        '                    session=session,\n'
        '                    name=f"{name}.lm_head",\n'
        '                )\n'
        '            elif logits_dtype == torch.float32:\n'
        '                self.logits_rounded = torch.zeros((rows, local_vocab), dtype=torch.bfloat16, device=device)\n'
        '                self.lm_head_proj = WidenedQuantizedProjection(\n'
        '                    self.output_hidden,\n'
        '                    lm_head,\n'
        '                    proj_out,\n'
        '                    session=session,\n'
        '                    name=f"{name}.lm_head",\n'
        '                    activation_mode="a16",\n'
        '                    workspace=workspace,\n'
        '                    rounded=self.logits_rounded,\n'
        '                )\n'
        '            else:\n'
        '                self.lm_head_proj = QuantizedProjection(\n'
        '                    self.output_hidden,\n'
        '                    lm_head,\n'
        '                    proj_out,\n'
        '                    session=session,\n'
        '                    name=f"{name}.lm_head",\n'
        '                    activation_mode="a16",\n'
        '                    workspace=workspace,\n'
        '                )',
    ),
    (
        'recipes/mistral5/mtp.py',
        '        if compute_logits and self.lm_head_proj is not None:\n'
        '            self.lm_head_proj(self.output_hidden)',
        '        if compute_logits and self.lm_head_proj is not None:\n'
        '            if self.logits_shortlist is not None:\n'
        '                self.logits[:, self.logits_shortlist :].fill_(float("-inf"))\n'
        '            self.lm_head_proj(self.output_hidden)',
    ),
    (
        'recipes/mistral5/weights.py',
        '    norm: torch.Tensor\n'
        '    lm_head: torch.Tensor | object\n'
        '    blocks: tuple[BlockWeights, ...]\n'
        '    mtp: MTPWeights | None\n'
        '    allocated_bytes: int\n'
        '    steering: SteeringSidecarV2 | None = None\n'
        '    mapped_host_bytes: int = 0',
        '    norm: torch.Tensor\n'
        '    lm_head: torch.Tensor | object\n'
        '    blocks: tuple[BlockWeights, ...]\n'
        '    mtp: MTPWeights | None\n'
        '    allocated_bytes: int\n'
        '    steering: SteeringSidecarV2 | None = None\n'
        '    mapped_host_bytes: int = 0\n'
        '    sm121_full_moe: bool = False',
    ),
    (
        'recipes/mistral5/weights.py',
        '        gdp_quantization: str | None = None,\n'
        '        lm_head_quantization: str | None = None,\n'
        '        steering_sidecar: str | Path | None = None,\n',
        '        gdp_quantization: str | None = None,\n'
        '        lm_head_quantization: str | None = None,\n'
        '        draft_vocab_size: int | None = None,\n'
        '        sm121_full_moe: bool = False,\n'
        '        steering_sidecar: str | Path | None = None,\n',
    ),
    (
        'recipes/mistral5/weights.py',
        '        if lm_head_quantization not in (None, "bf12"):\n'
        '            raise ValueError(\n'
        '                f"lm_head_quantization must be None or \'bf12\', got {lm_head_quantization!r}"\n'
        '            )\n'
        '        load_mtp = bool(include_mtp and manifest.config.mtp is not None)',
        '        if lm_head_quantization not in (None, "bf12", "mxfp8", "nvfp4"):\n'
        '            raise ValueError(\n'
        '                f"lm_head_quantization must be None, \'bf12\', \'mxfp8\', or \'nvfp4\', got {lm_head_quantization!r}"\n'
        '            )\n'
        '        load_mtp = bool(include_mtp and manifest.config.mtp is not None)\n'
        '        if draft_vocab_size is not None:\n'
        '            if shard.world_size != 1 or draft_head_quantization is None:\n'
        '                raise ValueError("draft_vocab_size requires TP=1 and quantized draft_head_quantization")\n'
        '            if not 128 <= draft_vocab_size <= manifest.config.vocab_size or draft_vocab_size % 128 != 0:\n'
        '                raise ValueError(f"draft_vocab_size must be a 128-aligned integer in [128, {manifest.config.vocab_size}]")',
    ),
    (
        'recipes/mistral5/weights.py',
        '                else:\n'
        '                    lm_head = loader.load_lm_head()\n'
        '            if lm_head_quantization == "bf12" and torch.device(device).type == "cuda":',
        # A temporary BF16 head must outlive the strict transient scopes until both heads are quantized.
        '            if lm_head_quantization != "bf12":\n'
        '                raw_lm_head = loader.load_lm_head(temporary=lm_head_quantization is not None)\n'
        '            if lm_head_quantization == "bf12" and torch.device(device).type == "cuda":',
    ),
    (
        'recipes/mistral5/weights.py',
        '                            raw_lm_head,\n'
        '                            draft_head_quantization,\n'
        '                            norm_weight=mtp_norm,',
        '                            raw_lm_head if draft_vocab_size is None else raw_lm_head[:draft_vocab_size],\n'
        '                            draft_head_quantization,\n'
        '                            norm_weight=mtp_norm,',
    ),
    (
        'recipes/mistral5/weights.py',
        '                            draft_head=(\n'
        '                                draft_head\n'
        '                                if draft_head is not None\n'
        '                                else _quantize_draft_head(\n'
        '                                    lm_head,\n'
        '                                    draft_head_quantization,\n'
        '                                    norm_weight=mtp.norm,\n'
        '                                )\n'
        '                            ),\n'
        '                        )\n'
        '            else:\n'
        '                mtp = None',
        '                            draft_head=(\n'
        '                                draft_head\n'
        '                                if draft_head is not None\n'
        '                                else _quantize_draft_head(\n'
        '                                    raw_lm_head if draft_vocab_size is None else raw_lm_head[:draft_vocab_size],\n'
        '                                    draft_head_quantization,\n'
        '                                    norm_weight=mtp.norm,\n'
        '                                )\n'
        '                            ),\n'
        '                        )\n'
        '            else:\n'
        '                mtp = None\n'
        '            if lm_head_quantization != "bf12":\n'
        '                with transient_storage_context(core_storage):\n'
        '                    lm_head = (\n'
        '                        raw_lm_head\n'
        '                        if lm_head_quantization is None\n'
        '                        else _quantize_draft_head(raw_lm_head, lm_head_quantization, norm_weight=norm)\n'
        '                    )\n'
        '                del raw_lm_head',
    ),
    (
        'recipes/mistral5/weights.py',
        '            steering=steering,\n'
        '            mapped_host_bytes=loader.mapped_host_bytes,\n'
        '        )',
        '            steering=steering,\n'
        '            mapped_host_bytes=loader.mapped_host_bytes,\n'
        '            sm121_full_moe=bool(sm121_full_moe),\n'
        '        )',
    ),
    (
        'recipes/mistral5/recipe.py',
        'def _nvfp4_draft_head_bytes(world_size: int, *, hidden_size: int = _NANO_HIDDEN_SIZE) -> int:\n'
        '    """Per-rank persistent NVFP4 draft head bytes (4-bit values, 128-padded swizzled E4M3 scales, FP32 gain)."""\n'
        '    local_rows = _VOCAB_SIZE // world_size\n'
        '    scale_rows = -(-local_rows // 128) * 128\n'
        '    scale_cols = -(-(hidden_size // 16) // 4) * 4\n'
        '    return local_rows * (hidden_size // 2) + scale_rows * scale_cols + 4\n'
        '\n'
        '\n'
        'def _mxfp8_draft_head_bytes(world_size: int, *, hidden_size: int = _NANO_HIDDEN_SIZE) -> int:\n'
        '    """Per-rank persistent MXFP8 draft head bytes (E4M3 values plus row-major and MMA-swizzled UE8M0 scales)."""\n'
        '    local_rows = _VOCAB_SIZE // world_size\n'
        '    return mxfp8_packed_bytes(local_rows, hidden_size)\n'
        '\n'
        '\n'
        'def _draft_head_bytes(fmt: str, world_size: int, *, hidden_size: int = _NANO_HIDDEN_SIZE) -> int:\n'
        '    if fmt == "nvfp4":\n'
        '        return _nvfp4_draft_head_bytes(world_size, hidden_size=hidden_size)\n'
        '    if fmt == "mxfp8":\n'
        '        return _mxfp8_draft_head_bytes(world_size, hidden_size=hidden_size)\n'
        '    raise ValueError(f"unsupported Mistral 5 draft head quantization format: {fmt!r}")',
        'def _nvfp4_draft_head_bytes(\n'
        '    world_size: int, *, hidden_size: int = _NANO_HIDDEN_SIZE, vocab_size: int = _VOCAB_SIZE\n'
        ') -> int:\n'
        '    """Per-rank persistent NVFP4 draft head bytes (4-bit values, 128-padded swizzled E4M3 scales, FP32 gain)."""\n'
        '    local_rows = vocab_size // world_size\n'
        '    scale_rows = -(-local_rows // 128) * 128\n'
        '    scale_cols = -(-(hidden_size // 16) // 4) * 4\n'
        '    return local_rows * (hidden_size // 2) + scale_rows * scale_cols + 4\n'
        '\n'
        '\n'
        'def _mxfp8_draft_head_bytes(\n'
        '    world_size: int, *, hidden_size: int = _NANO_HIDDEN_SIZE, vocab_size: int = _VOCAB_SIZE\n'
        ') -> int:\n'
        '    """Per-rank persistent MXFP8 draft head bytes (E4M3 values plus row-major and MMA-swizzled UE8M0 scales)."""\n'
        '    local_rows = vocab_size // world_size\n'
        '    return mxfp8_packed_bytes(local_rows, hidden_size)\n'
        '\n'
        '\n'
        'def _draft_head_bytes(\n'
        '    fmt: str, world_size: int, *, hidden_size: int = _NANO_HIDDEN_SIZE, vocab_size: int = _VOCAB_SIZE\n'
        ') -> int:\n'
        '    if fmt == "nvfp4":\n'
        '        return _nvfp4_draft_head_bytes(world_size, hidden_size=hidden_size, vocab_size=vocab_size)\n'
        '    if fmt == "mxfp8":\n'
        '        return _mxfp8_draft_head_bytes(world_size, hidden_size=hidden_size, vocab_size=vocab_size)\n'
        '    raise ValueError(f"unsupported Mistral 5 draft head quantization format: {fmt!r}")',
    ),
    (
        'recipes/mistral5/recipe.py',
        '    localspark: LocalSparkParameters = LocalSparkParameters()',
        '    localspark: LocalSparkParameters = LocalSparkParameters()\n'
        '    draft_vocab_size: int | None = param(\n'
        '        None,\n'
        '        flag="--draft-vocab-size",\n'
        '        metavar="N",\n'
        '        value_type=int,\n'
        '        min_value=128,\n'
        '        requires_speculation=True,\n'
        '        group="advanced options",\n'
        '        scope=ParameterScope.DRAFT_WEIGHT,\n'
        '        default_label="full 262144",\n'
        '        help="restrict quantized MTP draft head to the leading N Tekken tokens while verifying full 262144",\n'
        '        status_label=lambda v: f"draft vocab {v}" if v else None,\n'
        '    )\n'
        '    sm121_full_moe: bool = param(\n'
        '        False,\n'
        '        flag="--sm121-full-moe",\n'
        '        group="advanced options",\n'
        '        scope=ParameterScope.DEPLOYMENT,\n'
        '        help="give persistent b12x routed MoE all 48 SMs on SM121 TP=1 instead of reserving 12 SMs",\n'
        '        status_label=lambda v: "SM121 full MoE" if v else None,\n'
        '    )',
    ),
    (
        'recipes/mistral5/recipe.py',
        '        if self.steering_sidecar is not None:\n'
        '            sidecar_path = Path(self.steering_sidecar).expanduser()',
        '        if self.draft_vocab_size is not None:\n'
        '            if self.draft_quantization.draft_head_quantization is None:\n'
        '                raise UsageError("--draft-vocab-size requires --draft-head-quantization")\n'
        '            if context.world_size is not None and context.world_size != 1:\n'
        '                raise UsageError("--draft-vocab-size is only supported on TP=1")\n'
        '            if self.draft_vocab_size > _VOCAB_SIZE or self.draft_vocab_size % 128 != 0:\n'
        '                raise UsageError(f"--draft-vocab-size must be a 128-aligned integer <= {_VOCAB_SIZE}")\n'
        '        if self.steering_sidecar is not None:\n'
        '            sidecar_path = Path(self.steering_sidecar).expanduser()',
    ),
    (
        'recipes/mistral5/recipe.py',
        '        fmt = self.draft_quantization.draft_head_quantization\n'
        '        if fmt is not None and spec_active and context.world_size is not None:\n'
        '            weights_bytes += _draft_head_bytes(fmt, context.world_size, hidden_size=hidden_size)',
        '        fmt = self.draft_quantization.draft_head_quantization\n'
        '        draft_rows = self.draft_vocab_size or _VOCAB_SIZE\n'
        '        if fmt is not None and spec_active and context.world_size is not None:\n'
        '            weights_bytes += _draft_head_bytes(\n'
        '                fmt, context.world_size, hidden_size=hidden_size, vocab_size=draft_rows\n'
        '            )\n'
        '        if self.lm_head_quantization.lm_head_quantization in ("mxfp8", "nvfp4") and context.world_size is not None:\n'
        '            bf16_lm = (_VOCAB_SIZE // context.world_size) * hidden_size * 2\n'
        '            weights_bytes -= bf16_lm - _draft_head_bytes(\n'
        '                self.lm_head_quantization.lm_head_quantization, context.world_size, hidden_size=hidden_size\n'
        '            )',
    ),
    (
        'recipes/mistral5/bootstrap.py',
        '    @property\n'
        '    def gdp_quantization(self) -> str | None:\n'
        '        return self.parameters.gdp_quantization.gdp_quantization',
        '    @property\n'
        '    def gdp_quantization(self) -> str | None:\n'
        '        return self.parameters.gdp_quantization.gdp_quantization\n'
        '\n'
        '    @property\n'
        '    def draft_vocab_size(self) -> int | None:\n'
        '        return self.parameters.draft_vocab_size\n'
        '\n'
        '    @property\n'
        '    def sm121_full_moe(self) -> bool:\n'
        '        return bool(self.parameters.sm121_full_moe)',
    ),
    (
        'recipes/mistral5/bootstrap.py',
        '            allocate_tiered_prefill_acc=decoder_needs_tiered_prefill_acc(\n'
        '                weights, max_verify_tokens, mode="verify"\n'
        '            ),\n'
        '            dedicated_selected_positions=pool.include_donor_indices,\n'
        '        )',
        '            allocate_tiered_prefill_acc=decoder_needs_tiered_prefill_acc(\n'
        '                weights, max_verify_tokens, mode="verify"\n'
        '            ),\n'
        '            dedicated_selected_positions=pool.include_donor_indices,\n'
        '            allocate_logits_rounded=not isinstance(weights.lm_head, torch.Tensor),\n'
        '        )',
    ),
    (
        'recipes/mistral5/bootstrap.py',
        '    if config.gdp_quantization is not None:\n'
        '        tuning_payload["gdp_quantization"] = config.gdp_quantization\n'
        '        forward_namespace["gdp_quantization"] = config.gdp_quantization',
        '    if config.gdp_quantization is not None:\n'
        '        tuning_payload["gdp_quantization"] = config.gdp_quantization\n'
        '        forward_namespace["gdp_quantization"] = config.gdp_quantization\n'
        '    if config.draft_vocab_size is not None:\n'
        '        forward_namespace["draft_vocab_size"] = config.draft_vocab_size\n'
        '    if config.sm121_full_moe:\n'
        '        forward_namespace["sm121_full_moe"] = True',
    ),
    (
        'recipes/mistral5/bootstrap.py',
        '                gdp_quantization=config.gdp_quantization,\n'
        '                lm_head_quantization=config.lm_head_quantization,\n'
        '                steering_sidecar=config.steering_sidecar,',
        '                gdp_quantization=config.gdp_quantization,\n'
        '                lm_head_quantization=config.lm_head_quantization,\n'
        '                draft_vocab_size=config.draft_vocab_size,\n'
        '                sm121_full_moe=config.sm121_full_moe,\n'
        '                steering_sidecar=config.steering_sidecar,',
    ),
    (
        'recipes/mistral5/bootstrap.py',
        '            allocate_tiered_scratch=tiered.enabled,\n'
        '            allocate_tiered_prefill_acc=tiered.enabled,\n'
        '            dedicated_selected_positions=pool.include_donor_indices,\n'
        '        )',
        '            allocate_tiered_scratch=tiered.enabled,\n'
        '            allocate_tiered_prefill_acc=tiered.enabled,\n'
        '            dedicated_selected_positions=pool.include_donor_indices,\n'
        '            allocate_logits_rounded=not isinstance(weights.lm_head, torch.Tensor),\n'
        '        )',
    ),
    (
        'recipes/mistral5/recipe.py',
        '        choices=("bf12",),\n'
        '        scope=ParameterScope.TARGET_WEIGHT,\n'
        '        default_label="checkpoint precision",\n'
        '        help="losslessly pack lm_head into bit-exact BF12 + CSR storage on SM120/SM121;"\n'
        '        " saves ~380 MiB / world_size and accelerates bandwidth-bound vocabulary projection",',
        '        choices=("bf12", "mxfp8", "nvfp4"),\n'
        '        scope=ParameterScope.TARGET_WEIGHT,\n'
        '        default_label="checkpoint precision",\n'
        '        help="losslessly pack lm_head into bit-exact BF12 + CSR storage on SM120/SM121;"\n'
        '        " saves ~380 MiB / world_size and accelerates bandwidth-bound vocabulary projection."\n'
        '        " mxfp8 (-720 MiB) and nvfp4 (-1104 MiB) are lossy quantizations with FP32 widened logits",',
    ),
    (
        'recipes/mistral5/bootstrap.py',
        '        if self.lm_head_quantization not in (None, "bf12"):\n'
        '            raise ValueError(\n'
        '                f"lm_head_quantization must be None or \'bf12\', got {self.lm_head_quantization!r}"\n'
        '            )',
        '        if self.lm_head_quantization not in (None, "bf12", "mxfp8", "nvfp4"):\n'
        '            raise ValueError(\n'
        '                f"lm_head_quantization must be None, \'bf12\', \'mxfp8\', or \'nvfp4\', got {self.lm_head_quantization!r}"\n'
        '            )',
    ),
)


# Lossless 12-bit GDP wqkv_gate storage (--gdp-quantization slim12). New files copy verbatim.
SLIM_FILES: dict[str, Path] = {
    'components/slim_bf16.py': MODEL / 'recipe_overlay/slim_bf16.py',
}
_GDP_CHECK = ('        if gdp_quantization not in (None, "mxfp8"):\n'
              '            raise ValueError(f"gdp_quantization must be None or \'mxfp8\', got {gdp_quantization!r}")')
_GDP_CHECK_SLIM = ('        if gdp_quantization not in (None, "mxfp8", "slim12"):\n'
                   '            raise ValueError(f"gdp_quantization must be None, \'mxfp8\' or \'slim12\', got {gdp_quantization!r}")')
# The lm_head is not slimmed: upstream --lm-head-quantization bf12 is the lossless head path.
SLIM_PATCHES: tuple[tuple[str, str, str], ...] = (
    (
        'components/linear.py',
        '    if isinstance(weight, torch.Tensor):\n'
        '        return UnquantizedProjection(source, weight, output, session=session, name=name, bias=bias)',
        '    from .slim_bf16 import SlimBF16Weight, SlimProjection\n'
        '    if isinstance(weight, SlimBF16Weight):\n'
        '        if encoded is not None or bias is not None or source_activation != "identity":\n'
        '            raise ValueError(f"{name}: slim BF16 projections take plain BF16 activations without bias")\n'
        '        return SlimProjection(source, weight, output, session=session, name=name)\n'
        '    if isinstance(weight, torch.Tensor):\n'
        '        return UnquantizedProjection(source, weight, output, session=session, name=name, bias=bias)',
    ),
    (
        'recipes/mistral5/decoder.py',
        'def _is_mxfp8_weight(weight) -> bool:\n    return not isinstance(weight, torch.Tensor)',
        'def _is_mxfp8_weight(weight) -> bool:\n'
        '    from hyperflare_recipes.components.slim_bf16 import SlimBF16Weight\n'
        '    return not isinstance(weight, (torch.Tensor, SlimBF16Weight))',
    ),
    (
        'recipes/mistral5/recipe.py',
        '        flag="--gdp-quantization",\n        choices=("mxfp8",),',
        '        flag="--gdp-quantization",\n        choices=("mxfp8", "slim12"),',
    ),
    (
        'recipes/mistral5/recipe.py',
        '        if self.uses_low_vram_host_mapped_weights(context):\n            embed_bytes',
        '        if self.gdp_quantization.gdp_quantization == "slim12" and context.world_size is not None:\n'
        '            gdp_hidden, gdp_layers, qkv_gate_rows, _ = _gdp_mxfp8_dimensions(context.checkpoint)\n'
        '            weights_bytes += 3 * gdp_hidden * gdp_layers * (qkv_gate_rows // context.world_size) // 2\n'
        '        if self.uses_low_vram_host_mapped_weights(context):\n            embed_bytes',
    ),
    (
        'recipes/mistral5/bootstrap.py',
        '        if self.gdp_quantization not in (None, "mxfp8"):\n'
        '            raise ValueError(\n'
        '                f"gdp_quantization must be None or \'mxfp8\', got {self.gdp_quantization!r}"\n'
        '            )',
        '        if self.gdp_quantization not in (None, "mxfp8", "slim12"):\n'
        '            raise ValueError(\n'
        '                f"gdp_quantization must be None, \'mxfp8\' or \'slim12\', got {self.gdp_quantization!r}"\n'
        '            )',
    ),
    (
        'recipes/mistral5/weights.py',
        '                f"draft_head_quantization must be None, \'nvfp4\', or \'mxfp8\', got {draft_head_quantization!r}"\n'
        '            )\n' + _GDP_CHECK,
        '                f"draft_head_quantization must be None, \'nvfp4\', or \'mxfp8\', got {draft_head_quantization!r}"\n'
        '            )\n' + _GDP_CHECK_SLIM,
    ),
    (
        'recipes/mistral5/weights.py',
        '        """Load one complete fused decoder block (mixer + optional dense FFN or shortcut MoE)."""\n' + _GDP_CHECK,
        '        """Load one complete fused decoder block (mixer + optional dense FFN or shortcut MoE)."""\n' + _GDP_CHECK_SLIM,
    ),
    (
        'recipes/mistral5/weights.py',
        '                quantize_mxfp8=(gdp_quantization == "mxfp8"),\n                temporary=temporary,\n            )',
        '                quantize_mxfp8=(gdp_quantization == "mxfp8"),\n'
        '                slim12=(gdp_quantization == "slim12"),\n'
        '                temporary=temporary,\n            )',
    ),
    (
        'recipes/mistral5/weights.py',
        '        quantize_mxfp8: bool = False,\n        temporary: bool = False,\n    ) -> GDPWeights:',
        '        quantize_mxfp8: bool = False,\n        slim12: bool = False,\n        temporary: bool = False,\n    ) -> GDPWeights:',
    ),
    (
        'recipes/mistral5/weights.py',
        '                row_ranges=(q_range, k_range, v_range, o_range),\n'
        '                temporary=temporary,\n'
        '            )\n'
        '        w_decay_beta = self.load_bf16_linear_group(',
        '                row_ranges=(q_range, k_range, v_range, o_range),\n'
        '                temporary=temporary,\n'
        '            )\n'
        '            if slim12:\n'
        '                from hyperflare_recipes.components.slim_bf16 import encode_slim_bf16\n'
        '                wqkv_gate = encode_slim_bf16(wqkv_gate, allocate=None if temporary else persistent_empty)\n'
        '        w_decay_beta = self.load_bf16_linear_group(',
    ),
)


_USAGE = ('def usage(prepared):\n'
          '    report = prepared.memory_report\n'
          '    return tuple(RankUsage(rank["pages"], rank["free_device_bytes"]) for rank in report.get("ranks", (report,)))\n')
_USAGE_GB10 = (
    'def usage(prepared):\n'
    '    report = prepared.memory_report\n'
    '    ranks = tuple(RankUsage(rank["pages"], rank["free_device_bytes"]) for rank in report.get("ranks", (report,)))\n'
    '    # NemoChonk: on GB10 CUDA free excludes reclaimable file cache. Use the planner\'s live DRAM budget.\n'
    '    from ignition.cli.preparation import Host\n'
    '\n'
    '    gpus = Host.discover().gpus\n'
    '    if len(ranks) == 1 and len(gpus) == 1 and gpus[0].integrated:\n'
    '        (rank,), (gpu,) = ranks, gpus\n'
    '        print(f"After capture: {gpu.free_bytes / 2**30:.2f} GiB available on {gpu.name} "\n'
    '              f"({rank.free_bytes / 2**30:.2f} GiB CUDA free)", flush=True)\n'
    '        ranks = (replace(rank, free_bytes=gpu.free_bytes),)\n'
    '    return ranks\n'
)
_NANO_ALIASES = '        _nano_checkpoint("nemochonk-nano"),\n        _nano_checkpoint("mistral5"),\n'


def heretic_patches(checkpoint: dict) -> tuple[tuple[str, str, str], ...]:
    """Checkpoint alias ``nemochonk-heretic`` and the GB10 unified-memory usage override.

    The alias copies the Nano Preview declaration (same architecture, costs and ranks) with the
    pinned repository, revision, stored bytes and served name from model/checkpoint.json.
    """
    repository, revision = checkpoint['repository'], checkpoint['revision']
    if not re.fullmatch(r'[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+', repository):
        raise ValueError(f'checkpoint repository is not ORG/NAME: {repository!r}')
    if not re.fullmatch(r'[0-9a-f]{40}', revision):
        raise ValueError(f'checkpoint revision is not a 40-hex commit: {revision!r}')
    stored = sum(size for name, (size, _) in checkpoint['files'].items() if name.endswith('.safetensors'))
    if stored <= 0:
        raise ValueError('checkpoint lists no safetensors shards')
    alias = (
        _NANO_ALIASES
        + '        replace(\n'
        '            _nano_checkpoint("nemochonk-heretic"),\n'
        f'            repository="{repository}",\n'
        f'            revision="{revision}",\n'
        f'            stored_bytes={stored:_},\n'
        f'            served_model_name="{repository.split("/")[1]}",\n'
        '        ),\n'
    )
    return (
        ('recipes/mistral5/recipe.py', _USAGE, _USAGE_GB10),
        ('recipes/mistral5/recipe.py', _NANO_ALIASES, alias),
    )


def selected_patches(*, greedy: bool = False, gb10: bool = False,
                     slim: bool = False) -> tuple[tuple[str, str, str], ...]:
    """The former tools/recipe_patches.py transforms in their original order."""
    if slim and not gb10:
        raise ValueError('slim12 patches extend the GB10 patches; select gb10=True')
    patches: list[tuple[str, str, str]] = []
    if greedy:
        patches.append(GREEDY_PATCH)
    if gb10:
        patches.extend(GB10_PATCHES)
    if slim:
        patches.extend(SLIM_PATCHES)
    return tuple(patches)


def apply_transforms(package_root: Path, transforms, files: dict[str, Path] | None = None) -> None:
    """Copy new files, then apply exact single-occurrence transforms to a ``hyperflare_recipes`` tree."""
    for rel_path, source_path in (files or {}).items():
        target = package_root / rel_path
        if target.exists():
            raise ValueError(f'Recipe already contains {rel_path}')
        target.write_bytes(source_path.read_bytes())
    for rel_path, anchor, replacement in transforms:
        target = package_root / rel_path
        source = target.read_text(encoding='utf-8')
        if source.count(anchor) != 1:
            raise ValueError(f'Unexpected recipe anchor in {rel_path}')
        target.write_text(source.replace(anchor, replacement, 1), encoding='utf-8')


def patch_transforms(name: str, checkpoint: dict):
    """(transforms, new files) that make up one patch."""
    if name == 'heretic':
        return heretic_patches(checkpoint), {}
    if name == 'gb10':
        return GB10_PATCHES, {}
    if name == 'slim':
        return SLIM_PATCHES, SLIM_FILES
    if name == 'greedy':
        return (GREEDY_PATCH,), {}
    raise ValueError(f'unknown recipe patch {name!r}')


def expected_tree(package_root: Path, variant: str, checkpoint: dict) -> None:
    """The source tree a variant must produce: the Heretic changes, then the former apply_patches()."""
    names = VARIANTS[variant]
    apply_transforms(package_root, heretic_patches(checkpoint))
    slim = 'slim' in names
    apply_transforms(package_root, selected_patches(greedy='greedy' in names, gb10='gb10' in names, slim=slim),
                     SLIM_FILES if slim else None)


def patch_path(name: str) -> Path:
    return MODEL / f'patches/nemochonk-recipes-{name}.patch'


def variant_patches(variant: str) -> list[str]:
    """Repository-relative patch paths of one variant, as model/stack.json lists them."""
    return [patch_path(name).relative_to(MODEL.parent).as_posix() for name in VARIANTS[variant]]


def pinned_revision() -> str:
    stack = json.loads((MODEL / 'stack.json').read_text(encoding='utf-8'))
    return stack['releases'][stack['latest']]['recipes']


def git(cwd: Path, *args: str) -> str:
    env = {**os.environ, 'GIT_CONFIG_NOSYSTEM': '1', 'GIT_CONFIG_GLOBAL': os.devnull, 'LC_ALL': 'C'}
    result = subprocess.run(['git', '-C', str(cwd), *args], env=env, text=True, capture_output=True)
    if result.returncode:
        raise ValueError(f'git {" ".join(args)} failed in {cwd}: {result.stderr.strip()}')
    return result.stdout


def checkout(recipes: Path, revision: str, dest: Path) -> Path:
    """A disposable clone of ``recipes`` at ``revision``; the source clone is only read."""
    git(dest.parent, 'clone', '-q', '--shared', '--no-checkout', str(recipes.resolve()), dest.name)
    git(dest, 'checkout', '-q', '--detach', revision)
    if git(dest, 'rev-parse', 'HEAD').strip() != revision:
        raise ValueError(f'{recipes} does not resolve {revision}')
    return dest


def apply_patch(tree: Path, patch: bytes) -> None:
    with tempfile.NamedTemporaryFile(suffix='.patch') as file:
        file.write(patch)
        file.flush()
        git(tree, 'apply', file.name)


def generate(recipes: Path, revision: str, checkpoint: dict) -> dict[str, bytes]:
    """Patch name -> ``git diff`` bytes, each on top of the patches it needs."""
    patches: dict[str, bytes] = {}
    with tempfile.TemporaryDirectory() as temp:
        for name, base in PATCHES.items():
            tree = checkout(recipes, revision, Path(temp) / name)
            for prior in base:
                apply_patch(tree, patches[prior])
            git(tree, 'add', '-A')
            git(tree, '-c', 'user.name=build_recipe_patches', '-c', 'user.email=build@localhost',
                'commit', '-q', '--no-verify', '--no-gpg-sign', '--allow-empty', '-m', 'base')
            transforms, files = patch_transforms(name, checkpoint)
            apply_transforms(tree / PACKAGE, transforms, files)
            git(tree, 'add', '-A')
            diff = git(tree, 'diff', '--cached', '--full-index', '--no-color', '--no-ext-diff', '--no-renames',
                       '--src-prefix=a/', '--dst-prefix=b/')
            if not diff:
                raise ValueError(f'{name}: transforms changed nothing')
            patches[name] = diff.encode()
    return patches


def tree_files(root: Path) -> dict[str, bytes]:
    return {path.relative_to(root).as_posix(): path.read_bytes()
            for path in sorted(root.rglob('*')) if path.is_file() and '.git' not in path.relative_to(root).parts}


def differences(left: Path, right: Path) -> list[str]:
    a, b = tree_files(left), tree_files(right)
    return sorted(name for name in a.keys() | b.keys() if a.get(name) != b.get(name))


def verify(recipes: Path, revision: str, checkpoint: dict, patches: dict[str, bytes]) -> None:
    """Every variant's patch stack applies to ``revision`` and equals the directly transformed tree."""
    with tempfile.TemporaryDirectory() as temp:
        for variant, names in VARIANTS.items():
            patched = checkout(recipes, revision, Path(temp) / f'{variant}-patched')
            for name in names:
                apply_patch(patched, patches[name])
            expected = checkout(recipes, revision, Path(temp) / f'{variant}-expected')
            expected_tree(expected / PACKAGE, variant, checkpoint)
            changed = differences(patched, expected)
            if changed:
                raise ValueError(f'variant {variant} does not reproduce: {", ".join(changed)}')
            shutil.rmtree(patched)
            shutil.rmtree(expected)


def committed() -> dict[str, bytes]:
    return {name: patch_path(name).read_bytes() for name in PATCHES if patch_path(name).is_file()}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('recipes', type=Path, help='hyperflare-recipes clone containing the pinned commit')
    parser.add_argument('--revision', help='recipes commit (default: model/stack.json releases[latest].recipes)')
    parser.add_argument('--checkpoint', type=Path, default=MODEL / 'checkpoint.json')
    parser.add_argument('--check', action='store_true', help='compare with the committed patches; write nothing')
    args = parser.parse_args(argv)
    try:
        revision = args.revision or pinned_revision()
        checkpoint = json.loads(args.checkpoint.read_text(encoding='utf-8'))
        patches = generate(args.recipes, revision, checkpoint)
        verify(args.recipes, revision, checkpoint, patches)
    except (ValueError, OSError, KeyError) as exc:
        print(f'build_recipe_patches: {exc}', file=sys.stderr)
        return 2
    if args.check:
        stale = [name for name in PATCHES if committed().get(name) != patches[name]]
        for name in stale:
            print(f'stale: {patch_path(name).relative_to(MODEL.parent)}')
        return 1 if stale else 0
    patch_path('heretic').parent.mkdir(exist_ok=True)
    for name, patch in patches.items():
        patch_path(name).write_bytes(patch)
        print(f'{hashlib.sha256(patch).hexdigest()}  {patch_path(name).relative_to(MODEL.parent)}')
    for variant in VARIANTS:
        print(f'{variant}: {" ".join(variant_patches(variant))}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
