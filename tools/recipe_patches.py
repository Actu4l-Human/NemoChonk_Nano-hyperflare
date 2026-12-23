"""Isolated recipe overlays for experimental GB10 and diagnostic exports.

Stock profiles execute the pinned Hyperflare recipe tree untouched. Profiles
opting into greedy top-1 sampling or GB10 bandwidth/SM optimizations copy
``hyperflare_recipes`` into a temporary directory and apply exact single-match
transforms so the pinned build and baseline cores remain immutable.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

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
        '            if isinstance(lm_head, torch.Tensor):\n'
        '                self.lm_head_proj: UnquantizedProjection | QuantizedProjection | WidenedQuantizedProjection | None = (\n'
        '                    UnquantizedProjection(\n'
        '                        self.output_hidden,\n'
        '                        lm_head,\n'
        '                        self.logits,\n'
        '                        session=session,\n'
        '                        name=f"{name}.lm_head",\n'
        '                    )\n'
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
        '            if isinstance(lm_head, torch.Tensor):\n'
        '                self.lm_head_proj: UnquantizedProjection | QuantizedProjection | WidenedQuantizedProjection | None = (\n'
        '                    UnquantizedProjection(\n'
        '                        self.output_hidden,\n'
        '                        lm_head,\n'
        '                        proj_out,\n'
        '                        session=session,\n'
        '                        name=f"{name}.lm_head",\n'
        '                    )\n'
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
        '    lm_head: torch.Tensor\n'
        '    blocks: tuple[BlockWeights, ...]\n'
        '    mtp: MTPWeights | None\n'
        '    allocated_bytes: int\n'
        '    steering: SteeringSidecarV2 | None = None\n'
        '    mapped_host_bytes: int = 0',
        '    norm: torch.Tensor\n'
        '    lm_head: object\n'
        '    blocks: tuple[BlockWeights, ...]\n'
        '    mtp: MTPWeights | None\n'
        '    allocated_bytes: int\n'
        '    steering: SteeringSidecarV2 | None = None\n'
        '    mapped_host_bytes: int = 0\n'
        '    sm121_full_moe: bool = False',
    ),
    (
        'recipes/mistral5/weights.py',
        '        draft_head_quantization: str | None = None,\n'
        '        gdp_quantization: str | None = None,\n'
        '        steering_sidecar: str | Path | None = None,\n'
        '        tiered_packer: TieredExpertExtentPacker | None = None,\n'
        '        host_allocator: HostWeightAllocator | None = None,\n'
        '        mtp_overlay: str | Path | None = None,\n'
        '        load_mtp_indexer: bool = True,\n'
        '        core_storage=None,\n'
        '        progress=None,\n'
        '    ) -> Mistral5Weights:',
        '        draft_head_quantization: str | None = None,\n'
        '        gdp_quantization: str | None = None,\n'
        '        lm_head_quantization: str | None = None,\n'
        '        draft_vocab_size: int | None = None,\n'
        '        sm121_full_moe: bool = False,\n'
        '        steering_sidecar: str | Path | None = None,\n'
        '        tiered_packer: TieredExpertExtentPacker | None = None,\n'
        '        host_allocator: HostWeightAllocator | None = None,\n'
        '        mtp_overlay: str | Path | None = None,\n'
        '        load_mtp_indexer: bool = True,\n'
        '        core_storage=None,\n'
        '        progress=None,\n'
        '    ) -> Mistral5Weights:',
    ),
    (
        'recipes/mistral5/weights.py',
        '        if gdp_quantization not in (None, "mxfp8"):\n'
        '            raise ValueError(f"gdp_quantization must be None or \'mxfp8\', got {gdp_quantization!r}")\n'
        '        load_mtp = bool(include_mtp and manifest.config.mtp is not None)',
        '        if gdp_quantization not in (None, "mxfp8"):\n'
        '            raise ValueError(f"gdp_quantization must be None or \'mxfp8\', got {gdp_quantization!r}")\n'
        '        load_mtp = bool(include_mtp and manifest.config.mtp is not None)\n'
        '        if lm_head_quantization not in (None, "mxfp8", "nvfp4"):\n'
        '            raise ValueError(f"lm_head_quantization must be None, \'mxfp8\', or \'nvfp4\', got {lm_head_quantization!r}")\n'
        '        if draft_vocab_size is not None:\n'
        '            if shard.world_size != 1 or draft_head_quantization is None:\n'
        '                raise ValueError("draft_vocab_size requires TP=1 and quantized draft_head_quantization")\n'
        '            if not 128 <= draft_vocab_size <= manifest.config.vocab_size or draft_vocab_size % 128 != 0:\n'
        '                raise ValueError(f"draft_vocab_size must be a 128-aligned integer in [128, {manifest.config.vocab_size}]")',
    ),
    (
        'recipes/mistral5/weights.py',
        '            with transient_storage_context(core_storage):\n'
        '                embedding = loader.load_embeddings()\n'
        '                readout_logit, norm = loader.load_readout()\n'
        '                lm_head = loader.load_lm_head()',
        # A temporary BF16 head must outlive the strict transient scopes until both heads are quantized.
        '            with transient_storage_context(core_storage):\n'
        '                embedding = loader.load_embeddings()\n'
        '                readout_logit, norm = loader.load_readout()\n'
        '            raw_lm_head = loader.load_lm_head(temporary=lm_head_quantization is not None)',
    ),
    (
        'recipes/mistral5/weights.py',
        '                    if draft_head_quantization is not None:\n'
        '                        mtp = replace(\n'
        '                            mtp,\n'
        '                            draft_head=_quantize_draft_head(\n'
        '                                lm_head,\n'
        '                                draft_head_quantization,\n'
        '                                norm_weight=mtp.norm,\n'
        '                            ),\n'
        '                        )\n'
        '            else:\n'
        '                mtp = None',
        '                    if draft_head_quantization is not None:\n'
        '                        draft_src = raw_lm_head if draft_vocab_size is None else raw_lm_head[:draft_vocab_size]\n'
        '                        mtp = replace(\n'
        '                            mtp,\n'
        '                            draft_head=_quantize_draft_head(\n'
        '                                draft_src,\n'
        '                                draft_head_quantization,\n'
        '                                norm_weight=mtp.norm,\n'
        '                            ),\n'
        '                        )\n'
        '            else:\n'
        '                mtp = None\n'
        '            with transient_storage_context(core_storage):\n'
        '                lm_head = (\n'
        '                    raw_lm_head\n'
        '                    if lm_head_quantization is None\n'
        '                    else _quantize_draft_head(raw_lm_head, lm_head_quantization, norm_weight=norm)\n'
        '                )\n'
        '            del raw_lm_head',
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
        '    lm_head_quantization: str | None = param(\n'
        '        None,\n'
        '        flag="--lm-head-quantization",\n'
        '        choices=("mxfp8", "nvfp4"),\n'
        '        group="advanced options",\n'
        '        scope=ParameterScope.TARGET_WEIGHT,\n'
        '        default_label="checkpoint BF16",\n'
        '        help="quantize target output.weight to MXFP8 (-720 MiB) or NVFP4 (-1104 MiB) with FP32 widened logits",\n'
        '        status_label=lambda v: f"LM head {v}" if v else None,\n'
        '    )\n'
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
        '        if self.lm_head_quantization is not None and context.world_size is not None:\n'
        '            bf16_lm = (_VOCAB_SIZE // context.world_size) * hidden_size * 2\n'
        '            weights_bytes -= bf16_lm - _draft_head_bytes(\n'
        '                self.lm_head_quantization, context.world_size, hidden_size=hidden_size\n'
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
        '    def lm_head_quantization(self) -> str | None:\n'
        '        return self.parameters.lm_head_quantization\n'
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
        '    if config.lm_head_quantization is not None:\n'
        '        forward_namespace["lm_head_quantization"] = config.lm_head_quantization\n'
        '    if config.draft_vocab_size is not None:\n'
        '        forward_namespace["draft_vocab_size"] = config.draft_vocab_size\n'
        '    if config.sm121_full_moe:\n'
        '        forward_namespace["sm121_full_moe"] = True',
    ),
    (
        'recipes/mistral5/bootstrap.py',
        '                draft_head_quantization=config.draft_head_quantization,\n'
        '                gdp_quantization=config.gdp_quantization,\n'
        '                steering_sidecar=config.steering_sidecar,',
        '                draft_head_quantization=config.draft_head_quantization,\n'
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
)


def _validate_bool_flags(*, greedy: bool, gb10: bool) -> None:
    if type(greedy) is not bool or type(gb10) is not bool:
        raise ValueError(f'greedy and gb10 must be booleans, got greedy={greedy!r}, gb10={gb10!r}')


def selected_patches(*, greedy: bool = False, gb10: bool = False) -> tuple[tuple[str, str, str], ...]:
    _validate_bool_flags(greedy=greedy, gb10=gb10)
    patches: list[tuple[str, str, str]] = []
    if greedy:
        patches.append(GREEDY_PATCH)
    if gb10:
        patches.extend(GB10_PATCHES)
    return tuple(patches)


def patch_digest(*, greedy: bool = False, gb10: bool = False) -> bytes:
    """Return marker-digest bytes, preserving stock, greedy, and GB10 hashes verbatim."""
    _validate_bool_flags(greedy=greedy, gb10=gb10)
    if not gb10:
        return b'mistral5:top_k=1' if greedy else b''
    payload = json.dumps(selected_patches(greedy=greedy, gb10=gb10), sort_keys=True).encode()
    return b'mistral5:gb10:' + hashlib.sha256(payload).digest()


def apply_patches(package_root: Path, *, greedy: bool = False, gb10: bool = False) -> None:
    """Apply exact single-occurrence patches to an isolated ``hyperflare_recipes`` copy."""
    for rel_path, anchor, replacement in selected_patches(greedy=greedy, gb10=gb10):
        target = package_root / rel_path
        source = target.read_text(encoding='utf-8')
        if source.count(anchor) != 1:
            raise ValueError(f'Unexpected recipe anchor in {rel_path}; refusing experimental export')
        target.write_text(source.replace(anchor, replacement, 1), encoding='utf-8')
