# NemoChonk Nano Heretic on DGX Spark (NVIDIA Hyperflare)

Single-GPU local launcher, signed core exporter, and qualification suite for serving [`synthetic0x/NemoChonk-Nano-95B-A7B-Heretic`](https://huggingface.co/synthetic0x/NemoChonk-Nano-95B-A7B-Heretic/tree/10de1c683c072e9aa50965cd629faad8e1e76a1c) on one **NVIDIA DGX Spark (GB10 / SM121, GPU 0)** behind an OpenAI-compatible loopback endpoint (`http://127.0.0.1:8888/v1`).

This repository is an instance of the private [`Actu4l-Human/hyperflare-template`](https://github.com/Actu4l-Human/hyperflare-template). Everything outside `model/` and the four root documents (`README.md`, `AGENTS.md`, `.env.example`, `BENCHMARKS.md` if added) is the template's **core**: the launcher (`start.sh`, `stop.sh`, `scripts/`), the toolchain and clients (`tools/`), the shared patches (`patches/`), the exporter lock (`requirements/`) and CI. `template.lock` pins every core file by SHA-256; never edit core files here (see [Updating the core](#updating-the-core)). `model/` holds the NemoChonk pack: pins and patch stacks (`model/stack.json`), the checkpoint pin (`model/checkpoint.json`), the profiles and launch hooks (`model/config.sh`, `model/prepare.sh`, `model/launch.py`), the recipe patches, and the benchmark and qualification tools.

`scripts/prepare.sh` and `./start.sh` install the exporter and Flare from the pinned `NVIDIA/hyperflare-inference` and `local-inference-lab/hyperflare-recipes` commits under `work/tools`, verify all checkpoint file sizes and SHA-256 digests against [`model/checkpoint.json`](model/checkpoint.json), export and locally sign a GPU-specific core via Ignition, and serve it with native Rust `flare`.

> **Runtime change, requalification needed.** The earlier launcher served cores with stock Flare built from Hyperflare v0.7.10 pins. This layout serves with the template's patched Flare 0.7.11 runtime (`runtime.patches` in `model/stack.json`: attachment vision cache, turn retention and upstream scheduler fixes) and exports with recipes `99bb1183`. Every core is exported again, and the measurements below were taken on the earlier launcher and pins as each section states. Rerun the qualification suite and the benchmarks you rely on before replacing a working deployment.

Review the model license, publisher fingerprint, and usage terms in your terminal on first launch.

## Hardware & Software Prerequisites

- **Host hardware:** NVIDIA DGX Spark with a **GB10 (`sm_121`, compute capability `12.1`)** on GPU 0 (`linux` / `aarch64`), an idle GPU (`--memory-limit 100G` when serving, `[memory] reserve = "8G"` in the export config), and disk space for ~63.3 GB of safetensors shards plus the compiled core, build dependencies, staging directories, and caches.
- **OS & Python:** Linux ARM64 (`aarch64`) with the system `python3`, version **3.12 or newer**. The launcher and benchmarks need only its standard library. The exporter runs on its own pinned CPython 3.12 (`exporter_python` in `model/stack.json`), installed under `work/tools` with the template's `requirements/uv.lock`.
- **CUDA & native build tools:** CUDA 13.x toolkit (`CUDA_HOME`, default `/usr/local/cuda`) including `nvcc` and **CUPTI**, Rust, and the native build packages. `./start.sh` checks the Spark prerequisites before the first build and names anything missing.
- **Checkpoint metadata without weights:** [`model/tools/plan_checkpoint.py`](model/tools/plan_checkpoint.py) replaces `scripts/prepare.sh --plan`. Run it with an exporter Python once the exporter is installed: it checks the non-weight files, the shard index against the Mistral 5 recipe, the `nemochonk-heretic` recipe alias, and (online) the Hub shard sizes, LFS digests and tensor headers, without downloading the 63 GB weight shards.

## Quick Start

```bash
# Optional: copy and customize literal KEY=value overrides
install -m 600 .env.example .env

# 1. Preview the resolved Ignition export and Flare serve commands (no writes or downloads)
./start.sh --dry-run
DRY_RUN=1 scripts/prepare.sh

# 2. Install the exporter + Flare, export & sign the core (if missing), and serve on 127.0.0.1:8888
./start.sh

# 3. Optional: check checkpoint metadata and Hub tensor headers with the installed exporter
work/tools/exporter-0.7.11-gb10/venv/bin/python model/tools/plan_checkpoint.py
```

In a second terminal, query the OpenAI-compatible chat endpoint and stop the managed server when finished:

```bash
curl -fsS http://127.0.0.1:8888/v1/models

curl -fsS http://127.0.0.1:8888/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "NemoChonk-Nano-95B-A7B-Heretic",
    "messages": [{"role": "user", "content": "Compute (437 * 83) - (126 * 17). Reply with only the integer."}],
    "reasoning_effort": "low",
    "max_tokens": 1024
  }'

# Gracefully stop the managed Flare server, retaining the prepared core
./stop.sh
```

To export a signed core ahead of time without starting the HTTP server:

```bash
scripts/prepare.sh
FLARE_PROFILE=draft-slim-head scripts/prepare.sh
```

`./start.sh restart` replaces a running server whose settings changed; `./start.sh --parallel N` overrides `PARALLEL` for one launch.

## Serving & Export Profiles

Select a profile with `FLARE_PROFILE=<name>` in `.env` or the environment. Profiles sharing the same `Export` definition reuse one signed core; profiles with distinct export flags or GB10 recipe patches produce separate core records (`$STATE_DIR/core-<release>-<digest>.path`). The digest covers the release, the checkpoint pin, every export argument, the exporter's engine patches, lock and recipe patch stack, and the SHA-256 of any steering sidecar or MTP overlay. `model/launch.py` holds the table.

| Profile | Core family | Max MTP drafts | Verification | Export & kernel details |
|---|---|---:|---|---|
| `gdp-fast-packed` (default) | `GDP_FAST_PACKED` | 3 | `adaptive` | Recommended GB10 speed & memory profile: `gdp-fast` + `--packed-prefill`, which prefills several text prompts of up to 512 tokens each in one pass. Against `gdp-fast`, first tokens arrive 29% sooner at 16 clients and concurrent one-token scoring requests finish about 1.5 times faster, with no measurable change in total output. A 3,866-token prompt waited 8% longer for its first token at 16 clients, and the core loads 0.7 GiB more ([results](#packed-and-mixed-prefill)). It does not take `MTP_LOCAL_WINDOW`. |
| `gdp-fast` | `GDP_FAST` | 3 | `adaptive` | `gdp-fast-packed` without `--packed-prefill`: `--sm121-full-moe` + MXFP8 target GDP & `--lm-head-quantization mxfp8` + `--draft-vocab-size 65536` NVFP4 draft shortlist (lossy GDP & LM head) |
| `draft-slim-head` | `DRAFT_SLIM_HEAD` | 3 | `adaptive` | Lossless-target profile: `draft-fast` + upstream `--lm-head-quantization bf12` (recipes #552, bit-exact BF12 + CSR LM head). Not yet benchmarked against `draft-fast` on these pins. |
| `draft-fast` | `DRAFT_FAST` | 3 | `adaptive` | Lossless-target profile without slim layouts: original target weights + `--sm121-full-moe` + `--draft-vocab-size 65536` NVFP4 draft shortlist. The target still verifies against all 262,144 tokens. |
| `draft` | `DRAFT` | 3 | `adaptive` | Original target weights with `--draft-head-quantization nvfp4` (7-draft export capacity) |
| `draft-slim` | `DRAFT_SLIM` | 3 | `adaptive` | Experimental: `draft-fast` + `--gdp-quantization slim12`, a lossless 12-bit layout for GDP `wqkv_gate` read by a Triton kernel in decode graphs of up to 16 rows ([details](#lossless-12-bit-storage-experimental)) |
| `draft-slim-all` | `DRAFT_SLIM_ALL` | 3 | `adaptive` | Experimental: slim12 GDP `wqkv_gate` + upstream bf12 LM head |
| `control` | `CONTROL` | 3 | `adaptive` | Stock reference baseline: original target and draft head (`--mtp-draft-tokens 3 --include-no-mtp`) |
| `native` | `CONTROL` | 0 | `adaptive` | Non-speculative serving on the `CONTROL` core |
| `short` | `CONTROL` | 1 | `adaptive` | 1 MTP draft token on the `CONTROL` core |
| `deep` | `DRAFT` | 7 | `adaptive` | 7 MTP draft tokens on the `DRAFT` core |
| `draft-fixed` | `DRAFT` | 3 | `fixed` | Experimental: adds `--no-mtp-adaptive-verification` |
| `gdp` | `GDP` | 3 | `adaptive` | NVFP4 draft head + `--gdp-quantization mxfp8` (lossy target GDP) |
| `gdp-deep` | `GDP` | 7 | `adaptive` | 7 MTP draft tokens on the `GDP` core |
| `gdp-fixed` | `GDP` | 3 | `fixed` | Experimental: disables adaptive verification on `GDP` |
| `gdp-aware` | `GDP` | 3 | `aware` | Experimental: reuses the `GDP` core with a lab `flare` binary (`mtp_adaptive_verification_alpha = "2:1,4:0.75"`) that you build and pass as `FLARE_BIN` ([below](#experimental-gdp-aware-runtime)) |
| `gdp-sm121` | `GDP_SM121` | 3 | `adaptive` | Experimental GB10 patches: `--sm121-full-moe` (all 48 SMs on GB10 TP=1) |

Each profile selects an exporter with its recipe patch stack (`exporter.variants` in `model/stack.json`, applied in order to the pinned recipes):

| Exporter variant | Recipe patches (`model/patches/nemochonk-recipes-*.patch`) | Profiles |
|---|---|---|
| `base` | `heretic` | `control`, `native`, `short`, `draft`, `deep`, `draft-fixed`, `gdp`, `gdp-deep`, `gdp-fixed`, `gdp-aware` |
| `gb10` | `heretic`, `gb10` | `gdp-sm121`, `gdp-fast`, `gdp-fast-packed`, `draft-fast`, `draft-slim-head` |
| `gb10-slim` | `heretic`, `gb10`, `slim` | `draft-slim`, `draft-slim-all` |
| `greedy`, `gb10-greedy`, `gb10-slim-greedy` | the same stack + `greedy` | any profile with `GREEDY=1` |

The `heretic` patch adds the recipe alias `nemochonk-heretic` (the pinned Heretic revision, its stored size and served name) and gives the GB10 planner the host's live free memory, so the stock `ignition export nemochonk-heretic` resolves the verified snapshot from `[paths] hub_cache`. [`model/scripts/build_recipe_patches.py`](model/scripts/build_recipe_patches.py) regenerates all four patches from a recipes checkout at the pinned commit (`--check` compares without writing).

- **All 48 SMs for every core:** On R580 drivers the pinned Ignition reserves 8 of GB10's 48 SMs for a GPU KV-cache codec at export, and b12x then tunes every kernel for 40 SMs. Serving never enables GPU KV compression, so every export passes `--no-gpu-kv-codec` from the still-open [hyperflare-inference #1302](https://github.com/NVIDIA/hyperflare-inference/pull/1302), now applied to the managed exporter's Ignition by the core patch `patches/hyperflare-no-gpu-kv-codec.patch`. On `gdp-fast` this raised prefill from 5,259 to 5,695 tok/s at 32K (+8.3%) and from 5,160 to 5,504 tok/s at 128K (+6.7%), 3 runs each with no overlap. Decode stayed within run-to-run noise at 1 to 16 clients over 5 rounds. Teacher-forced drift against lossless `draft-fast` stayed in the `gdp-fast` band: mean KL 0.0112 against 0.0105, with 52 of 57 prompts above the 0.0073 rerun floor in both. The text and vision checks scored 33/35 and 16/16, against 34/35 and 14/16 for the old core. Receipts: `receipts/codec-20261224-045555/`.
- **Default profile:** `gdp-fast-packed` replaced `gdp-fast` as the default. It adds `--packed-prefill` to the `gdp-fast` export. With `PREPARE=0`, run `scripts/prepare.sh` once first. Set `FLARE_PROFILE=gdp-fast` to keep the earlier core, for example with `MTP_LOCAL_WINDOW`, which packed prefill does not take.
- **Diagnostic greedy core:** `GREEDY=1` exports a separate `top_k=1` core from the `*-greedy` exporter variant without modifying the normal sampled core. Fresh runs can still produce different token sequences.
- **Server-wide thinking budget:** `THINKING_BUDGET=N` (`0..32768`) sets `thinking_token_budget` in `$STATE_DIR/server.toml`, which the launcher passes to Flare with `--config`, so reasoning traces exceeding `N` tokens force `[/THINK]` and leave headroom for the final answer within `max_tokens`. A changed value needs `./start.sh restart`.
- **Vision slots & kernel search effort:** `IMAGE_CONCURRENCY` (`1..4`) controls active Pixtral vision slots in the exported core; `AUTOTUNE_EFFORT` (`off`, `default` or `audit`) selects Ignition's kernel search effort.
- **LocalSpark MTP overlays & Schema-v2 steering sidecars:** `MTP_OVERLAY=PATH` (optional `MTP_LOCAL_WINDOW=W` in `16..65536`) and `STEERING_SIDECAR=PATH` are validated, and their SHA-256 digests select the core record. Paths must be absolute, because the launcher runs from the checkout. The bundled generators (`model/tools/distill_mtp.py distill`, `model/tools/steering.py extract`) are experimental approximations; on GB10 neither produced an overlay or sidecar worth enabling by default.
- **Matching cores:** On start, the launcher compares the core's recorded preparation flags (`flare inspect`) with the selected profile and refuses a core exported for another profile, for example a `FLARE_CORE` from `gdp-fast-packed` with `FLARE_PROFILE=gdp-fast`.

### Experimental `gdp-aware` runtime

The pinned Flare CLI retired `--mtp-adaptive-verification-alpha`, so `gdp-aware` needs a Flare built with [`model/patches/nemochonk-flare-aware.patch`](model/patches/nemochonk-flare-aware.patch), which sets `mtp_adaptive_verification_alpha = "2:1,4:0.75"` in `flare-cli/src/main.rs`. The launcher does not build it; `scripts/check-patches.py` checks that it applies on top of the runtime patch stack (`lab.runtime.aware`). Build `flare-cli` from the pinned engine commit with the `runtime.patches` of `model/stack.json` and this patch applied, then serve with `FLARE_PROFILE=gdp-aware FLARE_BIN=/absolute/path/to/flare`. It uses the same core as `gdp`.

## Configuration (`.env`)

`.env` is read as literal `KEY=value` data, never as shell code; unknown keys are refused. Exported environment variables take precedence over `.env`. The template core's keys (`HOST`, `PORT`, `CONTEXT`, `PARALLEL`, the cache, path and timeout settings) are documented in [`.env.example`](.env.example); `model/env-keys.txt` lists the NemoChonk keys.

| Variable | Default | Allowed values / notes |
|---|---|---|
| `FLARE_PROFILE` | `gdp-fast-packed` | Any profile in the table above (`gdp-fast` is the same export without `--packed-prefill`; `draft` keeps original unquantized target weights; `control` is stock reference) |
| `GREEDY` | `0` | `1` exports and serves the separate `top_k=1` diagnostic core |
| `HOST`, `PORT` | `127.0.0.1`, `8888` | Port `1..65535`, always with `--no-advertise`. `HOST=0.0.0.0` requires `FLARE_API_KEY_FILE`. |
| `PARALLEL` | `16` | `1..16` concurrent requests (`--max-concurrency`). `1..4` share a 4-slot core; higher values export a core with that many slots. On GB10, 16 slots raised total output at 16 clients from 98.5 to 156.5 tok/s with no measurable change at 1 to 4 clients (5 rounds, `model/tools/bench_load.py`). Each request then decodes at about 12 tok/s. |
| `IMAGE_CONCURRENCY` | `2` | `1..4` active Pixtral vision slots (`--image-concurrency`). Changing this setting requires a separate export. |
| `AUTOTUNE_EFFORT` | `default` | `off`, `default`, or `audit` (`--autotune-effort`) |
| `CONTEXT` | `1048576` | `1..1048576` shared KV cache tokens (`--kv-cache-limit`); per-request model max is `1,048,576` (256K recommended ceiling for unassisted exact needle retrieval) |
| `PREFIX_CACHE_GIB` | `8` | `0..8` GiB host copy of prefix checkpoints evicted from GPU continuation slots (`--prefix-cache-memory`; `0` disables). With 8 unrelated 8K requests between turns, `8` kept 99.8% of later-turn prompt tokens reusable after the client dropped earlier reasoning, against 66.5% with `0`, and cut later-turn wall time by 43% (`model/tools/bench_multiturn.py`; 2 runs per setting on the previous pins, 1 run on the current pins). The core's disk cache (`PREFIX_CACHE_DISK_GIB`) replaces it; set `PREFIX_CACHE_GIB=0` with it. |
| `PREFIX_WORK_PERCENT` | `25` | `0..100` (`scheduler_checkpoint_extra_work_fraction = N / 100` in `server.toml`; `25` snapshots shared system prompts across 4096-token prefill chunks) |
| `FLARE_SCHEDULER_POLICY` | `balanced` | `balanced`, `interactive`, or `throughput` |
| `SCHEDULER_COST_CACHE` | `1` | `0` or `1`. Flare saves per-graph timings in `~/.cache/flare/scheduler-costs` and reloads them as scheduler priors on the next start. `0` passes `--no-scheduler-cost-cache`, so a run neither reads nor updates them. It changes serving only and reuses the same core. Without saved timings a `model/tools/bench_openai.py` visit spent 1.7 to 1.9% of its graph execution time on scheduler discovery runs on `gdp-fast`; with them it had at most one discovery run. |
| `THINKING_BUDGET` | `0` | `0..32768` (`0` disables; `>0` sets `thinking_token_budget` in `server.toml`, e.g. `3584` under `4096` `max_tokens`) |
| `MTP_OVERLAY` | *(unset)* | Optional absolute path to a validated Mistral 5 LocalSpark `--mtp-overlay` `.safetensors` |
| `MTP_LOCAL_WINDOW` | `0` | `0` (disabled) or `16..65536` sliding BF16 MTP ring-buffer window (`--mtp-local-window`) |
| `STEERING_SIDECAR` | *(unset)* | Optional absolute path to a validated Flare Schema-v2 `--steering-sidecar` `.safetensors` (scaled per request via `core_parameters.steering_scale` in `0..1`) |
| `PREPARE` | `auto` | `auto` prepares a missing core and runtime; `0` requires an existing prepared core |
| `HF_HUB_OFFLINE` | `0` | `0` or `1`; `1` forbids setup and Hugging Face downloads. Serving always passes `--offline`. |
| `STATE_DIR` | `$XDG_STATE_HOME/nemochonk-nano-hyperflare` or `~/.local/state/nemochonk-nano-hyperflare` | Absolute directory owned by the current user with mode `0700` (holds the local development signing key, trust store, kernel cache, exported cores and core records) |
| `HF_CACHE` | `$HF_HOME` or `~/.cache/huggingface` | Absolute Hugging Face cache; the checkpoint lives in `$HF_CACHE/hub` |
| `CUDA_HOME` | `/usr/local/cuda` | Path to CUDA 13.x toolkit with `bin/nvcc` and CUPTI |

> **Security note:** Keep `STATE_DIR` private (`chmod 0700`) and never commit or share it — it stores your local development signing key (`development-publisher.json`) and `trust.toml`.

### Moving from the earlier launcher

`STATE_DIR` keeps its default (`nemochonk-nano-hyperflare`), so signing keys and the trust store carry over. Cores and builds do not: the exporter and Flare now live under `work/tools`, and every profile exports a new core. Stop a server started by the earlier launcher with its own `./stop.sh` before switching.

| Earlier | Now |
|---|---|
| `--profile NAME` | `FLARE_PROFILE=NAME` |
| `--greedy` | `GREEDY=1` |
| `--thinking-budget`, `--image-concurrency`, `--autotune-effort`, `--steering-sidecar`, `--mtp-overlay`, `--mtp-local-window` | `THINKING_BUDGET`, `IMAGE_CONCURRENCY`, `AUTOTUNE_EFFORT`, `STEERING_SIDECAR`, `MTP_OVERLAY`, `MTP_LOCAL_WINDOW` |
| `SCHEDULER_POLICY` | `FLARE_SCHEDULER_POLICY` (same values; the old key is refused with this hint) |
| `PREPARE=1` | `PREPARE=auto` |
| `scripts/prepare.sh --plan` | `model/tools/plan_checkpoint.py` with an exporter Python |
| `scripts/prepare.sh --profile NAME` | `FLARE_PROFILE=NAME scripts/prepare.sh` |
| weights in `$STATE_DIR/hf/hub` | `HF_CACHE` (default `~/.cache/huggingface`). Set `HF_CACHE` to the literal path of the old `$STATE_DIR/hf` to reuse the downloaded weights. |
| `$STATE_DIR/config.toml` | export config written per export; serving settings in `$STATE_DIR/server.toml` |
| `requirements/model.json`, `requirements/sources.json` | `model/checkpoint.json`, `model/stack.json` |
| `tools/bench.py`, `tools/quality_cases.py` | `model/tools/nemochonk_bench.py`, `model/tools/nemochonk_quality_cases.py` (other NemoChonk tools keep their names under `model/tools/`) |
| `.work/`, `receipts/` | `work/` (ignored by the core `.gitignore`); move local receipts and evaluation data there |
| `contrib/nemochonk-hyperflare.service` | generated by `tools/systemd_unit.py` |

## Benchmarking & Qualification

All evaluation tools target a running loopback Flare server (default `--port 8888`) and write receipts exclusively to new files (`open(..., 'x')`) without storing raw prompt/answer transcripts unless explicitly requested (`--save-answers` in `qualify.py`). Keep receipts under `work/`, which Git ignores.

### Serial & Concurrent Microbenchmarks

```bash
# Serial native chat latency, decode tok/s, and MTP draft acceptance (arithmetic | retrieval | json | code)
python3 model/tools/nemochonk_bench.py --case retrieval --label gdp-fast-packed --receipt work/bench-gdp-fast-packed.json

# Warm prefix-cache benchmark (reuses one cache_salt across warmup + measured runs)
python3 model/tools/nemochonk_bench.py --case json --repeat-prefix --warmup 1 --runs 5 --receipt work/bench-cached.json

# Closed-loop concurrent client load (1, 2, 4, 8 or 16 clients x 4 cases each; rejects prompt cache hits)
python3 model/tools/bench_load.py --clients 4 --label gdp-fast-packed --receipt work/load-c4.json

# Shared-system-prompt prefix checkpointing benchmark (1 cold seed + distinct warm queries at c=1, 2, or 4)
python3 model/tools/bench_prefix.py --concurrency 4 --warm-queries 16 --label gdp-fast-packed --receipt work/prefix-c4.json

# Multi-turn reuse when the client drops earlier reasoning, with 8 unrelated 8K requests between turns
python3 model/tools/bench_multiturn.py --conversations 6 --turns 3 --cold 8 --receipt work/multiturn.json

# The bench_load tasks against any OpenAI-compatible server, scored from streaming and usage only
python3 model/tools/bench_openai.py --url http://127.0.0.1:8888 --model NemoChonk-Nano-95B-A7B-Heretic \
	--clients 1 4 16 --round 0 --label gdp-fast-packed --receipt work/openai-gdp-fast-packed.json
```

The template core also ships general clients and benchmarks under `tools/`; the NemoChonk results below come from the tools above.

### Comparison with Alzeo on the same weights

[Alzeo v1.70.0](https://github.com/hasso5703/alzeo/releases/tag/v1.70.0) runs Mistral's vLLM fork with closed GB10 kernels and reports 60.7 tok/s on the original Preview weights. We built its pinned package (`nano-gb10@sha256:0dda15b2`) from its Dockerfile, loaded the Heretic checkpoint in it with Alzeo's serving flags, and ran `model/tools/bench_openai.py` on both engines. Each cell is the median of 5 rotated rounds with the same prompts, seeds and sampling. Total output divides completion tokens by wall time, so it includes the time to first token.

| Clients | Total tok/s: `gdp-fast` | `draft` | Alzeo | Decode tok/s per request: `gdp-fast` | `draft` | Alzeo |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 47.7 | 37.8 | 47.6 | 62.3 | 46.7 | 68.4 |
| 4 | 94.3 | 79.3 | 86.9 | 31.5 | 27.5 | 36.3 |
| 16 | 153.4 | 134.3 | 138.2 | 13.4 | 11.8 | 15.2 |

`gdp-fast` matches or beats Alzeo on total output at every load, because its first token arrives sooner (183 against 261 ms at 1 client, 741 against 1,347 ms at 16). Alzeo decodes each request 10 to 16% faster. Alzeo also decodes 46% faster than `draft` at 1 client while both accept about the same number of tokens per verify step (2.38 against 2.35), so the gap is the cost of each step.

Nsight Systems traces of one client (3 requests of 256 tokens, CUDA graphs traced per kernel) show where that time goes. Flare's GPU is busy 98% of each step in both cases, so the gap is kernel time, not launch or scheduling overhead.

| GPU time per verify step (ms) | `draft-slim-head` | Alzeo |
|---|---:|---:|
| GDP `wqkv_gate` projection (18,432 × 3,072, 32 calls) | 15.7 | 11.1 |
| Routed and shared experts | 12.7 | 9.1 |
| LM head (262,144 × 3,072) | 5.6 | 2.6 |
| Everything else, including idle gaps | 16.5 | 14.6 |
| Step total (wall) | 50.5 | 37.3 |

We have not inspected Alzeo's weight formats, so the causes below are inferred from kernel timings and names. A device memory copy on this GB10 moves 230 GB/s, so reading the GDP projection as BF16 takes at least 490 µs per call. Alzeo's kernel for it takes 352 µs, which is consistent with reading a smaller encoding than BF16. Its LM head time is spent in a kernel named `screen_bits`, which suggests a low-bit screening pass rather than a full BF16 pass. The checkpoint's `params.json` declares FP8 E4M3 weights with 32-element blocks and UE8M0 scales (MXFP8) for its projections, which is the format `gdp-fast` uses. Alzeo verified 2.22 tokens per step in this trace against 2.42 for Flare. Fewer tokens per step would touch fewer experts, which may explain part of the expert gap. Per token, the traced steps cost 16.8 ms in Alzeo and 20.9 ms in `draft-slim-head`.

`gdp-fast`, traced the same way, does less GPU work per verify step than Alzeo: 36.0 against 37.3 ms. MXFP8 halves the bytes of the GDP projection (7.7 ms per step) and of the LM head (3.4 ms against 2.5 ms for Alzeo's `screen_bits`). Its decode gap is tokens per step: 1.93 against 2.22 in this trace. A low-bit LM head screen could save at most 0.9 ms of the 36 ms step, and it would change the temperature-1 distribution, so we did not build one.

In the earlier v0.7.10 A/B, `gdp-fast` accepted as many tokens per full-width round as `draft-fast` at 1 client (2.22 against 2.28), but verified only one draft token in 31% of its rounds, against 4% for `draft-fast`. We built two runtimes that make Helios's survival forecast more optimistic up to batch 4 (exponent 0.5 or 0.75 instead of 1, same core) and ran 5 rotated rounds at 1 to 16 clients. Both nearly removed the narrow rounds at 1 client, but tokens per round did not rise (2.15 and 2.26 against 2.24), and tokens per GPU second moved -10.6 to +10.7% between paired rounds with no consistent sign at 1, 2 or 4 clients. The stock forecast stays, and neither runtime ships. The fixed-width profiles (`draft-fixed`, `gdp-fixed`) do not start on the default 16-slot cores: Flare reports `rank 0 lacks speculative graph for batch 16 within selected generation geometry`.

On the same engine-neutral text and vision checks with one seed, `gdp-fast` (16 slots) scored 33/35 and 15/16, and Alzeo scored 34/35 and 15/16. Both engines answered "White" to one solid-color image.

### Lossless 12-bit storage (experimental)

The slim12 layout stores each BF16 weight as one byte of sign and mantissa plus a 4-bit exponent offset from a per-matrix base. Weights outside the 16-exponent window are kept exactly in a per-row list, and the original BF16 bits rebuild from the layout (`model/tests/test_slim_bf16.py`). Both byte planes are stored in 64-row groups, so each 128-column step of the kernel reads one contiguous chunk per plane. Decode graphs of up to 16 rows read 75% of the BF16 bytes through a Triton kernel that accumulates in FP32 and stores in the output's dtype. Larger graphs and prefill keep the BF16 tensor, so a core holds both copies.

- `--gdp-quantization slim12` covers the GDP `wqkv_gate` weights (+2.6 GiB).
- `--lm-head-quantization slim12` covers the 262,144 × 3,072 LM head (+1.15 GiB). It rebuilds bit-exact with 104,951 outlier weights (0.013%, at most 6 per row). On its own, the kernel computed FP32 logits in 5.27 ms against 6.86 ms for cuBLAS BF16 at 4 rows (23% faster), and 22.5% faster at 16 rows. Its largest difference from an FP64 reference was 2.3e-5, which comes from FP32 accumulation order.

The 64-row grouping replaced a row-major layout. In batch-1 traces it cut the LM head from 5.31 to 5.05 ms per step and the GDP projection from 15.00 to 14.90 ms. Over 3 rounds of `model/tools/bench_openai.py` at 1 to 16 clients on Hyperflare v0.7.10, both slim profiles cut GPU time per verify round against `draft-fast` in every paired round at 1 and 2 requests.

| GPU time per verify round, median of 3 rounds (ms) | `draft-fast` | `draft-slim-head` | `draft-slim-all` | Previous row-major layout: head, all |
|---|---:|---:|---:|---:|
| 1 request | 52.03 | 49.91 (-4.1%) | 48.87 (-6.1%) | -2.8%, -4.9% |
| 2 requests | 61.47 | 59.05 (-3.6%) | 58.50 (-4.8%) | -2.6%, -3.8% |
| 4 requests | 72.74 | 70.93 (-3.0%) | 68.88 (-4.8%) | -3.4%, -4.9% |
| 8 requests | 92.45 | 90.88 (-1.7%) | 86.13 (-4.7%) | -2.7%, +6.3% |
| 16 requests | 97.25 | 96.84 (-0.4%) | 96.57 (-0.7%) | -0.7%, -0.2% |

The previous-layout column comes from an earlier run against its own `draft-fast` baseline. At 8 requests the batch mix varies between runs (`draft-fast` took 82.8 ms per round in the earlier run and 92.5 ms in this one). `draft-slim-all` was slower at 8 requests in 2 of 3 earlier rounds and faster in all 3 rounds here, so it stays experimental until another run confirms it. `gdp-fast` (lossy) took 37.6 ms per round at 1 request in the earlier run.

At 1 client, median per-request decode speed was 49.3 tok/s for `draft-fast`, 50.5 for `draft-slim-head` and 51.7 for `draft-slim-all`. End-to-end totals at 2 to 16 clients moved with the varying output lengths and were not consistent in every round. On the engine-neutral text and vision checks with one seed, `draft-fast` scored 34/35 and 15/16, `draft-slim-head` 34/35 and 16/16, and `draft-slim-all` 34/35 and 15/16. The teacher-forced comparison under [Drift from the original target weights](#drift-from-the-original-target-weights) is the sharper check: `draft-slim-head` matches a rerun of the reference. The default keeps the `gdp-fast` weight formats because MXFP8 halves the GDP and LM head bytes, at the measured cost of about 0.002 nats per token.

The 12-bit GDP kernel has no headroom left on GB10. At 4 rows it takes 435 µs per call, which reads the planes at 195 GB/s. A kernel that only reads the same tiled planes and sums them reaches 197 to 199 GB/s, with byte or 32-bit loads and with K split 1 to 8 ways, and the same layout read at BF16 width reaches 207 GB/s. The 230 GB/s device copy rate counts a read and a write, so it is not a reachable target for a read-only GEMV. Replacing the padded 16-row `tl.dot` with per-row multiplies and sums was slower: 615 against 435 µs at 4 rows.

The slim12 patches anchor on exact recipe text, so a recipe pin bump can break them. Only the slim profiles fail, and `scripts/check-patches.py` and `model/scripts/build_recipe_patches.py --check` report it before any export. For recipes `99bb1183` the GB10 and slim12 GDP patches are re-anchored, and the slim12 LM-head patches are replaced by upstream `bf12`.

### Drift from the original target weights

Accuracy checks with one seed cannot separate small profile differences from sampling noise, so we also compared next-token distributions directly. `draft-fast` generated one continuation for each of 57 prompts (the 35 text checks and 22 held-out MMLU-Pro questions). Every core then scored the same 4,995 positions with teacher forcing: one Completions request per position with `max_tokens: 1` and `logprob_token_ids` set to the reference's top 20 plus the reference token. Each core reports logprobs for an identical candidate set. A second launch of `draft-fast` gives the run-to-run floor, which comes from nondeterministic expert reduction order.

| Against `draft-fast` | Rerun of `draft-fast` | `draft-slim-head` | `gdp-fast` |
|---|---:|---:|---:|
| Mean KL per token (nats) | 0.0073 | 0.0074 | 0.0104 |
| Median KL per token | 0.00074 | 0.00079 | 0.00121 |
| Extra NLL of the reference token (nats) | +0.0037 | +0.0039 | +0.0058 |
| Same top-1 token | 97.3% | 97.1% | 96.3% |
| Prompts with mean KL above the rerun | — | 31/57 | 49/57 |

`draft-slim-head` is indistinguishable from a rerun of the reference. `gdp-fast` adds a small, consistent drift: about 0.002 nats per token and 1 point of top-1 agreement beyond the floor, with more drift on MMLU-Pro than on the short text checks. The KL treats probability outside the candidate set as one bucket, so it is a lower bound. A core's own top token fell outside the candidate set at no more than 2 of 4,995 positions. Prompt logprobs (`--prompt-logprobs`) would score whole prompts in one request, but the Mistral 5 recipe does not support them in Hyperflare v0.7.10.

### Packed and mixed prefill

The pinned Mistral 5 recipe has two export options that change how short prompts are prefilled. `--packed-prefill` puts several text prompts of up to 512 tokens each into one prefill pass. `--mixed-prefill` runs one text prompt of up to 1,024 tokens as a lane in the same pass as the decode lanes, so decoding does not stop for it. Upstream lists both as unqualified on SM121. We exported `gdp-fast` with each option and with both. `gdp-fast-packed` is the core with `--packed-prefill`, and it is the default profile. The two cores with `--mixed-prefill` are not offered as profiles.

**Both cores exported with `--mixed-prefill` answered image prompts wrongly.** On the 16 vision checks, freshly started servers scored 5/16 with `--mixed-prefill` and 9/16 with both options, against 15/16 for `gdp-fast` and for `gdp-fast-packed`. A second pass on the same servers, after the text checks, scored 2/16 and 4/16 against 16/16 and 15/16, and 3 replies of the 4/16 pass hit the length limit. Over three passes each, the `--mixed-prefill` core got 12 of 48 right and `gdp-fast` 46 of 48.

The cause is in Flare's scheduler. The recipe builds mixed graphs without vision inputs, and Flare v0.7.11 still places image prompts in them ([hyperflare-inference #1407](https://github.com/NVIDIA/hyperflare-inference/pull/1407), open). We sent the 16 image prompts one at a time to an idle server and read the graph counters after each reply. On the `--mixed-prefill` core 13 prompts were prefilled in a mixed pass and 10 of those were answered wrongly. The other 3 ran an ordinary prefill pass and were right. `gdp-fast` ran all 16 in ordinary passes and got all 16 right. The stock recipe has the same defect. A core exported from it with the `gdp` flags and `--mixed-prefill`, without our GB10 patches, prefilled 9 of the 16 prompts in a mixed pass and got 8 of those wrong, and its 7 prompts in ordinary passes were right. With 4 image requests at once the two cores scored 2/16 and 3/16.

Packed prefill does not have this defect, because the scheduler admits only text prompts to a packed pass. With 4 image requests at once, `gdp-fast-packed` scored 133 of 144 against 138 of 144 for `gdp-fast` over 9 passes. That gap is within chance (one-sided Fisher exact p = 0.16), and the test would have flagged 15 misses or more against the 6 on `gdp-fast`. Solid-color images, mostly answered "White" or "Black", made up 10 of the 11 misses on `gdp-fast-packed` and 5 of the 6 on `gdp-fast`. Every pass on both cores ran 16 to 18 prefill passes for its 16 image prompts, which fits the text-only rule. With the 35 text checks running alongside, both cores scored 31 of 32 on the images.

For text, we ran 6 rotated rounds of `model/tools/bench_openai.py` at 1, 4 and 16 clients after one untimed round, with `gdp-fast` served twice in every round. Each cell pairs a core with the mean of the two `gdp-fast` visits in its round and gives the median change and the number of rounds with that sign.

| | `gdp-fast-packed` | `--mixed-prefill` | Both options |
|---|---:|---:|---:|
| Median first-token time at 16 clients (`gdp-fast`: 738 and 754 ms) | 527 ms, -29%, lower in 6/6 | 726 ms, -9%, lower in 4/6 | 591 ms, -18%, lower in 5/6 |
| The same for the three prompts of 39 to 109 tokens | -26%, lower in 6/6 | -11%, lower in 5/6 | -16%, lower in 6/6 |
| The same for the 3,866-token prompt | +8%, higher in 6/6 | +3%, higher in 4/6 | +1%, higher in 3/6 |
| Per-request decode speed at 16 clients | +5.9%, higher in 6/6 | -1.1%, higher in 2/6 | 0.0%, higher in 3/6 |
| Total output at 16 clients | -5.3%, higher in 2/6 | -1.3%, higher in 3/6 | +2.6%, higher in 4/6 |
| Total output at 4 clients | -0.5%, higher in 3/6 | -4.0%, higher in 0/6 | -0.3%, higher in 3/6 |
| Output while every client is active, 16 clients | +4.0%, higher in 4/6 | -7.0%, higher in 1/6 | -0.7%, higher in 3/6 |
| Output while every client is active, 4 clients | -5.3%, higher in 1/6 | -2.4%, higher in 2/6 | -2.7%, higher in 3/6 |
| Median first-token time at 1 client (`gdp-fast`: 159 ms) | 157 ms | 212 ms, +21%, higher in 5/6 | 158 ms |

Total output cannot separate these cores from `gdp-fast`. The second `gdp-fast` visit differed from the first by -1.8 to +22% at 16 clients, because one long reply at the end of a level sets its wall time, so a change of 5% either way would not show in 6 rounds. The rows for output while every client is active leave that tail out: they count tokens from the last client's first request to the first client's last reply. The only total-output change with one sign in every round is `--mixed-prefill` at 4 clients. Answers were right in 489 and 492 of 504 requests on `gdp-fast`, and in 493, 492 and 497 on the three cores.

Packing pays when several short prompts wait at once:

| | `gdp-fast` | `gdp-fast-packed` | `--mixed-prefill` | Both options |
|---|---:|---:|---:|---:|
| One-token scoring requests per second from 4 clients (prompts of 31 to 565 tokens, each prefilled in full) | 6.62 to 6.66, 3 runs | 10.06 and 10.32 | 6.60 | 8.26 |
| The same while 4 chats decode | 4.47 to 4.52, 3 runs | 6.66 and 6.81 | 5.55 | 7.31 |
| 16 warm queries from 4 clients on a 15K-token shared prompt, median of 10 bursts (s) | 4.84 and 4.86 | 4.50 | 5.06 | 4.42 |

In the second scoring run the 4 background chats generated 41.2 tok/s on `gdp-fast-packed` against 35.6 on `gdp-fast`. In the bursts each warm query's prefill took 92 ms on the two packing cores against 69 ms, because several queries share one pass. Flare's saved graph timings at the end of these runs put one packed pass over 16 prompts of up to 128 tokens each at 251 to 272 ms, and one ordinary pass for a single prompt of up to 256 tokens at 131 to 139 ms. Packing costs a long prompt some waiting at 16 clients: the 3,866-token prompt got its first token 8% later on `gdp-fast-packed`, in 6 of 6 rounds. Long prefill on an idle server is unchanged: 5,494 against 5,483 tok/s at 32K and 5,446 against 5,407 tok/s at 128K, medians of 3 alternating runs. The packed core has 8 more graphs and loads 60.2 GiB against 59.5 GiB, medians of 7 starts each.

We found no difference in next-token distributions. Each core scored 1,000 positions of the drift check (prompts of 31 to 565 tokens) with a fresh `cache_salt` per request, so every prompt was prefilled in full. Packed passes carried 2.1 to 2.4 prompts each, and under load the `--mixed-prefill` core ran 1,095 mixed passes and 3 ordinary prefill passes for its 1,000 scored prompts. Mean KL against `gdp-fast` was 0.0082 to 0.0091 nats per token for the three cores, and 0.0079 to 0.0094 for three reruns of `gdp-fast` itself, one run each. A second run at other positions gave 0.0104 and 0.0105 for `gdp-fast-packed` against 0.0109 for a rerun of `gdp-fast`. The check scores only the first token after a prefill.

We found no difference in reply lengths at 1 client. In the timed rounds and in two follow-up runs of 30 and 90 same-seed pairs, replies of 600 tokens or more looked more frequent on `gdp-fast-packed` (9 against 3 in the 120 pairs). We then sent one code prompt with the same seeds to both cores, one request at a time, for 600 more pairs in four alternating visits per core. In those, 23 replies on `gdp-fast-packed` and 25 on `gdp-fast` ran to 600 tokens or more. The test would have flagged 39 or more on `gdp-fast-packed`, about 1.5 times the `gdp-fast` rate. The median reply was 299 tokens on both, and the mean reply was 1.9% shorter on `gdp-fast-packed` (95% bootstrap interval -8.0% to +4.7%). All 720 pairs together give 32 against 28 (one-sided Fisher exact p = 0.35). No packed pass runs at 1 client: every request had a prefill pass of its own.

The timed rounds kept Flare's saved scheduler timings. In two rounds with `SCHEDULER_COST_CACHE=0`, scheduler discovery runs took 7 to 8% of graph execution time on the two cores with `--mixed-prefill` and 3 to 6% on `gdp-fast-packed`, against 1.7 to 1.9% on `gdp-fast`. With saved timings the `--mixed-prefill` core still spent 1.6 to 2.3% in every timed visit, so part of its deficit may fade on a longer-lived server. Receipts: `receipts/prefill-20261224-182203/`.

### Tried on GB10 and not adopted

Measured on the 48-SM `gdp-fast` core with the same 5-round A/B, prefill, quality and drift runs. Receipts: `receipts/codec-20261224-045555/`.

- **MXFP8 draft head** (`--draft-head-quantization mxfp8`): 2.03 tokens per verify step at 1 client against 2.00 with NVFP4, and total output 10 to 15% lower at 8 and 16 clients. A published +12 to 22% from this switch did not reproduce. Draft heads change proposals only, so outputs are unchanged.
- **Pin bump** to Hyperflare v0.7.11, recipes `99bb1183` and FlashInfer `a6abb9fe`: prefill was within 0.4 points of the current pins, decode was within noise, and drift was in the same band (mean KL 0.0108 against 0.0112). It also needs a re-anchored recipe patch set. This layout now uses those Hyperflare and recipes pins with the re-anchored patch set, because the template core ships Hyperflare 0.7.11 only.
- **Upstream lossless BF12 LM head** (recipes #552, bumped pins only), in place of MXFP8 on `gdp-fast`: mean KL fell from 0.0108 to 0.0097 against the 0.0073 floor, and top-1 agreement rose from 95.99% to 96.71%. GPU time per verify round rose 6.2% at batch 1 and 2.1% at batch 16 (3 of 3 rounds each). `draft-slim-head` stays the lossless-head option.
- **MTP retraining for Heretic:** `model/tools/distill_mtp.py probe` measured stock depth-1 MTP agreement with the 40-block target at 75.2% top-1 on Heretic and 75.0% on the Preview base, with the same corpus and code (16 sequences of 160 tokens). The Heretic edits did not decouple the draft head, so there is no Heretic-specific gap to retrain away.
- **Mixed prefill** (`--mixed-prefill`): both cores exported with it answered image prompts wrongly, because Flare v0.7.11 can prefill an image prompt in a mixed graph that has no vision inputs ([hyperflare-inference #1407](https://github.com/NVIDIA/hyperflare-inference/pull/1407), open). Total output at 4 clients was also 4% lower in all 6 rounds. Measure it again once a pinned release has the fix ([results](#packed-and-mixed-prefill)).

### Quality, Vision, MMLU-Pro, and Long-Context Qualification

Prepare evaluation dependencies and datasets outside the serving environment once:

```bash
python3 -m pip install -r model/requirements/eval.txt
hf download TIGER-Lab/MMLU-Pro data/test-00000-of-00001.parquet \
  --repo-type dataset \
  --revision b189ec765aa7ed75c8acfea42df31fdae71f97be \
  --local-dir work/eval-data/mmlu
python3 model/tools/qualify.py photos
```

With `./start.sh` running, score individual or combined suites:

```bash
# Combined quality suite: 168 MMLU-Pro items + 35 deterministic text checks + 16 vision probes
python3 model/tools/qualify.py quality --label gdp-fast-packed --receipt work/quality.jsonl

# Individual suites: text | vision | mmlu
python3 model/tools/qualify.py text --label gdp-fast-packed --receipt work/text.jsonl
python3 model/tools/qualify.py vision --label gdp-fast-packed --receipt work/vision.jsonl
python3 model/tools/qualify.py mmlu --label gdp-fast-packed --holdout --max-tokens 16384 --receipt work/mmlu-holdout.jsonl

# Retry only length-truncated rows from a 4096-token MMLU baseline with matching label, workers, and seed
python3 model/tools/qualify.py mmlu --label gdp-fast-packed --retry-capped work/quality.jsonl --max-tokens 8192 --receipt work/mmlu-retry.jsonl

# Proportional per-request thinking budget (87.5% of max_tokens) + automatic 16K retry on finish_reason=length
python3 model/tools/qualify.py mmlu --label gdp-fast-packed --holdout --auto-thinking-budget --auto-retry-max-tokens 16384 --receipt work/mmlu-policy.jsonl

# Loopback HTTP gateway: retries non-streaming length truncations once at 16384 tokens (add --auto-budget for a proportional thinking budget)
python3 model/tools/reasoning_policy.py --upstream-port 8888 --port 8889

# Long-context needle retrieval up to ~1.04M tokens (--retrieve lexical or --retrieve-hybrid 50%-overlap BM25 + 3-gram)
python3 model/tools/qualify.py context --sizes 524288 --positions 50 --retrieve-hybrid --receipt work/context-512k.jsonl
```

## Systemd User Services

After preparing a core and completing one interactive `./start.sh` launch so the trust store records your local publisher key, you can run the loopback server under `systemd --user`. `tools/systemd_unit.py` prints a hardened unit for this checkout (`PREPARE=0`, `HF_HUB_OFFLINE=1`, `UMask=0077`, `NoNewPrivileges=yes`):

```bash
python3 tools/systemd_unit.py > ~/.config/systemd/user/nemochonk-hyperflare.service
cp model/contrib/nemochonk-policy.service ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now nemochonk-hyperflare.service nemochonk-policy.service
```

[`model/contrib/nemochonk-policy.service`](model/contrib/nemochonk-policy.service) runs `model/tools/reasoning_policy.py` on `127.0.0.1:8889` and expects this checkout at `~/nemochonk_nano-hyperflare`; edit its `WorkingDirectory` and `ExecStart` for another location. Point non-streaming clients at port 8889: a chat completion that stops with `finish_reason=length` is sent once more with `max_tokens=16384`. Streaming requests pass through unchanged, because the gateway cannot take back tokens it already sent.

On the 196 held-out MMLU-Pro questions with `gdp-fast`, the retry raised correct answers from 160 to 163 with seed 42 and from 158 to 160 with seed 73. Each comparison is paired inside one run, because a capped first attempt scores zero at 4,096 tokens. Across both seeds, 11 of 392 answers hit the cap, the retry rescued 5, one still hit 16,384, and retries added 22 to 25% to the total request time. A proportional thinking budget with the same retry scored 160 with seed 42 and never reached the cap, so the gateway injects one only with `--auto-budget`.

After you pull a change to `model/stack.json`, `model/patches/` or the core, run `scripts/prepare.sh` once before you restart the service. Changed pins or patches select a new core record, and `PREPARE=0` refuses to start without it.

An installed exporter is reused by name: `work/tools/exporter-<release>-<variant>` is rebuilt only when its dependency lock changes. When you change a variant's patches or the release's commit pins, give the variant a new name in `model/stack.json` (and `model/launch.py`), or move the matching `work/tools/exporter-…` link aside before `scripts/prepare.sh`. Otherwise the new core is exported by the old recipe code.

The exporter does not depend on the system Python. If an OS upgrade removes the system interpreter, signed cores keep serving, and the exporter keeps its own pinned CPython under `work/tools`.

`FUSED_FP8_PREFILL` is gone: on FlashInfer `040a51d9`, export autotuning selects the fused FP8 prefill indexer by itself. Delete that line from an older `.env`, because the parser rejects unknown keys.

## Updating the core

```bash
python3 tools/template_sync.py verify                        # every core file matches template.lock
python3 tools/template_sync.py update --from <template path or Git URL> [--ref main]
git diff                                                     # review, then commit
```

`update` refuses to run over local core edits; make a core change in the template first. It never touches `model/` or the root documents.

## Running Unit Tests

CPU-only tests cover the core launcher, the NemoChonk profiles, export plans, core records and serving flags (`model/tests/test_profiles.py`, through `./start.sh --dry-run` and `DRY_RUN=1 scripts/prepare.sh`), recipe patches, MMLU-Pro splits, quality/vision/retrieval cases, and benchmark accounting:

```bash
scripts/check-offline.sh          # core tests, model tests, manifest digests, template.lock
bash model/ci.sh                  # needs network: eval.txt tests and recipe patches vs the pinned recipes
python3 scripts/check-patches.py  # needs network unless --hyperflare DIR --recipes DIR name local clones
```

## Project Structure

```text
.
├── .env.example                 # Literal KEY=value configuration template (instance-owned)
├── template.json, template.lock # Core file list and the pinned core hashes
├── start.sh, stop.sh, scripts/  # Core launcher: config.sh, prepare.sh, check-offline.sh, check-patches.py
├── tools/                       # Core service manager, toolchain, checkpoint verifier, clients, benchmarks
├── patches/                     # Core engine and runtime patches
├── requirements/                # Core exporter lock
└── model/
    ├── stack.json               # Pins, exporter variants, runtime and lab patch stacks, input digests
    ├── checkpoint.json          # Pinned HF repository, revision, file sizes, and SHA-256 digests
    ├── env-keys.txt             # NemoChonk .env keys
    ├── config.sh                # Profile, PARALLEL, export plan and core record (sourced by scripts/config.sh)
    ├── prepare.sh               # Recipe alias, checkpoint verification, export config (sourced by scripts/prepare.sh)
    ├── launch.py                # Profile table, export plan, and the tools/service.py hooks
    ├── ci.sh                    # CI: eval.txt tests and recipe patch regeneration check
    ├── patches/                 # nemochonk-recipes-{heretic,gb10,slim,greedy}.patch, nemochonk-flare-aware.patch
    ├── scripts/                 # build_recipe_patches.py
    ├── recipe_overlay/          # slim_bf16.py, added to the recipes by the slim patch
    ├── requirements/eval.txt    # Optional offline evaluation dependencies (duckdb, pillow)
    ├── contrib/                 # nemochonk-policy.service
    ├── tools/                   # Benchmarks, qualification, reasoning policy, steering, MTP overlays, plan check
    └── tests/                   # CPU-only unittest suite (test_*.py)
```
