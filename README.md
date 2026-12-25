# NemoChonk Nano Heretic on DGX Spark (NVIDIA Hyperflare)

Single-GPU local launcher, signed core exporter, and qualification suite for serving [`synthetic0x/NemoChonk-Nano-95B-A7B-Heretic`](https://huggingface.co/synthetic0x/NemoChonk-Nano-95B-A7B-Heretic/tree/10de1c683c072e9aa50965cd629faad8e1e76a1c) on one **NVIDIA DGX Spark (GB10 / SM121, GPU 0)** behind an OpenAI-compatible loopback endpoint (`http://127.0.0.1:8888/v1`).

`scripts/prepare.sh` and `./start.sh` bootstrap an isolated build tree from pinned `NVIDIA/hyperflare-inference` and `local-inference-lab/hyperflare-recipes` commits, verify all checkpoint shard sizes and SHA-256 digests against [`requirements/model.json`](requirements/model.json), export and locally sign a GPU-specific core via Ignition, and serve it with native Rust `flare`.

Review the model license, publisher fingerprint, and usage terms in your terminal on first launch.

## Hardware & Software Prerequisites

- **Host hardware:** NVIDIA DGX Spark with a **GB10 (`sm_121`, compute capability `12.1`)** on GPU 0 (`linux` / `aarch64`), an idle GPU (`--memory-limit 100G` with `[memory] reserve = "8G"`), and disk space for ~63.3 GB of safetensors shards plus the compiled core, build dependencies, staging directories, and caches.
- **OS & Python:** Linux ARM64 (`aarch64`) with **Python 3.12** (`python3.12` + development headers).
- **CUDA & native build tools:**
  - CUDA 13.x toolkit (`CUDA_HOME`, default `/usr/local/cuda`) including `nvcc` and **CUPTI** headers/libraries (`cupti.h` and `libcupti.so`).
  - Rust 1.88+ (`cargo`, `rustc`), `git`, `nvidia-smi`, `cmake`, `ninja`, `pkg-config`, `protoc`, `c++`, `make`, plus `libssl-dev` and `liburing-dev`.
  - Note: `--plan` mode (`scripts/prepare.sh --plan`) checks host architecture, Python 3.12, `git`, `nvidia-smi` (GB10 SM121), and Hugging Face checkpoint/tensor metadata without compiling the exporter or downloading the 63 GB weight shards.

## Quick Start

```bash
# Optional: copy and customize literal KEY=value overrides
cp .env.example .env
chmod 600 .env

# 1. Preview resolved Ignition export and Flare serve commands (no writes or downloads)
./start.sh --dry-run

# 2. Optional preflight: check GB10 and remote/cached checkpoint tensor metadata without weights
./scripts/prepare.sh --plan

# 3. Build exporter + Flare, export & sign the core (if missing), and serve on 127.0.0.1:8888
./start.sh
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

# Gracefully stop the managed Flare server (verifies PID, binary, and server.lock via pidfd)
./stop.sh
```

To export a signed core ahead of time without starting the HTTP server:

```bash
./scripts/prepare.sh
```

## Serving & Export Profiles

Select a profile via `--profile <name>` on `./start.sh` / `./scripts/prepare.sh` or `FLARE_PROFILE=<name>` in `.env`. Profiles sharing the same `Export` definition reuse one signed core; profiles with distinct export flags or GB10 recipe overlays produce separate core markers (`$STATE_DIR/core-<digest>`).

| Profile | Core family | Max MTP drafts | Verification | Export & kernel details |
|---|---|---:|---|---|
| `gdp-fast` (default) | `GDP_FAST` | 3 | `adaptive` | Recommended GB10 speed & memory profile: `--sm121-full-moe` + MXFP8 target GDP & `--lm-head-quantization mxfp8` + `--draft-vocab-size 65536` NVFP4 draft shortlist (lossy GDP & LM head) |
| `draft-slim-head` | `DRAFT_SLIM_HEAD` | 3 | `adaptive` | Lossless-target profile on the `pin-bump` branch: `draft-fast` + upstream `--lm-head-quantization bf12` (recipes #552, bit-exact BF12 + CSR LM head). Not yet benchmarked against `draft-fast` on these pins. |
| `draft-fast` | `DRAFT_FAST` | 3 | `adaptive` | Lossless-target profile without slim layouts: original target weights + `--sm121-full-moe` + `--draft-vocab-size 65536` NVFP4 draft shortlist. The target still verifies against all 262,144 tokens. |
| `draft` | `DRAFT` | 3 | `adaptive` | Original target weights with `--draft-head-quantization nvfp4` (7-draft export capacity) |
| `draft-slim` | `DRAFT_SLIM` | 3 | `adaptive` | Experimental: `draft-fast` + `--gdp-quantization slim12`, a lossless 12-bit layout for GDP `wqkv_gate` read by a Triton kernel in decode graphs of up to 16 rows ([details](#lossless-12-bit-storage-experimental)) |
| `draft-slim-all` | `DRAFT_SLIM_ALL` | 3 | `adaptive` | Experimental: both slim12 layouts (GDP `wqkv_gate` and LM head) |
| `control` | `CONTROL` | 3 | `adaptive` | Stock reference baseline: original target and draft head (`--mtp-draft-tokens 3 --include-no-mtp`) |
| `native` | `CONTROL` | 0 | `adaptive` | Non-speculative serving on the `CONTROL` core |
| `short` | `CONTROL` | 1 | `adaptive` | 1 MTP draft token on the `CONTROL` core |
| `deep` | `DRAFT` | 7 | `adaptive` | 7 MTP draft tokens on the `DRAFT` core |
| `draft-fixed` | `DRAFT` | 3 | `fixed` | Experimental: adds `--no-mtp-adaptive-verification` |
| `gdp` | `GDP` | 3 | `adaptive` | NVFP4 draft head + `--gdp-quantization mxfp8` (lossy target GDP) |
| `gdp-deep` | `GDP` | 7 | `adaptive` | 7 MTP draft tokens on the `GDP` core |
| `gdp-fixed` | `GDP` | 3 | `fixed` | Experimental: disables adaptive verification on `GDP` |
| `gdp-aware` | `GDP` | 3 | `aware` | Experimental: reuses `GDP` core with a separate patched `flare` binary (`mtp_adaptive_verification_alpha = "2:1,4:0.75"`) |
| `gdp-sm121` | `GDP_SM121` | 3 | `adaptive` | Experimental GB10 overlay: `--sm121-full-moe` (all 48 SMs on GB10 TP=1) |

- **All 48 SMs for every core:** On R580 drivers the pinned Ignition reserves 8 of GB10's 48 SMs for a GPU KV-cache codec at export, and b12x then tunes every kernel for 40 SMs. Serving never enables GPU KV compression, so every export passes `--no-gpu-kv-codec` from the still-open [hyperflare-inference #1302](https://github.com/NVIDIA/hyperflare-inference/pull/1302), applied from `patches/ignition-no-gpu-kv-codec.diff` to a temporary copy of Ignition. On `gdp-fast` this raised prefill from 5,259 to 5,695 tok/s at 32K (+8.3%) and from 5,160 to 5,504 tok/s at 128K (+6.7%), 3 runs each with no overlap. Decode stayed within run-to-run noise at 1 to 16 clients over 5 rounds. Teacher-forced drift against lossless `draft-fast` stayed in the `gdp-fast` band: mean KL 0.0112 against 0.0105, with 52 of 57 prompts above the 0.0073 rerun floor in both. The text and vision checks scored 33/35 and 16/16, against 34/35 and 14/16 for the old core. Cores exported before this change no longer match; run `./scripts/prepare.sh --profile <name>` once per profile you use. Receipts: `receipts/codec-20261224-045555/`.
- **Diagnostic greedy core:** Passing `--greedy` to `./start.sh` or `./scripts/prepare.sh` exports a separate `top_k=1` core via an isolated temporary recipe overlay without modifying the normal sampled core.
- **Server-wide thinking budget:** Passing `--thinking-budget N` (`0..32768`, overriding `THINKING_BUDGET`) to `./start.sh` configures `thinking_token_budget` in `config.toml` so reasoning traces exceeding `N` tokens force `[/THINK]` and leave headroom for the final answer within `max_tokens`.
- **Vision slots & kernel search effort:** `--image-concurrency N` (`1..4`, overriding `IMAGE_CONCURRENCY`) controls active Pixtral vision slots in the exported core; `--autotune-effort {off,default,audit}` (overriding `AUTOTUNE_EFFORT`) selects Ignition's kernel search effort.
- **LocalSpark MTP overlays & Schema-v2 steering sidecars:** `--mtp-overlay PATH` (optional `--mtp-local-window W` in `16..65536`) and `--steering-sidecar PATH` validate and hash external safetensors digests directly into the core marker. The bundled generators (`tools/distill_mtp.py distill`, `tools/steering.py extract`) are experimental approximations; on GB10 neither produced an overlay or sidecar worth enabling by default.

## Configuration (`.env`)

`.env` is parsed strictly as literal `KEY=value` lines (no quotes, shell expansion, or unknown keys). Exported environment variables take precedence over `.env`.

| Variable | Default | Allowed values / notes |
|---|---|---|
| `FLARE_PROFILE` | `gdp-fast` | Any profile in the table above (`draft` keeps original unquantized target weights; `control` is stock reference) |
| `PORT` | `8888` | `1..65535` (binds strictly to `127.0.0.1` with `--no-advertise`) |
| `PARALLEL` | `16` | `1..16` concurrent requests (`--max-concurrency`). `1..4` share a 4-slot core; higher values export a core with that many slots. On GB10, 16 slots raised total output at 16 clients from 98.5 to 156.5 tok/s with no measurable change at 1 to 4 clients (5 rounds, `tools/bench_load.py`). Each request then decodes at about 12 tok/s. |
| `IMAGE_CONCURRENCY` | `2` | `1..4` active Pixtral vision slots (`--image-concurrency`). Changing this setting requires a separate export. |
| `AUTOTUNE_EFFORT` | `default` | `off`, `default`, or `audit` (`--autotune-effort`) |
| `CONTEXT` | `1048576` | `4096..4194304` shared KV cache tokens (`--kv-cache-limit`); per-request model max is `1,048,576` (256K recommended ceiling for unassisted exact needle retrieval) |
| `PREFIX_CACHE_GIB` | `8` | `0..8` GiB host copy of prefix checkpoints evicted from GPU continuation slots (`--prefix-cache-memory`; `0` disables). With 8 unrelated 8K requests between turns, `8` kept 99.8% of later-turn prompt tokens reusable after the client dropped earlier reasoning, against 66.5% with `0`, and cut later-turn wall time by 43% (`tools/bench_multiturn.py`; 2 runs per setting on the previous pins, 1 run on the current pins). |
| `PREFIX_WORK_PERCENT` | `25` | `0..100` (`scheduler_checkpoint_extra_work_fraction = N / 100`; `25` snapshots shared system prompts across 4096-token prefill chunks) |
| `SCHEDULER_POLICY` | `balanced` | `balanced`, `interactive`, or `throughput` |
| `SCHEDULER_COST_CACHE` | `1` | `0` or `1`. Flare saves per-graph timings in `~/.cache/flare/scheduler-costs` and reloads them as scheduler priors on the next start. `0` passes `--no-scheduler-cost-cache`, so a run neither reads nor updates them. It changes serving only and reuses the same core. Without saved timings a `tools/bench_openai.py` visit spent 1.7 to 1.9% of its graph execution time on scheduler discovery runs on `gdp-fast`; with them it had at most one discovery run. |
| `THINKING_BUDGET` | `0` | `0..32768` (`0` disables; `>0` sets `thinking_token_budget` in `config.toml`, e.g. `3584` under `4096` `max_tokens`) |
| `MTP_OVERLAY` | *(unset)* | Optional path to a validated Mistral 5 LocalSpark `--mtp-overlay` `.safetensors` |
| `MTP_LOCAL_WINDOW` | `0` | `0` (disabled) or `16..65536` sliding BF16 MTP ring-buffer window (`--mtp-local-window`) |
| `STEERING_SIDECAR` | *(unset)* | Optional path to a validated Flare Schema-v2 `--steering-sidecar` `.safetensors` (scaled per request via `core_parameters.steering_scale` in `0..1`) |
| `PREPARE` | `1` | `1` auto-prepares missing core/runtime; `0` requires an existing prepared core |
| `HF_HUB_OFFLINE` | `0` | `0` or `1`; `1` forbids setup and Hugging Face downloads |
| `STATE_DIR` | `$XDG_STATE_HOME/nemochonk-nano-hyperflare` or `~/.local/state/nemochonk-nano-hyperflare` | Absolute non-symlink directory owned by current user with mode `0700` (must be dedicated/empty on first run; holds local development signing key, trust store, build cache, and exported cores) |
| `CUDA_HOME` | `/usr/local/cuda` | Path to CUDA 13.x toolkit with `bin/nvcc` and CUPTI |

> **Security note:** Keep `STATE_DIR` private (`chmod 0700`) and never commit or share it — it stores your local development signing key (`development-publisher.json`) and `trust.toml`.

## Benchmarking & Qualification

All evaluation tools target a running loopback Flare server (default `--port 8888`) and write receipts exclusively to new files (`open(..., 'x')`) without storing raw prompt/answer transcripts unless explicitly requested (`--save-answers` in `qualify.py`).

### Serial & Concurrent Microbenchmarks

```bash
# Serial native chat latency, decode tok/s, and MTP draft acceptance (arithmetic | retrieval | json | code)
python3.12 tools/bench.py --case retrieval --label gdp-fast --receipt .work/bench-gdp-fast.json

# Warm prefix-cache benchmark (reuses one cache_salt across warmup + measured runs)
python3.12 tools/bench.py --case json --repeat-prefix --warmup 1 --runs 5 --receipt .work/bench-cached.json

# Closed-loop concurrent client load (1, 2, 4, 8 or 16 clients x 4 cases each; rejects prompt cache hits)
python3.12 tools/bench_load.py --clients 4 --label gdp-fast --receipt .work/load-c4.json

# Shared-system-prompt prefix checkpointing benchmark (1 cold seed + distinct warm queries at c=1, 2, or 4)
python3.12 tools/bench_prefix.py --concurrency 4 --warm-queries 16 --label gdp-fast --receipt .work/prefix-c4.json

# Multi-turn reuse when the client drops earlier reasoning, with 8 unrelated 8K requests between turns
python3.12 tools/bench_multiturn.py --conversations 6 --turns 3 --cold 8 --receipt .work/multiturn.json

# The bench_load tasks against any OpenAI-compatible server, scored from streaming and usage only
python3.12 tools/bench_openai.py --url http://127.0.0.1:8888 --model NemoChonk-Nano-95B-A7B-Heretic \
	--clients 1 4 16 --round 0 --label gdp-fast --receipt .work/openai-gdp-fast.json
```

### Comparison with Alzeo on the same weights

[Alzeo v1.70.0](https://github.com/hasso5703/alzeo/releases/tag/v1.70.0) runs Mistral's vLLM fork with closed GB10 kernels and reports 60.7 tok/s on the original Preview weights. We built its pinned package (`nano-gb10@sha256:0dda15b2`) from its Dockerfile, loaded the Heretic checkpoint in it with Alzeo's serving flags, and ran `tools/bench_openai.py` on both engines. Each cell is the median of 5 rotated rounds with the same prompts, seeds and sampling. Total output divides completion tokens by wall time, so it includes the time to first token.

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

The default `gdp-fast` profile, traced the same way, does less GPU work per verify step than Alzeo: 36.0 against 37.3 ms. MXFP8 halves the bytes of the GDP projection (7.7 ms per step) and of the LM head (3.4 ms against 2.5 ms for Alzeo's `screen_bits`). Its decode gap is tokens per step: 1.93 against 2.22 in this trace. A low-bit LM head screen could save at most 0.9 ms of the 36 ms step, and it would change the temperature-1 distribution, so we did not build one.

In the earlier v0.7.10 A/B, `gdp-fast` accepted as many tokens per full-width round as `draft-fast` at 1 client (2.22 against 2.28), but verified only one draft token in 31% of its rounds, against 4% for `draft-fast`. We built two runtimes that make Helios's survival forecast more optimistic up to batch 4 (exponent 0.5 or 0.75 instead of 1, same core) and ran 5 rotated rounds at 1 to 16 clients. Both nearly removed the narrow rounds at 1 client, but tokens per round did not rise (2.15 and 2.26 against 2.24), and tokens per GPU second moved -10.6 to +10.7% between paired rounds with no consistent sign at 1, 2 or 4 clients. The stock forecast stays, and neither runtime ships. The fixed-width profiles (`draft-fixed`, `gdp-fixed`) do not start on the default 16-slot cores: Flare reports `rank 0 lacks speculative graph for batch 16 within selected generation geometry`.

On the same engine-neutral text and vision checks with one seed, `gdp-fast` (16 slots) scored 33/35 and 15/16, and Alzeo scored 34/35 and 15/16. Both engines answered "White" to one solid-color image.

### Lossless 12-bit storage (experimental)

The slim12 layout stores each BF16 weight as one byte of sign and mantissa plus a 4-bit exponent offset from a per-matrix base. Weights outside the 16-exponent window are kept exactly in a per-row list, and the original BF16 bits rebuild from the layout (`tests/test_slim_bf16.py`). Both byte planes are stored in 64-row groups, so each 128-column step of the kernel reads one contiguous chunk per plane. Decode graphs of up to 16 rows read 75% of the BF16 bytes through a Triton kernel that accumulates in FP32 and stores in the output's dtype. Larger graphs and prefill keep the BF16 tensor, so a core holds both copies.

- `--gdp-quantization slim12` covers the GDP `wqkv_gate` weights (+2.6 GiB).
- `--lm-head-quantization slim12` covers the 262,144 × 3,072 LM head (+1.15 GiB). It rebuilds bit-exact with 104,951 outlier weights (0.013%, at most 6 per row). On its own, the kernel computed FP32 logits in 5.27 ms against 6.86 ms for cuBLAS BF16 at 4 rows (23% faster), and 22.5% faster at 16 rows. Its largest difference from an FP64 reference was 2.3e-5, which comes from FP32 accumulation order.

The 64-row grouping replaced a row-major layout. In batch-1 traces it cut the LM head from 5.31 to 5.05 ms per step and the GDP projection from 15.00 to 14.90 ms. Over 3 rounds of `tools/bench_openai.py` at 1 to 16 clients on Hyperflare v0.7.10, both slim profiles cut GPU time per verify round against `draft-fast` in every paired round at 1 and 2 requests.

| GPU time per verify round, median of 3 rounds (ms) | `draft-fast` | `draft-slim-head` | `draft-slim-all` | Previous row-major layout: head, all |
|---|---:|---:|---:|---:|
| 1 request | 52.03 | 49.91 (-4.1%) | 48.87 (-6.1%) | -2.8%, -4.9% |
| 2 requests | 61.47 | 59.05 (-3.6%) | 58.50 (-4.8%) | -2.6%, -3.8% |
| 4 requests | 72.74 | 70.93 (-3.0%) | 68.88 (-4.8%) | -3.4%, -4.9% |
| 8 requests | 92.45 | 90.88 (-1.7%) | 86.13 (-4.7%) | -2.7%, +6.3% |
| 16 requests | 97.25 | 96.84 (-0.4%) | 96.57 (-0.7%) | -0.7%, -0.2% |

The previous-layout column comes from an earlier run against its own `draft-fast` baseline. At 8 requests the batch mix varies between runs (`draft-fast` took 82.8 ms per round in the earlier run and 92.5 ms in this one). `draft-slim-all` was slower at 8 requests in 2 of 3 earlier rounds and faster in all 3 rounds here, so it stays experimental until another run confirms it. `gdp-fast` (lossy) took 37.6 ms per round at 1 request in the earlier run.

At 1 client, median per-request decode speed was 49.3 tok/s for `draft-fast`, 50.5 for `draft-slim-head` and 51.7 for `draft-slim-all`. End-to-end totals at 2 to 16 clients moved with the varying output lengths and were not consistent in every round. On the engine-neutral text and vision checks with one seed, `draft-fast` scored 34/35 and 15/16, `draft-slim-head` 34/35 and 16/16, and `draft-slim-all` 34/35 and 15/16. The teacher-forced comparison under [Drift from the original target weights](#drift-from-the-original-target-weights) is the sharper check: `draft-slim-head` matches a rerun of the reference. `gdp-fast` stays the default because MXFP8 halves its GDP and LM head bytes, at the measured cost of about 0.002 nats per token.

The 12-bit GDP kernel has no headroom left on GB10. At 4 rows it takes 435 µs per call, which reads the planes at 195 GB/s. A kernel that only reads the same tiled planes and sums them reaches 197 to 199 GB/s, with byte or 32-bit loads and with K split 1 to 8 ways, and the same layout read at BF16 width reaches 207 GB/s. The 230 GB/s device copy rate counts a read and a write, so it is not a reachable target for a read-only GEMV. Replacing the padded 16-row `tl.dot` with per-row multiplies and sums was slower: 615 against 435 µs at 4 rows.

The slim12 patches anchor on exact recipe text, so a recipe pin bump can break them. Only the slim profiles fail, and the export refuses to run rather than build something wrong. On the `pin-bump` branch (recipes `99bb1183`) the GB10 and slim12 GDP patches are re-anchored, and the slim12 LM-head patches are replaced by upstream `bf12`.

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

### Tried on GB10 and not adopted

Measured on the 48-SM `gdp-fast` core with the same 5-round A/B, prefill, quality and drift runs. Receipts: `receipts/codec-20261224-045555/`.

- **MXFP8 draft head** (`--draft-head-quantization mxfp8`): 2.03 tokens per verify step at 1 client against 2.00 with NVFP4, and total output 10 to 15% lower at 8 and 16 clients. A published +12 to 22% from this switch did not reproduce. Draft heads change proposals only, so outputs are unchanged.
- **Pin bump** to Hyperflare v0.7.11, recipes `99bb1183` and FlashInfer `a6abb9fe`: prefill was within 0.4 points of the current pins, decode was within noise, and drift was in the same band (mean KL 0.0108 against 0.0112). It also needs a re-anchored recipe patch set. The bump, with that patch set, is on the `pin-bump` branch.
- **Upstream lossless BF12 LM head** (recipes #552, bumped pins only), in place of MXFP8 on `gdp-fast`: mean KL fell from 0.0108 to 0.0097 against the 0.0073 floor, and top-1 agreement rose from 95.99% to 96.71%. GPU time per verify round rose 6.2% at batch 1 and 2.1% at batch 16 (3 of 3 rounds each). `draft-slim-head` stays the lossless-head option on the current pins.
- **MTP retraining for Heretic:** `tools/distill_mtp.py probe` measured stock depth-1 MTP agreement with the 40-block target at 75.2% top-1 on Heretic and 75.0% on the Preview base, with the same corpus and code (16 sequences of 160 tokens). The Heretic edits did not decouple the draft head, so there is no Heretic-specific gap to retrain away.

### Quality, Vision, MMLU-Pro, and Long-Context Qualification

Prepare evaluation dependencies and datasets outside the serving environment once:

```bash
python3.12 -m pip install -r requirements/eval.txt
hf download TIGER-Lab/MMLU-Pro data/test-00000-of-00001.parquet \
  --repo-type dataset \
  --revision b189ec765aa7ed75c8acfea42df31fdae71f97be \
  --local-dir .work/eval-data/mmlu
python3.12 tools/qualify.py photos
```

With `./start.sh` running, score individual or combined suites:

```bash
# Combined quality suite: 168 MMLU-Pro items + 35 deterministic text checks + 16 vision probes
python3.12 tools/qualify.py quality --label gdp-fast --receipt .work/quality.jsonl

# Individual suites: text | vision | mmlu
python3.12 tools/qualify.py text --label gdp-fast --receipt .work/text.jsonl
python3.12 tools/qualify.py vision --label gdp-fast --receipt .work/vision.jsonl
python3.12 tools/qualify.py mmlu --label gdp-fast --holdout --max-tokens 16384 --receipt .work/mmlu-holdout.jsonl

# Retry only length-truncated rows from a 4096-token MMLU baseline with matching label, workers, and seed
python3.12 tools/qualify.py mmlu --label gdp-fast --retry-capped .work/quality.jsonl --max-tokens 8192 --receipt .work/mmlu-retry.jsonl

# Proportional per-request thinking budget (87.5% of max_tokens) + automatic 16K retry on finish_reason=length
python3.12 tools/qualify.py mmlu --label gdp-fast --holdout --auto-thinking-budget --auto-retry-max-tokens 16384 --receipt .work/mmlu-policy.jsonl

# Loopback HTTP gateway: retries non-streaming length truncations once at 16384 tokens (add --auto-budget for a proportional thinking budget)
python3.12 tools/reasoning_policy.py --upstream-port 8888 --port 8889

# Long-context needle retrieval up to ~1.04M tokens (--retrieve lexical or --retrieve-hybrid 50%-overlap BM25 + 3-gram)
python3.12 tools/qualify.py context --sizes 524288 --positions 50 --retrieve-hybrid --receipt .work/context-512k.jsonl
```

## Systemd User Service (`contrib/`)

After preparing a core and completing one interactive `./start.sh` launch so `$STATE_DIR/trust.toml` records your local publisher key, you can run the loopback server under `systemd --user` via [`contrib/nemochonk-hyperflare.service`](contrib/nemochonk-hyperflare.service) (`PREPARE=0`, `HF_HUB_OFFLINE=1`, `UMask=0077`, `NoNewPrivileges=yes`).

Install [`contrib/nemochonk-policy.service`](contrib/nemochonk-policy.service) beside it to run `tools/reasoning_policy.py` on `127.0.0.1:8889`. Point non-streaming clients at port 8889: a chat completion that stops with `finish_reason=length` is sent once more with `max_tokens=16384`. Streaming requests pass through unchanged, because the gateway cannot take back tokens it already sent.

On the 196 held-out MMLU-Pro questions with `gdp-fast`, the retry raised correct answers from 160 to 163 with seed 42 and from 158 to 160 with seed 73. Each comparison is paired inside one run, because a capped first attempt scores zero at 4,096 tokens. Across both seeds, 11 of 392 answers hit the cap, the retry rescued 5, one still hit 16,384, and retries added 22 to 25% to the total request time. A proportional thinking budget with the same retry scored 160 with seed 42 and never reached the cap, so the gateway injects one only with `--auto-budget`.

After you pull a change to `requirements/`, run `./scripts/prepare.sh` once before you restart the service. New pins build a new exporter and core, and `PREPARE=0` refuses to start without them.

`FUSED_FP8_PREFILL` is gone: on FlashInfer `040a51d9`, export autotuning selects the fused FP8 prefill indexer by itself. Delete that line from an older `.env`, because the parser rejects unknown keys.

## Running Unit Tests

CPU-only unit tests cover launcher dry-run behavior, profile/core markers, state-directory safety, recipe overlays, MMLU-Pro splits, quality/vision/retrieval cases, and benchmark accounting:

```bash
python3.12 -m unittest discover -s tests -v
```

## Project Structure

```text
.
├── .env.example                 # Literal KEY=value configuration template
├── .github/workflows/ci.yml     # Ubuntu Python 3.12 CPU unit tests & dry-run launch checks
├── contrib/                     # Hardened systemd --user loopback service unit template
├── patches/
│   └── ignition-no-gpu-kv-codec.diff  # hyperflare-inference #1302, applied to a temp copy of Ignition per export
├── start.sh                     # Wrapper: python3.12 -EBs tools/launch.py start "$@"
├── stop.sh                      # Wrapper: python3.12 -EBs tools/launch.py stop "$@"
├── scripts/
│   └── prepare.sh               # Wrapper: python3.12 -EBs tools/launch.py prepare "$@"
├── requirements/
│   ├── model.json               # Pinned HF repository, revision, file sizes, and SHA-256 digests
│   ├── sources.json             # Pinned hyperflare-inference, hyperflare-recipes, and uv digests
│   ├── pyproject.toml           # Python 3.12 / Linux aarch64 exporter & planner dependencies
│   ├── uv.lock                  # Frozen lockfile for isolated uv environments
│   └── eval.txt                 # Optional offline evaluation dependencies (duckdb, pillow)
├── tools/
│   ├── launch.py                # Profile registry, .env parser, locking, core preparation, and flare exec
│   ├── stack.py                 # Host/GB10/CUDA 13+CUPTI checks, source fetching, uv & cargo builds
│   ├── export.py                # Checkpoint SHA-256 & tensor-index verification + Ignition export/plan
│   ├── recipe_patches.py        # Immutable temp-dir overlays for --greedy, GB10 SM121 and slim12 profiles
│   ├── recipe_overlay/          # Recipe component files copied by overlays (slim_bf16.py)
│   ├── bench.py                 # Serial chat benchmark and native timing/usage/draft validation
│   ├── bench_load.py            # 1/2/4/8/16-client closed-loop throughput benchmark
│   ├── bench_openai.py          # The same load against any OpenAI-compatible server (streaming + usage)
│   ├── bench_prefix.py          # Serial and concurrent shared-system-prompt prefix reuse benchmark
│   ├── reasoning_policy.py      # Proportional thinking_token_budget + length-retry helper & 127.0.0.1 proxy
│   ├── steering.py              # Flare Schema-v2 steering sidecar builder, validator, and GPU extractor
│   ├── distill_mtp.py           # Heretic LocalSpark --mtp-overlay (+ GlobalKVTap) validator and GPU distiller
│   ├── qualify.py               # Scoring harness for quality, mmlu, text, vision, and context suites
│   ├── mmlu_cases.py            # Category-balanced MMLU-Pro loader, SHA-256 check, and capped-retry filter
│   ├── quality_cases.py         # 35 deterministic text reasoning/code/instruction checks
│   ├── vision_cases.py          # Synthetic PNG probes (OCR, charts, shapes) + verified CC0/public photos
│   ├── retrieval.py             # Lexical, 50%-overlap BM25 + 3-gram hybrid, and shared-prefix staging selector
│   └── workloads.py             # Shared Case dataclass
└── tests/                       # CPU-only unittest suite (test_*.py)
```
