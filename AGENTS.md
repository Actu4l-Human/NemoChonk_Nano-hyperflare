# AGENTS.md

## Project Overview

`NemoChonk_Nano-hyperflare` prepares, locally signs, serves, and evaluates `synthetic0x/NemoChonk-Nano-95B-A7B-Heretic` (pinned revision `10de1c683c072e9aa50965cd629faad8e1e76a1c`) on a single **NVIDIA DGX Spark (GB10 / SM121, GPU 0)** using pinned **NVIDIA Hyperflare** (`NVIDIA/hyperflare-inference` + `local-inference-lab/hyperflare-recipes` Mistral 5 recipe).

It is an instance of the private template `Actu4l-Human/hyperflare-template`. The template's **core** (everything outside `model/` and the root `README.md`, `AGENTS.md`, `.env.example`, `BENCHMARKS.md`) is copied byte for byte and pinned in `template.lock`. **Never edit a core file here**: `python3 -B tools/template_sync.py verify` fails, and `scripts/check-offline.sh` runs it. Make core changes in the template and pull them with `tools/template_sync.py update --from <template> [--ref REF]`. `CLAUDE.md` is core and describes the core rules.

The launcher, benchmarks and CPU tests use only the standard library of the system `python3` (3.12 or newer). The exporter (Ignition with its pinned CPython 3.12, `torch`, recipes) and Flare are installed by the core toolchain under `work/tools/`.

## Directory & File Map

- Core: `start.sh`, `stop.sh`, `scripts/config.sh` (`.env` parser, release resolver; sources `model/config.sh`), `scripts/prepare.sh` (export; sources `model/prepare.sh`), `scripts/check-offline.sh`, `scripts/check-patches.py`, `tools/service.py` (service manager; calls the hooks in `model/launch.py`), `tools/stack.py` (reads `model/stack.json`), `tools/toolchain.py`, `tools/checkpoint.py`, `tools/systemd_unit.py`, `tools/template_sync.py`, `patches/`, `requirements/uv.lock`, `.github/`.
- `model/stack.json` — engine `bf94837e` (0.7.11) and recipes `99bb1183` pins, runtime patch stack (template shared patches), exporter engine patches and lock, exporter variants (recipe patch stacks), lab stacks, and the SHA-256 of every listed input.
- `model/checkpoint.json` — pinned Hugging Face repository, revision, exact byte sizes, and SHA-256 digests for all 9 checkpoint files (~63.3 GB).
- `model/env-keys.txt` — the NemoChonk `.env` keys beyond the core allowlist.
- `model/config.sh` — `FLARE_PROFILE` and `PARALLEL` defaults; runs `model/launch.py shell` and sets `CORE_MARKER` and `exporter_component`. No side effects.
- `model/prepare.sh` — export plan (`ignition export nemochonk-heretic` + the planned arguments), checkpoint verification with `tools/checkpoint.py`, `[memory] reserve = "8G"`, kernel cache name.
- `model/launch.py` — the `PROFILES` registry, the export plan and core record digest, and the service hooks: profile drafts and verification, `--memory-limit 100G --kv-cache-extend off --prefix-cache-memory --mtp-draft-tokens`, `server.toml` (`scheduler_checkpoint_extra_work_fraction`, `thinking_token_budget`), and the inspected-core check.
- `model/patches/` — `nemochonk-recipes-{heretic,gb10,slim,greedy}.patch` (exporter variants) and `nemochonk-flare-aware.patch` (lab runtime for `gdp-aware`, never built by the launcher).
- `model/scripts/build_recipe_patches.py` — regenerates the recipe patches from a recipes checkout at the pinned commit (`--check` compares).
- `model/recipe_overlay/slim_bf16.py` — added to the recipes by the slim patch.
- `model/tools/` — `nemochonk_bench.py`, `bench_load.py`, `bench_prefix.py`, `bench_multiturn.py`, `bench_openai.py`, `reasoning_policy.py`, `steering.py`, `distill_mtp.py`, `qualify.py`, `mmlu_cases.py`, `nemochonk_quality_cases.py`, `vision_cases.py`, `retrieval.py`, `workloads.py`, `plan_checkpoint.py`. Names that a core `tools/` module already uses get a `nemochonk_` prefix, because `tools/` comes first on `PYTHONPATH`.
- `model/contrib/nemochonk-policy.service` — `systemd --user` unit for the reasoning-policy gateway; the server unit comes from `tools/systemd_unit.py`.
- `model/requirements/eval.txt` — `duckdb`, `pillow` for the MMLU and vision suites.
- `model/tests/` — CPU-only `unittest` modules; `test_profiles.py` drives `./start.sh --dry-run`, `DRY_RUN=1 scripts/prepare.sh` and a start against a fake Flare in a temporary copy of the checkout.
- `model/ci.sh` — run by the core CI `model` job: eval.txt tests and the recipe patch regeneration check.

## Hardware & Environment Assumptions

- **Serving/export target:** Linux `aarch64` on NVIDIA DGX Spark with GPU 0 = GB10 (`compute_cap` `12.1`), the system `python3` at 3.12 or newer (3.12 on Ubuntu 24.04, 3.14 on Ubuntu 26.04), CUDA 13.x with CUPTI, and the native build tools that `./start.sh` checks.
- **Unit tests:** Linux with `python3` 3.12 or 3.14. The MMLU and vision tests skip unless `model/requirements/eval.txt` is installed; `test_slim_bf16.py` needs `torch`.

## Verified Commands

```bash
# Preview export and serve commands without touching disk or network (default profile: gdp-fast-packed)
./start.sh --dry-run
FLARE_PROFILE=draft ./start.sh --dry-run
DRY_RUN=1 scripts/prepare.sh

# Export a signed core without starting the server (requires idle DGX Spark)
scripts/prepare.sh

# Start / stop managed loopback server on 127.0.0.1:8888
./start.sh
./stop.sh

# CPU checks: core and model tests, manifest digests, template.lock
scripts/check-offline.sh
python3 -B tools/stack.py validate --digests
python3 -B tools/template_sync.py verify
python3 scripts/check-patches.py --hyperflare DIR --recipes DIR   # local clones with the pinned commits
python3 model/scripts/build_recipe_patches.py --check RECIPES_DIR

# Benchmark a running local server (new receipt path required)
python3 model/tools/nemochonk_bench.py --case retrieval --label gdp-fast-packed --receipt work/bench.json
python3 model/tools/bench_load.py --clients 4 --label gdp-fast-packed --receipt work/load.json
python3 model/tools/bench_prefix.py --concurrency 4 --warm-queries 16 --label gdp-fast-packed --receipt work/prefix.json

# Run qualification suites against a running server
python3 model/tools/qualify.py photos
python3 model/tools/qualify.py quality --label gdp-fast-packed --receipt work/quality.jsonl
```

There is no configured linter, formatter, type checker, or package build step; do not invent commands that do not exist in the repository.

## Coding Conventions & Invariants

- **Strict `.env` parsing:** the core parser accepts its own allowlist plus `model/env-keys.txt`. When adding a NemoChonk knob, update `model/env-keys.txt`, the code that reads it (`model/launch.py` or `model/config.sh`), `.env.example`, `README.md`, and `model/tests/test_profiles.py` together. `.env.example` must keep giving the same dry run as no `.env` at all (a test checks this).
- **Core record isolation:** `model/launch.py plan()` names the core record `core-<release>-<digest>.path` from the release and its engine/recipes commits, the checkpoint pin, the recipe alias, the exporter variant, every export argument, the digests of the exporter's engine patches, lock and recipe patches (from `model/stack.json` inputs), and the SHA-256 of any steering sidecar or MTP overlay. Anything that changes the exported graph must enter that digest so incompatible cores are never reused. Serving-only settings (drafts, verification, prefix cache, server config, scheduler) must not. The core reuses an installed `work/tools/exporter-<release>-<variant>` by name and checks only its dependency lock, so a changed variant patch stack or commit pin needs a new variant name (or the old exporter link moved aside); otherwise a new core record is exported with old recipe code.
- **Patches, not in-place edits:** recipe changes are static patches in `model/patches/`, listed in `model/stack.json` with their digests and regenerated by `model/scripts/build_recipe_patches.py`; `scripts/check-patches.py` must keep every stack applying. Never mutate the installed sources under `work/tools`.
- **Two interpreters:** the launcher, benchmarks, and CPU tests must work on Python 3.12 and 3.14 with the standard library. Code that imports `torch` (`model/tools/distill_mtp.py distill`, `model/tools/steering.py extract`, `model/tests/test_slim_bf16.py`) or the recipes (`model/tools/plan_checkpoint.py`) runs on the exporter's CPython 3.12.
- **Process & state safety:** the core owns `STATE_DIR` checks, locking, the pidfd-verified `stop`, and loopback-only defaults (`HOST=0.0.0.0` needs an API key file). Serving always passes `--offline --verify-weights --no-advertise`.
- **Receipt hygiene:** benchmark and qualification tools open `--receipt` with mode `'x'` (never clobbering prior runs) and omit prompt/completion text by default. Keep receipts and evaluation data under `work/`, and keep `.env` and `STATE_DIR` out of Git.
