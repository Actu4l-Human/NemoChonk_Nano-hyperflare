# AGENTS.md

## Project Overview

`NemoChonk_Nano-hyperflare` prepares, locally signs, serves, and evaluates `synthetic0x/NemoChonk-Nano-95B-A7B-Heretic` (pinned revision `10de1c683c072e9aa50965cd629faad8e1e76a1c`) on a single **NVIDIA DGX Spark (GB10 / SM121, GPU 0)** using pinned **NVIDIA Hyperflare** (`NVIDIA/hyperflare-inference` + `local-inference-lab/hyperflare-recipes` Mistral 5 recipe).

The repository contains zero third-party runtime dependencies for its launcher and microbenchmarks (pure standard library on the system `python3`, 3.12 or newer). Heavy build/export dependencies (`ignition[prepare]`, `torch` cu132, `flare` Rust CLI, and the uv-managed CPython 3.12 that runs the exporter) are installed into isolated subdirectories under `$STATE_DIR/build/<BUILD_ID>`.

## Directory & File Map

- `start.sh`, `stop.sh`, `scripts/prepare.sh` — thin Bash entrypoints invoking `python3 -EBs tools/launch.py <start|stop|prepare> "$@"`.
- `.env.example` — template for literal `KEY=value` overrides (`.env` is gitignored).
- `requirements/`
  - `model.json` — pinned Hugging Face repository, revision, exact byte sizes, and SHA-256 digests for all 9 checkpoint files (~63.3 GB).
  - `sources.json` — pinned Git commits for `engine` (`NVIDIA/hyperflare-inference`), `recipes` (`local-inference-lab/hyperflare-recipes`), and `uv` ARM64 tarball URL + SHA-256.
  - `pyproject.toml`, `uv.lock` — locked Python 3.12 `linux`/`aarch64` environment definitions (`exporter` full sync vs `planner` `--only-group plan`).
  - `eval.txt` — external evaluation dependencies (`duckdb==1.4.3`, `pillow==13.0.0`) used only by `tools/qualify.py` MMLU/vision suites.
- `.github/workflows/ci.yml` — Ubuntu Python 3.12 and 3.14 CPU CI (`py_compile`, `unittest`, and all normal/greedy `--dry-run` previews).
- `contrib/nemochonk-hyperflare.service` — hardened `systemd --user` loopback service unit (`PREPARE=0`, `HF_HUB_OFFLINE=1`).
- `patches/ignition-no-gpu-kv-codec.diff` — code hunks of hyperflare-inference #1302; `tools/launch.py:ignition_root()` applies it with `patch --fuzz=0` to a temporary Ignition copy for every export, which passes `--no-gpu-kv-codec`. Its bytes are part of every core digest.
- `tools/`
  - `launch.py` — `.env` parser, `STATE_DIR` ownership/mode (`0700`) and `flock` enforcement, `PROFILES` registry (`control`, `native`, `short`, `draft`, `deep`, `draft-fixed`, `gdp`, `gdp-deep`, `gdp-fixed`, `gdp-aware`, `gdp-sm121`, `gdp-fast`, `gdp-fast-packed`), core digest calculation, `aware` Rust binary patching, `os.execve` server handoff, and `pidfd`-verified `stop`.
  - `stack.py` — `BUILD_ID` hash, Linux `aarch64` + Python 3.12 or newer + GB10 (`12.1`) + CUDA 13.x/CUPTI validation, pinned git fetches, `uv` verification, `uv sync --frozen --managed-python` (CPython 3.12 in `<build>/python`), and `cargo build --release --locked`.
  - `export.py` — Hugging Face snapshot verification (file size, SHA-256, `Mistral5Config` tensor index/header checks, GB10 unified-memory `Host.discover()` free-DRAM adjustment) and Ignition `plan`/`export`.
  - `recipe_patches.py` — exact single-match string transforms applied only in temporary copies of `hyperflare_recipes` for `--greedy` (`top_k=1`) and GB10 SM121 (`gb10=True`) profiles.
  - `bench.py`, `bench_load.py`, `bench_prefix.py` — serial, 1/2/4-client closed-loop, and shared-system-prompt prefix reuse benchmarks against `127.0.0.1:<PORT>` with strict timing, usage, cache-counter, and draft-acceptance checks.
  - `reasoning_policy.py` — proportional per-request `thinking_token_budget` helper, `finish_reason="length"` retry policy, and `127.0.0.1` HTTP gateway.
  - `steering.py`, `distill_mtp.py` — Flare Schema-v2 `--steering-sidecar` builder/validator/extractor and Heretic `LocalSpark` `--mtp-overlay` (`+ GlobalKVTap`) validator/distiller.
  - `qualify.py`, `mmlu_cases.py`, `quality_cases.py`, `vision_cases.py`, `retrieval.py`, `workloads.py` — offline-data preparation (`photos`), hybrid/staged-prefix retrieval, and scoring suites (`quality`, `mmlu`, `text`, `vision`, `context`).
- `tests/` — CPU-only `unittest` modules (`test_workflow.py`, `test_recipe_patches.py`, `test_bench_prefix.py`, `test_mmlu_splits.py`, `test_quality_cases.py`, `test_vision_cases.py`, `test_retrieval.py`, `test_reasoning_policy.py`, `test_steering.py`, `test_distill_mtp.py`).

## Hardware & Environment Assumptions

- **Serving/export target:** Linux `aarch64` on NVIDIA DGX Spark with GPU 0 = GB10 (`compute_cap` `12.1`), the system `python3` at 3.12 or newer (3.12 on Ubuntu 24.04, 3.14 on Ubuntu 26.04), CUDA 13.x with CUPTI headers and `libcupti.so`, Rust 1.88+ (`cargo`, `rustc`), `git`, `cmake`, `ninja`, `pkg-config`, `protoc`, `c++`, `make`, `libssl-dev`, `liburing-dev`.
- **Unit tests:** Run on Linux/POSIX with `python3` (note: `tests/test_workflow.py` executes `./start.sh`, `./stop.sh`, and `./scripts/prepare.sh` via `bash`, uses `fcntl`/`os.pidfd_open` paths on Linux, and requires `duckdb` + `pillow` from `requirements/eval.txt` for `test_mmlu_splits.py` and `test_vision_cases.py`).

## Verified Commands

```bash
# Preview export and serve commands without touching disk or network (default profile: gdp-fast-packed)
./start.sh --dry-run
./start.sh --dry-run --profile draft

# Check GB10 host and checkpoint metadata without downloading 63 GB weights (requires DGX Spark)
./scripts/prepare.sh --plan

# Export signed core without starting the server (requires idle DGX Spark)
./scripts/prepare.sh

# Start / stop managed loopback server on 127.0.0.1:8888
./start.sh
./stop.sh

# Run CPU unit tests (install requirements/eval.txt first so MMLU and vision unit tests run)
python3 -m pip install -r requirements/eval.txt
python3 -m unittest discover -s tests -v

# Benchmark a running local server (new receipt path required)
python3 tools/bench.py --case retrieval --label gdp-fast-packed --receipt .work/bench.json
python3 tools/bench_load.py --clients 4 --label gdp-fast-packed --receipt .work/load.json
python3 tools/bench_prefix.py --concurrency 4 --warm-queries 16 --label gdp-fast-packed --receipt .work/prefix.json

# Run qualification suites against a running server
python3 tools/qualify.py photos
python3 tools/qualify.py quality --label gdp-fast-packed --receipt .work/quality.jsonl
```

There is no configured linter, formatter, type checker, or package build step; do not invent commands that do not exist in the repository.

## Coding Conventions & Invariants

- **Strict `.env` parsing:** `tools/launch.py:configure()` accepts only the allowlisted keys in `.env.example` as literal `KEY=value` lines (no quotes, variable expansion, or inline comments). When adding a knob, update `configure()`, `.env.example`, `README.md`, and `tests/test_workflow.py` together.
- **Core cache isolation:** Core marker names (`state / f'core-{digest[:24]}'`) hash `stack.BUILD_ID`, `stack.MODEL`, Ignition export flags, `tools/export.py` bytes, `patches/ignition-no-gpu-kv-codec.diff` bytes, and `recipe_patches.patch_digest(...)`. Any change that alters exported graph semantics must participate in that digest so incompatible cores are never silently reused.
- **Immutable pinned sources:** Never mutate `$STATE_DIR/build/<BUILD_ID>/recipes` or `engine` in place. Recipe overlays in `tools/recipe_patches.py`, the Ignition codec patch in `tools/launch.py:ignition_root()`, and the `gdp-aware` binary build in `tools/launch.py:prepare_aware()` copy source trees into `tempfile.TemporaryDirectory` first and refuse inexact matches.
- **Two interpreters:** The launcher, benchmarks, and CPU tests run on whichever `python3` is on `PATH` and must work on both 3.12 and 3.14; the launcher and benchmarks use the standard library only. Code that imports `torch` (`tools/export.py`, `tools/distill_mtp.py distill`, `tools/steering.py extract`, `tests/test_slim_bf16.py`) runs on the exporter environment's CPython 3.12, whose version comes from `requires-python` in `requirements/pyproject.toml`. `stack.install()` passes `--managed-python` with `UV_PYTHON_INSTALL_DIR=<build>/python` and `UV_NO_CONFIG=1`, so a user-level `uv.toml` or global Python pin cannot change that interpreter; never pass the launcher's `sys.executable` to uv, and never name `python3.12` in an entrypoint.
- **Process & state safety:**
  - `STATE_DIR` must be an absolute, non-symlink directory owned by `os.getuid()` with mode `0o700`, and empty on first initialization (guarded by `server.lock`).
  - `stop()` verifies `/proc/<pid>/exe` and `/proc/<pid>/fd/<lock>` via `os.pidfd_open` before sending `SIGTERM` — never weaken this check to raw PID signaling.
  - Server binds strictly to `127.0.0.1` (`--host 127.0.0.1 --no-advertise --verify-weights --offline`).
- **Receipt hygiene:** Benchmark and qualification tools open `--receipt` with mode `'x'` (never clobbering prior runs) and omit prompt/completion text by default so private transcripts and secrets are not leaked into artifacts. Keep `.work/`, `.env`, and `STATE_DIR` out of Git.
