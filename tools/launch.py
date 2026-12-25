import argparse
from contextlib import contextmanager
from dataclasses import dataclass
import fcntl
import hashlib
import json
import os
from pathlib import Path
import select
import shlex
import shutil
import signal
import socket
import stat
import subprocess
import sys
import tempfile
from typing import Literal

from distill_mtp import validate_overlay
import stack
from recipe_patches import apply_patches, patch_digest
from steering import validate_sidecar

AUTOTUNE_EFFORTS = ('off', 'default', 'audit')
# hyperflare-inference #1302 (open): skip the GPU KV-codec Green Context reservation, which holds
# 8 of 48 GB10 SMs on R580 drivers although serving never enables GPU KV compression.
# 48 SMs: +8.3% prefill at 32K and +6.7% at 128K on gdp-fast; decode within noise; drift unchanged.
CODEC_PATCH = stack.ROOT / 'patches/ignition-no-gpu-kv-codec.diff'


@dataclass(frozen=True)
class Export:
    drafts: int
    extra: tuple[str, ...] = ()
    gb10: bool = False
    slim: bool = False

    def flags(self, *, slots, image_concurrency, autotune_effort):
        return ['--gpus', '0', '--max-concurrency', str(slots), '--image-concurrency', str(image_concurrency),
                '--prefill-chunk-size', '4096', '--autotune-effort', autotune_effort,
                '--mtp-draft-tokens', str(self.drafts), '--speculative-token-capacity', '32',
                '--include-no-mtp', *self.extra, '--no-gpu-kv-codec']


@dataclass(frozen=True)
class Profile:
    core: Export
    drafts: int
    verification: Literal['adaptive', 'fixed', 'aware'] = 'adaptive'


CONTROL = Export(3)
DRAFT = Export(7, ('--draft-head-quantization', 'nvfp4'))
GDP = Export(7, (*DRAFT.extra, '--gdp-quantization', 'mxfp8'))
GDP_SM121 = Export(7, (*GDP.extra, '--sm121-full-moe'), gb10=True)
GDP_FAST = Export(7, (*GDP_SM121.extra, '--lm-head-quantization', 'mxfp8', '--draft-vocab-size', '65536'), gb10=True)
# Original target weights: full-SM MoE and a draft shortlist change no target value.
DRAFT_FAST = Export(7, (*DRAFT.extra, '--sm121-full-moe', '--draft-vocab-size', '65536'), gb10=True)
# Experimental: GDP wqkv_gate in a lossless 12-bit layout for decode graphs of at most 16 rows.
DRAFT_SLIM = Export(7, (*DRAFT_FAST.extra, '--gdp-quantization', 'slim12'), gb10=True, slim=True)
# Lossless BF12 + CSR LM head from upstream recipes (#552), in place of the retired slim12 head.
DRAFT_SLIM_HEAD = Export(7, (*DRAFT_FAST.extra, '--lm-head-quantization', 'bf12'), gb10=True)
DRAFT_SLIM_ALL = Export(7, (*DRAFT_SLIM.extra, '--lm-head-quantization', 'bf12'), gb10=True, slim=True)
# --packed-prefill (unqualified on SM121 upstream) prefills several short text prompts in one pass:
# first-token time at 16 clients fell 29% and one-token scoring ran 1.5x faster, with no measurable
# change in total output. --mixed-prefill is not offered: Flare v0.7.11 can prefill an image prompt in
# a mixed graph, which has no vision inputs (hyperflare-inference #1407).
GDP_FAST_PACKED = Export(7, (*GDP_FAST.extra, '--packed-prefill'), gb10=True)
PROFILES = {
    'control': Profile(CONTROL, 3), 'native': Profile(CONTROL, 0), 'short': Profile(CONTROL, 1),
    'draft': Profile(DRAFT, 3), 'deep': Profile(DRAFT, 7), 'draft-fixed': Profile(DRAFT, 3, 'fixed'),
    'gdp': Profile(GDP, 3), 'gdp-deep': Profile(GDP, 7), 'gdp-fixed': Profile(GDP, 3, 'fixed'),
    'gdp-aware': Profile(GDP, 3, 'aware'),
    'gdp-sm121': Profile(GDP_SM121, 3),
    'gdp-fast': Profile(GDP_FAST, 3),
    'draft-fast': Profile(DRAFT_FAST, 3),
    'draft-slim': Profile(DRAFT_SLIM, 3),
    'draft-slim-head': Profile(DRAFT_SLIM_HEAD, 3),
    'draft-slim-all': Profile(DRAFT_SLIM_ALL, 3),
    'gdp-fast-packed': Profile(GDP_FAST_PACKED, 3),
}
# Default since packed prefill passed the reply-length, long-prefill and concurrent-image checks against
# gdp-fast, with no measurable change in total output.
DEFAULT_PROFILE = 'gdp-fast-packed'
MAX_PARALLEL = 16
# 16 slots: no measurable change at 1-4 clients and +59% total output at 16 clients on GB10.
DEFAULT_PARALLEL = 16
# PARALLEL 1..4 serves the 4-slot core; higher values export a core with that many request slots.
MIN_EXPORT_SLOTS = 4
DEFAULT_IMAGE_CONCURRENCY = 2
DEFAULT_PREFIX_WORK_PERCENT = 25
# Host spillover keeps conversation checkpoints that cold traffic evicts from GPU continuation slots.
DEFAULT_PREFIX_CACHE_GIB = 8

# Helios scores prefix survival as p**alpha. Keep the ordinary forecast for batches 1 and 2.
BATCH_ALPHA = '2:1,4:0.75'
AWARE_ANCHOR = '    config["scheduler_policy"] = args.server.scheduler_policy.into();'
AWARE_PATCH = f'{AWARE_ANCHOR}\n    config["mtp_adaptive_verification_alpha"] = "{BATCH_ALPHA}".into();'


def configure():
    path = stack.ROOT / '.env'
    if not path.exists():
        return
    keys = {'STATE_DIR', 'CUDA_HOME', 'FLARE_PROFILE', 'PREPARE', 'HF_HUB_OFFLINE',
            'PORT', 'PARALLEL', 'CONTEXT', 'PREFIX_CACHE_GIB', 'PREFIX_WORK_PERCENT',
            'SCHEDULER_POLICY', 'SCHEDULER_COST_CACHE', 'THINKING_BUDGET', 'IMAGE_CONCURRENCY',
            'AUTOTUNE_EFFORT', 'STEERING_SIDECAR', 'MTP_OVERLAY', 'MTP_LOCAL_WINDOW'}
    for n, line in enumerate(path.read_text().splitlines(), 1):
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        key, sep, value = line.partition('=')
        if not sep or key not in keys or not value:
            raise ValueError(f'{path}:{n}: expected a supported KEY=value (see .env.example)')
        os.environ.setdefault(key, value)


def number(key, default, low, high):
    raw = os.getenv(key, str(default))
    if not raw.isascii() or not raw.isdecimal() or not low <= int(raw) <= high:
        raise ValueError(f'{key} must be an integer in {low}..{high}')
    return int(raw)


def write_atomic(path, text):
    with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, delete=False) as tmp:
        tmp.write(text)
    os.replace(tmp.name, path)


def core_path(state, entry):
    path = Path(entry)
    if not path.is_absolute():
        raise ValueError('Expected an absolute Ignition cache entry')
    core = (path / 'model.safetensors').resolve(strict=True)
    if not core.is_relative_to(state / 'cores') or not core.is_file() or not core.stat().st_size:
        raise ValueError(f'Invalid exported core: {core}')
    return core


def scheduler_policy():
    policy = os.getenv('SCHEDULER_POLICY', 'balanced')
    if policy not in ('balanced', 'interactive', 'throughput'):
        raise ValueError('SCHEDULER_POLICY must be balanced, interactive or throughput')
    return policy


def resolve_thinking_budget(cli_value=None):
    if cli_value is not None:
        if not 0 <= cli_value <= 32768:
            raise ValueError('--thinking-budget must be an integer in 0..32768')
        return cli_value
    return number('THINKING_BUDGET', 0, 0, 32768)


def resolve_parallel():
    return number('PARALLEL', DEFAULT_PARALLEL, 1, MAX_PARALLEL)


def resolve_image_concurrency(cli_value=None):
    if cli_value is not None:
        if not 1 <= cli_value <= 4:
            raise ValueError('--image-concurrency must be an integer in 1..4')
        return cli_value
    return number('IMAGE_CONCURRENCY', DEFAULT_IMAGE_CONCURRENCY, 1, 4)


def resolve_autotune_effort(cli_value=None):
    effort = cli_value if cli_value is not None else os.getenv('AUTOTUNE_EFFORT', 'default')
    if effort not in AUTOTUNE_EFFORTS:
        raise ValueError(f'AUTOTUNE_EFFORT must be one of {", ".join(AUTOTUNE_EFFORTS)}')
    return effort


def resolve_mtp_local_window(cli_value=None):
    window = cli_value if cli_value is not None else number('MTP_LOCAL_WINDOW', 0, 0, 65536)
    if window and not 16 <= window <= 65536:
        raise ValueError('--mtp-local-window must be 0 or an integer in 16..65536')
    return window


def resolve_user_path(raw, label):
    if not raw.strip():
        raise ValueError(f'{label} must not be empty')
    expanded = Path(raw).expanduser()
    if not expanded.is_absolute():
        base = Path(os.environ.get('FLARE_CALLER_CWD') or os.getcwd())
        expanded = base / expanded
    return expanded.resolve()


def configuration(state, *, thinking_budget=None):
    paths = {'hub_cache': state / 'hf/hub', 'kernel_cache': state / 'kernels' / stack.BUILD_ID,
             'core_cache': state / 'cores'}
    settings = ''.join(f'{name} = {json.dumps(str(path), ensure_ascii=False)}\n' for name, path in paths.items())
    fraction = number('PREFIX_WORK_PERCENT', DEFAULT_PREFIX_WORK_PERCENT, 0, 100) / 100
    thinking = resolve_thinking_budget(thinking_budget)
    budget = f'thinking_token_budget = {thinking}\n' if thinking else ''
    return (f'[server]\nscheduler_checkpoint_extra_work_fraction = {fraction}\n{budget}'
            f'[memory]\nreserve = "8G"\n[paths]\n{settings}')


@contextmanager
def recipe_root(build, *, greedy, gb10, slim=False):
    if not greedy and not gb10 and not slim:
        yield build
        return
    with tempfile.TemporaryDirectory(dir=build) as temp:
        root = Path(temp)
        package = Path('recipes/hyperflare_recipes')
        shutil.copytree(build / package, root / package, ignore=shutil.ignore_patterns('__pycache__'))
        apply_patches(root / package, greedy=greedy, gb10=gb10, slim=slim)
        yield root


@contextmanager
def ignition_root(build):
    with tempfile.TemporaryDirectory(dir=build) as temp:
        root = Path(temp)
        shutil.copytree(build / 'engine/ignition', root / 'ignition', ignore=shutil.ignore_patterns('__pycache__'))
        subprocess.run(['patch', '-p1', '--forward', '--batch', '--fuzz=0', '--no-backup-if-mismatch',
                        '--quiet', '-d', str(root), '-i', str(CODEC_PATCH)], check=True, stdin=subprocess.DEVNULL)
        yield root


def prepare(state, build, marker, flags, plan, lock, *, greedy, gb10, slim=False):
    python = stack.install(state, build, plan, lock)
    env = stack.environment(state)
    env['PATH'] = f"{python.parent}:{env['PATH']}"
    mode = 'plan' if plan else 'prepare'
    cmd = [python, '-Bs', stack.ROOT / 'tools/export.py', mode, *flags]
    entries = []
    with recipe_root(build, greedy=greedy, gb10=gb10, slim=slim) as root, ignition_root(build) as ignition:
        env['PYTHONPATH'] = os.pathsep.join((str(root / 'recipes'), str(ignition), str(build / 'engine')))
        with subprocess.Popen(cmd, cwd=root, env=env, text=True, stdout=subprocess.PIPE,
                              pass_fds=(lock,)) as proc:
            for line in proc.stdout:
                print(line, end='', flush=True)
                if line.startswith('Exported cache entry: '):
                    entries.append(line.removeprefix('Exported cache entry: ').rstrip('\n'))
            if proc.wait():
                raise RuntimeError(f'Ignition {mode} failed (exit {proc.returncode})')
    if not plan:
        if len(entries) != 1:
            raise RuntimeError('Expected one Ignition cache entry; no core record changed')
        core = core_path(state, entries[0])
        write_atomic(marker, str(core.parent) + '\n')
        print(f'Prepared {core}', flush=True)


def runtime(build, profile):
    if PROFILES[profile].verification != 'aware':
        return build / 'flare'
    key = json.dumps([AWARE_ANCHOR, AWARE_PATCH]).encode()
    return build / ('flare-aware-' + hashlib.sha256(key).hexdigest()[:12])


def prepare_aware(state, build, binary, lock):
    # The pinned CLI retired the alpha flag, and flare-cli/Cargo.toml resolves ../flare and ../helios.
    engine = build / 'engine'
    with tempfile.TemporaryDirectory(dir=engine) as temp:
        crate = Path(temp)
        shutil.copytree(engine / 'flare-cli', crate, dirs_exist_ok=True, ignore=shutil.ignore_patterns('target'))
        main = crate / 'src/main.rs'
        source = main.read_text()
        if source.count(AWARE_ANCHOR) != 1:
            raise ValueError('Unexpected Flare scheduler configuration; refusing aware build')
        main.write_text(source.replace(AWARE_ANCHOR, AWARE_PATCH))
        print(f'Building experimental Flare with batch:alpha {BATCH_ALPHA}...', flush=True)
        subprocess.run(['cargo', 'build', '--release', '--frozen'], cwd=crate, env=stack.environment(state),
                       stdin=subprocess.DEVNULL, check=True, pass_fds=(lock,))
        (crate / 'target/release/flare').replace(binary)


def serve_command(state, build, core, profile, port):
    selected = PROFILES[profile]
    cache = number('PREFIX_CACHE_GIB', DEFAULT_PREFIX_CACHE_GIB, 0, 8)
    return [str(runtime(build, profile)), 'run', str(core), '--config', str(state / 'config.toml'),
            '--publisher-keys', str(state / 'development-publisher.json'),
            '--trust-store', str(state / 'trust.toml'), '--verify-weights', '--offline',
            '--gpus', '0', '--host', '127.0.0.1', '--no-advertise', '--port', str(port),
            '--served-model-name', stack.NAME, '--scheduler-policy', scheduler_policy(),
            '--max-concurrency', str(resolve_parallel()), '--memory-limit', '100G',
            '--kv-cache-limit', str(number('CONTEXT', 1048576, 4096, 4194304)), '--kv-cache-extend', 'off',
            '--prefix-cache-memory', f'{cache}G' if cache else '0',
            '--mtp-draft-tokens', str(selected.drafts),
            *(['--no-mtp-adaptive-verification'] if selected.verification == 'fixed' else []),
            *([] if number('SCHEDULER_COST_CACHE', 1, 0, 1) else ['--no-scheduler-cost-cache'])]


def stop(state):
    record = state / 'running.json'
    if not record.exists():
        print('No managed Flare server.')
        return
    identity = json.loads(record.read_text())
    pid = identity['pid']
    try:
        fd = os.pidfd_open(pid)
    except ProcessLookupError:
        print('Managed Flare has already exited.')
        return
    try:
        proc = Path('/proc') / str(pid)
        if ((proc / 'exe').readlink() != Path(identity['binary'])
                or not (proc / 'fd' / str(identity['lock'])).samefile(state / 'server.lock')):
            raise RuntimeError('Cannot verify Flare process ownership; refusing to signal it')
        signal.pidfd_send_signal(fd, signal.SIGTERM)
        if not select.select([fd], [], [], 30)[0]:
            raise RuntimeError('Flare has not exited after 30 seconds')
        print('Flare stopped.')
    finally:
        os.close(fd)


def main():
    os.umask(0o077)
    configure()
    parser = argparse.ArgumentParser(
        description='Prepare or serve NemoChonk Nano Heretic on one DGX Spark (GPU 0).',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='''First run: scripts/prepare.sh --plan checks the GB10 and checkpoint metadata.
For export, use an idle Spark with CUDA 13.x including CUPTI, Rust 1.88+,
Git, CMake, Ninja, pkg-config, protoc, build-essential, Python 3.12 headers,
libssl-dev and liburing-dev. Allow space for 63 GB of weights plus the
compiled core, build dependencies, staging and caches.

./start.sh builds the exporter and Flare, signs a local core and runs Flare
on 127.0.0.1:8888. Review the publisher and model license in your terminal.
Run ./stop.sh from a second shell to stop the server. Keep the state directory
private: it contains your development signing key.

Profiles sharing one core (numbers are maximum MTP draft tokens):
  gdp-fast-packed 3 (default)     recommended GB10 speed profile: gdp-fast + several short
                                  text prompts in one prefill pass (--packed-prefill);
                                  does not take --mtp-local-window
  gdp-fast 3                      gdp-fast-packed without --packed-prefill: SM121 full MoE
                                  + MXFP8 target GDP & LM head + 65,536-token NVFP4
                                  draft shortlist (lossy GDP & LM head)
  draft-slim-head 3               recommended lossless-target profile: draft-fast +
                                  bit-exact 12-bit LM head for decode graphs <= 16 rows
  draft-fast 3                    lossless-target profile without slim layouts: original
                                  target weights + SM121 full MoE + 65,536-token NVFP4 draft
  draft 3, deep 7                 original target weights with NVFP4 draft head
  draft-slim 3                    experimental: draft-fast + lossless 12-bit GDP
                                  wqkv_gate for decode graphs of up to 16 rows
  draft-slim-all 3                experimental: both lossless 12-bit layouts
  native 0, short 1, control 3    reference baseline: original target and draft head
  gdp 3, gdp-deep 7               NVFP4 draft head + MXFP8 target GDP (lossy)
  draft-fixed 3, gdp-fixed 3      experimental: disable adaptive verification
  gdp-aware 3                     experimental: favor wider verification at batch four
                                  with a separate release binary and the same GDP core
  gdp-sm121 3                     experimental: give routed MoE all 48 SMs on GB10 TP=1

Use .env.example for overrides. Set PREPARE=0 to require an existing core.
Compare: python3.12 tools/bench.py --case retrieval --label gdp-fast-packed''')
    parser.add_argument('action', choices=('start', 'stop', 'prepare'))
    parser.add_argument('--profile', default=os.getenv('FLARE_PROFILE', DEFAULT_PROFILE), choices=PROFILES)
    parser.add_argument('--greedy', action='store_true', help='use a separate top-k 1 export for diagnostics; '
                        'fresh runs can still produce different token sequences')
    parser.add_argument('--dry-run', action='store_true', help='preview only, no writes or downloads')
    parser.add_argument('--plan', action='store_true', help='run Ignition planning and metadata checks without weights')
    parser.add_argument('--thinking-budget', type=int, default=None,
                        help='server-wide thinking_token_budget in 0..32768 (0 disables; overrides THINKING_BUDGET)')
    parser.add_argument('--image-concurrency', type=int, default=None,
                        help='exported active image request slots in 1..4 (overrides IMAGE_CONCURRENCY)')
    parser.add_argument('--autotune-effort', choices=AUTOTUNE_EFFORTS, default=None,
                        help='Ignition kernel search effort: off, default, or audit (overrides AUTOTUNE_EFFORT)')
    parser.add_argument('--steering-sidecar', default=None,
                        help='path to a Flare Schema-v2 steering sidecar safetensors (overrides STEERING_SIDECAR)')
    parser.add_argument('--mtp-overlay', default=None,
                        help='path to a Mistral 5 LocalSpark MTP overlay safetensors (overrides MTP_OVERLAY)')
    parser.add_argument('--mtp-local-window', type=int, default=None,
                        help='LocalSpark sliding BF16 MTP window in 16..65536, 0 disables (overrides MTP_LOCAL_WINDOW)')
    args = parser.parse_args()
    home = Path(os.getenv('XDG_STATE_HOME') or Path.home() / '.local/state')
    state = Path(os.getenv('STATE_DIR', home / 'nemochonk-nano-hyperflare'))
    if not state.is_absolute() or state.is_symlink() or '\n' in str(state) or ':' in str(state):
        raise ValueError('STATE_DIR must be an absolute non-symlink path without newlines or colons')
    state = state.resolve()
    if state.exists():
        info = state.stat()
        if info.st_uid != os.getuid() or stat.S_IMODE(info.st_mode) != 0o700 or not state.is_dir():
            raise ValueError('STATE_DIR must be a private directory you own (chmod 700)')
    if args.action == 'stop':
        if (args.plan or args.dry_run or args.greedy or args.thinking_budget is not None
                or args.image_concurrency is not None or args.autotune_effort is not None
                or args.steering_sidecar is not None or args.mtp_overlay is not None
                or args.mtp_local_window is not None):
            parser.error('stop takes no planning options')
        return stop(state)
    if args.profile not in PROFILES:
        parser.error('unknown FLARE_PROFILE')
    if os.getenv('HF_HUB_OFFLINE', '0') not in ('0', '1'):
        raise ValueError('HF_HUB_OFFLINE must be 0 or 1')
    auto = number('PREPARE', 1, 0, 1)
    build = state / 'build' / stack.BUILD_ID
    export = PROFILES[args.profile].core
    binary = runtime(build, args.profile)
    aware = PROFILES[args.profile].verification == 'aware'
    if aware:
        print(f'Adaptive prefix survival, max batch:alpha = {BATCH_ALPHA}. Runtime: {binary}', flush=True)
    thinking = resolve_thinking_budget(args.thinking_budget)
    if thinking:
        print(f'Server thinking_token_budget = {thinking} tokens.', flush=True)
    slots = max(MIN_EXPORT_SLOTS, resolve_parallel())
    image_conc = resolve_image_concurrency(args.image_concurrency)
    autotune = resolve_autotune_effort(args.autotune_effort)
    local_window = resolve_mtp_local_window(args.mtp_local_window)
    sidecar_raw = args.steering_sidecar if args.steering_sidecar is not None else os.getenv('STEERING_SIDECAR')
    overlay_raw = args.mtp_overlay if args.mtp_overlay is not None else os.getenv('MTP_OVERLAY')
    selected = PROFILES[args.profile]
    if (overlay_raw or local_window) and selected.drafts < 1:
        raise ValueError('--mtp-overlay and --mtp-local-window require a speculative profile (drafts >= 1)')
    if local_window and '--packed-prefill' in export.extra:
        raise ValueError('--mtp-local-window needs a profile without packed prefill, such as gdp-fast')

    extra_flags = []
    content_digests = []
    verified_inputs = []
    if sidecar_raw is not None:
        sidecar_path = resolve_user_path(sidecar_raw, '--steering-sidecar / STEERING_SIDECAR')
        sidecar_info = validate_sidecar(sidecar_path)
        extra_flags.extend(['--steering-sidecar', str(sidecar_path)])
        content_digests.append(f"steering:{sidecar_info['sha256']}".encode())
        verified_inputs.append((validate_sidecar, sidecar_path, sidecar_info['sha256']))
    if overlay_raw is not None:
        overlay_path = resolve_user_path(overlay_raw, '--mtp-overlay / MTP_OVERLAY')
        overlay_info = validate_overlay(overlay_path)
        extra_flags.extend(['--mtp-overlay', str(overlay_path)])
        content_digests.append(f"mtp_overlay:{overlay_info['sha256']}".encode())
        verified_inputs.append((validate_overlay, overlay_path, overlay_info['sha256']))
    if local_window:
        extra_flags.extend(['--mtp-local-window', str(local_window)])

    config = configuration(state, thinking_budget=args.thinking_budget)
    flags = ['export', 'nemochonk-heretic', '--config', str(state / 'config.toml'),
             *export.flags(slots=slots, image_concurrency=image_conc, autotune_effort=autotune), *extra_flags]
    digest = hashlib.sha256(json.dumps([stack.BUILD_ID, stack.MODEL, flags], sort_keys=True).encode())
    digest.update((stack.ROOT / 'tools/export.py').read_bytes())
    digest.update(patch_digest(greedy=args.greedy, gb10=export.gb10, slim=export.slim))
    digest.update(CODEC_PATCH.read_bytes())
    for blob in content_digests:
        digest.update(blob)
    if args.greedy:
        print('Greedy sampling: separate top-k 1 core. The normal sampled core is unchanged.', flush=True)
    marker = state / f'core-{digest.hexdigest()[:24]}'
    port = number('PORT', 8888, 1, 65535)
    start = args.action == 'start' and not args.plan
    if args.dry_run:
        print(f"{stack.MODEL['repository']}@{stack.MODEL['revision']} | {args.profile} | {marker}")
        print(shlex.join(['ignition', *flags]))
        if start:
            print(shlex.join(serve_command(state, build, '<signed core>', args.profile, port)))
        return
    if start and not auto and not marker.is_file():
        raise RuntimeError('No matching prepared core. Run scripts/prepare.sh for this profile first.')
    if start and not auto and aware and not binary.is_file():
        raise RuntimeError('Missing aware runtime. Run scripts/prepare.sh --profile gdp-aware first.')
    state.mkdir(mode=0o700, exist_ok=True, parents=True)
    lockfile = state / 'server.lock'
    if not lockfile.exists() and any(state.iterdir()):
        raise ValueError('Use a dedicated empty STATE_DIR for the first run')
    with lockfile.open('a') as handle:
        lock = handle.fileno()
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError('This state directory is already preparing or serving a core') from exc
        (state / 'running.json').unlink(missing_ok=True)
        if start:
            serve_command(state, build, '', args.profile, port)
            with socket.socket() as probe:
                probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                probe.bind(('127.0.0.1', port))
        write_atomic(state / 'config.toml', config)
        if args.plan or not marker.is_file():
            for validator, ext_path, exp_sha in verified_inputs:
                if validator(ext_path)['sha256'] != exp_sha:
                    raise ValueError(f'Input artifact changed concurrently before export: {ext_path}')
            prepare(state, build, marker, flags, args.plan, lock, greedy=args.greedy, gb10=export.gb10,
                    slim=export.slim)
        if args.plan:
            return
        core = core_path(state, marker.read_text().rstrip('\n'))
        if aware and not binary.is_file():
            prepare_aware(state, build, binary, lock)
        if not start:
            print(f'Core ready: {core}')
            return
        command = serve_command(state, build, core, args.profile, port)
        print(f'Launching {args.profile} on http://127.0.0.1:{port}/v1. Review any trust prompt in Flare.', flush=True)
        os.set_inheritable(lock, True)
        write_atomic(state / 'running.json', json.dumps({'pid': os.getpid(), 'binary': command[0], 'lock': lock}))
        os.execve(command[0], command, stack.environment(state))


if __name__ == '__main__':
    try:
        main()
    except (ValueError, OSError, RuntimeError, subprocess.CalledProcessError) as exc:
        sys.exit(f'Error: {exc}')
