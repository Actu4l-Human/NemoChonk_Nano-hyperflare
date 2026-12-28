"""NemoChonk Nano Heretic: export profiles, the export plan, and the tools/service.py hooks.

model/config.sh runs `launch.py shell`, which reads the launch settings from the environment
and prints shell assignments: the exporter variant, the Ignition export arguments and the core
record path. A rejected setting is printed as plan_error.
"""
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import shlex
import sys
from typing import Literal

ROOT = Path(__file__).resolve().parents[1]
if __name__ == '__main__':
    # An isolated interpreter does not put the core tools on the path.
    sys.path.append(str(ROOT / 'tools'))
import stack  # noqa: E402
from stack import LaunchError  # noqa: E402

DESCRIPTION = ('Manage native NemoChonk Nano Heretic Hyperflare serving on one DGX Spark (GPU 0). '
               'FLARE_PROFILE selects the profile (default gdp-fast-packed); see .env.example and README.md.')
AUTOTUNE_EFFORTS = ('off', 'default', 'audit')
# The recipe alias that model/patches/nemochonk-recipes-heretic.patch adds for the pinned Heretic snapshot.
RECIPE_ALIAS = 'nemochonk-heretic'


@dataclass(frozen=True)
class Export:
    drafts: int
    extra: tuple[str, ...] = ()
    gb10: bool = False
    slim: bool = False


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
# 16 slots: no measurable change at 1-4 clients and +59% total output at 16 clients on GB10.
DEFAULT_PARALLEL = 16
# PARALLEL 1..4 serves the 4-slot core; higher values export a core with that many request slots.
MIN_EXPORT_SLOTS = 4
DEFAULT_IMAGE_CONCURRENCY = 2
# Host spillover keeps conversation checkpoints that cold traffic evicts from GPU continuation slots.
DEFAULT_PREFIX_CACHE_GIB = 8
MIN_CONTEXT = 4096
DEFAULT_PREFIX_WORK_PERCENT = 25
# Helios scores prefix survival as p**alpha. gdp-aware keeps the ordinary forecast for batches 1 and 2;
# model/patches/nemochonk-flare-aware.patch fixes this value in its lab Flare build.
BATCH_ALPHA = '2:1,4:0.75'
# Export-defining flags: a core whose preparation lists a different value belongs to another profile.
_CORE_FLAGS = ('--draft-head-quantization', '--gdp-quantization', '--lm-head-quantization', '--draft-vocab-size',
               '--sm121-full-moe', '--packed-prefill', '--mtp-local-window', '--steering-sidecar', '--mtp-overlay')
# Ignition may record these files under another path; the core record already keys their contents.
_PRESENCE_FLAGS = ('--steering-sidecar', '--mtp-overlay')


def number(env, key, default, low, high):
    raw = env.get(key, str(default))
    if not raw.isascii() or not raw.isdecimal() or not low <= int(raw) <= high:
        raise ValueError(f'{key} must be an integer in {low}..{high}')
    return int(raw)


def variant(export, greedy):
    base = 'gb10-slim' if export.slim else 'gb10' if export.gb10 else 'base'
    if not greedy:
        return base
    return 'greedy' if base == 'base' else f'{base}-greedy'


def user_file(env, key):
    raw = env.get(key)
    if raw is None:
        return None
    if not raw.strip():
        raise ValueError(f'{key} must not be empty')
    path = Path(raw).expanduser()
    # The launcher runs from the checkout, not the caller's directory.
    if not path.is_absolute():
        raise ValueError(f'{key} must be an absolute path')
    return path.resolve()


def _validators():
    tools = str(ROOT / 'model/tools')
    if tools not in sys.path:
        sys.path.append(tools)
    from distill_mtp import validate_overlay
    from steering import validate_sidecar
    return validate_sidecar, validate_overlay


def plan(env):
    """The exporter variant, Ignition export arguments and core record for these settings."""
    name = env.get('FLARE_PROFILE', DEFAULT_PROFILE)
    if name not in PROFILES:
        raise ValueError(f'FLARE_PROFILE must be one of {", ".join(PROFILES)}')
    selected = PROFILES[name]
    export = selected.core
    greedy = env.get('GREEDY', '0')
    if greedy not in ('0', '1'):
        raise ValueError('GREEDY must be 0 or 1')
    slots = max(MIN_EXPORT_SLOTS, number(env, 'PARALLEL', DEFAULT_PARALLEL, 1, 16))
    images = number(env, 'IMAGE_CONCURRENCY', DEFAULT_IMAGE_CONCURRENCY, 1, 4)
    effort = env.get('AUTOTUNE_EFFORT', 'default')
    if effort not in AUTOTUNE_EFFORTS:
        raise ValueError(f'AUTOTUNE_EFFORT must be one of {", ".join(AUTOTUNE_EFFORTS)}')
    window = number(env, 'MTP_LOCAL_WINDOW', 0, 0, 65536)
    if window and window < 16:
        raise ValueError('MTP_LOCAL_WINDOW must be 0 or an integer in 16..65536')
    sidecar = user_file(env, 'STEERING_SIDECAR')
    overlay = user_file(env, 'MTP_OVERLAY')
    if (overlay or window) and selected.drafts < 1:
        raise ValueError('MTP_OVERLAY and MTP_LOCAL_WINDOW require a speculative profile (drafts >= 1)')
    if window and '--packed-prefill' in export.extra:
        raise ValueError('MTP_LOCAL_WINDOW needs a profile without packed prefill, such as gdp-fast')
    # scripts/prepare.sh passes --max-concurrency PARALLEL first; Ignition keeps the last value.
    args = ['--max-concurrency', str(slots), '--image-concurrency', str(images), '--prefill-chunk-size', '4096',
            '--autotune-effort', effort, '--mtp-draft-tokens', str(export.drafts),
            '--speculative-token-capacity', '32', '--include-no-mtp', *export.extra, '--no-gpu-kv-codec']
    contents = []
    if sidecar or overlay:
        validate_sidecar, validate_overlay = _validators()
        for key, path, flag, validate in (('STEERING_SIDECAR', sidecar, '--steering-sidecar', validate_sidecar),
                                          ('MTP_OVERLAY', overlay, '--mtp-overlay', validate_overlay)):
            if path is None:
                continue
            try:
                digest = validate(path)['sha256']
            except (OSError, ValueError) as error:
                raise ValueError(f'{key}: {error}') from None
            args.extend([flag, str(path)])
            contents.append([flag, digest])
    if window:
        args.extend(['--mtp-local-window', str(window)])
    selected_variant = variant(export, greedy == '1')
    manifest = stack.get()
    exporter = manifest['exporter']
    # Every input that shapes the export, by content: a changed patch or file selects a new core.
    digests = [[path, manifest['inputs'][path]]
               for path in (*exporter['engine_patches'], exporter['lock'], *exporter['variants'][selected_variant])]
    release = env['STACK_RELEASE']
    pins = manifest['releases'][release]
    key = json.dumps([release, pins, env['PINNED_MODEL'], env['PINNED_REVISION'], RECIPE_ALIAS, selected_variant,
                      args, digests, contents])
    record = hashlib.sha256(key.encode()).hexdigest()[:24]
    return {'variant': selected_variant, 'args': args, 'marker': f"{env['STATE_DIR']}/core-{release}-{record}.path"}


def _number(env, key, default, low, high):
    try:
        return number(env, key, default, low, high)
    except ValueError as error:
        raise LaunchError(str(error)) from None


def configure(args, env):
    # model/config.sh validated FLARE_PROFILE and the export settings.
    args.profile = env['FLARE_PROFILE']
    selected = PROFILES[args.profile]
    args.drafts, args.verification = selected.drafts, selected.verification
    if args.verification == 'aware' and args.managed:
        raise LaunchError('FLARE_PROFILE=gdp-aware needs FLARE_BIN: a Flare build of this release with '
                          'model/patches/nemochonk-flare-aware.patch (see README.md); the launcher does not build it')
    # The core caps CONTEXT at 1,048,576 tokens; keep the earlier launcher's 4,096-token floor.
    context = str(args.context)
    if context.isascii() and context.isdecimal() and int(context) < MIN_CONTEXT:
        raise LaunchError(f'CONTEXT must be at least {MIN_CONTEXT:,} tokens')
    # NemoChonk keeps Flare's saved graph timings unless a benchmark sets SCHEDULER_COST_CACHE=0.
    env.setdefault('SCHEDULER_COST_CACHE', '1')
    if str(args.parallel) != env['PARALLEL']:
        # --parallel overrides PARALLEL, and the export slots and core record follow it.
        env['PARALLEL'] = str(args.parallel)
        env['CORE_MARKER'] = plan(env)['marker']
    args.prefix_gib = _number(env, 'PREFIX_CACHE_GIB', DEFAULT_PREFIX_CACHE_GIB, 0, 8)
    if args.prefix_gib and env.get('PREFIX_CACHE_GIB') and env.get('PREFIX_CACHE_DISK_GIB', '0') != '0':
        raise LaunchError('PREFIX_CACHE_DISK_GIB replaces the host prefix cache; set PREFIX_CACHE_GIB=0 with it')


def required_flags(args, env) -> dict[str, str]:
    flags = {'--kv-cache-extend': 'NemoChonk serving', '--memory-limit': 'NemoChonk serving'}
    if args.verification == 'fixed':
        flags['--no-mtp-adaptive-verification'] = f'FLARE_PROFILE={args.profile}'
    return flags


def run_command(args, env, run: list[str]) -> list[str]:
    after_limit = run.index('--kv-cache-limit', 2) + 2
    options = ['--memory-limit', '100G', '--kv-cache-extend', 'off']
    if not args.disk_gib:
        options.extend(['--prefix-cache-memory', f'{args.prefix_gib}G' if args.prefix_gib else '0'])
    options.extend(['--mtp-draft-tokens', str(args.drafts)])
    if args.verification == 'fixed':
        options.append('--no-mtp-adaptive-verification')
    run[after_limit:after_limit] = options
    # The signed core is local: serving never contacts the Hub, whatever HF_HUB_OFFLINE says for setup.
    if '--offline' not in run[2:]:
        key = next((i for i, arg in enumerate(run) if i > 1 and arg == '--api-key-file'), len(run))
        run.insert(key, '--offline')
    return run


def server_config(args, env) -> str:
    fraction = _number(env, 'PREFIX_WORK_PERCENT', DEFAULT_PREFIX_WORK_PERCENT, 0, 100) / 100
    budget = _number(env, 'THINKING_BUDGET', 0, 0, 32768)
    text = f'[server]\nscheduler_checkpoint_extra_work_fraction = {fraction}\n'
    if budget:
        text += f'thinking_token_budget = {budget}\n'
    return text


def _flag_values(flags):
    values = {}
    for i, flag in enumerate(flags):
        if flag in _CORE_FLAGS:
            following = flags[i + 1] if i + 1 < len(flags) else None
            present = flag in _PRESENCE_FLAGS or following is None or following.startswith('--')
            values[flag] = True if present else following
    return values


def check_core(args, env, report: dict):
    preparation = report.get('preparation')
    flags = preparation.get('reproduction_args') if isinstance(preparation, dict) else None
    if not isinstance(flags, list) or not all(isinstance(flag, str) for flag in flags):
        return
    # Ignition records non-default values only, so an absent flag means the recipe default.
    expected = _flag_values(plan(env)['args'])
    actual = _flag_values(flags)
    for flag in _CORE_FLAGS:
        if expected.get(flag) != actual.get(flag):
            raise LaunchError(f'core does not match FLARE_PROFILE={args.profile} ({flag}); '
                              'unset FLARE_CORE or prepare this profile with scripts/prepare.sh')
    if '--mtp-draft-tokens' in flags:
        exported = flags[flags.index('--mtp-draft-tokens') + 1:][:1]
        if not exported or not exported[0].isdecimal() or int(exported[0]) < args.drafts:
            raise LaunchError(f'core has fewer MTP draft tokens than FLARE_PROFILE={args.profile} uses')


def dry_run_lines(args, env) -> list[str]:
    greedy = env.get('GREEDY') == '1'
    lines = [f'Profile {args.profile}: {args.drafts} MTP draft tokens, {args.verification} verification; '
             f'exporter-{args.version}-{variant(PROFILES[args.profile].core, greedy)}']
    if greedy:
        lines.append('Greedy sampling: separate top-k 1 core. The normal sampled core is unchanged.')
    if args.verification == 'aware':
        lines.append(f'Adaptive prefix survival, max batch:alpha = {BATCH_ALPHA}. Runtime: {args.binary}')
    return lines


def main(argv):
    if argv != ['shell']:
        print('usage: launch.py shell', file=sys.stderr)
        return 2
    try:
        result = plan(os.environ)
    except ValueError as error:
        print(f'plan_error={shlex.quote(str(error))}')
        return 0
    print('plan_error=')
    print(f"plan_variant={shlex.quote(result['variant'])}")
    print(f"plan_marker={shlex.quote(result['marker'])}")
    print(f"nemochonk_export_args=({' '.join(map(shlex.quote, result['args']))})")
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
