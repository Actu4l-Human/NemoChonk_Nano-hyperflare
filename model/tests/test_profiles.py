"""NemoChonk profiles, export plans, core records and serving flags through ./start.sh and scripts/prepare.sh."""
import importlib.util
import json
from pathlib import Path
import shlex
import shutil
import socket
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'model/tools'), str(ROOT / 'model/tests')]
import distill_mtp  # noqa: E402
import reasoning_policy  # noqa: E402
import steering  # noqa: E402
from test_distill_mtp import _make_safetensors  # noqa: E402

sys.path.append(str(ROOT / 'tools'))
spec = importlib.util.spec_from_file_location('nemochonk_launch', ROOT / 'model/launch.py')
launch = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = launch
spec.loader.exec_module(launch)

RECORD = '[prepare.sh] Would record the exported model.safetensors path in '
GDP_FAST_ARGS = ['--draft-head-quantization', 'nvfp4', '--gdp-quantization', 'mxfp8', '--sm121-full-moe',
                 '--lm-head-quantization', 'mxfp8', '--draft-vocab-size', '65536']

# Answers the launcher's runtime probes, inspect (from report.json) and readiness checks, and logs each call.
FAKE_FLARE = r'''#!/usr/bin/python3
import json, sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
argv = sys.argv[1:]
here = Path(__file__).parent
with (here / 'calls.jsonl').open('a') as log:
    log.write(json.dumps(argv) + '\n')
if argv == ['--version']:
    print('flare 0.7.11')
elif argv[:2] == ['run', '--help']:
    print('  --scheduler-policy <POLICY>\n  --no-scheduler-cost-cache\n  --kv-cache-extend <MODE>\n'
          '  --memory-limit <LIMIT>\n  --no-mtp-adaptive-verification')
elif argv[0] == 'inspect':
    print((here / 'report.json').read_text())
else:
    model = argv[argv.index('--served-model-name') + 1]
    replies = {
        '/health': {'status': 'ok'},
        '/v1/models': {'object': 'list', 'data': [{'id': model, 'object': 'model'}]},
        '/v1/chat/completions': {
            'id': 'chat', 'object': 'chat.completion', 'model': model,
            'choices': [{'index': 0, 'message': {'role': 'assistant', 'content': 'OK'}, 'finish_reason': 'stop'}],
            'usage': {'prompt_tokens': 5, 'completion_tokens': 1, 'total_tokens': 6}},
    }

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.rfile.read(int(self.headers.get('Content-Length') or 0))
            body = json.dumps(replies[self.path.split('?')[0]]).encode()
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        do_POST = do_GET

        def log_message(self, *args):
            pass

    host, port = argv[argv.index('--host') + 1], int(argv[argv.index('--port') + 1])
    ThreadingHTTPServer((host, port), Handler).serve_forever()
'''


def value(tokens, flag):
    """The last value given for a flag, as the exporter and Flare read it."""
    index = len(tokens) - 1 - tokens[::-1].index(flag)
    return tokens[index + 1]


class Preview:
    def __init__(self, stdout):
        self.stdout = stdout
        lines = stdout.splitlines()
        export = shlex.split(next(line for line in lines if line.startswith('Would run: ')).removeprefix('Would run: '))
        self.export = export[export.index('nemochonk-heretic') + 1:]
        self.marker = next(line.removeprefix(RECORD) for line in lines if line.startswith(RECORD))
        self.inspect, self.serve = (shlex.split(line) for line in lines[-2:])
        # Serving options after `<flare> run <core>`; the core path follows the core record.
        self.run_args = self.serve[3:]


class ProfileTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name) / 'checkout'
        shutil.copytree(ROOT, cls.root, symlinks=True,
                        ignore=shutil.ignore_patterns('.git', 'work', '.env', '__pycache__', '.audit'))

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.state = self.tmp / 'state'

    def run_script(self, *command, **settings):
        env = {'HOME': str(self.tmp / 'home'), 'PATH': '/usr/bin:/bin', 'STATE_DIR': str(self.state),
               'HF_CACHE': str(self.tmp / 'hf')} | settings
        return subprocess.run(command, cwd=self.root, env=env, capture_output=True, text=True, timeout=60)

    def preview(self, *args, **settings):
        result = self.run_script('./start.sh', '--dry-run', *args, **settings)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse(self.state.exists(), 'a dry run must not write')
        return Preview(result.stdout)

    def refused(self, message, *args, **settings):
        result = self.run_script('./start.sh', '--dry-run', *args, **settings)
        self.assertEqual(result.returncode, 1, result.stdout)
        self.assertIn(message, result.stderr)
        self.assertFalse(self.state.exists())

    def test_default_is_gdp_fast_packed_with_16_slots_on_loopback(self):
        default = self.preview()
        self.assertIn('Profile gdp-fast-packed: 3 MTP draft tokens, adaptive verification; exporter-0.7.11-gb10',
                      default.stdout)
        self.assertEqual(default.export, [
            '--gpus', '0', '--max-concurrency', '16', '--max-concurrency', '16', '--image-concurrency', '2',
            '--prefill-chunk-size', '4096', '--autotune-effort', 'default', '--mtp-draft-tokens', '7',
            '--speculative-token-capacity', '32', '--include-no-mtp', *GDP_FAST_ARGS, '--packed-prefill',
            '--no-gpu-kv-codec', '--config', f'{self.state}/<temporary-export-config>'])
        self.assertEqual(Path(default.marker).parent, self.state)
        self.assertRegex(Path(default.marker).name, r'^core-0\.7\.11-[0-9a-f]{24}\.path$')
        run = default.run_args
        for flag, expected in (('--host', '127.0.0.1'), ('--max-concurrency', '16'), ('--kv-cache-limit', '1048576'),
                               ('--memory-limit', '100G'), ('--kv-cache-extend', 'off'),
                               ('--prefix-cache-memory', '8G'), ('--mtp-draft-tokens', '3'),
                               ('--scheduler-policy', 'balanced'),
                               ('--served-model-name', 'NemoChonk-Nano-95B-A7B-Heretic')):
            self.assertEqual(value(run, flag), expected, flag)
        # The local core never needs the Hub; Flare keeps its saved graph timings by default.
        self.assertIn('--offline', run)
        self.assertIn('--verify-weights', run)
        self.assertNotIn('--no-scheduler-cost-cache', run)
        self.assertNotIn('--no-mtp-adaptive-verification', run)

    def test_every_profile_previews_with_and_without_greedy(self):
        for name in launch.PROFILES:
            for greedy in ('0', '1'):
                with self.subTest(profile=name, greedy=greedy):
                    settings = {'FLARE_BIN': '/usr/bin/true'} if name == 'gdp-aware' else {}
                    preview = self.preview(FLARE_PROFILE=name, GREEDY=greedy, **settings)
                    self.assertEqual(value(preview.run_args, '--mtp-draft-tokens'),
                                     str(launch.PROFILES[name].drafts))
                    self.assertIn('--offline', preview.run_args)

    def test_export_slots_follow_parallel_with_a_four_slot_floor(self):
        base, low, wide, default = (self.preview(PARALLEL=p) for p in ('4', '2', '8', '16'))
        self.assertEqual(low.marker, base.marker)
        self.assertEqual(value(low.export, '--max-concurrency'), '4')
        self.assertEqual(value(low.run_args, '--max-concurrency'), '2')
        self.assertNotEqual(wide.marker, base.marker)
        self.assertNotEqual(default.marker, wide.marker)
        self.assertEqual(value(wide.export, '--max-concurrency'), '8')
        self.assertEqual(value(wide.run_args, '--max-concurrency'), '8')
        self.assertEqual(value(default.export, '--max-concurrency'), '16')
        single = self.preview(PARALLEL='1')
        self.assertEqual(single.marker, base.marker)
        self.assertEqual(value(single.run_args, '--max-concurrency'), '1')
        # --parallel selects the same core record as PARALLEL, in the plan and the preparation.
        flag = self.preview('--parallel', '2')
        self.assertEqual(flag.marker, low.marker)
        self.assertIn(low.marker, flag.inspect[2])
        for parallel in ('0', '17', '1a', ''):
            with self.subTest(parallel=parallel):
                self.refused('PARALLEL must be 1–16', PARALLEL=parallel)
        self.refused('CONTEXT must be at least 4,096 tokens', CONTEXT='4095')

    def test_greedy_export_never_reuses_a_sampled_core(self):
        greedy = self.preview(FLARE_PROFILE='control', GREEDY='1')
        self.assertIn('Greedy sampling: separate top-k 1 core.', greedy.stdout)
        self.assertIn('exporter-0.7.11-greedy', greedy.stdout)
        self.assertEqual(greedy.marker, self.preview(FLARE_PROFILE='native', GREEDY='1').marker)
        self.assertNotEqual(greedy.marker, self.preview(FLARE_PROFILE='control').marker)
        self.assertNotEqual(greedy.marker, self.preview(FLARE_PROFILE='draft', GREEDY='1').marker)
        self.assertIn('exporter-0.7.11-gb10-slim-greedy', self.preview(FLARE_PROFILE='draft-slim', GREEDY='1').stdout)
        self.refused('GREEDY must be 0 or 1', GREEDY='yes')

    def test_profiles_select_their_recipe_patch_stack(self):
        for name, variant in (('control', 'base'), ('gdp-aware', 'base'), ('gdp-fast', 'gb10'),
                              ('draft-slim-head', 'gb10'), ('draft-slim', 'gb10-slim'),
                              ('draft-slim-all', 'gb10-slim')):
            with self.subTest(profile=name):
                result = self.run_script('scripts/prepare.sh', DRY_RUN='1', FLARE_PROFILE=name)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn(f'exporter-0.7.11-{variant}/venv/bin/ignition export nemochonk-heretic ', result.stdout)
                self.assertIn(f'with the {variant} recipe patches', result.stdout)
        self.assertFalse(self.state.exists())

    def test_prepare_dry_run_writes_the_memory_reserve_into_the_export_config(self):
        result = self.run_script('scripts/prepare.sh', DRY_RUN='1')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('[prepare.sh]   [memory]\n[prepare.sh]   reserve = "8G"\n', result.stdout)
        self.assertIn(f'kernel_cache = "{self.state}/kernels-0711"', result.stdout)
        self.assertIn('Would verify synthetic0x/NemoChonk-Nano-95B-A7B-Heretic@10de1c683c072e9aa50965cd629faad8e1e76a1c',
                      result.stdout)
        marker, = (line.removeprefix(RECORD) for line in result.stdout.splitlines() if line.startswith(RECORD))
        self.assertEqual(marker, self.preview().marker)
        self.assertFalse(self.state.exists())

    def test_packed_prefill_profile_exports_its_own_core_and_serves_like_gdp_fast(self):
        fast = self.preview(FLARE_PROFILE='gdp-fast')
        packed = self.preview(FLARE_PROFILE='gdp-fast-packed')
        self.assertNotEqual(packed.marker, fast.marker)
        self.assertEqual(set(packed.export) ^ set(fast.export), {'--packed-prefill'})
        self.assertEqual(packed.run_args, fast.run_args)
        self.refused('MTP_LOCAL_WINDOW needs a profile without packed prefill', MTP_LOCAL_WINDOW='2048')
        windowed = self.preview(FLARE_PROFILE='gdp-fast', MTP_LOCAL_WINDOW='2048')
        self.assertEqual(value(windowed.export, '--mtp-local-window'), '2048')
        self.assertNotEqual(windowed.marker, fast.marker)

    def test_export_knobs_overlays_and_sidecars_isolate_core_records(self):
        base = self.preview()
        self.assertEqual(value(base.export, '--image-concurrency'), '2')
        self.assertEqual(value(base.export, '--autotune-effort'), 'default')
        tuned = self.preview(IMAGE_CONCURRENCY='1', AUTOTUNE_EFFORT='audit')
        self.assertNotEqual(tuned.marker, base.marker)
        self.assertEqual(value(tuned.export, '--image-concurrency'), '1')
        self.assertEqual(value(tuned.export, '--autotune-effort'), 'audit')
        self.assertEqual(tuned.run_args, base.run_args)

        sidecar = self.tmp / 'steer.safetensors'
        steering.build_sidecar(sidecar, {20: ([[1.0] + [0.0] * 3071], [0.5])})
        first = self.preview(STEERING_SIDECAR=str(sidecar))
        self.assertEqual(value(first.export, '--steering-sidecar'), str(sidecar.resolve()))
        self.assertNotEqual(first.marker, base.marker)
        sidecar.unlink()
        steering.build_sidecar(sidecar, {20: ([[0.0, 1.0] + [0.0] * 3070], [0.5])})
        self.assertNotEqual(self.preview(STEERING_SIDECAR=str(sidecar)).marker, first.marker,
                            'a sidecar with new contents at the same path needs a new core')

        overlay = self.tmp / 'mtp.safetensors'
        specs = {'mtp_norm.weight': ('BF16', (3072,), 1.0)}
        for key, shape in distill_mtp.GLOBAL_KV_TAP_SHAPES.items():
            dtype = 'F32' if key.endswith(('in_norm.weight', 'q_norm.weight', 'attn_sink')) else 'BF16'
            specs[key] = (dtype, shape, 0.25)
        overlay.write_bytes(_make_safetensors(specs))
        windowed = {'FLARE_PROFILE': 'gdp-fast', 'MTP_OVERLAY': str(overlay), 'MTP_LOCAL_WINDOW': '2048'}
        first = self.preview(**windowed)
        self.assertIn('--mtp-overlay', first.export)
        self.assertEqual(value(first.export, '--mtp-local-window'), '2048')
        specs['mtp_norm.weight'] = ('BF16', (3072,), 1.5)
        overlay.write_bytes(_make_safetensors(specs))
        self.assertNotEqual(self.preview(**windowed).marker, first.marker)

        self.refused('require a speculative profile', FLARE_PROFILE='native', MTP_OVERLAY=str(overlay))
        self.refused('IMAGE_CONCURRENCY must be an integer in 1..4', IMAGE_CONCURRENCY='5')
        self.refused('AUTOTUNE_EFFORT must be one of off, default, audit', AUTOTUNE_EFFORT='max')
        self.refused('MTP_LOCAL_WINDOW must be 0 or an integer in 16..65536', FLARE_PROFILE='gdp-fast',
                     MTP_LOCAL_WINDOW='8')
        self.refused('STEERING_SIDECAR must not be empty', STEERING_SIDECAR='')
        self.refused('STEERING_SIDECAR must be an absolute path', STEERING_SIDECAR='steer.safetensors')
        self.refused('STEERING_SIDECAR: ', STEERING_SIDECAR=str(overlay))

    def test_unknown_profile_and_renamed_settings_fail_before_planning(self):
        self.refused('FLARE_PROFILE must be one of control, native,', FLARE_PROFILE='bogus')
        self.refused('SCHEDULER_POLICY was removed: it is now FLARE_SCHEDULER_POLICY', SCHEDULER_POLICY='balanced')

    def test_host_prefix_cache_defaults_to_8_gib_and_yields_to_the_disk_cache(self):
        self.assertEqual(value(self.preview().run_args, '--prefix-cache-memory'), '8G')
        self.assertEqual(value(self.preview(PREFIX_CACHE_GIB='0').run_args, '--prefix-cache-memory'), '0')
        self.refused('PREFIX_CACHE_GIB must be an integer in 0..8', PREFIX_CACHE_GIB='9')
        disk = self.preview(PREFIX_CACHE_DISK_GIB='4').run_args
        self.assertEqual(disk.count('--prefix-cache-memory'), 1)
        self.assertEqual(value(disk, '--prefix-cache-memory'), '0')
        self.assertEqual(value(disk, '--prefix-cache-disk-limit'), '4G')
        self.refused('set PREFIX_CACHE_GIB=0 with it', PREFIX_CACHE_DISK_GIB='4', PREFIX_CACHE_GIB='8')

    def test_fixed_and_aware_profiles_reuse_the_gdp_core(self):
        stock = self.preview(FLARE_PROFILE='gdp')
        fixed = self.preview(FLARE_PROFILE='gdp-fixed')
        aware = self.preview(FLARE_PROFILE='gdp-aware', FLARE_BIN='/usr/bin/true')
        self.assertEqual(stock.marker, fixed.marker)
        self.assertEqual(stock.marker, aware.marker)
        self.assertEqual(aware.serve[0], '/usr/bin/true')
        self.assertIn('Adaptive prefix survival, max batch:alpha = 2:1,4:0.75. Runtime: /usr/bin/true', aware.stdout)
        self.assertEqual([a for a in aware.run_args if a != '--trust-store'],
                         [a for a in stock.run_args if a != '--trust-store' and not a.endswith('trust.toml')])
        self.assertNotIn('--no-mtp-adaptive-verification', aware.run_args)
        self.assertEqual(set(fixed.run_args) ^ set(stock.run_args), {'--no-mtp-adaptive-verification'})
        self.refused('FLARE_PROFILE=gdp-aware needs FLARE_BIN', FLARE_PROFILE='gdp-aware')

    def test_gb10_fast_profiles_use_distinct_cores(self):
        gdp, sm, fast = (self.preview(FLARE_PROFILE=p) for p in ('gdp', 'gdp-sm121', 'gdp-fast'))
        self.assertEqual(len({gdp.marker, sm.marker, fast.marker}), 3)
        self.assertIn('--sm121-full-moe', sm.export)
        self.assertNotIn('--lm-head-quantization', sm.export)
        self.assertIn('--lm-head-quantization mxfp8 --draft-vocab-size 65536', shlex.join(fast.export))
        for preview in (gdp, sm, fast):
            self.assertIn('--no-gpu-kv-codec', preview.export)
        self.assertEqual(value(self.preview(FLARE_SCHEDULER_POLICY='interactive').run_args, '--scheduler-policy'),
                         'interactive')
        self.refused('FLARE_SCHEDULER_POLICY must be balanced, interactive or throughput', FLARE_SCHEDULER_POLICY='fifo')

    def test_server_config_carries_prefix_work_and_thinking_budget(self):
        path = self.state / 'server.toml'
        default = self.preview()
        self.assertIn(f'Would write {path}:\n  [server]\n  scheduler_checkpoint_extra_work_fraction = 0.25\n',
                      default.stdout)
        self.assertNotIn('thinking_token_budget', default.stdout)
        self.assertEqual(value(default.run_args, '--config'), str(path))
        tuned = self.preview(PREFIX_WORK_PERCENT='5', THINKING_BUDGET='3584')
        self.assertIn('  scheduler_checkpoint_extra_work_fraction = 0.05\n  thinking_token_budget = 3584\n',
                      tuned.stdout)
        self.assertEqual(tuned.marker, default.marker, 'server settings never change the core')
        self.refused('THINKING_BUDGET must be an integer in 0..32768', THINKING_BUDGET='32769')
        self.refused('PREFIX_WORK_PERCENT must be an integer in 0..100', PREFIX_WORK_PERCENT='101')

    def test_cost_cache_knob_changes_the_serve_command_and_not_the_core(self):
        warm = self.preview(FLARE_PROFILE='gdp-fast')
        self.assertEqual(self.preview(FLARE_PROFILE='gdp-fast', SCHEDULER_COST_CACHE='1').run_args, warm.run_args)
        cold = self.preview(FLARE_PROFILE='gdp-fast', SCHEDULER_COST_CACHE='0')
        self.assertEqual(cold.marker, warm.marker)
        self.assertEqual(set(cold.run_args) ^ set(warm.run_args), {'--no-scheduler-cost-cache'})
        self.refused('SCHEDULER_COST_CACHE must be 0 or 1', SCHEDULER_COST_CACHE='off')

    def test_env_example_matches_the_defaults_and_unknown_keys_fail(self):
        env_file = self.root / '.env'
        self.addCleanup(env_file.unlink, missing_ok=True)
        default = self.preview()
        shutil.copy(ROOT / '.env.example', env_file)
        self.assertEqual(self.preview().stdout, default.stdout)
        env_file.write_text('SCHEDULER_COST_CACHE=0\nUNKNOWN_KNOB=1\n')
        self.refused('unsupported .env option UNKNOWN_KNOB')
        env_file.write_text('SCHEDULER_POLICY=balanced\n')
        self.refused('it is now FLARE_SCHEDULER_POLICY')

    def test_policy_gateway_unit_serves_the_moved_gateway_behind_the_server_unit(self):
        gateway = (ROOT / 'model/contrib/nemochonk-policy.service').read_text(encoding='utf-8')
        for expected in ('BindsTo=nemochonk-hyperflare.service', 'NoNewPrivileges=yes', 'UMask=0077'):
            self.assertIn(expected, gateway)
        exec_start, = (line.split('=', 1)[1].split() for line in gateway.splitlines() if line.startswith('ExecStart='))
        script = next(i for i, arg in enumerate(exec_start) if arg.endswith('/reasoning_policy.py'))
        self.assertTrue(exec_start[script].endswith('/model/tools/reasoning_policy.py'))
        args = reasoning_policy.build_parser().parse_args(exec_start[script + 1:])
        self.assertEqual((args.port, args.upstream_port, args.retry_max_tokens, args.auto_budget),
                         (8889, 8888, 16384, False))


def free_port():
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        return sock.getsockname()[1]


class CoreMatchTests(unittest.TestCase):
    """A real start against a fake Flare: the inspected core must match FLARE_PROFILE."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.root = self.tmp / 'checkout'
        shutil.copytree(ROOT, self.root, symlinks=True,
                        ignore=shutil.ignore_patterns('.git', 'work', '.env', '__pycache__', '.audit'))
        self.state = self.tmp / 'state'
        self.flare = self.tmp / 'bin/flare'
        self.flare.parent.mkdir()
        self.flare.write_text(FAKE_FLARE)
        self.flare.chmod(0o700)
        self.core = self.tmp / 'core.safetensors'
        self.core.write_bytes(b'core')
        self.port = free_port()
        self.addCleanup(self.run_script, './stop.sh')

    def run_script(self, *command, **settings):
        env = {'HOME': str(self.tmp / 'home'), 'PATH': '/usr/bin:/bin', 'STATE_DIR': str(self.state),
               'HF_CACHE': str(self.tmp / 'hf'), 'FLARE_BIN': str(self.flare), 'FLARE_CORE': str(self.core),
               'PREPARE': '0', 'PORT': str(self.port), 'WAIT_TIMEOUT': '30'} | settings
        return subprocess.run(command, cwd=self.root, env=env, capture_output=True, text=True, timeout=60)

    def report(self, *flags):
        args = ['ignition', 'export', 'nemochonk-heretic', *flags]
        (self.flare.parent / 'report.json').write_text(json.dumps(
            {'model': {'max_active': 16}, 'core': {}, 'preparation': {'reproduction_args': args}}))

    def runs(self):
        calls = [json.loads(line) for line in (self.flare.parent / 'calls.jsonl').read_text().splitlines()]
        return [argv for argv in calls if argv[0] == 'run' and '--help' not in argv]

    def test_matching_core_starts_with_the_profile_flags_and_a_mismatch_is_refused(self):
        self.report('--mtp-draft-tokens', '7', *GDP_FAST_ARGS)
        started = self.run_script('./start.sh', FLARE_PROFILE='gdp-fast', THINKING_BUDGET='3584')
        self.assertEqual(started.returncode, 0, started.stderr)
        run, = self.runs()
        self.assertEqual(value(run, '--mtp-draft-tokens'), '3')
        self.assertEqual(value(run, '--kv-cache-extend'), 'off')
        self.assertEqual((self.state / 'server.toml').read_text(),
                         '[server]\nscheduler_checkpoint_extra_work_fraction = 0.25\nthinking_token_budget = 3584\n')
        stopped = self.run_script('./stop.sh')
        self.assertEqual(stopped.returncode, 0, stopped.stderr)

        # A packed-prefill core is a different export, even with the same quantization.
        self.report(*GDP_FAST_ARGS, '--packed-prefill')
        refused = self.run_script('./start.sh', FLARE_PROFILE='gdp-fast')
        self.assertEqual(refused.returncode, 1, refused.stdout)
        self.assertIn('core does not match FLARE_PROFILE=gdp-fast (--packed-prefill)', refused.stderr)
        self.report()
        refused = self.run_script('./start.sh', FLARE_PROFILE='gdp-fast')
        self.assertIn('core does not match FLARE_PROFILE=gdp-fast (--draft-head-quantization)', refused.stderr)
        self.report('--draft-head-quantization', 'nvfp4', '--mtp-draft-tokens', '3')
        deep = self.run_script('./start.sh', FLARE_PROFILE='deep')
        self.assertIn('core has fewer MTP draft tokens than FLARE_PROFILE=deep uses', deep.stderr)
        self.report('--mtp-draft-tokens', '3')
        control = self.run_script('./start.sh', FLARE_PROFILE='control')
        self.assertEqual(control.returncode, 0, control.stderr)
        self.assertEqual(len(self.runs()), 2)


if __name__ == '__main__':
    unittest.main()
