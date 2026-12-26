import contextlib
import errno
import hashlib
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
import unittest.mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
from bench_load import measure
from export import verify
import launch
from launch import core_path
from qualify import ask, sampling
from workloads import Case


class Workflow(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.state = self.root / 'private state'

    def cli(self, *args, **env):
        return subprocess.run(args, cwd=ROOT, capture_output=True, text=True, timeout=10,
                              env={'PATH': os.environ['PATH'], 'HOME': str(self.root),
                                   'STATE_DIR': str(self.state), **env})

    def test_entrypoints_run_on_a_host_whose_only_python_is_python3(self):
        tools = self.root / 'bin'
        tools.mkdir()
        (tools / 'python3').symlink_to(sys.executable)
        for name in ('bash', 'readlink', 'dirname'):
            (tools / name).symlink_to(shutil.which(name))
        for script in ('./start.sh', './scripts/prepare.sh'):
            with self.subTest(script=script):
                result = self.cli(script, '--dry-run', PATH=str(tools))
                self.assertEqual(result.returncode, 0, result.stderr)
        rejected = self.cli('./stop.sh', '--dry-run', PATH=str(tools))
        self.assertEqual(rejected.returncode, 2, rejected.stderr)

    def test_host_check_accepts_python_3_12_and_newer(self):
        def spark(version):
            return unittest.mock.patch.multiple(
                launch.stack,
                sys=SimpleNamespace(platform='linux', version_info=version),
                platform=SimpleNamespace(machine=lambda: 'aarch64'),
                shutil=SimpleNamespace(which=lambda name: f'/usr/bin/{name}'),
                subprocess=SimpleNamespace(check_output=lambda *args, **kwargs: 'NVIDIA GB10, 12.1\n'))

        for version in ((3, 12, 3), (3, 14, 4)):
            with self.subTest(version=version), spark(version):
                launch.stack.check_host(plan=True)
        with spark((3, 11, 9)), self.assertRaises(RuntimeError):
            launch.stack.check_host(plan=True)

    def test_preview_never_creates_state_and_rejects_oversubscribed_slots(self):
        result = self.cli('./start.sh', '--dry-run', '--profile', 'native', PARALLEL='2')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('--mtp-draft-tokens 0', result.stdout.splitlines()[-1])
        self.assertIn('--host 127.0.0.1', result.stdout)
        self.assertNotEqual(self.cli('./start.sh', '--dry-run', PARALLEL='17').returncode, 0)
        self.assertFalse(self.state.exists())

    def test_parallel_above_four_exports_a_wider_core(self):
        def preview(parallel=None):
            run = self.cli('./start.sh', '--dry-run', **({} if parallel is None else {'PARALLEL': parallel}))
            self.assertEqual(run.returncode, 0, run.stderr)
            lines = run.stdout.splitlines()
            return lines[0].split(' | ')[-1], lines[1], lines[-1]

        base_marker, base_export, _ = preview('4')
        low_marker, _, low_serve = preview('2')
        wide_marker, wide_export, wide_serve = preview('8')
        default_marker, default_export, _ = preview()
        self.assertEqual(low_marker, base_marker)
        self.assertIn('--max-concurrency 16 ', default_export)
        self.assertNotEqual(default_marker, wide_marker)
        self.assertIn('--max-concurrency 2 ', low_serve)
        self.assertNotEqual(wide_marker, base_marker)
        self.assertIn('--max-concurrency 4 ', base_export)
        self.assertIn('--max-concurrency 8 ', wide_export)
        self.assertIn('--max-concurrency 8 ', wide_serve)

    def test_greedy_export_never_reuses_a_sampled_core(self):
        def marker(profile, *args):
            result = self.cli('./start.sh', '--dry-run', '--profile', profile, *args)
            self.assertEqual(result.returncode, 0, result.stderr)
            return next(line.split(' | ')[-1] for line in result.stdout.splitlines() if ' | ' in line)

        greedy = marker('control', '--greedy')
        self.assertEqual(greedy, marker('native', '--greedy'))
        self.assertNotEqual(greedy, marker('control'))
        self.assertNotEqual(greedy, marker('draft', '--greedy'))
        self.assertFalse(self.state.exists())

    def test_packed_prefill_profile_exports_its_own_core_and_serves_like_gdp_fast(self):
        def preview(profile):
            run = self.cli('./start.sh', '--dry-run', '--profile', profile)
            self.assertEqual(run.returncode, 0, run.stderr)
            lines = run.stdout.splitlines()
            export, = (s.split() for s in lines if s.startswith('ignition export '))
            return next(s.split(' | ')[-1] for s in lines if ' | ' in s), export, lines[-1].split()

        fast_marker, fast_export, fast_serve = preview('gdp-fast')
        packed_marker, packed_export, packed_serve = preview('gdp-fast-packed')
        self.assertNotEqual(packed_marker, fast_marker)
        self.assertEqual(set(packed_export) ^ set(fast_export), {'--packed-prefill'})
        self.assertEqual(packed_serve, fast_serve)
        window = ('--mtp-local-window', '2048')
        self.assertNotEqual(self.cli('./start.sh', '--dry-run', '--profile', 'gdp-fast-packed', *window).returncode, 0)
        self.assertNotEqual(self.cli('./start.sh', '--dry-run', '--profile', 'gdp-fast-packed',
                                     MTP_LOCAL_WINDOW='2048').returncode, 0)
        self.assertEqual(self.cli('./start.sh', '--dry-run', '--profile', 'gdp-fast', *window).returncode, 0)
        self.assertFalse(self.state.exists())

    def test_export_knobs_overlays_and_sidecars_isolate_core_digests(self):
        import steering

        def marker_and_export(extra_args=(), extra_env=None):
            run = self.cli('./start.sh', '--dry-run', *extra_args, **(extra_env or {}))
            self.assertEqual(run.returncode, 0, run.stderr)
            lines = run.stdout.splitlines()
            marker = next(s.split(' | ')[-1] for s in lines if ' | ' in s)
            export_line = next(s for s in lines if s.startswith('ignition export '))
            return marker, export_line

        base_marker, base_cmd = marker_and_export()
        self.assertIn('--image-concurrency 2', base_cmd)
        self.assertIn('--autotune-effort default', base_cmd)

        img1_marker, img1_cmd = marker_and_export(('--image-concurrency', '1', '--autotune-effort', 'audit'))
        self.assertNotEqual(img1_marker, base_marker)
        self.assertIn('--image-concurrency 1', img1_cmd)
        self.assertIn('--autotune-effort audit', img1_cmd)
        env_marker, _ = marker_and_export(extra_env={'IMAGE_CONCURRENCY': '1', 'AUTOTUNE_EFFORT': 'audit'})
        self.assertEqual(env_marker, img1_marker)

        sidecar = self.root / 'steer.safetensors'
        v_a = [1.0] + [0.0] * 3071
        v_b = [0.0, 1.0] + [0.0] * 3070
        steering.build_sidecar(sidecar, {20: ([v_a], [0.5])})
        sc1_marker, sc1_cmd = marker_and_export(('--steering-sidecar', str(sidecar)))
        self.assertIn('--steering-sidecar', sc1_cmd)
        self.assertNotEqual(sc1_marker, base_marker)
        sidecar.unlink()
        steering.build_sidecar(sidecar, {20: ([v_b], [0.5])})
        sc2_marker, _ = marker_and_export(('--steering-sidecar', str(sidecar)))
        self.assertNotEqual(sc1_marker, sc2_marker)

        overlay = self.root / 'mtp.safetensors'
        from test_distill_mtp import _make_safetensors
        import distill_mtp
        specs = {'mtp_norm.weight': ('BF16', (3072,), 1.0)}
        for key, shape in distill_mtp.GLOBAL_KV_TAP_SHAPES.items():
            dtype = 'F32' if key.endswith(('in_norm.weight', 'q_norm.weight', 'attn_sink')) else 'BF16'
            specs[key] = (dtype, shape, 0.25)
        overlay.write_bytes(_make_safetensors(specs))
        windowed = ('--profile', 'gdp-fast', '--mtp-overlay', str(overlay), '--mtp-local-window', '2048')
        ov1_marker, ov1_cmd = marker_and_export(windowed)
        self.assertIn('--mtp-overlay', ov1_cmd)
        self.assertIn('--mtp-local-window 2048', ov1_cmd)
        specs['mtp_norm.weight'] = ('BF16', (3072,), 1.5)
        overlay.write_bytes(_make_safetensors(specs))
        ov2_marker, _ = marker_and_export(windowed)
        self.assertNotEqual(ov1_marker, ov2_marker)

        bad_native = self.cli('./start.sh', '--dry-run', '--profile', 'native', '--mtp-overlay', str(overlay))
        self.assertNotEqual(bad_native.returncode, 0)
        bad_img = self.cli('./start.sh', '--dry-run', '--image-concurrency', '5')
        self.assertNotEqual(bad_img.returncode, 0)
        bad_win = self.cli('./start.sh', '--dry-run', '--mtp-local-window', '8')
        self.assertNotEqual(bad_win.returncode, 0)
        bad_empty = self.cli('./start.sh', '--dry-run', '--steering-sidecar', '')
        self.assertNotEqual(bad_empty.returncode, 0)

    def test_ci_workflow_and_systemd_service_templates_exist_and_stay_consistent(self):
        ci = (ROOT / '.github/workflows/ci.yml').read_text(encoding='utf-8')
        self.assertIn('unittest discover -s tests -v', ci)
        self.assertIn('./start.sh', ci)
        unit = (ROOT / 'contrib/nemochonk-hyperflare.service').read_text(encoding='utf-8')
        for expected in ('Environment=PREPARE=0', 'Environment=HF_HUB_OFFLINE=1',
                         'NoNewPrivileges=yes', 'UMask=0077', 'start.sh', 'stop.sh'):
            self.assertIn(expected, unit)
        gateway = (ROOT / 'contrib/nemochonk-policy.service').read_text(encoding='utf-8')
        for expected in ('BindsTo=nemochonk-hyperflare.service', 'NoNewPrivileges=yes', 'UMask=0077'):
            self.assertIn(expected, gateway)
        exec_start, = (line.split('=', 1)[1].split() for line in gateway.splitlines() if line.startswith('ExecStart='))
        script = exec_start.index('%h/nemochonk_nano-hyperflare/tools/reasoning_policy.py')
        import reasoning_policy
        args = reasoning_policy.build_parser().parse_args(exec_start[script + 1:])
        self.assertEqual((args.port, args.upstream_port, args.retry_max_tokens, args.auto_budget), (8889, 8888, 16384, False))

    def test_serving_keeps_an_8_gib_host_prefix_cache_unless_disabled(self):
        def serve_args(**env):
            run = self.cli('./start.sh', '--dry-run', **env)
            self.assertEqual(run.returncode, 0, run.stderr)
            return run.stdout.splitlines()[-1].split()

        default = serve_args()
        self.assertEqual(default[default.index('--prefix-cache-memory') + 1], '8G')
        disabled = serve_args(PREFIX_CACHE_GIB='0')
        self.assertEqual(disabled[disabled.index('--prefix-cache-memory') + 1], '0')
        self.assertNotEqual(self.cli('./start.sh', '--dry-run', PREFIX_CACHE_GIB='9').returncode, 0)

    def test_aware_runtime_reuses_gdp_core_without_forcing_a_fixed_width(self):
        def preview(profile):
            run = self.cli('./start.sh', '--dry-run', '--profile', profile)
            self.assertEqual(run.returncode, 0, run.stderr)
            lines = run.stdout.splitlines()
            return next(s.split(' | ')[-1] for s in lines if ' | ' in s), lines[-1].split(' run ', 1)

        marker, (stock, args) = preview('gdp')
        aware_marker, (aware, aware_args) = preview('gdp-aware')
        fixed_marker, (fixed, fixed_args) = preview('gdp-fixed')
        self.assertEqual(marker, aware_marker)
        self.assertEqual(marker, fixed_marker)
        self.assertNotEqual(aware, stock)
        self.assertEqual(fixed, stock)
        self.assertEqual(aware_args, args)
        self.assertNotIn('--no-mtp-adaptive-verification', aware_args)
        self.assertIn('--no-mtp-adaptive-verification', fixed_args)
        self.assertFalse(self.state.exists())
        original = launch.runtime(self.root, 'gdp-aware')
        with unittest.mock.patch.object(launch, 'AWARE_PATCH', launch.AWARE_PATCH + '\n'):
            self.assertNotEqual(launch.runtime(self.root, 'gdp-aware'), original)

    def test_gb10_fast_profiles_use_distinct_cores_and_configurable_server_knobs(self):
        def preview(profile, **extra_env):
            run = self.cli('./start.sh', '--dry-run', '--profile', profile, **extra_env)
            self.assertEqual(run.returncode, 0, run.stderr)
            lines = run.stdout.splitlines()
            return next(s.split(' | ')[-1] for s in lines if ' | ' in s), lines[1], lines[-1]

        gdp_marker, gdp_export, gdp_serve = preview('gdp')
        sm_marker, sm_export, sm_serve = preview('gdp-sm121')
        fast_marker, fast_export, fast_serve = preview('gdp-fast', SCHEDULER_POLICY='interactive')

        self.assertEqual(len({gdp_marker, sm_marker, fast_marker}), 3)
        self.assertIn('--sm121-full-moe', sm_export)
        self.assertNotIn('--lm-head-quantization', sm_export)
        self.assertIn('--lm-head-quantization mxfp8 --draft-vocab-size 65536', fast_export)
        for export in (gdp_export, sm_export, fast_export):
            self.assertIn(' --no-gpu-kv-codec', export)
        self.assertIn('--scheduler-policy balanced', gdp_serve)
        self.assertIn('--scheduler-policy interactive', fast_serve)
        self.assertNotIn('--no-mtp-adaptive-verification', sm_serve)

        default_run = self.cli('./start.sh', '--dry-run')
        self.assertEqual(default_run.returncode, 0, default_run.stderr)
        self.assertEqual(launch.DEFAULT_PREFIX_WORK_PERCENT, 25)
        self.assertIn(f' | {launch.DEFAULT_PROFILE} | ', default_run.stdout)
        self.assertIn('scheduler_checkpoint_extra_work_fraction = 0.25\n', launch.configuration(self.state))
        os.environ['PREFIX_WORK_PERCENT'] = '5'
        try:
            self.assertIn('scheduler_checkpoint_extra_work_fraction = 0.05\n', launch.configuration(self.state))
        finally:
            os.environ.pop('PREFIX_WORK_PERCENT', None)

        bad = self.cli('./start.sh', '--dry-run', SCHEDULER_POLICY='fifo')
        self.assertNotEqual(bad.returncode, 0)
        os.environ['THINKING_BUDGET'] = '3584'
        try:
            self.assertIn('thinking_token_budget = 3584\n', launch.configuration(self.state))
        finally:
            os.environ.pop('THINKING_BUDGET', None)
        self.assertNotIn('thinking_token_budget', launch.configuration(self.state))
        card = {'id': launch.stack.NAME, 'flare': {'sampling_defaults': {'top_k': -1}, 'thinking_token_budget': 3584}}
        with self.assertRaises(ValueError):
            sampling(card, 42)
        self.assertEqual(sampling(card, 42, 3584)['thinking_token_budget'], 3584)

    def test_cost_cache_knob_changes_the_serve_command_and_not_the_core(self):
        def preview(**env):
            run = self.cli('./start.sh', '--dry-run', '--profile', 'gdp-fast', **env)
            self.assertEqual(run.returncode, 0, run.stderr)
            lines = run.stdout.splitlines()
            return next(s.split(' | ')[-1] for s in lines if ' | ' in s), lines[-1].split()

        marker, serve = preview()
        self.assertNotIn('--no-scheduler-cost-cache', serve)
        self.assertEqual(preview(SCHEDULER_COST_CACHE='1'), (marker, serve))
        cold_marker, cold_serve = preview(SCHEDULER_COST_CACHE='0')
        self.assertEqual(cold_marker, marker)
        self.assertEqual(set(cold_serve) ^ set(serve), {'--no-scheduler-cost-cache'})
        self.assertNotEqual(self.cli('./start.sh', '--dry-run', SCHEDULER_COST_CACHE='off').returncode, 0)
        self.assertFalse(self.state.exists())

    def test_env_file_accepts_every_template_knob_and_rejects_unknown_keys(self):
        env_file = self.root / '.env'
        with unittest.mock.patch.object(launch.stack, 'ROOT', self.root):
            env_file.write_text((ROOT / '.env.example').read_text(encoding='utf-8'), encoding='utf-8')
            with unittest.mock.patch.dict(os.environ, clear=True):
                launch.configure()
                self.assertEqual(os.environ['SCHEDULER_COST_CACHE'], '1')
                self.assertEqual(os.environ['FLARE_PROFILE'], launch.DEFAULT_PROFILE)
            env_file.write_text('SCHEDULER_COST_CACHE=0\nUNKNOWN_KNOB=1\n', encoding='utf-8')
            with unittest.mock.patch.dict(os.environ, clear=True), self.assertRaisesRegex(ValueError, r'\.env:2'):
                launch.configure()

    def test_budget_and_retrieval_controls_require_their_own_suites(self):
        for options in [('text', '--holdout'), ('vision', '--max-tokens', '8192'), ('mmlu', '--retrieve'),
                        ('mmlu', '--retry-capped', 'old', '--label', 'draft'),
                        ('mmlu', '--holdout', '--retry-capped', 'old', '--max-tokens', '16384'),
                        ('vision', '--thinking-budget', '1024'),
                        ('mmlu', '--thinking-budget', '0'),
                        ('mmlu', '--thinking-budget', '4096')]:
            with self.subTest(options=options):
                result = self.cli(sys.executable, '-EBs', 'tools/qualify.py', *options, '--receipt', 'new')
                self.assertEqual(result.returncode, 2, result.stderr)

    def test_cli_thinking_budget_validates_bounds_and_overrides_env(self):
        ok = self.cli('./start.sh', '--dry-run', '--profile', 'gdp-fast', '--thinking-budget', '3584',
                      THINKING_BUDGET='1024')
        self.assertEqual(ok.returncode, 0, ok.stderr)
        self.assertIn('Server thinking_token_budget = 3584 tokens.', ok.stdout)
        for bad in (['./start.sh', '--dry-run', '--thinking-budget', '-1'],
                    ['./start.sh', '--dry-run', '--thinking-budget', '32769'],
                    ['./stop.sh', '--thinking-budget', '3584']):
            with self.subTest(bad=bad):
                res = self.cli(*bad)
                self.assertNotEqual(res.returncode, 0)

    def test_start_reuses_time_wait_port_but_rejects_live_listener(self):
        with socket.create_server(('127.0.0.1', 0)) as listener:
            address = listener.getsockname()
            env = dict(PORT=str(address[1]), HF_HUB_OFFLINE='1')
            busy = self.cli('./start.sh', **env)
            self.assertNotEqual(busy.returncode, 0)
            self.assertIn(os.strerror(errno.EADDRINUSE), busy.stderr)

            # Close the server side first so its port enters TIME_WAIT.
            with socket.create_connection(address, timeout=2) as client:
                listener.accept()[0].close()
                self.assertEqual(client.recv(1), b'')

        restart = self.cli('./start.sh', **env)
        self.assertNotIn(os.strerror(errno.EADDRINUSE), restart.stderr)
        self.assertTrue((self.state / 'config.toml').is_file(), restart.stderr)
    def test_missing_offline_core_and_insecure_state_fail_before_setup(self):
        result = self.cli('./start.sh', PREPARE='0', HF_HUB_OFFLINE='1')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('matching prepared core', result.stderr)
        self.assertFalse(self.state.exists())
        self.state.mkdir()
        self.state.chmod(0o755)
        result = self.cli('./start.sh', '--dry-run')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('private directory', result.stderr)

    def test_existing_user_configuration_is_not_our_state(self):
        self.state.mkdir(mode=0o700)
        path = self.state / 'config.toml'
        path.write_text('user = "original"')
        result = self.cli('./scripts/prepare.sh', '--plan', HF_HUB_OFFLINE='1')
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(path.read_text(), 'user = "original"')

    def test_wrong_checkpoint_digest_even_with_the_right_size(self):
        path = self.root / 'weight'
        path.write_bytes(b'1234')
        manifest = {'weight': (4, hashlib.sha256(b'1234').hexdigest())}
        verify(self.root, manifest)
        path.write_bytes(b'1235')
        with self.assertRaisesRegex(ValueError, 'SHA256 mismatch'):
            verify(self.root, manifest)

    def test_core_must_not_escape_cache(self):
        entry = self.state / 'cores' / 'entry'
        entry.mkdir(parents=True)
        outside = self.root / 'other'
        outside.write_bytes(b'data')
        (entry / 'model.safetensors').symlink_to(outside)
        with self.assertRaises(ValueError):
            core_path(self.state, str(entry))

    def test_stop_rejects_unrelated_process(self):
        self.state.mkdir(mode=0o700)
        with subprocess.Popen(['sleep', '10']) as child:
            try:
                (self.state / 'running.json').write_text(json.dumps({
                    'pid': child.pid, 'binary': '/unrelated/flare', 'lock': 3}))
                result = self.cli('./stop.sh')
                self.assertNotEqual(result.returncode, 0)
                self.assertIn('refusing to signal', result.stderr)
                self.assertIsNone(child.poll())
            finally:
                child.terminate()


@contextlib.contextmanager
def endpoint(replies):
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            requests.append(json.loads(self.rfile.read(int(self.headers['Content-Length']))))
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps(replies[len(requests) - 1]).encode())

        def log_message(self, *args):
            pass

    with HTTPServer(('127.0.0.1', 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, args=(0.01,))
        thread.start()
        try:
            yield str(server.server_port), requests
        finally:
            server.shutdown()
            thread.join()


def response(cached=0):
    return dict(model='NemoChonk-Nano-95B-A7B-Heretic',
                choices=[dict(finish_reason='stop', message=dict(content='["Kai", "Mira", "Zoe"]'))],
                usage=dict(prompt_tokens=80, completion_tokens=11, completion_tokens_details=dict(reasoning_tokens=3)),
                timings=dict(prompt_n=80-cached, cache_n=cached, prompt_ms=20, predicted_n=11,
                             predicted_ms=250, draft_n=8, draft_n_accepted=4))


class Qualification(unittest.TestCase):
    def test_truncation_does_not_score_and_seed_respects_core(self):
        reply = response()
        reply['choices'][0].update(finish_reason='length', message=dict(content='48'))
        card = dict(id=reply['model'], flare=dict(sampling_defaults=dict(top_k=1, temperature=1, seed=0)))
        case = Case('math', 'speed', 'What is 6 times 8?', lambda text: text == '48')
        with endpoint([reply]) as (port, requests):
            row = ask(SimpleNamespace(port=int(port), label='local', params=sampling(card, 123),
                                      suite='text', workers=1, save_answers=False), case)
        self.assertFalse(row['correct'])
        self.assertNotIn('answer', row)
        self.assertEqual((requests[0]['top_k'], requests[0]['temperature'], requests[0]['seed']), (1, 1, 123))

    def test_image_answer_without_image_tokens_is_not_a_vision_result(self):
        reply = response()
        reply['usage']['prompt_tokens_details'] = {'multimodal_tokens': {'image': 0}}
        with endpoint([reply]) as (port, _):
            with self.assertRaisesRegex(ValueError, 'image token'):
                ask(SimpleNamespace(port=int(port), label='local', params={}, suite='vision', save_answers=False),
                    Case('colors', 'color', 'Read the color.', bool, b'pixels'))

    def test_load_retains_misses_but_rejects_cached_work(self):
        with endpoint([response() for _ in range(4)]) as (port, _):
            mixed = measure(int(port), 1, 0)
        self.assertEqual(mixed['correct'], 1)
        self.assertEqual(mixed['generated'], 44)
        with endpoint([response(64), response(), response(), response()]) as (port, _):
            cached = measure(int(port), 1, 0)
        self.assertFalse(cached['valid'])
        self.assertNotIn('aggregate_tps', cached)


class Bench(unittest.TestCase):
    def run_client(self, replies, *options):
        with endpoint(replies) as (port, requests):
            result = subprocess.run([sys.executable, '-B', 'tools/bench.py', '--port', port, '--case', 'json',
                                     '--warmup', '1', '--runs', '1', *options], cwd=ROOT,
                                    text=True, capture_output=True, timeout=5)
            return result.returncode, json.loads(result.stdout), requests

    def test_cached_prompt_accounting_and_first_to_last_decode(self):
        status, result, requests = self.run_client([response(), response(64)], '--repeat-prefix')
        self.assertEqual(status, 0, result)
        self.assertEqual(requests[0]['cache_salt'], requests[1]['cache_salt'])
        self.assertEqual(result['summary']['prompt_n']['median'], 16)
        self.assertEqual(result['summary']['prompt_tokens']['median'], 80)
        self.assertEqual(result['summary']['decode_tps']['median'], 40)
        self.assertEqual(result['summary']['draft_acceptance'], 0.5)
        self.assertNotIn('Kai', json.dumps(result))

    def test_invalid_answers_and_measurements_never_count(self):
        bad = response()
        bad['choices'][0].update(finish_reason='length', message=dict(content='not the answer'))
        bad['timings']['draft_n_accepted'] = 9
        status, result, requests = self.run_client([response(), bad])
        self.assertNotEqual(requests[0]['cache_salt'], requests[1]['cache_salt'])
        self.assertEqual(status, 1)
        self.assertFalse(result['valid'])
        self.assertEqual(result['summary'], {})
        self.assertCountEqual(result['samples'][1]['errors'], ['wrong_answer', 'truncated', 'invalid_timings_or_usage'])

    def test_conflicting_cache_counters_invalidate_receipt(self):
        bad = response(64)
        bad['usage']['prompt_tokens_details'] = {'cached_tokens': 0}
        status, result, _ = self.run_client([response(), bad], '--repeat-prefix')
        self.assertEqual(status, 1)
        self.assertIn('invalid_timings_or_usage', result['samples'][1]['errors'])

    def test_cache_miss_is_not_a_warm_measurement(self):
        status, result, _ = self.run_client([response(), response()], '--repeat-prefix')
        self.assertEqual(status, 1)
        self.assertIn('cache_miss', result['samples'][1]['errors'])
