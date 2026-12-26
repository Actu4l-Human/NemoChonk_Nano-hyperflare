import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tarfile
import tempfile
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
REQ = ROOT / 'requirements'
SOURCES = json.loads((REQ / 'sources.json').read_text())
MODEL = json.loads((REQ / 'model.json').read_text())
NAME = MODEL['repository'].split('/')[1]
BUILD_ID = hashlib.sha256(b''.join((REQ / f).read_bytes() for f in
                                  ('sources.json', 'pyproject.toml', 'uv.lock'))).hexdigest()[:16]


def check_host(plan):
    if (sys.platform, platform.machine()) != ('linux', 'aarch64') or sys.version_info < (3, 12):
        raise RuntimeError('Use Linux arm64 with Python 3.12 or newer on a DGX Spark')
    needed = ['git', 'nvidia-smi']
    if not plan:
        needed += ['cargo', 'rustc', 'protoc', 'pkg-config', 'cmake', 'ninja', 'c++', 'make']
    missing = [name for name in needed if not shutil.which(name)]
    if missing:
        raise RuntimeError('Install missing build tools: ' + ', '.join(missing))
    gpu = subprocess.check_output(['nvidia-smi', '-i', '0', '--query-gpu=name,compute_cap',
                                   '--format=csv,noheader'], text=True).strip()
    if 'GB10' not in gpu or not gpu.endswith('12.1'):
        raise RuntimeError(f'Expected a GB10 (SM121) on GPU 0, found {gpu}')
    if plan:
        return
    cuda = Path(os.environ.get('CUDA_HOME', '/usr/local/cuda'))
    version = subprocess.check_output([cuda / 'bin/nvcc', '--version'], text=True)
    layouts = (cuda, cuda / 'targets/sbsa-linux', cuda / 'targets/aarch64-linux', cuda / 'extras/CUPTI')
    if ('release 13.' not in version or not any((p / 'include/cupti.h').is_file() for p in layouts)
            or not any((p / lib / 'libcupti.so').is_file() for p in layouts for lib in ('lib', 'lib64'))):
        raise RuntimeError('Set CUDA_HOME to a CUDA 13.x toolkit with CUPTI headers and libraries')


def environment(state):
    env = {key: os.environ[key] for key in ('HOME', 'PATH', 'TERM', 'LANG', 'RUSTUP_HOME') if key in os.environ}
    cuda = os.environ.get('CUDA_HOME', '/usr/local/cuda')
    env.update(PATH=f"{cuda}/bin:{env['PATH']}", CUDA_HOME=cuda, CUDA_VISIBLE_DEVICES='0',
               XDG_CACHE_HOME=str(state / 'cache'), TRITON_CACHE_DIR=str(state / 'triton' / BUILD_ID),
               GIT_TERMINAL_PROMPT='0', GIT_CONFIG_GLOBAL=os.devnull, GIT_ALLOW_PROTOCOL='https:file',
               UV_CACHE_DIR=str(state / 'uv-cache'), CARGO_HOME=str(state / 'cargo'),
               HF_HOME=str(state / 'hf'), HF_HUB_DISABLE_IMPLICIT_TOKEN='1', HF_HUB_DISABLE_TELEMETRY='1',
               HF_HUB_OFFLINE=os.environ.get('HF_HUB_OFFLINE', '0'),
               BUILD_NVEP='0', FLASHINFER_BUILD_NO_PIP='1', PYTHONNOUSERSITE='1', LC_ALL='C.UTF-8')
    return env


def install_uv(build):
    url, digest = SOURCES['uv']
    with tempfile.TemporaryDirectory(dir=build) as temp:
        archive = Path(temp) / 'uv.tgz'
        with urlopen(url, timeout=60) as response, archive.open('wb') as output:
            shutil.copyfileobj(response, output)
        with archive.open('rb') as src:
            if hashlib.file_digest(src, 'sha256').hexdigest() != digest:
                raise RuntimeError('uv archive SHA256 mismatch')
        binary = Path(temp) / 'uv'
        with tarfile.open(archive) as tar, binary.open('wb') as output:
            with tar.extractfile('uv-aarch64-unknown-linux-gnu/uv') as src:
                shutil.copyfileobj(src, output)
        binary.chmod(0o700)
        binary.replace(build / 'uv')


def install(state, build, plan, lock):
    check_host(plan)
    build.mkdir(parents=True, exist_ok=True)
    env = environment(state)
    venv = build / ('planner' if plan else 'exporter')
    env.update(UV_PROJECT_ENVIRONMENT=str(venv), UV_PYTHON_INSTALL_DIR=str(build / 'python'), UV_NO_CONFIG='1')
    offline = env['HF_HUB_OFFLINE'] == '1'

    def run(*args):
        subprocess.run(args, env=env, cwd=build, check=True, stdin=subprocess.DEVNULL, pass_fds=(lock,))

    if offline:
        if not (venv / 'bin/python').is_file() or not (build / (venv.name + '.ready')).exists():
            raise RuntimeError(f'Offline mode requires a prepared {venv.name} environment')
        return venv / 'bin/python'
    for name in ('engine', 'recipes'):
        if not (build / name).exists():
            repo, pin = SOURCES[name]
            with tempfile.TemporaryDirectory(dir=build) as temp:
                src = Path(temp) / name
                run('git', 'init', '-q', src)
                run('git', '-C', src, 'fetch', '--no-tags', '--depth=1', f'https://github.com/{repo}.git', pin)
                run('git', '-C', src, 'checkout', '-q', '--detach', pin)
                src.rename(build / name)
    if not (build / 'uv').is_file():
        install_uv(build)
    for name in ('pyproject.toml', 'uv.lock'):
        shutil.copyfile(REQ / name, build / name)
    print(f'Preparing the locked {venv.name} environment...', flush=True)
    run(build / 'uv', 'sync', '--frozen', '--managed-python', *(['--only-group', 'plan'] if plan else []))
    if not plan and not (build / 'flare').exists():
        run('cargo', 'build', '--release', '--locked', '--manifest-path', 'engine/flare-cli/Cargo.toml')
        (build / 'engine/flare-cli/target/release/flare').replace(build / 'flare')
    (build / (venv.name + '.ready')).touch()
    return venv / 'bin/python'
