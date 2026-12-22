from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import sys

from stack import MODEL, NAME


def verify(directory, files):
    for name, (size, digest) in files.items():
        path = directory / name
        if not path.is_file() or path.stat().st_size != size:
            raise ValueError(f'Missing or incomplete checkpoint file: {path}')
        with path.open('rb') as src:
            if hashlib.file_digest(src, 'sha256').hexdigest() != digest:
                raise ValueError(f'SHA256 mismatch: {path}')


def snapshot(cache, plan):
    from huggingface_hub import HfApi, snapshot_download
    from hyperflare_recipes.recipes.mistral5.config import Mistral5Config

    repo, rev = MODEL['repository'], MODEL['revision']
    files = MODEL['files']
    weights = {name for name in files if name.endswith('.safetensors')}
    wanted = {k: v for k, v in files.items() if not plan or k not in weights}
    offline = os.environ['HF_HUB_OFFLINE'] == '1'
    directory = cache / ('models--' + repo.replace('/', '--')) / 'snapshots' / rev
    if not offline:
        snapshot_download(repo, revision=rev, cache_dir=cache, token=False,
                          allow_patterns=list(wanted), max_workers=4)
    if directory.exists() and any(p.name not in files for p in directory.iterdir()):
        raise ValueError(f'Unexpected asset in private snapshot: {directory}')
    print(f'Checking SHA256 of {len(wanted)} files in {directory}', flush=True)
    verify(directory, wanted)
    index = json.loads((directory / 'consolidated.safetensors.index.json').read_text())['weight_map']
    expected = Mistral5Config.load(directory).expected_checkpoint_tensors()
    if set(index.values()) != weights or index.keys() != expected.keys():
        raise ValueError('Checkpoint index does not match the pinned shards and Mistral 5 recipe')
    print(f'Index matches all {len(index):,} expected backbone, MTP and vision tensors.', flush=True)
    if plan and not offline:
        api = HfApi(token=False)
        info = api.model_info(repo, revision=rev, files_metadata=True)
        indexed = {item.rfilename: item for item in info.siblings}
        for name in sorted(weights):
            item = indexed.get(name)
            if not item or not item.lfs or info.sha != rev or [item.size, item.lfs.sha256] != files[name]:
                raise ValueError(f'Hub metadata mismatch: {name}')
            header = api.parse_safetensors_file_metadata(repo, name, revision=rev, timeout=30)
            for key, tensor in header.tensors.items():
                if index.get(key) != name or expected.pop(key, None) != (tensor.dtype, tuple(tensor.shape)):
                    raise ValueError(f'Unexpected tensor or storage layout: {name}: {key}')
        if expected:
            raise ValueError(f'Missing tensor: {next(iter(expected))}')
        print('Hub shard sizes, LFS digests and tensor header layouts match.', flush=True)
    return directory


def main(mode, *argv):
    from hyperflare_recipes.recipes.mistral5.recipe import RECIPE
    from ignition import cli
    from ignition.cli.config import Configuration
    from ignition.cli.preparation import Host, derive, resolve_model, resolve_parameters

    base = next(c for c in RECIPE.checkpoints if c.alias == 'nemochonk-nano')
    size = sum(size for key, (size, _) in MODEL['files'].items() if key.endswith('.safetensors'))
    target = replace(base, alias='nemochonk-heretic', repository=MODEL['repository'],
                     revision=MODEL['revision'], stored_bytes=size, served_model_name=NAME)

    def usage(prepared):
        rank, = RECIPE.usage(prepared)
        # On GB10 CUDA free excludes reclaimable file cache. Use the planner's live DRAM budget.
        gpu, = Host.discover().gpus
        if gpu.integrated:
            print(f'After capture: {gpu.free_bytes / 2**30:.2f} GiB available on {gpu.name} '
                  f'({rank.free_bytes / 2**30:.2f} GiB CUDA free)', flush=True)
            rank = replace(rank, free_bytes=gpu.free_bytes)
        return (rank,)

    recipes = (replace(RECIPE, checkpoints=(target,), served_model_name=NAME, usage=usage),)
    if mode == 'capture':
        return cli.main(argv, recipes=recipes, source_roots=(('hyperflare_recipes', Path.cwd() / 'recipes/hyperflare_recipes'),))
    args = cli.parse_args(argv, recipes=recipes)
    config = Configuration.load(args.config)
    cache = config.directory('hub_cache')
    model = resolve_model(config, args.model, recipes=recipes)
    params = resolve_parameters(model, args, config, world_size=1)
    plan = derive(config, model, Host.discover(), parameters=params, gpus=args.gpus)
    print(f'{target.repository}@{target.revision} | {plan.gpus[0].name} TP{plan.world_size} | '
          f'estimated fixed memory {plan.fixed_bytes / 2**30:.2f} GiB before KV cache | '
          f'model limit {plan.declared_context:,} tokens per request', flush=True)
    directory = snapshot(cache, mode == 'plan')
    model.verify(cache)
    if mode == 'plan':
        print('Plan only. No weight data, GPU graphs or generated answers checked.')
        return 0
    if not model.cached(cache) or model.snapshot(cache) != directory:
        raise ValueError('Ignition did not resolve the verified checkpoint')
    # The Hub library reads its offline switch at import time.
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.execv(sys.executable, [sys.executable, '-Bs', __file__, 'capture', *argv])


if __name__ == '__main__':
    from ignition.errors import FlareError

    try:
        raise SystemExit(main(*sys.argv[1:]))
    except (ValueError, OSError, FlareError) as exc:
        raise SystemExit(str(exc)) from exc
