"""Check the pinned NemoChonk checkpoint's metadata without downloading weights.

Replaces the old ``scripts/prepare.sh --plan``. Run it with an exporter Python, whose
``hyperflare_recipes`` provides the Mistral 5 recipe (for example
``work/tools/exporter-0.7.11-base/venv/bin/python model/tools/plan_checkpoint.py``):

- online: fetch the non-weight files of model/checkpoint.json into the Hugging Face cache;
- check the size and SHA-256 of every non-weight file;
- check that the shard index names exactly the pinned shards and the tensors the
  Mistral 5 recipe expects (backbone, MTP and vision);
- check that Ignition resolves the recipe alias ``nemochonk-heretic`` to this
  checkpoint and accepts the cached snapshot;
- online: check the Hub revision, shard sizes, LFS digests and every tensor's
  dtype and shape from the safetensors headers.

HF_HUB_OFFLINE=1 skips both online steps. The cache is ``$HF_CACHE/hub``
(default ``~/.cache/huggingface/hub``), as the launcher uses it.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

CHECKPOINT = Path(__file__).resolve().parents[1] / 'checkpoint.json'
ALIAS = 'nemochonk-heretic'  # declared by model/patches/nemochonk-recipes-heretic.patch


def verify(directory: Path, files: dict) -> None:
    for name, (size, digest) in files.items():
        path = directory / name
        if not path.is_file() or path.stat().st_size != size:
            raise ValueError(f'Missing or incomplete checkpoint file: {path}')
        with path.open('rb') as src:
            if hashlib.file_digest(src, 'sha256').hexdigest() != digest:
                raise ValueError(f'SHA256 mismatch: {path}')


def plan(cache: Path, model: dict, offline: bool) -> Path:
    from hyperflare_recipes.recipes.mistral5.config import Mistral5Config
    from hyperflare_recipes.recipes.mistral5.recipe import RECIPE
    from ignition.registry import resolve

    repo, rev, files = model['repository'], model['revision'], model['files']
    weights = {name for name in files if name.endswith('.safetensors')}
    wanted = {name: pin for name, pin in files.items() if name not in weights}
    directory = cache / ('models--' + repo.replace('/', '--')) / 'snapshots' / rev
    if not offline:
        from huggingface_hub import snapshot_download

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
    resolved = resolve(ALIAS, cache, recipes=(RECIPE,))
    if (resolved.checkpoint.repository, resolved.checkpoint.revision) != (repo, rev):
        raise ValueError(f'The exporter recipes resolve {ALIAS} to '
                         f'{resolved.checkpoint.repository}@{resolved.checkpoint.revision}, not {repo}@{rev}')
    resolved.verify(cache)
    if not offline:
        from huggingface_hub import HfApi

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


def main(argv: list[str] | None = None) -> int:
    # Same order as scripts/config.sh. This tool does not read .env; pass --hub-cache if it sets HF_CACHE.
    hf_cache = Path(os.environ.get('HF_CACHE') or os.environ.get('HF_HOME') or Path.home() / '.cache/huggingface')
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--hub-cache', type=Path, default=hf_cache / 'hub',
                        help='Hugging Face hub cache directory (default: $HF_CACHE or $HF_HOME, then '
                             '~/.cache/huggingface, plus /hub; .env is not read)')
    parser.add_argument('--checkpoint', type=Path, default=CHECKPOINT)
    args = parser.parse_args(argv)
    model = json.loads(args.checkpoint.read_text(encoding='utf-8'))
    plan(args.hub_cache, model, offline=os.environ.get('HF_HUB_OFFLINE') == '1')
    print(f'{model["repository"]}@{model["revision"]}: plan only. '
          'No weight data, GPU graphs or generated answers checked.', flush=True)
    return 0


if __name__ == '__main__':
    from ignition.errors import FlareError

    try:
        raise SystemExit(main())
    except (ValueError, OSError, FlareError) as exc:
        raise SystemExit(str(exc)) from exc
