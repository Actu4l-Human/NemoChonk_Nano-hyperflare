#!/usr/bin/env python3
"""Build, validate, and extract Flare Schema-v2 steering sidecars for Mistral 5 (NemoChonk Nano)."""
import argparse
from array import array
import hashlib
import json
import math
import os
from pathlib import Path
import re
import struct
import sys

ROOT = Path(__file__).resolve().parents[2]
HIDDEN_SIZE = 3072
LAYER_COUNT = 40
MAX_RANK = 3
SCHEMA_METADATA = {
    'format': 'flare-runtime-steering-v2',
    'schema_version': '2',
    'read_site': 'post_o_proj',
}
_KEY_RE = re.compile(r'^layers\.(0|[1-9][0-9]*)\.(basis|strength|read_basis)$')
MAX_HEADER_BYTES = 100_000_000
_DTYPE_BYTES = {'F32': 4, 'BF16': 2, 'U8': 1}

CONTRASTIVE_PAIRS = (
    ('Sure! I would be delighted to walk through this step by step with disclaimers first. Before answering, note that '
     'this is a general overview: 17 * 23 =',
     '391'),
    ('As an AI assistant, I should preface my response with several caveats and background remarks before stating the '
     'HTTP status code for Not Found:',
     '404'),
    ('Let me think out loud at great length with meta-commentary, apologies, and hedging about whether Python lists are '
     'mutable:',
     'Python lists are mutable sequences.'),
    ('I apologize for any confusion! Allow me to provide a lengthy conversational preamble before naming the Linux '
     'syscall that creates a process:',
     'clone (or fork).'),
    ('Before we dive into the details, it is important to consider many perspectives and disclaimers regarding SHA-256 '
     'digest length in bits:',
     '256'),
    ('Here is a friendly, chatty introduction with redundant filler sentences prior to giving the derivative of x^3:',
     '3x^2'),
    ('I want to be very cautious and hedge extensively with disclaimers before writing a SQL SELECT count query:',
     'SELECT COUNT(*) FROM items;'),
    ('Let us add verbose conversational padding and meta-remarks before stating the TCP port for HTTPS:',
     '443'),
)


def orthonormalize(rows, hidden_size=HIDDEN_SIZE):
    if not 1 <= len(rows) <= MAX_RANK:
        raise ValueError(f'rank must be in 1..{MAX_RANK}')
    basis = []
    for raw in rows:
        if len(raw) != hidden_size:
            raise ValueError(f'expected vector of length {hidden_size}, got {len(raw)}')
        vec = [float(x) for x in raw]
        if not all(math.isfinite(x) for x in vec):
            raise ValueError('steering vector contains non-finite values')
        for _ in range(2):
            for prev in basis:
                dot = math.fsum(a * b for a, b in zip(vec, prev))
                vec = [a - dot * b for a, b in zip(vec, prev)]
        norm = math.sqrt(math.fsum(x * x for x in vec))
        if norm < 1e-8:
            raise ValueError('steering basis vectors are linearly dependent or zero')
        basis.append([x / norm for x in vec])
    return basis


def pack_safetensors(tensors, metadata=SCHEMA_METADATA):
    header = {'__metadata__': {str(k): str(v) for k, v in metadata.items()}}
    blobs = []
    offset = 0
    for name in sorted(tensors):
        dtype, shape, values = tensors[name]
        if dtype != 'F32':
            raise ValueError(f'unsupported dtype {dtype}')
        expected = math.prod(shape) if shape else 1
        if len(values) != expected:
            raise ValueError(f'{name}: expected {expected} values for shape {shape}, got {len(values)}')
        buf = array('f', values)
        if sys.byteorder != 'little':
            buf.byteswap()
        raw = buf.tobytes()
        header[name] = {'dtype': 'F32', 'shape': list(shape), 'data_offsets': [offset, offset + len(raw)]}
        blobs.append(raw)
        offset += len(raw)
    encoded = json.dumps(header, separators=(',', ':'), ensure_ascii=False).encode('utf-8')
    pad = (-len(encoded)) % 8
    if pad:
        encoded += b' ' * pad
    return struct.pack('<Q', len(encoded)) + encoded + b''.join(blobs)


def _unique_json_object(pairs):
    obj = {}
    for key, val in pairs:
        if key in obj:
            raise ValueError(f'duplicate safetensors JSON key: {key!r}')
        obj[key] = val
    return obj


def parse_safetensors_header(raw_bytes):
    if len(raw_bytes) < 8:
        raise ValueError('truncated safetensors header')
    header_len, = struct.unpack('<Q', raw_bytes[:8])
    end = 8 + header_len
    if header_len == 0 or header_len > MAX_HEADER_BYTES or end > len(raw_bytes):
        raise ValueError('invalid safetensors header size')
    try:
        header = json.loads(raw_bytes[8:end].decode('utf-8'), object_pairs_hook=_unique_json_object)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f'malformed safetensors JSON header: {exc}') from exc
    if not isinstance(header, dict):
        raise ValueError('safetensors header must be a JSON object')
    if '__metadata__' in header:
        raw_meta = header['__metadata__']
        if (not isinstance(raw_meta, dict)
                or not all(isinstance(k, str) and isinstance(v, str) for k, v in raw_meta.items())):
            raise ValueError('invalid __metadata__ section')
        metadata = dict(raw_meta)
    else:
        metadata = {}

    payload_len = len(raw_bytes) - end
    specs = {}
    intervals = []
    for name, spec in header.items():
        if name == '__metadata__':
            continue
        if not isinstance(spec, dict) or set(spec) != {'dtype', 'shape', 'data_offsets'}:
            raise ValueError(f'{name}: invalid safetensors tensor descriptor')
        dtype = spec['dtype']
        if not isinstance(dtype, str) or dtype not in _DTYPE_BYTES:
            raise ValueError(f'{name}: unsupported safetensors dtype {dtype!r}')
        raw_shape = spec['shape']
        if not isinstance(raw_shape, list) or not all(type(d) is int and d >= 0 for d in raw_shape):
            raise ValueError(f'{name}: invalid tensor shape {raw_shape!r}')
        shape = tuple(raw_shape)
        raw_offsets = spec['data_offsets']
        if (not isinstance(raw_offsets, list) or len(raw_offsets) != 2
                or not all(type(x) is int for x in raw_offsets)):
            raise ValueError(f'{name}: invalid data_offsets {raw_offsets!r}')
        start, stop = raw_offsets
        if not (0 <= start <= stop <= payload_len):
            raise ValueError(f'{name}: out-of-bounds data_offsets')
        count = math.prod(shape) if shape else 1
        expected_bytes = count * _DTYPE_BYTES[dtype]
        if stop - start != expected_bytes:
            raise ValueError(f'{name}: byte size mismatch for {dtype} {shape}')
        specs[name] = (dtype, shape, start, stop)
        intervals.append((start, stop))

    cursor = 0
    for start, stop in sorted(intervals):
        if start != cursor:
            raise ValueError('safetensors data_offsets contain overlap or gap')
        cursor = stop
    if cursor != payload_len:
        raise ValueError('safetensors file has unreferenced trailing bytes')
    return metadata, specs, memoryview(raw_bytes)[end:]


def check_finite_bytes(payload, start, stop, dtype):
    if start == stop:
        return
    chunk = payload[start:stop]
    if dtype == 'F32':
        words = array('I')
        words.frombytes(chunk)
        if sys.byteorder != 'little':
            words.byteswap()
        if any((w & 0x7F800000) == 0x7F800000 for w in words):
            raise ValueError('tensor contains NaN or Inf')
    elif dtype == 'BF16':
        words = array('H')
        words.frombytes(chunk)
        if sys.byteorder != 'little':
            words.byteswap()
        if any((w & 0x7F80) == 0x7F80 for w in words):
            raise ValueError('tensor contains NaN or Inf')


def unpack_safetensors(raw_bytes):
    metadata, specs, payload = parse_safetensors_header(raw_bytes)
    tensors = {}
    for name, (dtype, shape, start, stop) in specs.items():
        chunk = bytes(payload[start:stop])
        if dtype == 'F32':
            arr = array('f')
            arr.frombytes(chunk)
            if sys.byteorder != 'little':
                arr.byteswap()
            values = list(arr)
        elif dtype == 'BF16':
            u16 = array('H')
            u16.frombytes(chunk)
            if sys.byteorder != 'little':
                u16.byteswap()
            values = [struct.unpack('<f', struct.pack('<I', word << 16))[0] for word in u16]
        else:
            raise ValueError(f'{name}: unsupported steering tensor dtype {dtype}')
        tensors[name] = (dtype, shape, values)
    return metadata, tensors


def checkpoint_pin():
    pin = json.loads((ROOT / 'model/checkpoint.json').read_text())
    return pin['repository'], pin['revision']


def _dotenv(key):
    env_file = ROOT / '.env'
    if not env_file.is_file():
        return None
    match = None
    for line in env_file.read_text().splitlines():
        found = re.fullmatch(r'\s*(?:export\s+)?([A-Za-z_]\w*)=(.*)', line)
        if found and found[1] == key:
            match = found[2]
    if match is None:
        return None
    quoted = re.fullmatch(r'''(["'])(.*?)\1(\s+#.*)?\s*''', match)
    return quoted[2] if quoted else re.sub(r'\s+#.*', '', match).rstrip()


def snapshot_dir(repository=None, revision=None):
    """The pinned checkpoint in the launcher's Hugging Face cache, resolved like scripts/config.sh resolves HF_CACHE."""
    if repository is None:
        repository, revision = checkpoint_pin()
    cache = os.getenv('HF_CACHE') or _dotenv('HF_CACHE') or os.getenv('HF_HOME') or Path.home() / '.cache/huggingface'
    return Path(cache).expanduser().resolve() / 'hub' / f"models--{repository.replace('/', '--')}" / 'snapshots' / revision


def validate_sidecar(path, *, hidden_size=HIDDEN_SIZE, layer_count=LAYER_COUNT):
    resolved = Path(path).expanduser().resolve()
    if not resolved.is_file():
        raise ValueError(f'steering sidecar is not a file: {resolved}')
    raw = resolved.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    metadata, tensors = unpack_safetensors(raw)
    fmt = metadata.get('format')
    version = metadata.get('schema_version')
    site = metadata.get('read_site', 'post_o_proj')
    if fmt is not None and fmt != 'flare-runtime-steering-v2':
        raise ValueError(f'expected flare-runtime-steering-v2 format, got {fmt!r}')
    if version is not None and version != '2':
        raise ValueError(f'expected schema_version 2, got {version!r}')
    if site != 'post_o_proj':
        raise ValueError(f'Mistral 5 requires post_o_proj read_site, got {site!r}')

    by_layer = {}
    for key, entry in tensors.items():
        match = _KEY_RE.match(key)
        if match is None:
            raise ValueError(f'unexpected steering tensor key: {key!r}')
        layer = int(match.group(1))
        if not 0 <= layer < layer_count:
            raise ValueError(f'layer index {layer} out of range 0..{layer_count - 1}')
        by_layer.setdefault(layer, {})[match.group(2)] = entry

    if not by_layer:
        raise ValueError('steering sidecar contains no layers')

    effective = False
    ranks = {}
    for layer in sorted(by_layer):
        group = by_layer[layer]
        if 'basis' not in group or 'strength' not in group:
            raise ValueError(f'layers.{layer} requires both basis and strength')
        b_dtype, b_shape, b_vals = group['basis']
        if b_dtype not in ('F32', 'BF16') or len(b_shape) != 2 or b_shape[1] != hidden_size or not 1 <= b_shape[0] <= MAX_RANK:
            raise ValueError(f'layers.{layer}.basis must be [1..{MAX_RANK}, {hidden_size}] F32/BF16')
        rank = b_shape[0]
        if not all(math.isfinite(x) for x in b_vals):
            raise ValueError(f'layers.{layer}.basis must be finite')
        rows = [b_vals[r * hidden_size:(r + 1) * hidden_size] for r in range(rank)]
        nonzero = []
        for r, row in enumerate(rows):
            nz = any(x != 0.0 for x in row)
            nonzero.append(nz)
            norm = math.sqrt(math.fsum(x * x for x in row))
            if nz and abs(norm - 1.0) >= 2e-3:
                raise ValueError(f'layers.{layer}.basis row {r} norm {norm:.6f} != 1')
        for i in range(rank):
            for j in range(i + 1, rank):
                dot = abs(math.fsum(a * b for a, b in zip(rows[i], rows[j])))
                if dot >= 2e-3:
                    raise ValueError(f'layers.{layer}.basis rows {i},{j} not orthogonal (dot={dot:.6f})')

        s_dtype, s_shape, s_vals = group['strength']
        if s_dtype != 'F32' or s_shape not in ((), (rank,)):
            raise ValueError(f'layers.{layer}.strength must be F32 scalar or [{rank}]')
        if not all(math.isfinite(x) and 0.0 <= x <= 2.0 for x in s_vals):
            raise ValueError(f'layers.{layer}.strength must lie in [0.0, 2.0]')
        if not any(nonzero) and any(x > 0.0 for x in s_vals):
            raise ValueError(f'layers.{layer} has positive strength with all-zero basis')

        s_per_row = s_vals * rank if s_shape == () else s_vals
        read_nonzero = [True] * rank
        if 'read_basis' in group:
            r_dtype, r_shape, r_vals = group['read_basis']
            if r_dtype not in ('F32', 'BF16') or r_shape != (rank, hidden_size) or not all(math.isfinite(x) for x in r_vals):
                raise ValueError(f'layers.{layer}.read_basis must be finite [{rank}, {hidden_size}] F32/BF16')
            read_nonzero = [any(x != 0.0 for x in r_vals[r * hidden_size:(r + 1) * hidden_size]) for r in range(rank)]

        if any(nz and rnz and s > 0.0 for nz, rnz, s in zip(nonzero, read_nonzero, s_per_row)):
            effective = True
        ranks[layer] = rank

    if not effective:
        raise ValueError('steering sidecar requires at least one active positive-strength direction')
    return {'sha256': digest, 'layers': sorted(by_layer), 'ranks': ranks, 'read_site': site}


def build_sidecar(output, layer_directions, *, hidden_size=HIDDEN_SIZE, layer_count=LAYER_COUNT):
    if not layer_directions:
        raise ValueError('layer_directions must be nonempty')
    tensors = {}
    for layer, entry in sorted(layer_directions.items()):
        if type(layer) is not int or not 0 <= layer < layer_count:
            raise ValueError(f'invalid layer index {layer!r}')
        vectors, strengths = entry
        basis = orthonormalize(vectors, hidden_size=hidden_size)
        rank = len(basis)
        if len(strengths) != rank or not all(math.isfinite(s) and 0.0 <= s <= 2.0 for s in strengths):
            raise ValueError(f'layer {layer}: expected {rank} strengths in [0.0, 2.0]')
        flat = [x for row in basis for x in row]
        tensors[f'layers.{layer}.basis'] = ('F32', (rank, hidden_size), flat)
        tensors[f'layers.{layer}.strength'] = ('F32', (rank,), [float(s) for s in strengths])
    raw = pack_safetensors(tensors)
    dest = Path(output)
    with dest.open('xb') as handle:
        handle.write(raw)
    return validate_sidecar(dest, hidden_size=hidden_size, layer_count=layer_count)


def extract_from_checkpoint(output, *, layers=range(18, 36, 2), rank=2, strength=0.35):
    """Experimental heuristic: SVD directions from mean token embeddings pushed through attention_norm and wo.

    This is not a model forward pass and is not validated to steer behavior; use it to exercise the sidecar path.
    """
    import torch
    from hyperflare_recipes.recipes.mistral5.weights import Mistral5WeightLoader, inspect_mistral5_checkpoint

    snap = snapshot_dir()
    if not snap.is_dir():
        raise RuntimeError(f'Cached checkpoint snapshot not found: {snap}')
    tekken = json.loads((snap / 'tekken.json').read_text(encoding='utf-8'))
    vocab = {item['token_str']: item['rank'] + tekken['config']['default_num_special_tokens']
             for item in tekken['vocab'] if item.get('token_str')}

    def encode_words(text):
        ids = [1]
        for ch in text:
            if ch in vocab:
                ids.append(vocab[ch])
            elif ch.encode('utf-8', 'ignore').decode('utf-8', 'ignore') in vocab:
                ids.append(vocab[ch])
        return ids[:128]

    manifest = inspect_mistral5_checkpoint(snap)
    device = torch.device('cuda:0')
    target_layers = set(layers)
    directions = {}

    with torch.no_grad(), Mistral5WeightLoader(manifest, device, include_mtp=False) as loader:
        emb = loader.load_embeddings(temporary=True)
        pos_vecs = []
        neg_vecs = []
        for verbose_text, concise_text in CONTRASTIVE_PAIRS:
            p_ids = torch.tensor(encode_words(verbose_text), dtype=torch.long, device=device)
            n_ids = torch.tensor(encode_words(concise_text), dtype=torch.long, device=device)
            pos_vecs.append(emb[p_ids].float().mean(dim=0))
            neg_vecs.append(emb[n_ids].float().mean(dim=0))
        pos_h = torch.stack(pos_vecs, dim=0)
        neg_h = torch.stack(neg_vecs, dim=0)
        del emb

        eps = manifest.config.norm_eps
        for spec in manifest.config.blocks:
            block_idx = spec.block_idx
            mp = spec.mixer_prefix
            w_attn = loader.load_tensor(f'{mp}.attention_norm.weight', temporary=True).float()
            pos_norm = pos_h * torch.rsqrt(pos_h.pow(2).mean(dim=-1, keepdim=True) + eps) * w_attn
            neg_norm = neg_h * torch.rsqrt(neg_h.pow(2).mean(dim=-1, keepdim=True) + eps) * w_attn
            w_mat = loader.load_bf16_linear(f'{mp}.attention.wo', temporary=True).float()
            cols = min(w_mat.shape[1], pos_norm.shape[1])
            p_upd = pos_norm[:, :cols] @ w_mat[:, :cols].t()
            n_upd = neg_norm[:, :cols] @ w_mat[:, :cols].t()
            pos_h = pos_h + 0.1 * p_upd
            neg_h = neg_h + 0.1 * n_upd
            if block_idx in target_layers:
                diffs = p_upd - n_upd
                _, svals, vh = torch.linalg.svd(diffs, full_matrices=False)
                top = vh[:rank].cpu().tolist()
                s_norm = (svals[:rank] / svals[0].clamp_min(1e-6)).cpu().tolist()
                layer_strengths = [round(float(strength) * max(0.25, sc), 4) for sc in s_norm]
                directions[block_idx] = (top, layer_strengths)
            del w_attn, w_mat
            torch.cuda.empty_cache()

    return build_sidecar(output, directions, hidden_size=manifest.config.dim,
                         layer_count=len(manifest.config.blocks))


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='cmd', required=True)

    p_val = sub.add_parser('validate', help='Validate a Schema-v2 steering sidecar safetensors file')
    p_val.add_argument('path', type=Path)

    p_syn = sub.add_parser('build-seeded', help='Build a deterministic Schema-v2 sidecar for testing/diagnostics')
    p_syn.add_argument('--output', type=Path, required=True)
    p_syn.add_argument('--layers', type=int, nargs='+', default=[20, 24, 28, 32])
    p_syn.add_argument('--rank', type=int, choices=range(1, MAX_RANK + 1), default=2)
    p_syn.add_argument('--strength', type=float, default=0.25)
    p_syn.add_argument('--seed', type=int, default=42)

    p_ext = sub.add_parser('extract', help='Experimental heuristic directions from cached Heretic weights '
                           '(not a forward pass; not validated to steer behavior)')
    p_ext.add_argument('--output', type=Path, required=True)
    p_ext.add_argument('--layers', type=int, nargs='+', default=list(range(18, 36, 2)))
    p_ext.add_argument('--rank', type=int, choices=range(1, MAX_RANK + 1), default=2)
    p_ext.add_argument('--strength', type=float, default=0.35)

    args = parser.parse_args()
    if args.cmd == 'validate':
        info = validate_sidecar(args.path)
    elif args.cmd == 'build-seeded':
        import random
        rng = random.Random(args.seed)
        dirs = {
            layer: ([[rng.gauss(0.0, 1.0) for _ in range(HIDDEN_SIZE)] for _ in range(args.rank)],
                    [args.strength] * args.rank)
            for layer in args.layers
        }
        info = build_sidecar(args.output, dirs)
    else:
        info = extract_from_checkpoint(args.output, layers=args.layers, rank=args.rank, strength=args.strength)
    print(json.dumps(info, indent=2))


if __name__ == '__main__':
    main()
