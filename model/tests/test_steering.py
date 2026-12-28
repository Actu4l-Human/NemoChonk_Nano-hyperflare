import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import steering


class SteeringTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_snapshot_dir_follows_the_launcher_hf_cache(self):
        self.root = self.root.resolve()
        (self.root / 'model').mkdir()
        (self.root / 'model/checkpoint.json').write_text(json.dumps({'repository': 'org/Model', 'revision': 'a' * 40}))
        suffix = Path('hub/models--org--Model/snapshots') / ('a' * 40)
        with mock.patch.object(steering, 'ROOT', self.root), \
                mock.patch.dict(os.environ, {'HOME': str(self.root / 'home')}, clear=True):
            self.assertEqual(steering.snapshot_dir(), self.root / 'home/.cache/huggingface' / suffix)
            (self.root / '.env').write_text('STATE_DIR=/x\nexport HF_CACHE="/srv/hf"  # weights\n')
            self.assertEqual(steering.snapshot_dir(), Path('/srv/hf') / suffix)
            os.environ['HF_CACHE'] = str(self.root / 'env-hf')
            self.assertEqual(steering.snapshot_dir(), self.root / 'env-hf' / suffix)
            self.assertEqual(steering.snapshot_dir('o/R', 'b' * 40),
                             self.root / 'env-hf/hub/models--o--R/snapshots' / ('b' * 40))

    def test_build_and_validate_orthonormal_schema_v2_sidecar(self):
        out = self.root / 'sidecar.safetensors'
        v0 = [1.0 if i == 0 else (0.5 if i == 1 else 0.0) for i in range(64)]
        v1 = [0.5 if i == 0 else (1.0 if i == 1 else 0.25 if i == 2 else 0.0) for i in range(64)]
        info = steering.build_sidecar(out, {4: ([v0, v1], [0.4, 0.2])}, hidden_size=64, layer_count=8)
        self.assertEqual(info['layers'], [4])
        self.assertEqual(info['ranks'], {4: 2})
        self.assertEqual(info['read_site'], 'post_o_proj')

        meta, tensors = steering.unpack_safetensors(out.read_bytes())
        self.assertEqual(meta['format'], 'flare-runtime-steering-v2')
        self.assertEqual(meta['schema_version'], '2')
        _, shape, vals = tensors['layers.4.basis']
        self.assertEqual(shape, (2, 64))
        dot = sum(a * b for a, b in zip(vals[:64], vals[64:]))
        self.assertAlmostEqual(dot, 0.0, places=6)

    def test_rejects_existing_output_path(self):
        out = self.root / 'exists.safetensors'
        out.write_bytes(b'old')
        with self.assertRaises(FileExistsError):
            steering.build_sidecar(out, {0: ([[1.0] + [0.0] * 15], [0.5])}, hidden_size=16, layer_count=4)

    def test_rejects_non_orthogonal_out_of_range_or_zero_strength_sidecars(self):
        bad_non_orth = steering.pack_safetensors({
            'layers.0.basis': ('F32', (2, 8), [1.0] + [0.0] * 7 + [1.0] + [0.0] * 7),
            'layers.0.strength': ('F32', (2,), [0.5, 0.5]),
        })
        p1 = self.root / 'non_orth.safetensors'
        p1.write_bytes(bad_non_orth)
        with self.assertRaisesRegex(ValueError, 'orthogonal'):
            steering.validate_sidecar(p1, hidden_size=8, layer_count=4)

        bad_strength = steering.pack_safetensors({
            'layers.0.basis': ('F32', (1, 8), [1.0] + [0.0] * 7),
            'layers.0.strength': ('F32', (1,), [2.5]),
        })
        p2 = self.root / 'bad_strength.safetensors'
        p2.write_bytes(bad_strength)
        with self.assertRaisesRegex(ValueError, 'strength'):
            steering.validate_sidecar(p2, hidden_size=8, layer_count=4)

        zero_eff = steering.pack_safetensors({
            'layers.0.basis': ('F32', (1, 8), [1.0] + [0.0] * 7),
            'layers.0.strength': ('F32', (1,), [0.0]),
        })
        p3 = self.root / 'zero.safetensors'
        p3.write_bytes(zero_eff)
        with self.assertRaisesRegex(ValueError, 'active positive-strength'):
            steering.validate_sidecar(p3, hidden_size=8, layer_count=4)

        bad_site = steering.pack_safetensors({
            'layers.0.basis': ('F32', (1, 8), [1.0] + [0.0] * 7),
            'layers.0.strength': ('F32', (1,), [0.5]),
        }, metadata={'format': 'flare-runtime-steering-v2', 'schema_version': '2', 'read_site': 'pre_o_proj'})
        p4 = self.root / 'pre_o.safetensors'
        p4.write_bytes(bad_site)
        with self.assertRaisesRegex(ValueError, 'post_o_proj'):
            steering.validate_sidecar(p4, hidden_size=8, layer_count=4)

        leading_zero = steering.pack_safetensors({
            'layers.01.basis': ('F32', (1, 8), [1.0] + [0.0] * 7),
            'layers.01.strength': ('F32', (1,), [0.5]),
        })
        p5 = self.root / 'leading_zero.safetensors'
        p5.write_bytes(leading_zero)
        with self.assertRaisesRegex(ValueError, 'unexpected steering tensor key'):
            steering.validate_sidecar(p5, hidden_size=8, layer_count=4)

        trailing = steering.pack_safetensors({
            'layers.0.basis': ('F32', (1, 8), [1.0] + [0.0] * 7),
            'layers.0.strength': ('F32', (1,), [0.5]),
        }) + b'\x00'
        p6 = self.root / 'trailing.safetensors'
        p6.write_bytes(trailing)
        with self.assertRaisesRegex(ValueError, 'trailing bytes'):
            steering.validate_sidecar(p6, hidden_size=8, layer_count=4)


if __name__ == '__main__':
    unittest.main()
