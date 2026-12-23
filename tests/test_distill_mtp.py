from array import array
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import distill_mtp


def _make_safetensors(specs):
    header = {}
    blobs = []
    offset = 0
    for name in sorted(specs):
        dtype, shape, fill = specs[name]
        count = 1
        for d in shape:
            count *= d
        if dtype == 'F32':
            arr = array('f', [float(fill)] * count)
            raw = arr.tobytes()
        elif dtype == 'BF16':
            word = struct.unpack('<I', struct.pack('<f', float(fill)))[0] >> 16
            arr = array('H', [word] * count)
            raw = arr.tobytes()
        else:
            raw = bytes([int(fill) & 0xFF]) * count
        header[name] = {'dtype': dtype, 'shape': list(shape), 'data_offsets': [offset, offset + len(raw)]}
        blobs.append(raw)
        offset += len(raw)
    enc = json.dumps(header, separators=(',', ':')).encode('utf-8')
    enc += b' ' * ((-len(enc)) % 8)
    return struct.pack('<Q', len(enc)) + enc + b''.join(blobs)


class DistillMtpTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_validates_complete_global_kv_tap_and_bf16_mtp_overlay(self):
        specs = {'mtp_norm.weight': ('BF16', (3072,), 1.0)}
        for key, shape in distill_mtp.GLOBAL_KV_TAP_SHAPES.items():
            dtype = 'F32' if key.endswith(('in_norm.weight', 'q_norm.weight', 'attn_sink')) else 'BF16'
            specs[key] = (dtype, shape, 0.25)
        path = self.root / 'overlay.safetensors'
        path.write_bytes(_make_safetensors(specs))
        info = distill_mtp.validate_overlay(path)
        self.assertTrue(info['has_global_kv_tap'])
        self.assertEqual(info['num_tensors'], 8)

    def test_rejects_non_mtp_or_incomplete_global_kv_tap_or_unpaired_scales(self):
        p_non = self.root / 'non_mtp.safetensors'
        p_non.write_bytes(_make_safetensors({'layers.0.attention_norm.weight': ('BF16', (4096,), 1.0)}))
        with self.assertRaisesRegex(ValueError, 'non-MTP'):
            distill_mtp.validate_overlay(p_non)

        p_inc = self.root / 'incomplete_gkv.safetensors'
        p_inc.write_bytes(_make_safetensors({
            'mtp_layers.0.global_kv_tap.in_norm.weight': ('F32', (4096,), 1.0),
        }))
        with self.assertRaisesRegex(ValueError, 'Incomplete GlobalKVTap'):
            distill_mtp.validate_overlay(p_inc)

        p_scale = self.root / 'missing_scale.safetensors'
        p_scale.write_bytes(_make_safetensors({
            'mtp_linear.weight': ('BF16', (3072, 6144), 0.1),
        }))
        with self.assertRaisesRegex(ValueError, 'qscale_weight'):
            distill_mtp.validate_overlay(p_scale)

    def test_rejects_wrong_shape_or_nonfinite_values(self):
        p_shape = self.root / 'bad_shape.safetensors'
        p_shape.write_bytes(_make_safetensors({'mtp_norm.weight': ('BF16', (2048,), 1.0)}))
        with self.assertRaisesRegex(ValueError, 'expected BF16'):
            distill_mtp.validate_overlay(p_shape)

        p_nan = self.root / 'nan.safetensors'
        p_nan.write_bytes(_make_safetensors({'mtp_norm.weight': ('BF16', (3072,), float('nan'))}))
        with self.assertRaisesRegex(ValueError, 'NaN or Inf'):
            distill_mtp.validate_overlay(p_nan)

        p_rb = self.root / 'bad_rb.safetensors'
        p_rb.write_bytes(_make_safetensors({'mtp_layers.0.router_biases': ('BF16', (512,), 0.0)}))
        with self.assertRaisesRegex(ValueError, 'expected F32'):
            distill_mtp.validate_overlay(p_rb)

        p_exp = self.root / 'ok_expert.safetensors'
        p_exp.write_bytes(_make_safetensors({
            'mtp_layers.0.experts.0.w1.weight': ('U8', (4096, 384), 1),
            'mtp_layers.0.experts.0.w1.weight_scale': ('U8', (4096, 24), 127),
        }))
        self.assertEqual(distill_mtp.validate_overlay(p_exp)['num_tensors'], 2)


if __name__ == '__main__':
    unittest.main()
