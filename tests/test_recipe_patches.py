from pathlib import Path
import shutil
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import bench
import recipe_patches as rp
import stack


class RecipePatches(unittest.TestCase):
    def test_stock_and_greedy_digests_preserve_existing_core_markers(self):
        self.assertEqual(rp.patch_digest(), b'')
        self.assertEqual(rp.patch_digest(greedy=True), b'mistral5:top_k=1')
        base = rp.patch_digest(gb10=True)
        greedy_gb10 = rp.patch_digest(greedy=True, gb10=True)
        self.assertEqual(len({b'', rp.patch_digest(greedy=True), base, greedy_gb10}), 4)
        for bad_level in ('v2', 0, 1):
            with self.subTest(bad_level=bad_level), self.assertRaises(ValueError):
                rp.patch_digest(gb10=bad_level)  # type: ignore[arg-type]
        original = rp.GB10_PATCHES
        try:
            rp.GB10_PATCHES = (*original[:-1], (original[-1][0], original[-1][1], original[-1][2] + '\n'))
            self.assertNotEqual(rp.patch_digest(gb10=True), base)
        finally:
            rp.GB10_PATCHES = original

    def test_slim_digest_is_separate_and_tracks_the_overlay_file(self):
        gb10 = rp.patch_digest(gb10=True)
        slim = rp.patch_digest(gb10=True, slim=True)
        self.assertTrue(slim.startswith(gb10))
        self.assertNotEqual(slim, gb10)
        self.assertNotEqual(rp.patch_digest(slim=True), b'')
        with tempfile.TemporaryDirectory() as temp:
            changed = Path(temp) / 'slim_bf16.py'
            changed.write_bytes(rp.SLIM_FILES['components/slim_bf16.py'].read_bytes() + b'\n')
            original = dict(rp.SLIM_FILES)
            try:
                rp.SLIM_FILES['components/slim_bf16.py'] = changed
                self.assertNotEqual(rp.patch_digest(gb10=True, slim=True), slim)
            finally:
                rp.SLIM_FILES.clear()
                rp.SLIM_FILES.update(original)

    def test_apply_patches_fails_closed_on_missing_or_duplicate_anchor(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            target = root / 'recipes/mistral5'
            target.mkdir(parents=True)
            (target / 'recipe.py').write_text('no matching sampling defaults\n', encoding='utf-8')
            with self.assertRaises(ValueError):
                rp.apply_patches(root, greedy=True)
            _, anchor, _ = rp.GREEDY_PATCH
            (target / 'recipe.py').write_text(f'{anchor}\n{anchor}\n', encoding='utf-8')
            with self.assertRaises(ValueError):
                rp.apply_patches(root, greedy=True)

    def test_apply_patches_compiles_cleanly_on_pinned_recipe_tree_when_present(self):
        pinned = stack.ROOT / '.work/gb10/build' / stack.BUILD_ID / 'recipes/hyperflare_recipes'
        if not pinned.is_dir():
            self.skipTest('private pinned recipe build not present')
        with tempfile.TemporaryDirectory() as temp:
            copy = Path(temp) / 'hyperflare_recipes'
            shutil.copytree(pinned, copy, ignore=shutil.ignore_patterns('__pycache__'))
            rp.apply_patches(copy, greedy=True, gb10=True, slim=True)
            changed = {path for path, _, _ in rp.selected_patches(greedy=True, gb10=True, slim=True)}
            for rel_path in changed | set(rp.SLIM_FILES):
                source = (copy / rel_path).read_text(encoding='utf-8')
                compile(source, str(copy / rel_path), 'exec')
            with self.assertRaises(ValueError):
                rp.apply_patches(copy, slim=True)

    def test_single_step_zero_predicted_ms_timings_are_accepted(self):
        reply = {
            'timings': {
                'cache_n': 1024,
                'prompt_n': 12,
                'prompt_ms': 18.5,
                'predicted_n': 3,
                'predicted_ms': 0.0,
                'predicted_per_second': 0.0,
                'draft_n': 3,
                'draft_n_accepted': 2,
            },
            'usage': {
                'prompt_tokens': 1036,
                'completion_tokens': 3,
                'prompt_tokens_details': {'cached_tokens': 1024},
                'completion_tokens_details': {'reasoning_tokens': 0},
            },
        }
        parsed = bench.metrics(reply)
        self.assertEqual(parsed['prompt_tokens'], 1036)
        self.assertNotIn('decode_tps', parsed)
        self.assertEqual(parsed['reasoning_tokens'], 0)
