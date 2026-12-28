import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import textwrap
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'model/scripts'))
import build_recipe_patches as brp

RECIPES = os.environ.get('NEMOCHONK_RECIPES')
CHECKPOINT = json.loads((ROOT / 'model/checkpoint.json').read_text(encoding='utf-8'))


def pinned_revision():
    if (ROOT / 'model/stack.json').is_file():
        return brp.pinned_revision()
    return brp.git(Path(RECIPES), 'rev-parse', 'HEAD').strip()


def added_file(patch: str, path: str) -> str:
    """Content of a file the patch creates."""
    section = patch.split(f'diff --git a/{path} b/{path}\n', 1)[1].split('\ndiff --git ', 1)[0]
    lines = section.split('\n@@ ', 1)[1].split('\n')[1:]
    return ''.join(line[1:] + '\n' for line in lines if line.startswith('+'))


class RecipePatches(unittest.TestCase):
    def test_transforms_fail_closed_on_missing_or_duplicate_anchor(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            target = root / 'recipes/mistral5'
            target.mkdir(parents=True)
            (target / 'recipe.py').write_text('no matching sampling defaults\n', encoding='utf-8')
            with self.assertRaises(ValueError):
                brp.apply_transforms(root, (brp.GREEDY_PATCH,))
            _, anchor, _ = brp.GREEDY_PATCH
            (target / 'recipe.py').write_text(f'{anchor}\n{anchor}\n', encoding='utf-8')
            with self.assertRaises(ValueError):
                brp.apply_transforms(root, (brp.GREEDY_PATCH,))
            (root / 'components').mkdir()
            (root / 'components/slim_bf16.py').write_text('', encoding='utf-8')
            with self.assertRaises(ValueError):
                brp.apply_transforms(root, (), brp.SLIM_FILES)
        with self.assertRaises(ValueError):
            brp.selected_patches(slim=True)

    def test_slim_patch_adds_the_overlay_file_verbatim(self):
        patch = brp.patch_path('slim').read_text(encoding='utf-8')
        for rel_path, source in brp.SLIM_FILES.items():
            path = f'{brp.PACKAGE}/{rel_path}'
            self.assertIn(f'diff --git a/{path} b/{path}\nnew file mode 100644\n', patch)
            self.assertEqual(added_file(patch, path), source.read_text(encoding='utf-8'))

    def test_heretic_patch_declares_the_pinned_checkpoint(self):
        patch = brp.patch_path('heretic').read_text(encoding='utf-8')
        stored = sum(size for name, (size, _) in CHECKPOINT['files'].items() if name.endswith('.safetensors'))
        for line in ('_nano_checkpoint("nemochonk-heretic")', f'repository="{CHECKPOINT["repository"]}"',
                     f'revision="{CHECKPOINT["revision"]}"', f'stored_bytes={stored:_}',
                     f'served_model_name="{CHECKPOINT["repository"].split("/")[1]}"'):
            self.assertIn(f'\n+            {line},\n', patch)
        with self.assertRaises(ValueError):
            brp.heretic_patches({**CHECKPOINT, 'revision': 'main'})

    def test_every_variant_starts_with_heretic_and_stacks_in_generation_order(self):
        for variant, names in brp.VARIANTS.items():
            with self.subTest(variant=variant):
                self.assertEqual(names[0], 'heretic')
                for index, name in enumerate(names):
                    base = brp.PATCHES[name]
                    self.assertLessEqual(len(base), index)
                    self.assertEqual(names[:len(base)], base)

    @unittest.skipUnless((ROOT / 'model/stack.json').is_file(), 'model/stack.json not present')
    def test_stack_json_variants_are_the_verified_stacks(self):
        stack = json.loads((ROOT / 'model/stack.json').read_text(encoding='utf-8'))
        expected = {variant: brp.variant_patches(variant) for variant in brp.VARIANTS}
        self.assertEqual(stack['exporter']['variants'], expected)


@unittest.skipUnless(RECIPES, 'set NEMOCHONK_RECIPES to a hyperflare-recipes clone with the pinned commit')
class PinnedRecipes(unittest.TestCase):
    def test_committed_patches_reproduce_the_transforms_for_every_variant(self):
        brp.verify(Path(RECIPES), pinned_revision(), CHECKPOINT, brp.committed())

    def test_regenerated_patches_equal_the_committed_patches(self):
        self.assertEqual(brp.generate(Path(RECIPES), pinned_revision(), CHECKPOINT), brp.committed())

    def test_patched_sources_compile_and_slim_does_not_apply_twice(self):
        committed = brp.committed()
        with tempfile.TemporaryDirectory() as temp:
            clean = brp.checkout(Path(RECIPES), pinned_revision(), Path(temp) / 'clean')
            tree = brp.checkout(Path(RECIPES), pinned_revision(), Path(temp) / 'tree')
            for name in brp.VARIANTS['gb10-slim-greedy']:
                brp.apply_patch(tree, committed[name])
            changed = brp.differences(clean, tree)
            self.assertIn(f'{brp.PACKAGE}/components/slim_bf16.py', changed)
            for rel_path in changed:
                compile((tree / rel_path).read_text(encoding='utf-8'), str(tree / rel_path), 'exec')
            with self.assertRaises(ValueError):
                brp.apply_patch(tree, committed['slim'])

    @unittest.skipUnless(importlib.util.find_spec('ignition'), 'needs the exporter environment (ignition)')
    def test_stock_ignition_resolves_the_heretic_alias(self):
        with tempfile.TemporaryDirectory() as temp:
            tree = brp.checkout(Path(RECIPES), pinned_revision(), Path(temp) / 'tree')
            brp.apply_patch(tree, brp.committed()['heretic'])
            probe = textwrap.dedent('''
                import json
                from hyperflare_recipes.recipes.mistral5.recipe import RECIPE
                from ignition.cli.config import Configuration
                from ignition.cli.preparation import resolve_model
                model = resolve_model(Configuration.load(None), 'nemochonk-heretic', recipes=(RECIPE,))
                c = model.checkpoint
                print(json.dumps([c.repository, c.revision, c.stored_bytes, RECIPE.served_name(c)]))
            ''')
            env = {**os.environ, 'PYTHONPATH': str(tree), 'HF_HUB_OFFLINE': '1'}
            out = subprocess.run([sys.executable, '-B', '-c', probe], env=env, text=True,
                                 capture_output=True, check=True).stdout
        stored = sum(size for name, (size, _) in CHECKPOINT['files'].items() if name.endswith('.safetensors'))
        self.assertEqual(json.loads(out.splitlines()[-1]),
                         [CHECKPOINT['repository'], CHECKPOINT['revision'], stored,
                          CHECKPOINT['repository'].split('/')[1]])


if __name__ == '__main__':
    unittest.main()
