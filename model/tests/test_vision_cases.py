from io import BytesIO
from itertools import islice
from pathlib import Path
import sys
import tempfile
import unittest

try:
    from PIL import Image
except ImportError:  # model/requirements/eval.txt is installed by model/ci.sh, not by the offline core check
    raise unittest.SkipTest('pillow is not installed (model/requirements/eval.txt)')

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from vision_cases import vision_cases


class VisionCases(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_color_scores_match_pixels_and_reject_extra_words(self):
        cases = list(islice(vision_cases(self.root), 4))
        for case, name in zip(cases, ('blue', 'red', 'green', 'yellow'), strict=True):
            with self.subTest(name=name), Image.open(BytesIO(case.image)) as image:
                expected = Image.new('RGB', (384, 384), name)
                self.assertEqual((image.mode, image.size, image.tobytes()),
                                 (expected.mode, expected.size, expected.tobytes()))
                self.assertTrue(case.score(f'  {name.upper()}\n'))
                self.assertFalse(case.score(f'{name}.'))
                self.assertFalse(case.score(f'It is {name}'))
                self.assertFalse(case.score(''))

    def test_serial_requires_the_exact_identifier(self):
        case = next(c for c in vision_cases(self.root) if c.key == 'ocr_label')
        self.assertTrue(case.score('TK-7439\n'))
        for wrong in ('TK7439', 'tk-7439', 'HC-3652', 'Serial: TK-7439', 'TK-7439 or HC-3652', ' '):
            self.assertFalse(case.score(wrong), wrong)

    def test_corrupt_cache_is_rejected_before_decoding(self):
        cache = self.root / 'photos'
        cache.mkdir()
        (cache / 'chelsea.png').write_bytes(b'corrupt')
        with self.assertRaisesRegex(ValueError, 'SHA256 mismatch'):
            list(vision_cases(self.root))
