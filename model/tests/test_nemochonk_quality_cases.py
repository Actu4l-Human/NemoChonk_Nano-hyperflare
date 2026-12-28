from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from mmlu_cases import grader
from nemochonk_quality_cases import text_cases


class QualityCases(unittest.TestCase):
    def setUp(self):
        self.score = {case.key: case.score for case in text_cases()}

    def test_mmlu_uses_one_final_choice(self):
        correct = grader('C')
        for answer in ('Answer: B\n**Answer: C**\n', 'The answer is (C).', 'answer: c', '**Final Answer:** C'):
            self.assertTrue(correct(answer), answer)
        for answer in ('Answer: C or D', 'Answer: C\nActually, none of these.',
                       'Answer: C\nAnswer: D', 'I could answer C, but I am not sure.', 'C', '', None):
            self.assertFalse(correct(answer), answer)

    def test_short_answers_must_stand_alone(self):
        self.assertTrue(self.score['minimum'](' -7\n'))
        self.assertFalse(self.score['minimum']('7'))
        self.assertTrue(self.score['signal']('SIGTERM'))
        self.assertFalse(self.score['signal']('SIGTERM or SIGKILL'))
        self.assertTrue(self.score['race']('UNKNOWN'))
        self.assertFalse(self.score['race']('UNKNOWN, maybe Theo'))
        for score in self.score.values():
            self.assertFalse(score('  '))

    def test_equivalent_expressions(self):
        solutions = {
            'pages': '-(-x // y)',
            'dial': '(x + y + 36) % 12',
            'digit': 'x % (y*y) // y',
            'series': '(x+x+y-1)*y//2',
            'blend': 'x + (y-x+2)//4',
            'diagonal': '(x+y)*(x+y+1)//2+x',
            'rental': 'y*x - x*(y//3)',
            'rotate': '3 - x + y * 4',
        }
        for key, expression in solutions.items():
            with self.subTest(key=key):
                self.assertTrue(self.score[key](expression))

    def test_boundary_errors(self):
        self.assertFalse(self.score['pages']('x // y + 1'))
        self.assertFalse(self.score['blend']('(3*x+y+1)//4'))
        self.assertFalse(self.score['series']('x*y + (y-1)//2*y'))
        self.assertFalse(self.score['rotate']('4*y + x'))

    def test_unsafe_or_undefined_expressions_fail_closed(self):
        for suffix in (' + __import__("os")', ' + 0*(x(y))', ' + 0*(2**999999999)',
                       ' + 0/(y+1)', ' + 0//(x-65)', ' + 0%0', ' # comment', '\x00',
                       ' + ' + '-' * 5000 + '0', ' + ('):
            with self.subTest(suffix=suffix[:30]):
                self.assertFalse(self.score['pages']('(x+y-1)//y' + suffix))
