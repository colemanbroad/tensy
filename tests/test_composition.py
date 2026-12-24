"""Fast sample of the same programs run by 'just composition'."""
import unittest

from tests.composition import check
from tests.programs import generate, matrix
from tensy import jaxshim


class TestComposition(unittest.TestCase):
    def test_combinations(self):
        # Include all five features together regardless of the random draws.
        programs = [list(matrix())[-1], *(generate(seed) for seed in range(10))]
        with jaxshim.installed():
            for program in programs:
                with self.subTest(program=program):
                    check(program)
