import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import app_v2 as beam

EI = (1.0, 1.0)


def reactions(length, supports, loads):
    _, shear, result = beam.solve_beam(length, *EI, supports, loads)
    assert shear[-1] == pytest.approx(0.0, abs=1e-6)  # the diagram closes
    return [r["vertical"] for r in result]


def pin(x):
    return {"type": "pin", "x": x}


def test_simple_beam_uniform_load():
    assert reactions(20, [pin(0), pin(20)], [{"type": "udl", "w": -9.4, "a": 0, "b": 20}]) == pytest.approx([94, 94])


def test_point_and_partial_uniform_load():
    loads = [{"type": "point", "P": -30, "x": 2}, {"type": "udl", "w": -5, "a": 4, "b": 7.3}]
    right = (30 * 2 + 5 * 3.3 * 5.65) / 10
    assert reactions(10, [pin(0), pin(10)], loads) == pytest.approx([30 + 16.5 - right, right])


def test_two_equal_spans():
    # 3wL/8, 5wL/4, 3wL/8
    assert reactions(12, [pin(0), pin(6), pin(12)], [{"type": "udl", "w": -10, "a": 0, "b": 12}]) == pytest.approx([22.5, 75, 22.5])


def test_propped_cantilever():
    # fixed end 11P/16, prop 5P/16
    supports = [{"type": "fixed", "x": 0}, pin(8)]
    assert reactions(8, supports, [{"type": "point", "P": -16, "x": 4}]) == pytest.approx([11, 5])


def test_concrete_shear_is_the_same_beam_in_both_units():
    kip = beam.compute_phi_vc("Imperial", 0.75, 4000, 16, 22)
    assert kip == pytest.approx(2 * 0.75 * math.sqrt(4000) * 16 * 22 / 1000)
    kn = beam.compute_phi_vc("SI", 0.75, 4000 * 0.00689476, 16 * 25.4, 22 * 25.4)
    assert kn / 4.44822 == pytest.approx(kip, rel=0.03)
