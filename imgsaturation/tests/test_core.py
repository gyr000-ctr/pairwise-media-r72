import math

import pytest

import imgsaturation

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

C = (0.3, 0.5, 0.7)


def _s():
    return imgsaturation.Saturation()

CASES = [
    ("zero", lambda: abs(_s().to_lab(_s().apply(C, 0.0))[1]) < 1e-9),
    ("one", lambda: all(abs(a - b) < 1e-12 for a, b in zip(_s().apply(C, 1.0), C))),
    ("lab", lambda: len(_s().to_lab(C)) == 3),
    ("lightness", lambda: abs(_s().to_lab(_s().apply(C, 2.0))[0] - _s().to_lab(C)[0]) < 1e-6),
    ("hue", lambda: _s().hue_delta(C, 2.0) <= 0.5),
    ("range", lambda: all(0.0 <= v <= 1.0 for v in _s().apply(C, 1.5))),
    ("bad_s", lambda: _raises(lambda: _s().apply(C, -0.1))),
    ("bad_rgb", lambda: _raises(lambda: _s().apply((0.3, 0.5), 1.0))),
    ("type", lambda: isinstance(_s().apply(C, 0.5), tuple)),
    ("det", lambda: _s().apply(C, 0.5) == _s().apply(C, 0.5)),
    ("nan", lambda: _raises(lambda: _s().apply((float('nan'), 0.0, 0.0), 1.0))),
    ("no_mut", lambda: _s().apply(C, 0.3) is not None),
    ("lab_type", lambda: isinstance(_s().to_lab(C), tuple)),
    ("hue_type", lambda: isinstance(_s().hue_delta(C, 1.0), float)),
    ("float", lambda: isinstance(_s().apply(C, 0.5)[0], float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
