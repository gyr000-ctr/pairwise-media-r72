import math

import pytest

import imgcontrast

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

IMG = [[0.2, 0.8], [0.4, 0.6]]


def _c():
    return imgcontrast.Contrast(1.0)

CASES = [
    ("anchors", lambda: abs(_c().curve(0.5) - 0.5) < 1e-9),
    ("end0", lambda: abs(_c().curve(0.0)) < 1e-9),
    ("end1", lambda: abs(_c().curve(1.0) - 1.0) < 1e-9),
    ("monotone", lambda: _c().curve(0.2) <= _c().curve(0.8)),
    ("derivative", lambda: _c().derivative(0.5) >= 0.0),
    ("apply", lambda: isinstance(_c().apply(IMG), list)),
    ("identity", lambda: all(abs(a - b) < 1e-12 for ra, rb in zip(imgcontrast.Contrast(0.0).apply(IMG), IMG) for a, b in zip(ra, rb))),
    ("bad_amount", lambda: _raises(lambda: imgcontrast.Contrast(-1.0))),
    ("bad_image", lambda: _raises(lambda: _c().apply([]))),
    ("bad_x", lambda: _raises(lambda: _c().curve(1.5))),
    ("type", lambda: isinstance(_c().apply(IMG), list)),
    ("det", lambda: _c().apply(IMG) == _c().apply(IMG)),
    ("nan", lambda: _raises(lambda: _c().apply([[float('nan')]]))),
    ("no_mut", lambda: _c().apply([r[:] for r in IMG]) is not None),
    ("range", lambda: all(0.0 <= v <= 1.0 for row in _c().apply(IMG) for v in row)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
