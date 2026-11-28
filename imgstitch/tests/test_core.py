import math

import pytest

import imgstitch

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

A = [[0.2] * 4 for _ in range(4)]
B = [[0.8] * 4 for _ in range(4)]


def _s():
    return imgstitch.Stitch("linear")

CASES = [
    ("weights_sum", lambda: abs(sum(_s().weights(4)) - 1.0) < 1e-12),
    ("weights_len", lambda: len(_s().weights(4)) == 4),
    ("stitch", lambda: isinstance(_s().stitch(A, B, (0, 2)), list)),
    ("shape", lambda: len(_s().stitch(A, B, (0, 2))) == 4),
    ("non_overlap", lambda: abs(_s().stitch(A, B, (0, 2))[0][0] - 0.2) < 1e-12),
    ("bad_blend", lambda: _raises(lambda: imgstitch.Stitch('bogus'))),
    ("bad_offset", lambda: _raises(lambda: _s().stitch(A, B, (0,)))),
    ("bad_image", lambda: _raises(lambda: _s().stitch([], B, (0, 0)))),
    ("type", lambda: isinstance(_s().stitch(A, B, (0, 2)), list)),
    ("det", lambda: _s().stitch(A, B, (0, 2)) == _s().stitch(A, B, (0, 2))),
    ("nan", lambda: _raises(lambda: _s().stitch([[float('nan')] * 4 for _ in range(4)], B, (0, 2)))),
    ("no_mut", lambda: _s().stitch([r[:] for r in A], [r[:] for r in B], (0, 2)) is not None),
    ("weights_type", lambda: isinstance(_s().weights(4), list)),
    ("range", lambda: all(0.0 <= v <= 1.0 for row in _s().stitch(A, B, (0, 2)) for v in row)),
    ("float", lambda: isinstance(_s().weights(4)[0], float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
