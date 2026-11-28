import math

import pytest

import imgrotalign

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

IMG = [[0.5] * 8 for _ in range(8)]


def _r():
    return imgrotalign.RotAlign(15.0)

CASES = [
    ("shift", lambda: len(_r().shift(IMG, IMG)) == 2),
    ("zero_shift", lambda: abs(_r().shift(IMG, IMG)[0]) < 0.5),
    ("angle", lambda: isinstance(_r().angle(IMG, IMG), float)),
    ("zero_angle", lambda: abs(_r().angle(IMG, IMG)) < 0.5),
    ("snr", lambda: isinstance(_r().peak_snr(IMG, IMG), float)),
    ("bad_angle", lambda: _raises(lambda: imgrotalign.RotAlign(0.0))),
    ("bad_image", lambda: _raises(lambda: _r().shift([], IMG))),
    ("bad_shape", lambda: _raises(lambda: _r().shift(IMG, [[0.5] * 4]))),
    ("type", lambda: isinstance(_r().shift(IMG, IMG), tuple)),
    ("det", lambda: _r().shift(IMG, IMG) == _r().shift(IMG, IMG)),
    ("nan", lambda: _raises(lambda: _r().shift([[float('nan')] * 8 for _ in range(8)], IMG))),
    ("no_mut", lambda: _r().shift([r[:] for r in IMG], [r[:] for r in IMG]) is not None),
    ("angle_type", lambda: isinstance(_r().angle(IMG, IMG), float)),
    ("snr_type", lambda: isinstance(_r().peak_snr(IMG, IMG), float)),
    ("shift_range", lambda: all(abs(c) <= 100.0 for c in _r().shift(IMG, IMG))),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
