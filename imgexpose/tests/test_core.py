import math

import pytest

import imgexpose

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

C = (0.2, 0.4, 0.6)


def _e():
    return imgexpose.Expose(1.0, True)

CASES = [
    ("gain", lambda: abs(_e().gain() - 2.0) < 1e-9),
    ("apply", lambda: isinstance(_e().apply(C), tuple)),
    ("zero", lambda: all(abs(a - b) < 1e-12 for a, b in zip(imgexpose.Expose(0.0, True).apply(C), C))),
    ("bounded", lambda: all(0.0 <= v <= 1.0 for v in _e().apply((1.0, 1.0, 1.0)))),
    ("hue", lambda: _e().hue_delta(C) <= 1.0),
    ("linear", lambda: abs(_e().to_linear(1.0) - 1.0) < 1e-12),
    ("bad_ev", lambda: _raises(lambda: imgexpose.Expose(float('nan'), True))),
    ("bad_rgb", lambda: _raises(lambda: _e().apply((0.2, 0.4)))),
    ("bad_channel", lambda: _raises(lambda: _e().apply((1.5, 0.0, 0.0)))),
    ("type", lambda: isinstance(_e().apply(C), tuple)),
    ("det", lambda: _e().apply(C) == _e().apply(C)),
    ("nan", lambda: _raises(lambda: _e().apply((float('nan'), 0.0, 0.0)))),
    ("no_mut", lambda: _e().apply(C) is not None),
    ("gain_type", lambda: isinstance(_e().gain(), float)),
    ("hue_type", lambda: isinstance(_e().hue_delta(C), float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
