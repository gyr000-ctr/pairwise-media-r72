"""imgsaturation 核心实现：Lab 色度缩放 + 色域钳制（仅标准库）。

流程：sRGB -> 线性 RGB -> XYZ(D65) -> CIE Lab；在 Lab 空间将
chroma（a、b 分量）乘以饱和度 s，保持 L 不变；若结果超出 sRGB
色域，则沿等色相方向（a、b 等比例）二分回压至色域边界。
"""

import math

__all__ = ["Saturation", "InvalidSaturationError"]

# 线性 RGB <-> XYZ（sRGB 精确矩阵，IEC 61966-2-1）
_M_RGB2XYZ = (
    (0.41239079926595934, 0.357584339383878, 0.1804807884018343),
    (0.21263900587151027, 0.715168678767756, 0.07219231536073371),
    (0.01933081871559182, 0.119194779794626, 0.9505321522496607),
)
_M_XYZ2RGB = (
    (3.2409699419045226, -1.537383177570094, -0.4986107602930034),
    (-0.9692436362808796, 1.8759675015077202, 0.04155505740717559),
    (0.05563007969699366, -0.20397695888897652, 1.0569715142428786),
)

# D65 白点取前向矩阵行和（即 (1,1,1) 的 XYZ），
# 保证灰度颜色在 RGB->XYZ->Lab 往返中 a、b 精确为 0
_XN = _M_RGB2XYZ[0][0] + _M_RGB2XYZ[0][1] + _M_RGB2XYZ[0][2]
_YN = _M_RGB2XYZ[1][0] + _M_RGB2XYZ[1][1] + _M_RGB2XYZ[1][2]
_ZN = _M_RGB2XYZ[2][0] + _M_RGB2XYZ[2][1] + _M_RGB2XYZ[2][2]

_DELTA = 6.0 / 29.0
_DELTA3 = _DELTA ** 3
_3D2 = 3.0 * _DELTA * _DELTA
_4_29 = 4.0 / 29.0

_GAMUT_EPS = 1e-12


class InvalidSaturationError(ValueError):
    """饱和度参数非法（用于与 RGB 输入非法的普通 ValueError 相区分）。"""


def _srgb_to_linear(c):
    if c <= 0.04045:
        return c / 12.92
    return ((c + 0.055) / 1.055) ** 2.4


def _linear_to_srgb(c):
    if c <= 0.0031308:
        return 12.92 * c
    return 1.055 * (c ** (1.0 / 2.4)) - 0.055


def _f(t):
    if t > _DELTA3:
        return t ** (1.0 / 3.0)
    return t / _3D2 + _4_29


def _f_inv(t):
    if t > _DELTA:
        return t * t * t
    return _3D2 * (t - _4_29)


def _rgb_to_lab(r, g, b):
    r = _srgb_to_linear(r)
    g = _srgb_to_linear(g)
    b = _srgb_to_linear(b)
    x = _M_RGB2XYZ[0][0] * r + _M_RGB2XYZ[0][1] * g + _M_RGB2XYZ[0][2] * b
    y = _M_RGB2XYZ[1][0] * r + _M_RGB2XYZ[1][1] * g + _M_RGB2XYZ[1][2] * b
    z = _M_RGB2XYZ[2][0] * r + _M_RGB2XYZ[2][1] * g + _M_RGB2XYZ[2][2] * b
    fx = _f(x / _XN)
    fy = _f(y / _YN)
    fz = _f(z / _ZN)
    return (116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz))


def _lab_to_rgb(L, a, b):
    fy = (L + 16.0) / 116.0
    fx = fy + a / 500.0
    fz = fy - b / 200.0
    x = _XN * _f_inv(fx)
    y = _YN * _f_inv(fy)
    z = _ZN * _f_inv(fz)
    r = _M_XYZ2RGB[0][0] * x + _M_XYZ2RGB[0][1] * y + _M_XYZ2RGB[0][2] * z
    g = _M_XYZ2RGB[1][0] * x + _M_XYZ2RGB[1][1] * y + _M_XYZ2RGB[1][2] * z
    b_ = _M_XYZ2RGB[2][0] * x + _M_XYZ2RGB[2][1] * y + _M_XYZ2RGB[2][2] * z
    return (_linear_to_srgb(r), _linear_to_srgb(g), _linear_to_srgb(b_))


def _in_gamut(rgb):
    for v in rgb:
        if v < -_GAMUT_EPS or v > 1.0 + _GAMUT_EPS:
            return False
    return True


def _clamp01(v):
    if v < 0.0:
        return 0.0
    if v > 1.0:
        return 1.0
    return v


class Saturation:
    """基于 Lab 色度缩放的饱和度调整器。"""

    @staticmethod
    def _validate_rgb(rgb):
        try:
            n = len(rgb)
        except TypeError:
            raise ValueError(
                "rgb 必须是长度为 3 的 (r, g, b) 序列，得到 %r" % (rgb,)
            ) from None
        if n != 3:
            raise ValueError("rgb 必须包含 3 个分量，得到 %d 个" % n)
        out = []
        for v in rgb:
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise ValueError("rgb 分量必须是实数，得到 %r" % (v,))
            v = float(v)
            if not math.isfinite(v):
                raise ValueError("rgb 分量必须是有限值，得到 %r" % (v,))
            if v < 0.0 or v > 1.0:
                raise ValueError("rgb 分量必须位于 [0, 1]，得到 %r" % (v,))
            out.append(v)
        return out[0], out[1], out[2]

    @staticmethod
    def _validate_s(s):
        if isinstance(s, bool) or not isinstance(s, (int, float)):
            raise InvalidSaturationError("饱和度 s 必须是实数，得到 %r" % (s,))
        s = float(s)
        if not math.isfinite(s):
            raise InvalidSaturationError("饱和度 s 必须是有限值，得到 %r" % (s,))
        if s < 0.0:
            raise InvalidSaturationError("饱和度 s 必须 >= 0，得到 %r" % (s,))
        return s

    def to_lab(self, rgb):
        """sRGB（0..1 三元组）-> CIE Lab 三元组。"""
        r, g, b = self._validate_rgb(rgb)
        return _rgb_to_lab(r, g, b)

    def apply(self, rgb, s):
        """调整饱和度：Lab 空间 chroma 乘以 s，超色域时等色相回压。"""
        r, g, b = self._validate_rgb(rgb)
        s = self._validate_s(s)
        if s == 1.0:
            return (r, g, b)
        L, a, bb = _rgb_to_lab(r, g, b)
        a *= s
        bb *= s
        out = _lab_to_rgb(L, a, bb)
        if not _in_gamut(out):
            # 沿等色相射线（a、b 等比例缩放）二分回压到色域边界
            lo, hi = 0.0, 1.0
            for _ in range(60):
                mid = 0.5 * (lo + hi)
                if _in_gamut(_lab_to_rgb(L, a * mid, bb * mid)):
                    lo = mid
                else:
                    hi = mid
            out = _lab_to_rgb(L, a * lo, bb * lo)
        return (_clamp01(out[0]), _clamp01(out[1]), _clamp01(out[2]))

    def hue_delta(self, rgb, s):
        """apply 前后 Lab 色相角之差（度，0..180）。"""
        L, a, b = self.to_lab(rgb)
        _, a2, b2 = _rgb_to_lab(*self.apply(rgb, s))
        if a * a + b * b < 1e-18 and a2 * a2 + b2 * b2 < 1e-18:
            return 0.0
        h1 = math.degrees(math.atan2(b, a))
        h2 = math.degrees(math.atan2(b2, a2))
        d = abs(h1 - h2) % 360.0
        if d > 180.0:
            d = 360.0 - d
        return float(d)

    def apply_batch(self, pixels, s):
        """批量处理像素（可迭代的三元组），带缓存以加速重复颜色。"""
        s = self._validate_s(s)
        cache = {}
        result = []
        append = result.append
        for px in pixels:
            key = (px[0], px[1], px[2])
            v = cache.get(key)
            if v is None:
                v = self.apply(key, s)
                cache[key] = v
            append(v)
        return result
