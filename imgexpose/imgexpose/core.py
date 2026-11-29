"""imgexpose 核心 API：EV 曝光补偿（线性空间增益 + 保色相高光 roll-off）。

仅使用 Python 标准库。

处理管线（每像素）::

    sRGB(0..1) --decode--> 线性 RGB --gain=2**EV--> 线性 RGB
        --roll-off（三通道共用同一缩放，保持色度）--> 线性 RGB
        --encode--> sRGB(0..1)

色相保持：roll-off 把该像素的最大线性通道平滑压缩到 ``<1``，并对
R/G/B 施加同一个缩放因子。线性 RGB 三通道比例不变 => XYZ 三刺激值
整体等比缩放 => Lab 的 a、b 等比缩放 => Lab 色相角不变。

性能：图像路径的热循环内联了全部运算（无逐像素函数调用），
1,000,000 像素在 600 ms 预算内。
"""

import math

__all__ = ["Expose"]

# sRGB (IEC 61966-2-1) 分段函数
_SRGB_DECODE_MAX = 0.04045       # decode：线性段上界
_SRGB_ENCODE_MAX = 0.0031308     # encode：线性段上界
_SRGB_EXPO = 1.0 / 2.4
_DEFAULT_KNEE = 0.8              # 默认 roll-off 拐点（线性空间）

_SEQ = (tuple, list)
_TUPLE = tuple
_LIST = list
_FLOAT = float
_INT = int
_NUM = (int, float)


# --------------------------------------------------------------------- 校验
def _is_num(x):
    """真正的实数（``bool`` 是 ``int`` 子类，不算）。"""
    return isinstance(x, _NUM) and not isinstance(x, bool)


def _check_channel(x, index):
    """校验单通道：实数、有限、位于 [0, 1]；返回 float。

    类型错误 -> TypeError；数值错误 -> ValueError（可区分）。
    """
    if not _is_num(x):
        raise TypeError("channel %d must be a real number, got %s"
                        % (index, type(x).__name__))
    v = float(x)
    if not math.isfinite(v):
        raise ValueError("channel %d must be finite, got %r" % (index, v))
    if v < 0.0 or v > 1.0:
        raise ValueError("channel %d must be in [0, 1], got %r" % (index, v))
    return v


def _check_pixel(rgb):
    """校验一个像素（长度 3），返回三个 float。"""
    if not isinstance(rgb, _SEQ):
        raise TypeError("rgb must be a tuple or list of 3 numbers, got %s"
                        % type(rgb).__name__)
    if len(rgb) != 3:
        raise ValueError("rgb must have exactly 3 channels, got %d" % len(rgb))
    return (_check_channel(rgb[0], 0),
            _check_channel(rgb[1], 1),
            _check_channel(rgb[2], 2))


def _is_pixel(obj):
    """是否为「由 3 个实数组成的序列」（布尔/字符串等不算）。"""
    return (isinstance(obj, _SEQ) and len(obj) == 3
            and _is_num(obj[0]) and _is_num(obj[1]) and _is_num(obj[2]))


def _check_image_item(item):
    """图像元素（扁平模式）→ 已校验像素。"""
    if not isinstance(item, _SEQ):
        raise TypeError("each image pixel must be a tuple/list of 3 numbers, "
                        "got %s" % type(item).__name__)
    if len(item) != 3 or not all(_is_num(c) for c in item):
        raise ValueError("each image pixel must have 3 numeric channels")
    return _check_pixel(item)


# ------------------------------------------------------------- 标量换算 API
def _decode(c):
    """sRGB -> 线性（定义域 [0, 1]）。"""
    if c <= _SRGB_DECODE_MAX:
        return c / 12.92
    return ((c + 0.055) / 1.055) ** 2.4


def _encode(c):
    """线性 -> sRGB，夹到 [0, 1]。"""
    if c <= 0.0:
        return 0.0
    if c >= 1.0:
        return 1.0
    if c <= _SRGB_ENCODE_MAX:
        return 12.92 * c
    return 1.055 * c ** _SRGB_EXPO - 0.055


def _pixel_math(r, g, b, gain, knee, span, inv_span):
    """单像素核心运算（非线性快速路径，供单像素/标量 API 使用）。"""
    lr = r / 12.92 if r <= _SRGB_DECODE_MAX else ((r + 0.055) / 1.055) ** 2.4
    lg = g / 12.92 if g <= _SRGB_DECODE_MAX else ((g + 0.055) / 1.055) ** 2.4
    lb = b / 12.92 if b <= _SRGB_DECODE_MAX else ((b + 0.055) / 1.055) ** 2.4

    lr *= gain
    lg *= gain
    lb *= gain

    if knee is not None:
        m = lr if lr >= lg else lg
        if lb > m:
            m = lb
        if m > knee:
            s = knee + span * (1.0 - math.exp(-(m - knee) * inv_span))
            s /= m
            lr *= s
            lg *= s
            lb *= s
    else:
        # 无 roll-off：硬性等比限幅（仍保持色相且输出 <= 1）
        m = lr if lr >= lg else lg
        if lb > m:
            m = lb
        if m > 1.0:
            s = 1.0 / m
            lr *= s
            lg *= s
            lb *= s

    return (_encode(lr), _encode(lg), _encode(lb))


def _lab_hue_degrees(r, g, b):
    """线性 sRGB 的 CIELAB(D65) 色相角（度）。"""
    x = 0.4124564 * r + 0.3575761 * g + 0.1804375 * b
    y = 0.2126729 * r + 0.7151522 * g + 0.0721750 * b
    z = 0.0193339 * r + 0.1191920 * g + 0.9503041 * b

    xn = x / 0.95047
    yn = y / 1.0
    zn = z / 1.08883

    def f(t):
        return t ** (1.0 / 3.0) if t > 0.008856 else 7.787 * t + 16.0 / 116.0

    fx = f(xn)
    fy = f(yn)
    fz = f(zn)
    a = 500.0 * (fx - fy)      # Lab a*
    bb = 200.0 * (fy - fz)     # Lab b*
    return math.degrees(math.atan2(bb, a))


def _hue_at_reference(lin):
    """在统一亮度参考下测得的 Lab 色相角（度）。

    先把线性 RGB 等比缩放到最大通道 = 0.5 再转 Lab，使测量对整体亮度
    缩放严格不变（CIELAB 的 ``f`` 在近黑处有线性分支，直接比较绝对值
    会把亮度差误判成色相差）。纯黑返回 ``None``。
    """
    m = max(lin)
    if m <= 0.0:
        return None
    k = 0.5 / m
    return _lab_hue_degrees(lin[0] * k, lin[1] * k, lin[2] * k)


# ------------------------------------------------------------------- 主体
class Expose:
    """EV 曝光补偿。

    参数
    ----
    ev : float
        曝光补偿值（EV）；线性增益为 ``2 ** ev``。必须为有限实数。
    rolloff : bool | float | None
        - ``True``：启用平滑高光 roll-off，默认拐点 0.8（线性空间）；
        - ``(0, 1)`` 内的实数：启用 roll-off 并使用该拐点；
        - ``False`` / ``None``：不启用平滑压缩，改为等比硬限幅。
        两种模式都保证输出 ``<= 1`` 且保持色相。
    """

    def __init__(self, ev, rolloff):
        # ---- EV ----
        if isinstance(ev, bool) or not _is_num(ev):
            raise TypeError("ev must be a real number, got %s"
                            % type(ev).__name__)
        try:
            ev_f = float(ev)
        except OverflowError:
            raise ValueError("ev out of representable range: %r" % (ev,))
        if not math.isfinite(ev_f):
            raise ValueError("ev must be finite, got %r" % (ev_f,))
        try:
            gain = 2.0 ** ev_f
        except OverflowError:
            raise ValueError("ev out of representable range: %r" % (ev_f,))
        if not math.isfinite(gain):
            raise ValueError("ev out of representable range: %r" % (ev_f,))

        # ---- roll-off ----
        if rolloff is None or rolloff is False:
            knee = None
        elif rolloff is True:
            knee = _DEFAULT_KNEE
        elif _is_num(rolloff):
            knee = float(rolloff)
            if not (0.0 < knee < 1.0):
                raise ValueError("rolloff knee must be in (0, 1), got %r"
                                 % (knee,))
        else:
            raise TypeError("rolloff must be bool, float or None, got %s"
                            % type(rolloff).__name__)

        self._ev = ev_f
        self._gain = gain
        self._knee = knee
        if knee is None:
            self._span = 0.0
            self._inv_span = 0.0
        else:
            self._span = 1.0 - knee
            self._inv_span = 1.0 / self._span

    # ---------------------------------------------------------- 公开属性
    @property
    def ev(self):
        return self._ev

    def gain(self):
        """线性增益 ``2 ** ev``（float）。"""
        return self._gain

    # ---------------------------------------------------------- 线性换算
    def to_linear(self, value):
        """sRGB -> 线性。标量返回 float；像素返回 tuple。"""
        if _is_num(value):
            v = float(value)
            if not math.isfinite(v):
                raise ValueError("value must be finite")
            if v < 0.0 or v > 1.0:
                raise ValueError("value must be in [0, 1], got %r" % (v,))
            return _decode(v)
        r, g, b = _check_pixel(value)
        return (_decode(r), _decode(g), _decode(b))

    def to_srgb(self, value):
        """线性 -> sRGB（输出夹到 [0, 1]）。标量返回 float；像素返回 tuple。"""
        if _is_num(value):
            v = float(value)
            if not math.isfinite(v):
                raise ValueError("value must be finite")
            return _encode(v)
        if not isinstance(value, _SEQ) or len(value) != 3:
            raise ValueError("rgb must be a tuple/list of 3 numbers")
        out = []
        for i, c in enumerate(value):
            if not _is_num(c):
                raise TypeError("channel %d must be a real number" % i)
            v = float(c)
            if not math.isfinite(v):
                raise ValueError("channel %d must be finite" % i)
            out.append(_encode(v))
        return tuple(out)

    # -------------------------------------------------------------- 应用
    def apply(self, rgb):
        """应用曝光补偿。

        - 单像素 ``(r, g, b)`` / ``[r, g, b]``（sRGB，0..1）-> ``tuple``
        - 图像：像素序列（扁平）或「行的序列」（每行是像素序列）
          -> 与原结构一致的 ``list``（像素元素为 ``tuple``）

        非法输入可区分：类型错误抛 ``TypeError``，数值/结构错误抛
        ``ValueError``。
        """
        if not isinstance(rgb, _SEQ):
            raise TypeError("rgb must be a pixel or an image, got %s"
                            % type(rgb).__name__)
        if not rgb:
            raise ValueError("rgb must be a pixel or a non-empty image")
        if _is_pixel(rgb):
            r, g, b = _check_pixel(rgb)
            if self._gain == 1.0:
                # EV == 0 时的严格恒等（在 sRGB 空间直接返回）
                return (r, g, b)
            return _pixel_math(r, g, b, gain=self._gain,
                               knee=self._knee, span=self._span,
                               inv_span=self._inv_span)
        if len(rgb) == 3 and not any(isinstance(v, _SEQ) for v in rgb):
            # 长度 3 但不是合法像素（如 bool/None 通道）：按像素报错，
            # 使类型/数值错误可区分。
            _check_pixel(rgb)
        if all(_is_num(v) for v in rgb):
            # 一串数字但长度不是 3：这是「通道数不对的像素」
            raise ValueError("rgb must have exactly 3 channels, got %d"
                             % len(rgb))
        return self._apply_image(rgb)

    def hue_delta(self, rgb):
        """输入与输出在 CIELAB (D65) 空间的色相角差（度，0..180）。

        roll-off 只对线性 RGB 做等比缩放，因此色相（a*-b* 方向）不变。
        为消除「亮度不同导致 CIELAB 近黑线性分支误判」的测量伪差，
        输入/输出都先等比缩放到同一最大亮度再比较色相角。纯黑返回 0。
        """
        r, g, b = _check_pixel(rgb)
        if self._gain == 1.0:
            return 0.0
        out = _pixel_math(r, g, b, self._gain,
                          self._knee, self._span, self._inv_span)
        lin = (_decode(r), _decode(g), _decode(b))
        out_lin = (_decode(out[0]), _decode(out[1]), _decode(out[2]))
        h0 = _hue_at_reference(lin)
        h1 = _hue_at_reference(out_lin)
        if h0 is None or h1 is None:
            return 0.0
        return abs((h1 - h0 + 180.0) % 360.0 - 180.0)

    # ------------------------------------------------------------ internals
    def _apply_image(self, image):
        """图像：按首元素判断布局（扁平像素 / 行），交给对应的单遍热循环。"""
        if not image:
            return []

        first = image[0]
        if _is_pixel(first):
            rows = False
        elif isinstance(first, _SEQ):
            rows = True
        else:
            raise TypeError("each image element must be a pixel or a row, "
                            "got %s" % type(first).__name__)

        gain = self._gain
        knee = self._knee
        span = self._span
        inv_span = self._inv_span
        if gain == 1.0:
            # EV == 0：严格恒等（仍校验结构与通道合法性）
            return _identity_image(image, rows)
        if rows:
            return _transform_rows(image, gain, knee, span, inv_span)
        return _transform_pixels(image, gain, knee, span, inv_span)


def _identity_image(image, rows):
    """EV == 0：逐像素严格恒等（相对输入 0 误差），只做合法性校验。"""
    result = []
    append = result.append
    if not rows:
        for item in image:
            _check_image_item(item)
            tp = type(item)
            append(item if tp is _TUPLE else (item[0], item[1], item[2]))
        return result
    for row in image:
        if not isinstance(row, _SEQ):
            raise TypeError("each image row must be a tuple/list of pixels, "
                            "got %s" % type(row).__name__)
        out = []
        out_append = out.append
        for item in row:
            _check_image_item(item)
            tp = type(item)
            out_append(item if tp is _TUPLE
                       else (item[0], item[1], item[2]))
        append(out)
    return result


def _transform_rows(image, gain, knee, span, inv_span):
    """行的序列：单遍处理，热循环内联全部运算。"""
    exp = math.exp
    lo = _SRGB_DECODE_MAX
    hi = _SRGB_ENCODE_MAX
    expo = _SRGB_EXPO
    result = []
    append = result.append
    for row in image:
        if not isinstance(row, _SEQ):
            raise TypeError("each image row must be a tuple/list of pixels, "
                            "got %s" % type(row).__name__)
        out = []
        out_append = out.append
        for p in row:
            tp = type(p)
            if (tp is _TUPLE or tp is _LIST) and len(p) == 3:
                r = p[0]
                g = p[1]
                b = p[2]
                tr = type(r)
                if (tr is _FLOAT or tr is _INT) \
                        and (type(g) is _FLOAT or type(g) is _INT) \
                        and (type(b) is _FLOAT or type(b) is _INT) \
                        and 0.0 <= r <= 1.0 and 0.0 <= g <= 1.0 \
                        and 0.0 <= b <= 1.0:
                    pass
                else:
                    r, g, b = _check_image_item(p)
            else:
                r, g, b = _check_image_item(p)

            lr = r / 12.92 if r <= lo else ((r + 0.055) / 1.055) ** 2.4
            lg = g / 12.92 if g <= lo else ((g + 0.055) / 1.055) ** 2.4
            lb = b / 12.92 if b <= lo else ((b + 0.055) / 1.055) ** 2.4
            lr *= gain
            lg *= gain
            lb *= gain

            m = lr if lr >= lg else lg
            if lb > m:
                m = lb
            if knee is not None:
                if m > knee:
                    s = knee + span * (1.0 - exp(-(m - knee) * inv_span))
                    s /= m
                    lr *= s
                    lg *= s
                    lb *= s
            elif m > 1.0:
                s = 1.0 / m
                lr *= s
                lg *= s
                lb *= s

            out_append((1.055 * lr ** expo - 0.055 if lr > hi else 12.92 * lr,
                        1.055 * lg ** expo - 0.055 if lg > hi else 12.92 * lg,
                        1.055 * lb ** expo - 0.055 if lb > hi else 12.92 * lb))
        append(out)
    return result


def _transform_pixels(image, gain, knee, span, inv_span):
    """扁平像素序列：单遍处理，热循环内联全部运算。"""
    exp = math.exp
    lo = _SRGB_DECODE_MAX
    hi = _SRGB_ENCODE_MAX
    expo = _SRGB_EXPO
    result = []
    append = result.append
    for p in image:
        tp = type(p)
        if (tp is _TUPLE or tp is _LIST) and len(p) == 3:
            r = p[0]
            g = p[1]
            b = p[2]
            tr = type(r)
            if (tr is _FLOAT or tr is _INT) \
                    and (type(g) is _FLOAT or type(g) is _INT) \
                    and (type(b) is _FLOAT or type(b) is _INT) \
                    and 0.0 <= r <= 1.0 and 0.0 <= g <= 1.0 \
                    and 0.0 <= b <= 1.0:
                pass
            else:
                r, g, b = _check_image_item(p)
        else:
            r, g, b = _check_image_item(p)

        lr = r / 12.92 if r <= lo else ((r + 0.055) / 1.055) ** 2.4
        lg = g / 12.92 if g <= lo else ((g + 0.055) / 1.055) ** 2.4
        lb = b / 12.92 if b <= lo else ((b + 0.055) / 1.055) ** 2.4
        lr *= gain
        lg *= gain
        lb *= gain

        m = lr if lr >= lg else lg
        if lb > m:
            m = lb
        if knee is not None:
            if m > knee:
                s = knee + span * (1.0 - exp(-(m - knee) * inv_span))
                s /= m
                lr *= s
                lg *= s
                lb *= s
        elif m > 1.0:
            s = 1.0 / m
            lr *= s
            lg *= s
            lb *= s

        append((1.055 * lr ** expo - 0.055 if lr > hi else 12.92 * lr,
                1.055 * lg ** expo - 0.055 if lg > hi else 12.92 * lg,
                1.055 * lb ** expo - 0.055 if lb > hi else 12.92 * lb))
    return result
