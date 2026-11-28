"""imgcontrast 核心 API（S 曲线对比度，仅使用 Python 标准库）。

曲线采用以 0.5 为对称中心的三次 S 曲线::

    f(x) = x + h * x * (1 - x) * (2x - 1),    h = amount / 2

其中 ``amount`` 为对比度参数，合法范围是 ``[0, 2]``。该曲线满足：

* ``f(0) == 0``、``f(0.5) == 0.5``、``f(1) == 1``（在浮点下也精确成立）；
* ``f'(x) = 1 - h * (6x^2 - 6x + 1) >= 0``，于是曲线单调不减、不会产生截断；
* 中点斜率 ``f'(0.5) = 1 + amount / 4``，与 ``amount`` 成线性关系；
* ``amount == 0`` 时 ``f(x) == x``，即恒等变换。

直方图保形：``apply`` 对每个像素施加同一个单调曲线，因此像素间的
大小顺序（直方图形状）保持不变，只会被整体拉伸/压缩而不会出现截断。
"""

import math
import numbers

__all__ = [
    "Contrast",
    "MAX_AMOUNT",
    "ContrastError",
    "InvalidContrastError",
    "InvalidImageError",
    "InvalidIntensityError",
]

#: 允许的最大对比度参数。
MAX_AMOUNT = 2.0
#: amount 到曲线系数 h 的固定比例；h = MAX_AMOUNT * _SCALE = 1 时曲线仍然单调。
_SCALE = 0.5


class ContrastError(ValueError):
    """imgcontrast 输入错误基类。

    继承 ``ValueError``，因此调用方既可以用 ``ValueError`` 统一捕获，
    也可以按下面的具体子类区分出错原因（例如非法对比度 vs 非法图像）。
    """


class InvalidContrastError(ContrastError, TypeError):
    """非法的对比度参数。

    与 :class:`InvalidImageError`、:class:`InvalidIntensityError` 是
    不同的异常类型，调用方可以区分究竟是哪个参数不合法。
    """

    def __init__(self, amount, reason):
        self.amount = amount
        self.reason = reason
        ContrastError.__init__(
            self, "invalid contrast amount {!r}: {}".format(amount, reason)
        )


class InvalidImageError(ContrastError, TypeError):
    """非法的图像结构（非二维、空图像、行长度不一致等）。"""

    def __init__(self, reason):
        self.reason = reason
        ContrastError.__init__(self, "invalid image: {}".format(reason))


class InvalidIntensityError(ContrastError, TypeError):
    """非法的强度值（越界、NaN/Inf、非实数等）。"""

    def __init__(self, value, where="intensity"):
        self.value = value
        self.where = where
        ContrastError.__init__(
            self, "invalid {} {!r}: must be a real number in [0, 1]".format(where, value)
        )


def _check_unit(value, where):
    """把 ``value`` 规整为 [0, 1] 内的 float，否则抛出异常。"""
    if type(value) is not float:
        if isinstance(value, numbers.Real):
            # int/bool/Fraction 等实数统一转成 float；complex 等会走到 else。
            value = float(value)
        else:
            raise InvalidIntensityError(value, where)
    # NaN 与任何数比较都为 False，因此也会在这里被拒绝；Inf 同样越界。
    if not (0.0 <= value <= 1.0):
        raise InvalidIntensityError(value, where)
    return value


def _check_amount(amount):
    """校验对比度参数并返回 float。"""
    if type(amount) is not float:
        if isinstance(amount, numbers.Real):
            amount = float(amount)
        else:
            raise InvalidContrastError(amount, "must be a real number")
    if not math.isfinite(amount):
        raise InvalidContrastError(amount, "must be finite")
    if amount < 0.0 or amount > MAX_AMOUNT:
        raise InvalidContrastError(
            amount, "must be within [0, {}]".format(MAX_AMOUNT)
        )
    return amount


class Contrast:
    """S 曲线对比度变换。"""

    def __init__(self, amount):
        """构造。

        参数
        ----
        amount : float
            对比度参数，实数且位于 ``[0, 2]``。0 表示恒等，越大对比度越强。
            非法值（负数、NaN、Inf、越界或非数值）抛出
            :class:`InvalidContrastError`。
        """
        self.amount = _check_amount(amount)
        self._h = self.amount * _SCALE

    def curve(self, x):
        """返回 S 曲线在 ``x`` 处的取值（``x`` 必须位于 ``[0, 1]``）。"""
        x = _check_unit(x, "curve coordinate")
        h = self._h
        if h == 0.0:
            return x
        return x + h * x * (1.0 - x) * (2.0 * x - 1.0)

    def derivative(self, x):
        """返回 S 曲线在 ``x`` 处的导数（非负，``x`` 必须位于 ``[0, 1]``）。"""
        x = _check_unit(x, "curve coordinate")
        return 1.0 - self._h * (6.0 * x * x - 6.0 * x + 1.0)

    def apply(self, image):
        """对二维图像逐像素应用 S 曲线，返回新的 ``list[list[float]]``。

        输入必须是矩形二维序列（行可为 list/tuple），像素为 ``[0, 1]``
        内的实数。输入不会被修改；结构非法或像素非法时分别抛出
        :class:`InvalidImageError` / :class:`InvalidIntensityError`。
        """
        if not isinstance(image, (list, tuple)) or len(image) == 0:
            raise InvalidImageError("image must be a non-empty 2D sequence")
        h = self._h
        out = []
        append_row = out.append
        width = None
        for row in image:
            if not isinstance(row, (list, tuple)):
                raise InvalidImageError("each row must be a list or tuple")
            n = len(row)
            if n == 0:
                raise InvalidImageError("rows must not be empty")
            if width is None:
                width = n
            elif n != width:
                raise InvalidImageError("all rows must have the same length")
            new_row = []
            append = new_row.append
            if h == 0.0:
                # 恒等：保留原值（仅做类型/范围校验），保证逐位一致。
                for v in row:
                    if type(v) is not float:
                        v = _check_unit(v, "pixel")
                    elif not (0.0 <= v <= 1.0):
                        raise InvalidIntensityError(v, "pixel")
                    append(v)
            else:
                for v in row:
                    if type(v) is not float:
                        v = _check_unit(v, "pixel")
                    elif not (0.0 <= v <= 1.0):
                        raise InvalidIntensityError(v, "pixel")
                    append(v + h * v * (1.0 - v) * (2.0 * v - 1.0))
            append_row(new_row)
        return out

    def __repr__(self):
        return "Contrast({!r})".format(self.amount)
