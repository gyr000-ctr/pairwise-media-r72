"""imgstitch 核心 API（仅标准库）。

功能：
- 线性距离权重融合（weights / stitch，blend="linear"）
- 动态规划最小误差接缝融合（blend="seam"）
- 相位相关偏移估计（estimate_offset）
- 重叠区均值比曝光补偿（exposure_ratio）

约束实现要点：
- 融合权重和为 1（|sum - 1| <= 1e-12）
- 非重叠区逐像素不变
- 拼接尺寸与偏移严格一致
- 非法输入（融合模式 / 偏移 / 图像 / NaN）抛 ValueError，可区分
"""

import cmath
import math

__all__ = ["Stitch"]

_BLEND_MODES = ("linear", "seam")


def _is_num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


class Stitch:
    """图像拼接器。"""

    def __init__(self, blend):
        """构造。blend 必须为 "linear" 或 "seam"，否则 ValueError。"""
        if not isinstance(blend, str) or blend not in _BLEND_MODES:
            raise ValueError(
                "未知融合模式 %r，可选: %s" % (blend, ", ".join(_BLEND_MODES))
            )
        self.blend = blend

    # ------------------------------------------------------------------
    # 权重
    # ------------------------------------------------------------------
    def weights(self, w):
        """长度为 w 的线性距离权重（对第一张图），和为 1。

        位置越靠重叠区左侧（靠近 a 的一侧）权重越大。
        """
        if isinstance(w, bool) or not isinstance(w, int) or w < 1:
            raise ValueError("权重长度必须为正整数，得到 %r" % (w,))
        if w == 1:
            return [1.0]
        s = w * (w + 1) / 2.0  # sum(w - i for i in range(w))
        return [(w - i) / s for i in range(w)]

    # ------------------------------------------------------------------
    # 校验
    # ------------------------------------------------------------------
    @staticmethod
    def _validate_offset(offset):
        if not isinstance(offset, (tuple, list)) or len(offset) != 2:
            raise ValueError("偏移必须为 (dy, dx) 二元组，得到 %r" % (offset,))
        dy, dx = offset
        for v in (dy, dx):
            if isinstance(v, bool) or not isinstance(v, int):
                raise ValueError("偏移分量必须为整数，得到 %r" % (offset,))
        return dy, dx

    @staticmethod
    def _validate_image(img, name):
        if not isinstance(img, (list, tuple)) or len(img) == 0:
            raise ValueError("图像 %s 不能为空" % name)
        w = None
        for row in img:
            if not isinstance(row, (list, tuple)) or len(row) == 0:
                raise ValueError("图像 %s 存在空行" % name)
            if w is None:
                w = len(row)
            elif len(row) != w:
                raise ValueError("图像 %s 行宽不一致" % name)
            for v in row:
                if not _is_num(v):
                    raise ValueError("图像 %s 含非数值像素 %r" % (name, v))
                if not math.isfinite(v):
                    raise ValueError("图像 %s 含非有限像素（NaN/Inf）" % name)
        return len(img), w

    # ------------------------------------------------------------------
    # 拼接
    # ------------------------------------------------------------------
    def stitch(self, a, b, offset):
        """按 offset=(dy, dx) 把 b 相对 a 平移后拼接。

        返回新的二维 list；非重叠区逐像素保持原值，重叠区按融合模式混合。
        """
        ha, wa = self._validate_image(a, "a")
        hb, wb = self._validate_image(b, "b")
        dy, dx = self._validate_offset(offset)

        y0 = min(0, dy)
        x0 = min(0, dx)
        y1 = max(ha, dy + hb)
        x1 = max(wa, dx + wb)

        # 重叠区（画布坐标）
        oy0, oy1 = max(0, dy), min(ha, dy + hb)
        ox0, ox1 = max(0, dx), min(wa, dx + wb)
        oh = max(0, oy1 - oy0)
        ow = max(0, ox1 - ox0)

        if self.blend == "seam" and oh > 0 and ow > 0:
            return self._stitch_seam(a, b, dy, dx, y0, y1, x0, x1,
                                     oy0, oy1, ox0, ox1)

        wx = self.weights(ow) if ow > 0 else None
        wy = self.weights(oh) if oh > 0 else None

        out = []
        for y in range(y0, y1):
            row = []
            append = row.append
            a_in_y = 0 <= y < ha
            b_in_y = dy <= y < dy + hb
            a_row = a[y] if a_in_y else None
            b_row = b[y - dy] if b_in_y else None
            for x in range(x0, x1):
                in_a = a_row is not None and 0 <= x < wa
                in_b = b_row is not None and dx <= x < dx + wb
                if in_a and in_b:
                    va = a_row[x]
                    vb = b_row[x - dx]
                    if wx is not None and wy is not None:
                        wa_ = (wx[x - ox0] + wy[y - oy0]) * 0.5
                    elif wx is not None:
                        wa_ = wx[x - ox0]
                    else:
                        wa_ = wy[y - oy0]
                    append(wa_ * va + (1.0 - wa_) * vb)
                elif in_a:
                    append(a_row[x])
                else:
                    append(b_row[x - dx])
            out.append(row)
        return out

    # ------------------------------------------------------------------
    # 动态规划最小误差接缝
    # ------------------------------------------------------------------
    def _stitch_seam(self, a, b, dy, dx, y0, y1, x0, x1, oy0, oy1, ox0, ox1):
        oh = oy1 - oy0
        ow = ox1 - ox0

        # 能量图：重叠区两图像素差平方
        energy = []
        for j in range(oh):
            ra = a[oy0 + j]
            rb = b[oy0 + j - dy]
            erow = []
            for i in range(ow):
                d = ra[ox0 + i] - rb[ox0 + i - dx]
                erow.append(d * d)
            energy.append(erow)

        # DP：自上而下找累计误差最小的竖向路径
        INF = float("inf")
        cost = [list(r) for r in energy]
        parent = [None] * oh
        for j in range(1, oh):
            par = [0] * ow
            prow = cost[j - 1]
            crow = cost[j]
            erow = energy[j]
            for i in range(ow):
                best = prow[i]
                bi = i
                if i > 0 and prow[i - 1] < best:
                    best = prow[i - 1]
                    bi = i - 1
                if i + 1 < ow and prow[i + 1] < best:
                    best = prow[i + 1]
                    bi = i + 1
                crow[i] = erow[i] + best
                par[i] = bi
            parent[j] = par

        # 回溯路径：path[j] = 该列及左侧取 a，右侧取 b 的分界
        last = cost[oh - 1]
        pi = min(range(ow), key=lambda i: last[i])
        path = [0] * oh
        path[oh - 1] = pi
        for j in range(oh - 1, 0, -1):
            pi = parent[j][pi]
            path[j - 1] = pi

        out = []
        for y in range(y0, y1):
            row = []
            append = row.append
            a_in_y = 0 <= y < len(a)
            b_in_y = dy <= y < dy + len(b)
            a_row = a[y] if a_in_y else None
            b_row = b[y - dy] if b_in_y else None
            j = y - oy0
            for x in range(x0, x1):
                in_a = a_row is not None and 0 <= x < len(a_row)
                in_b = b_row is not None and dx <= x < dx + len(b_row)
                if in_a and in_b:
                    if x - ox0 <= path[j]:
                        append(a_row[x])
                    else:
                        append(b_row[x - dx])
                elif in_a:
                    append(a_row[x])
                else:
                    append(b_row[x - dx])
            out.append(row)
        return out

    # ------------------------------------------------------------------
    # 曝光补偿（重叠区均值比）
    # ------------------------------------------------------------------
    @staticmethod
    def exposure_ratio(a, b, offset):
        """返回 b 应乘的曝光补偿系数（重叠区均值比 mean(a)/mean(b)）。"""
        Stitch._validate_image(a, "a")
        Stitch._validate_image(b, "b")
        dy, dx = Stitch._validate_offset(offset)
        ha, wa = len(a), len(a[0])
        hb, wb = len(b), len(b[0])
        oy0, oy1 = max(0, dy), min(ha, dy + hb)
        ox0, ox1 = max(0, dx), min(wa, dx + wb)
        if oy1 <= oy0 or ox1 <= ox0:
            raise ValueError("两图无重叠区，无法估计曝光比")
        sa = 0.0
        sb = 0.0
        n = 0
        for y in range(oy0, oy1):
            ra = a[y]
            rb = b[y - dy]
            for x in range(ox0, ox1):
                sa += ra[x]
                sb += rb[x - dx]
                n += 1
        if sb == 0.0:
            raise ValueError("重叠区 b 均值为 0，无法估计曝光比")
        return (sa / n) / (sb / n)

    # ------------------------------------------------------------------
    # 相位相关偏移估计
    # ------------------------------------------------------------------
    @staticmethod
    def estimate_offset(a, b):
        """用相位相关估计 b 相对 a 的整数偏移 (dy, dx)。"""
        Stitch._validate_image(a, "a")
        Stitch._validate_image(b, "b")
        ha, wa = len(a), len(a[0])
        hb, wb = len(b), len(b[0])
        h = 1
        while h < max(ha, hb):
            h <<= 1
        w = 1
        while w < max(wa, wb):
            w <<= 1

        fa = _fft2(a, h, w)
        fb = _fft2(b, h, w)
        # 互功率谱归一化
        cross = []
        for y in range(h):
            ra = fa[y]
            rb = fb[y]
            crow = []
            for x in range(w):
                p = ra[x] * rb[x].conjugate()
                m = abs(p)
                crow.append(p / m if m > 0 else 0j)
            cross.append(crow)
        pc = _ifft2(cross)

        # 找峰值（亚像素前的整数峰）
        best = -1.0
        by = bx = 0
        for y in range(h):
            row = pc[y]
            for x in range(w):
                v = row[x].real
                if v > best:
                    best = v
                    by, bx = y, x
        # 环绕转换为有符号偏移
        if by > h // 2:
            by -= h
        if bx > w // 2:
            bx -= w
        return (by, bx)


# ----------------------------------------------------------------------
# 纯标准库 2D FFT（基-2 迭代）
# ----------------------------------------------------------------------

def _fft1d(vec, invert):
    n = len(vec)
    a = list(vec)
    j = 0
    for i in range(1, n):
        bit = n >> 1
        while j & bit:
            j ^= bit
            bit >>= 1
        j |= bit
        if i < j:
            a[i], a[j] = a[j], a[i]
    length = 2
    while length <= n:
        ang = 2.0 * math.pi / length * (1 if invert else -1)
        wlen = cmath.exp(1j * ang)
        half = length >> 1
        for i in range(0, n, length):
            w = 1 + 0j
            for k in range(i, i + half):
                u = a[k]
                v = a[k + half] * w
                a[k] = u + v
                a[k + half] = u - v
                w *= wlen
        length <<= 1
    if invert:
        inv = 1.0 / n
        for i in range(n):
            a[i] *= inv
    return a


def _fft2(img, h, w):
    rows = []
    for y in range(h):
        src = img[y] if y < len(img) else ()
        row = [complex(src[x]) if x < len(src) else 0j for x in range(w)]
        rows.append(_fft1d(row, False))
    for x in range(w):
        col = _fft1d([rows[y][x] for y in range(h)], False)
        for y in range(h):
            rows[y][x] = col[y]
    return rows


def _ifft2(spec):
    h = len(spec)
    w = len(spec[0])
    rows = [_fft1d(row, True) for row in spec]
    for x in range(w):
        col = _fft1d([rows[y][x] for y in range(h)], True)
        for y in range(h):
            rows[y][x] = col[y]
    return rows
