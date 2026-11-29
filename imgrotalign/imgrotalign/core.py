"""旋转对齐核心实现（仅使用 Python 标准库）。

实现思路
========
* 自研迭代 radix-2 Cooley-Tukey FFT（旋转因子缓存），支撑纯标准库的频域配准。
* 配准度量：FFT 实现的零均值归一化循环互相关（NCC）。相比白化相位相关，它
  保留频谱幅度加权，对窄带/强结构纹理的峰更尖锐、定位更稳；可选 Hann 窗抑制
  循环相关的边界环绕假峰。亚像素/亚角度由三点抛物拟合给出。
* 平移估计（shift）：居中增长金字塔。先在居中 64px 窗粗定位（捕获大位移），
  再在以粗估计为中心的 128px 全分辨率窗精测，窗口原点差加窗内残差合成全图位移。
* 旋转估计（angle）：降采样 -> Hann 加窗 -> FFT 对数幅度谱（对平移不敏感，
  空间旋转映射为谱面同角度旋转）-> 沿径向环带投影得到角度方向 1D 循环剖面 ->
  1D 循环 NCC，把旋转转化为角度方向的循环平移；按 max_angle 限定搜索范围。
* 纯旋转矩阵（rotation_matrix）由 cos/sin 构造，正交且行列式恒为 1，不引入缩放。
* 对齐（align）：先补偿旋转，再估计残余平移并反向补偿，逆映射双线性 warp。
"""

import math

__all__ = ["RotAlign", "RotAlignError"]


class RotAlignError(ValueError):
    """非法参数（含非法最大角度）。继承 ValueError 以便通用捕获。"""


# --------------------------------------------------------------------------- #
# FFT（迭代 radix-2，旋转因子缓存）
# --------------------------------------------------------------------------- #
_TWIDDLES = {}          # n -> (正向 wlen 序列, 反向 wlen 序列)


def _twiddles(n):
    tw = _TWIDDLES.get(n)
    if tw is None:
        fwd = []
        inv = []
        length = 2
        while length <= n:
            base = 2.0 * math.pi / length
            fwd.append(complex(math.cos(base), -math.sin(base)))
            inv.append(complex(math.cos(base), math.sin(base)))
            length <<= 1
        tw = (fwd, inv)
        _TWIDDLES[n] = tw
    return tw


def fft(a, invert=False):
    """原地 radix-2 FFT，长度必须为 2 的幂。a 为 complex 列表。"""
    n = len(a)
    if n <= 1:
        return a
    # 位逆序置换
    j = 0
    for i in range(1, n):
        bit = n >> 1
        while j & bit:
            j ^= bit
            bit >>= 1
        j ^= bit
        if i < j:
            a[i], a[j] = a[j], a[i]
    fwd, inv = _twiddles(n)
    stage = 0
    length = 2
    while length <= n:
        wlen = inv[stage] if invert else fwd[stage]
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
        stage += 1
    if invert:
        scale = 1.0 / n
        for i in range(n):
            a[i] *= scale
    return a


def _next_pow2(n):
    p = 1
    while p < n:
        p <<= 1
    return p


def fft2(grid, invert=False):
    """二维 FFT。grid: 行优先 complex 列表的列表，尺寸不足 2 的幂时零填。

    返回 (变换结果, 原始高, 原始宽, 填充高, 填充宽)。
    """
    h = len(grid)
    w = len(grid[0]) if h else 0
    ph, pw = _next_pow2(h), _next_pow2(w)
    rows = [[complex(v) for v in row] + [0j] * (pw - w) for row in grid]
    if ph > h:
        rows += [[0j] * pw for _ in range(ph - h)]
    for row in rows:
        fft(row, invert)
    for c in range(pw):
        col = [rows[r][c] for r in range(ph)]
        fft(col, invert)
        for r in range(ph):
            rows[r][c] = col[r]
    return rows, h, w, ph, pw


# --------------------------------------------------------------------------- #
# 输入校验与基础工具
# --------------------------------------------------------------------------- #
def _validate(a, b=None):
    """校验并转为 float 网格（不修改入参）。b 为 None 时只校验 a。"""
    if not isinstance(a, list) or len(a) == 0:
        raise RotAlignError("图像必须为非空二维列表")
    h = len(a)
    w = None
    fa = []
    for row in a:
        if not isinstance(row, list) or len(row) == 0:
            raise RotAlignError("图像行必须为非空列表")
        if w is None:
            w = len(row)
        elif len(row) != w:
            raise RotAlignError("图像各行长度必须一致")
        out = [0.0] * w
        for c, v in enumerate(row):
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise RotAlignError("像素值必须为数值")
            fv = float(v)
            if math.isnan(fv) or math.isinf(fv):
                raise RotAlignError("像素值必须有限（含 NaN/Inf 非法）")
            out[c] = fv
        fa.append(out)
    if b is None:
        return fa
    if not isinstance(b, list) or len(b) == 0:
        raise RotAlignError("图像必须为非空二维列表")
    if len(b) != h or any(not isinstance(r, list) or len(r) != w for r in b):
        raise RotAlignError("两幅图像尺寸必须一致")
    fb = []
    for row in b:
        out = [0.0] * w
        for c, v in enumerate(row):
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise RotAlignError("像素值必须为数值")
            fv = float(v)
            if math.isnan(fv) or math.isinf(fv):
                raise RotAlignError("像素值必须有限（含 NaN/Inf 非法）")
            out[c] = fv
        fb.append(out)
    return fa, fb


def _block_downsample(img, target):
    """块平均降采样，使长边不超过 target（2 的幂友好，target 为 2 的幂）。"""
    h = len(img)
    w = len(img[0])
    long_side = h if h >= w else w
    if long_side <= target:
        return img
    f = 1
    while (long_side // (f * 2)) >= target // 2 and (long_side // (f * 2)) > 0:
        f *= 2
    # 保证缩小后长边落在 [target/2, target]
    nh, nw = h // f, w // f
    if nh == 0 or nw == 0:
        return img
    out = [[0.0] * nw for _ in range(nh)]
    ff = float(f * f)
    for r in range(nh):
        r0 = r * f
        dst = out[r]
        bands = img[r0:r0 + f]
        for c in range(nw):
            c0 = c * f
            s = 0.0
            for band in bands:
                seg = band[c0:c0 + f]
                s += sum(seg)
            dst[c] = s / ff
    return out


# --------------------------------------------------------------------------- #
# 相位相关
# --------------------------------------------------------------------------- #
def _parabola(c0, cm, cp):
    """三点抛物拟合，返回峰值相对中心整数点的亚像素偏移（|值| <= 1）。

    c0/cm/cp 分别为中心、左（-1）、右（+1）整数点的相关分。
    对 z(x)=A(x-d)^2+B(x-d)+C 在 {-1,0,+1} 采样，解得 d = (cm-cp)/(2(cm-2c0+cp))。
    """
    den = cm - 2.0 * c0 + cp
    if abs(den) <= 1e-15:
        return 0.0
    d = 0.5 * (cm - cp) / den
    if d > 1.0:
        d = 1.0
    elif d < -1.0:
        d = -1.0
    return d


def _hann_weights(n):
    if n <= 1:
        return [1.0]
    return [0.5 - 0.5 * math.cos(2.0 * math.pi * i / (n - 1)) for i in range(n)]


def normalized_cross_correlation(a, b, window=False):
    """FFT 实现的二维零均值归一化循环互相关。

    返回 (dy, dx, 峰值, 相关面, ph, pw)，dy/dx 为亚像素位移，约定
    b[p] ≈ a[p - (dy,dx)]。相比白化相位相关，保留频谱幅度加权，
    对窄带/纹理图的峰更尖锐、定位更稳；局部窗口内容近似，边界效应小。
    window=True 时先乘 Hann 窗，进一步压制循环相关的边界环绕假峰。
    """
    h = len(a)
    w = len(a[0])
    ph, pw = _next_pow2(h), _next_pow2(w)

    if window:
        wy = _hann_weights(h)
        wx = _hann_weights(w)
        a = [[a[r][c] * wy[r] * wx[c] for c in range(w)] for r in range(h)]
        b = [[b[r][c] * wy[r] * wx[c] for c in range(w)] for r in range(h)]

    # 零均值
    total = 0.0
    for row in a:
        total += sum(row)
    ma = total / (h * w)
    total = 0.0
    for row in b:
        total += sum(row)
    mb = total / (h * w)
    za = [[v - ma for v in row] for row in a]
    zb = [[v - mb for v in row] for row in b]

    fa = [[complex(za[r][c]) if r < h and c < w else 0j for c in range(pw)]
          for r in range(ph)]
    fb = [[complex(zb[r][c]) if r < h and c < w else 0j for c in range(pw)]
          for r in range(ph)]
    for row in fa:
        fft(row)
    for row in fb:
        fft(row)
    for c in range(pw):
        col = [fa[r][c] for r in range(ph)]
        fft(col)
        for r in range(ph):
            fa[r][c] = col[r]
        col = [fb[r][c] for r in range(ph)]
        fft(col)
        for r in range(ph):
            fb[r][c] = col[r]

    ea = 0.0
    eb = 0.0
    for r in range(h):
        for c in range(w):
            ea += za[r][c] * za[r][c]
            eb += zb[r][c] * zb[r][c]
    if ea <= 1e-15 or eb <= 1e-15:
        # 无纹理（常量图）：相关面全 0，位移按 0 处理
        surf = [[0.0] * pw for _ in range(ph)]
        return 0.0, 0.0, 0.0, surf, ph, pw
    norm = math.sqrt(ea * eb)

    cross = [[fa[r][c].conjugate() * fb[r][c] for c in range(pw)] for r in range(ph)]
    for row in cross:
        fft(row, True)
    for c in range(pw):
        col = [cross[r][c] for r in range(ph)]
        fft(col, True)
        for r in range(ph):
            cross[r][c] = col[r]
    surf = [[cross[r][c].real / norm for c in range(pw)] for r in range(ph)]

    pk = surf[0][0]
    pr = pc = 0
    for r in range(ph):
        row = surf[r]
        for c in range(pw):
            v = row[c]
            if v > pk:
                pk, pr, pc = v, r, c

    rm = (pr - 1) % ph
    rp = (pr + 1) % ph
    cm = (pc - 1) % pw
    cp = (pc + 1) % pw
    dy = _parabola(surf[pr][pc], surf[rm][pc], surf[rp][pc])
    dx = _parabola(surf[pr][pc], surf[pr][cm], surf[pr][cp])

    sy = pr + dy
    sx = pc + dx
    if sy > ph / 2.0:
        sy -= ph
    if sx > pw / 2.0:
        sx -= pw
    return sy, sx, pk, surf, ph, pw


# 向后兼容说明：核心频域配准统一使用归一化互相关（NCC），相比白化相位相关
# 对窄带纹理更稳健；亚像素仍由相关面三点抛物拟合给出。


# --------------------------------------------------------------------------- #
# 旋转：FFT 幅度谱 -> 径向投影 -> 1D 循环互相关
# --------------------------------------------------------------------------- #
_ANG_BINS = 1024          # 角度方向采样数（循环，0.3516 度/格）
_ANG_RINGS = 40           # 径向环数


def _hann_grid(h, w):
    wy = _hann_weights(h)
    wx = _hann_weights(w)
    return [[wy[r] * wx[c] for c in range(w)] for r in range(h)]


def _log_spectrum(img):
    """中心化的对数幅度谱（对平移不敏感，旋转映射为谱面旋转）。"""
    h = len(img)
    w = len(img[0])
    win = _hann_grid(h, w)
    windowed = [[img[r][c] * win[r][c] for c in range(w)] for r in range(h)]
    spec, _, _, ph, pw = fft2(windowed)
    # fftshift + 对数平方幅度（省掉 sqrt）
    rh, rw = ph // 2, pw // 2
    out = [[0.0] * pw for _ in range(ph)]
    for r in range(ph):
        sr = (r + rh) % ph
        for c in range(pw):
            sc = (c + rw) % pw
            z = spec[sr][sc]
            out[r][c] = math.log1p(z.real * z.real + z.imag * z.imag)
    return out


def _angular_profile(spec):
    """对数幅度谱沿径向环带平均，得到角度方向 1D 剖面（循环）。"""
    h = len(spec)
    w = len(spec[0])
    cy = (h - 1) / 2.0
    cx = (w - 1) / 2.0
    rmax = 0.5 * min(h, w) - 1.0
    prof = [0.0] * _ANG_BINS
    # 每个角度 bin 的中心方向
    for k in range(_ANG_BINS):
        theta = 2.0 * math.pi * k / _ANG_BINS
        ct = math.cos(theta)
        st = math.sin(theta)
        acc = 0.0
        cnt = 0
        for j in range(1, _ANG_RINGS + 1):
            rr = rmax * j / (_ANG_RINGS + 1)
            x = cx + rr * ct
            y = cy + rr * st
            x0 = int(math.floor(x))
            y0 = int(math.floor(y))
            if 0 <= x0 < w - 1 and 0 <= y0 < h - 1:
                fx = x - x0
                fy = y - y0
                v = (
                    spec[y0][x0] * (1.0 - fx) * (1.0 - fy)
                    + spec[y0][x0 + 1] * fx * (1.0 - fy)
                    + spec[y0 + 1][x0] * (1.0 - fx) * fy
                    + spec[y0 + 1][x0 + 1] * fx * fy
                )
                acc += v
                cnt += 1
        if cnt:
            prof[k] = acc / cnt
    # 去掉直流偏置，降低零频对互相关的主导
    mean = sum(prof) / _ANG_BINS
    prof = [v - mean for v in prof]
    return prof


def _circular_ncc_1d(x, y, max_bins=None):
    """1D 循环归一化互相关（FFT 实现），返回 y 相对 x 的亚 bin 循环位移。

    约定与 2D 一致：y[k] ≈ x[k - s] 时返回 s。
    max_bins: 仅在 |s| <= max_bins 的循环位移内寻峰（角度搜索范围约束）。
    剖面含平坦/零能段，白化相位相关会放大噪声，故改用归一化互相关。
    """
    n0 = len(x)
    n = _next_pow2(n0)
    mx = sum(x) / n0
    my = sum(y) / n0
    zx = [v - mx for v in x] + [0.0] * (n - n0)
    zy = [v - my for v in y] + [0.0] * (n - n0)
    ex = math.sqrt(sum(v * v for v in zx))
    ey = math.sqrt(sum(v * v for v in zy))
    if ex <= 1e-15 or ey <= 1e-15:
        return 0.0, 0.0, [0.0] * n0, 0
    fx = [complex(v) for v in zx]
    fy = [complex(v) for v in zy]
    fft(fx)
    fft(fy)
    # conj(Fx)·Fy 的 IFFT = 循环互相关 R[s]=Σ x[k]·y[k+s]，峰位于位移 s
    cross = [fx[k].conjugate() * fy[k] for k in range(n)]
    fft(cross, invert=True)
    full = [cross[k].real / (ex * ey) for k in range(n)]
    # 仅保留真实周期 n0 内的位移（零填部分为伪值）
    surf = [full[k] for k in range(n0)]

    if max_bins is None or max_bins >= n0 // 2:
        candidates = range(n0)
    else:
        mb = int(min(max_bins, n0 // 2 - 1))
        candidates = list(range(0, mb + 1)) + list(range(n0 - mb, n0))

    pk = None
    idx = 0
    for k in candidates:
        v = surf[k]
        if pk is None or v > pk:
            pk, idx = v, k

    lo = surf[(idx - 1) % n0]
    hi = surf[(idx + 1) % n0]
    d = _parabola(surf[idx], lo, hi)
    shift = idx + d
    if shift > n0 / 2.0:
        shift -= n0
    return shift, pk, surf, idx


# --------------------------------------------------------------------------- #
# 旋转 warp（逆映射 + 双线性，纯旋转矩阵行列式恒为 1）
# --------------------------------------------------------------------------- #
def _rotate_shift(img, deg, dy, dx):
    """绕图像中心旋转 deg 度并平移，逆映射双线性，边界填 0。"""
    h = len(img)
    w = len(img[0])
    theta = math.radians(deg)
    cs = math.cos(theta)
    sn = math.sin(theta)
    cx = (w - 1) / 2.0
    cy = (h - 1) / 2.0
    out = [[0.0] * w for _ in range(h)]
    for r in range(h):
        dst = out[r]
        y = r - cy
        # y 相关项对整行恒定，提到内层循环外
        rx_rot_y = sn * y
        ry_rot = cs * y
        for c in range(w):
            x = c - cx
            # 逆映射：先按 -deg 反旋转，再按 -(dy,dx) 反平移。
            # shift 约定 b[p]=a[p-s]，对齐时目标点 p 取源点 p-s，
            # 即源坐标 = 中心反旋转坐标 - (dy,dx)。
            sx = cx + cs * x + rx_rot_y - dx
            sy = cy - sn * x + ry_rot - dy
            x0 = int(math.floor(sx))
            y0 = int(math.floor(sy))
            if 0 <= x0 < w - 1 and 0 <= y0 < h - 1:
                fx = sx - x0
                fy = sy - y0
                row0 = img[y0]
                row1 = img[y0 + 1]
                v00 = row0[x0]
                v10 = row0[x0 + 1]
                v01 = row1[x0]
                v11 = row1[x0 + 1]
                dst[c] = (
                    v00 * (1.0 - fx) * (1.0 - fy)
                    + v10 * fx * (1.0 - fy)
                    + v01 * (1.0 - fx) * fy
                    + v11 * fx * fy
                )
    return out


# --------------------------------------------------------------------------- #
# 主类
# --------------------------------------------------------------------------- #
class RotAlign:
    """旋转/平移对齐器。

    参数
    ----
    max_angle: float，允许估计的最大旋转角度（度），必须为有限正数且 <= 180。
    """

    def __init__(self, max_angle):
        if isinstance(max_angle, bool) or not isinstance(max_angle, (int, float)):
            raise RotAlignError("max_angle 必须为数值")
        mv = float(max_angle)
        if math.isnan(mv) or math.isinf(mv) or mv <= 0.0 or mv > 180.0:
            raise RotAlignError("max_angle 必须为区间 (0, 180] 内的有限正数")
        self.max_angle = mv

    # ------------------------------------------------------------------ #
    def shift(self, a, b):
        """平移估计，返回 (dy, dx)：b 相对 a 的亚像素位移，约定 b[p]=a[p-s]。

        居中增长金字塔：64px 居中窗粗定位（Hann 抑制环绕）-> 128px 全分辨率
        居中窗（中心跟随粗估计）精测，亚像素由相关面三点抛物拟合给出。
        """
        fa, fb = _validate(a, b)
        h, w = len(fa), len(fa[0])

        def centered(img, size, center_y, center_x):
            half = size // 2
            r0 = max(0, min(h - size, int(round(center_y - half))))
            c0 = max(0, min(w - size, int(round(center_x - half))))
            return [row[c0:c0 + size] for row in img[r0:r0 + size]], r0, c0

        cy, cx = h / 2.0, w / 2.0

        # 粗级：64px 居中窗
        coarse_size = min(64, h, w)
        if coarse_size < 16:
            # 极小图：直接整图相关
            sy, sx, *_ = normalized_cross_correlation(fa, fb, window=True)
            return (float(sy), float(sx))
        wa, _, _ = centered(fa, coarse_size, cy, cx)
        wb, _, _ = centered(fb, coarse_size, cy, cx)
        sy, sx, *_ = normalized_cross_correlation(wa, wb, window=True)
        est_y, est_x = float(sy), float(sx)

        # 细级：128px 全分辨率居中窗，中心跟随粗估计
        fine = min(128, h, w)
        if fine <= coarse_size:
            return (est_y, est_x)
        wa, ar0, ac0 = centered(fa, fine, cy, cx)
        wb, br0, bc0 = centered(fb, fine, cy + est_y, cx + est_x)
        # 两窗内容并非完全重合，Hann 抑制循环相关的边界环绕假峰，显著提升亚像素精度
        ry, rx, *_ = normalized_cross_correlation(wa, wb, window=True)
        # 窗口原点差 + 窗内残差 = 全图位移
        fine_y = (br0 - ar0) + ry
        fine_x = (bc0 - ac0) + rx
        return (float(fine_y), float(fine_x))

    # ------------------------------------------------------------------ #
    def angle(self, a, b):
        """旋转估计（度），返回 b 相对 a 的旋转角，亚度精度，受 max_angle 约束。"""
        fa, fb = _validate(a, b)
        da = _block_downsample(fa, 128)
        db = _block_downsample(fb, 128)
        pa = _angular_profile(_log_spectrum(da))
        pb = _angular_profile(_log_spectrum(db))
        bin_deg = 360.0 / _ANG_BINS
        max_bins = int(math.ceil(self.max_angle / bin_deg))
        shift_bins, _, _, _ = _circular_ncc_1d(pa, pb, max_bins)
        deg = shift_bins * bin_deg
        # 整数峰已限定在搜索范围内，钳制仅吸收抛物亚 bin 外推越过边界的部分
        if deg > self.max_angle:
            deg = self.max_angle
        elif deg < -self.max_angle:
            deg = -self.max_angle
        return float(deg)

    # ------------------------------------------------------------------ #
    def peak_snr(self, a, b):
        """两图相关峰信噪比（可测 float）。

        在居中 64px 窗（旋转/平移后中心区域始终有效，避开 warp 零填充边界）
        上计算 Hann 加窗归一化互相关面。SNR 定义为零位移原点 3x3 邻域的
        平均相关强度，相对远离原点的环带（棋盘距离 8~20）背景的标准化 z 值。
        未对齐时相关峰偏离原点，原点仅为背景；对齐后峰回到原点，SNR 显著升高。
        """
        fa, fb = _validate(a, b)
        h, w = len(fa), len(fa[0])
        size = min(64, h, w)
        if size < 8:
            size = min(h, w)
        half = size // 2
        r0 = max(0, min(h - size, h // 2 - half))
        c0 = max(0, min(w - size, w // 2 - half))
        wa = [row[c0:c0 + size] for row in fa[r0:r0 + size]]
        wb = [row[c0:c0 + size] for row in fb[r0:r0 + size]]
        _, _, _, surf, ph, pw = normalized_cross_correlation(wa, wb, window=True)

        local = sum(
            surf[r % ph][c % pw] for r in (-1, 0, 1) for c in (-1, 0, 1)
        ) / 9.0
        ring = []
        for r in range(ph):
            row = surf[r]
            dr = min(r, ph - r)
            for c in range(pw):
                d = dr + min(c, pw - c)
                if 8 <= d <= 20:
                    ring.append(row[c])
        if not ring:
            return float(local)
        mean = sum(ring) / len(ring)
        var = sum((v - mean) ** 2 for v in ring) / len(ring)
        std = math.sqrt(var)
        if std <= 1e-15:
            # 背景完全平坦（如常量/无纹理图）：返回有限的可测值
            return float(local)
        return float((local - mean) / std)

    # ------------------------------------------------------------------ #
    def align(self, a, b):
        """对齐 b：先补偿旋转再补偿平移，返回与 a 同尺寸的对齐后 float 图像。

        shift 约定 b[p]=a[p-s]；要把 b 移回 a 的坐标系，需对 b 施加 -s，
        故最终 warp 的平移参数取估计位移的相反数。为控制 100 万像素耗时，
        平移估计在全分辨率中心窗内进行（仅小尺寸 warp），全图只做一次合并 warp。
        """
        fa, fb = _validate(a, b)
        h, w = len(fa), len(fa[0])
        deg = self.angle(fa, fb)

        win = min(192, h, w)
        if win >= 128:
            half = win // 2
            r0 = max(0, min(h - win, h // 2 - half))
            c0 = max(0, min(w - win, w // 2 - half))
            wa = [row[c0:c0 + win] for row in fa[r0:r0 + win]]
            wb = [row[c0:c0 + win] for row in fb[r0:r0 + win]]
            # 窗为全分辨率裁剪，像素尺度与全图一致，窗内位移即全图位移
            wb_derot = _rotate_shift(wb, -deg, 0.0, 0.0)
            dy, dx = self.shift(wa, wb_derot)
        else:
            derot = _rotate_shift(fb, -deg, 0.0, 0.0)
            dy, dx = self.shift(fa, derot)
        return _rotate_shift(fb, -deg, -dy, -dx)

    # ------------------------------------------------------------------ #
    @staticmethod
    def rotation_matrix(deg):
        """纯旋转 2x2 矩阵，行列式恒为 1（不引入缩放）。"""
        t = math.radians(deg)
        c, s = math.cos(t), math.sin(t)
        return ((c, -s), (s, c))
