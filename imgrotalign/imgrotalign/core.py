"""imgrotalign 核心 API（初始未实现，仅标准库）。"""


class RotAlign:
    def __init__(self, max_angle):
        """构造"""
        raise NotImplementedError

    def shift(self, a, b):
        """平移估计"""
        raise NotImplementedError

    def angle(self, a, b):
        """旋转估计"""
        raise NotImplementedError
