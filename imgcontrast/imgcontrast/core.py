"""imgcontrast 核心 API（初始未实现，仅标准库）。"""


class Contrast:
    def __init__(self, amount):
        """构造"""
        raise NotImplementedError

    def curve(self, x):
        """S 曲线"""
        raise NotImplementedError

    def apply(self, image):
        """应用"""
        raise NotImplementedError
