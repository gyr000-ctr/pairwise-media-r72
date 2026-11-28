"""imgsaturation 核心 API（初始未实现，仅标准库）。"""


class Saturation:
    def apply(self, rgb, s):
        """调整"""
        raise NotImplementedError

    def to_lab(self, rgb):
        """Lab"""
        raise NotImplementedError
