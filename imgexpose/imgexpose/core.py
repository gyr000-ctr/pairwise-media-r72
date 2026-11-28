"""imgexpose 核心 API（初始未实现，仅标准库）。"""


class Expose:
    def __init__(self, ev, rolloff):
        """构造"""
        raise NotImplementedError

    def gain(self):
        """线性增益"""
        raise NotImplementedError

    def apply(self, rgb):
        """应用"""
        raise NotImplementedError
