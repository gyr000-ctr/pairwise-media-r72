"""imgstitch 核心 API（初始未实现，仅标准库）。"""


class Stitch:
    def __init__(self, blend):
        """构造"""
        raise NotImplementedError

    def weights(self, w):
        """融合权重"""
        raise NotImplementedError

    def stitch(self, a, b, offset):
        """拼接"""
        raise NotImplementedError
