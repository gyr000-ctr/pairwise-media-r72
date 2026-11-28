# imgrotalign

## 题面（可直接粘贴）

旋转对齐（相位相关 + 峰值定位）。约束：平移估计与真值差 ≤0.5 像素（亚像素抛物拟合）；旋转估计与真值差 ≤0.5 度；对齐后相关峰信噪比提升可测；纯旋转不引入缩放（≤1e-12）；100 万像素不超过 900 ms；非法最大角度可区分报错。 工作目录为仓库内的 imgrotalign/。 验收：cd imgrotalign && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd imgrotalign && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图像处理
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
