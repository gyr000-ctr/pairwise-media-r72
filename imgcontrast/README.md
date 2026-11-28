# imgcontrast

## 题面（可直接粘贴）

对比度（S 曲线 + 直方图保形）。约束：曲线单调不减且过 (0,0)、(0.5,0.5)、(1,1)（≤1e-9）；对比度参数线性影响曲线斜率（≤1e-6）；曲线不得产生截断（导数非负，≤1e-12）；强度 0 恒等（≤1e-12）；100 万像素不超过 500 ms；非法对比度可区分报错。 工作目录为仓库内的 imgcontrast/。 验收：cd imgcontrast && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd imgcontrast && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图像处理
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
