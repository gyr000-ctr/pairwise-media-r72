# imgexpose

## 题面（可直接粘贴）

曝光补偿（EV + 保色相）。约束：EV 换算为线性增益 2^EV（≤1e-9）；在线性空间施加后回转（往返 ≤1e-6）；色相在 Lab 空间保持（Δh ≤1 度）；高光 roll-off 使输出不超 1（≤1e-12）；EV=0 时恒等（≤1e-12）；100 万像素不超过 600 ms；非法 EV 可区分报错。 工作目录为仓库内的 imgexpose/。 验收：cd imgexpose && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd imgexpose && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图像处理
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
