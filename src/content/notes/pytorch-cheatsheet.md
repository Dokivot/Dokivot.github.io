---
title: "PyTorch 常用操作速查表"
created: 2026-07-27
updated: 2026-07-27
maturity: evergreen
tags: ["PyTorch"]
related_notes: []
related_posts: []
---

# PyTorch 常用操作速查表

> 面向个人日常查阅，覆盖从 Tensor 基础到训练流程的高频用法。

---

## 目录

1. [Tensor 创建与初始化](#1-tensor-创建与初始化)
2. [Tensor 属性与类型](#2-tensor-属性与类型)
3. [索引与切片](#3-索引与切片)
4. [形状操作](#4-形状操作)
5. [数学与逐元素运算](#5-数学与逐元素运算)
6. [归约运算](#6-归约运算)
7. [矩阵与线性代数](#7-矩阵与线性代数)
8. [广播机制](#8-广播机制)
9. [自动求导 Autograd](#9-自动求导-autograd)
10. [设备管理 CPU/GPU](#10-设备管理-cpugpu)
11. [数据加载与预处理](#11-数据加载与预处理)
12. [模型构建 nn.Module](#12-模型构建-nnmodule)
13. [常用网络层](#13-常用网络层)
14. [损失函数](#14-损失函数)
15. [优化器](#15-优化器)
16. [训练循环与评估](#16-训练循环与评估)
17. [模型保存与加载](#17-模型保存与加载)
18. [随机数与复现性](#18-随机数与复现性)
19. [性能与混合精度](#19-性能与混合精度)
20. [常用工具](#20-常用工具)

---

## 1. Tensor 创建与初始化

### torch.tensor

从 Python 列表或数值直接创建 Tensor。

```python
import torch

t = torch.tensor([[1, 2], [3, 4]])
print(t)
# tensor([[1, 2],
#         [3, 4]])
```

### zeros / ones / empty / full

创建全零、全一、未初始化、指定填充值的 Tensor。

```python
z  = torch.zeros(2, 3)              # 全零，形状 (2, 3)
o  = torch.ones(3, dtype=torch.int) # 全一，整型
e  = torch.empty(2, 2)              # 未初始化，值是内存残留
f  = torch.full((2, 2), 7.0)        # 全填充 7.0
```

### arange / linspace

创建等差数列。

```python
a = torch.arange(0, 10, 2)     # [0, 2, 4, 6, 8]，步长 2
l = torch.linspace(0, 1, 5)    # [0.0, 0.25, 0.5, 0.75, 1.0]，均分 5 点
```

### rand / randn / randint

均匀分布、标准正态、随机整数。

```python
r  = torch.rand(2, 3)              # 均匀分布 [0, 1)
n  = torch.randn(2, 3)             # 标准正态 N(0, 1)
ri = torch.randint(0, 10, (2, 3))  # [0, 10) 范围随机整数
```

### eye

创建单位矩阵。

```python
I = torch.eye(3)  # 3x3 单位矩阵
```

### like 系列

以已有 Tensor 的形状和 dtype 为模板创建新 Tensor。

```python
x = torch.randn(3, 4)
z = torch.zeros_like(x)   # 同形状同 dtype 的全零
o = torch.ones_like(x)
r = torch.rand_like(x)    # 同形状的均匀随机
```

### 从 NumPy 互转

Tensor 与 NumPy 数组共享内存（CPU 上），零拷贝。

```python
import numpy as np

a_np = np.array([1.0, 2.0, 3.0])
t = torch.from_numpy(a_np)     # numpy -> tensor
t[0] = 99
print(a_np)                    # array([99.,  2.,  3.])，共享内存

t2 = torch.tensor([4.0, 5.0])
b_np = t2.numpy()              # tensor -> numpy
```

> **注意**：`from_numpy` 继承 NumPy 数组的 dtype；GPU Tensor 转 numpy 需先 `.cpu()`。

---

## 2. Tensor 属性与类型

### shape / dtype / device

查看 Tensor 的形状、数据类型、所在设备。

```python
x = torch.randn(3, 4, dtype=torch.float32)
print(x.shape)    # torch.Size([3, 4])
print(x.dtype)    # torch.float32
print(x.device)   # cpu
```

### to() 类型与设备转换

`to()` 可同时转换 dtype 和 device。

```python
x = torch.randn(2, 2, dtype=torch.float32)
y = x.to(torch.float16)         # 转半精度
y = x.to('cuda')                # 转 GPU（需有 GPU）
y = x.to(dtype=torch.int64)     # 转整型
```

### 快捷类型转换

`float() / long() / int() / bool() / double()` 等。

```python
x = torch.tensor([1.5, 2.7])
print(x.int())    # tensor([1, 2], dtype=torch.int32)
print(x.long())   # tensor([1, 2], dtype=torch.int64)
print(x.bool())   # tensor([True, True])
```

### item()

单元素 Tensor 转为 Python 标量。

```python
x = torch.tensor([3.14])
print(x.item())   # 3.14
```

> **注意**：`item()` 仅适用于单元素 Tensor，多元素会报错。

### numpy()

Tensor 转 NumPy 数组（CPU 上共享内存）。

```python
x = torch.ones(3)
arr = x.numpy()
print(type(arr))  # <class 'numpy.ndarray'>
```

### 常见 dtype 对照表

| PyTorch dtype     | 对应 C 类型   | 说明          |
|-------------------|--------------|---------------|
| `torch.float32`   | 32-bit float | 默认浮点      |
| `torch.float64`   | 64-bit float | 双精度        |
| `torch.float16`   | 16-bit float | 半精度        |
| `torch.bfloat16`  | bf16         | 训练常用      |
| `torch.int64`     | 64-bit int   | 索引/标签常用 |
| `torch.int32`     | 32-bit int   |               |
| `torch.bool`      | bool         | 掩码常用      |

---

## 3. 索引与切片

### 基础切片

与 NumPy 切片语法一致。

```python
x = torch.arange(12).reshape(3, 4)
print(x[0])        # 第 0 行
print(x[:, 1])     # 所有行的第 1 列
print(x[1:3, :2])  # 第 1~2 行，前 2 列
```

### 整数与列表索引

```python
x = torch.arange(6).reshape(2, 3)
print(x[1, 2])            # 标量：第 1 行第 2 列 -> tensor(5)
print(x[[0, 1], [2, 0]])  # 高级索引：取 (0,2) 和 (1,0) -> tensor([2, 3])
```

### 布尔索引

用布尔掩码筛选元素。

```python
x = torch.tensor([1, 2, 3, 4, 5])
mask = x > 3
print(x[mask])  # tensor([4, 5])
```

### index_select

按指定维度的索引序号选取子集。

```python
x = torch.arange(6).reshape(2, 3)
idx = torch.tensor([0, 2])
print(torch.index_select(x, dim=1, index=idx))
# 选取第 0 和第 2 列
```

### masked_select

按布尔掩码提取一维结果。

```python
x = torch.tensor([[1, 2], [3, 4]])
mask = x > 2
print(torch.masked_select(x, mask))  # tensor([3, 4])
```

### gather

按指定维度的索引"收集"元素，常用于按标签取概率。

```python
x = torch.tensor([[10, 20, 30],
                  [40, 50, 60]])
idx = torch.tensor([[2], [0]])   # 第 0 行取索引 2，第 1 行取索引 0
print(torch.gather(x, dim=1, index=idx))
# tensor([[30],
#         [40]])
```

### scatter

`gather` 的逆操作，将值按索引散布到目标 Tensor。

```python
src = torch.tensor([[1, 2], [3, 4]])
idx = torch.tensor([[0, 1], [1, 0]])
out = torch.zeros(2, 2, dtype=torch.long)
out.scatter_(dim=1, index=idx, src=src)
print(out)
# tensor([[1, 2],
#         [4, 3]])
```

### where

按条件从两个 Tensor 中逐元素选择。

```python
x = torch.tensor([1, 2, 3, 4])
y = torch.tensor([10, 20, 30, 40])
cond = torch.tensor([True, False, True, False])
print(torch.where(cond, x, y))  # tensor([1, 20, 3, 40])
```

> **注意**：布尔索引返回的是数据副本（不是视图）；`gather`/`scatter_` 的 index 必须与 src 维度兼容。

---

## 4. 形状操作

### view / reshape

改变 Tensor 形状。`view` 要求内存连续，`reshape` 自动处理。

```python
x = torch.arange(12)
y = x.view(3, 4)       # 要求连续
z = x.reshape(2, 6)    # 不连续也能用
print(z.shape)         # torch.Size([2, 6])
```

> **注意**：`view` 在 transpose 后可能报错，改用 `reshape` 或先 `.contiguous()`。

### squeeze / unsqueeze

移除或添加大小为 1 的维度。

```python
x = torch.randn(1, 3, 1, 4)
y = x.squeeze()         # 移除所有大小为 1 的维度 -> (3, 4)
z = y.unsqueeze(0)      # 在位置 0 添加维度 -> (1, 3, 4)
```

### expand / repeat

`expand` 广播扩展（不复制数据），`repeat` 实际复制数据。

```python
x = torch.randn(1, 3)
e = x.expand(4, 3)      # 扩展到 (4, 3)，共享数据
r = x.repeat(4, 1)      # 重复到 (4, 3)，复制数据
```

### permute / transpose

交换维度。`permute` 可重排所有维度，`transpose` 交换两个维度。

```python
x = torch.randn(2, 3, 4)    # (C, H, W)
y = x.permute(1, 2, 0)      # -> (3, 4, 2)
z = x.transpose(0, 1)       # 交换 dim 0 和 1 -> (3, 2, 4)
```

### flatten

将指定维度范围展平。

```python
x = torch.randn(2, 3, 4)
y = x.flatten(start_dim=1)  # -> (2, 12)
```

### cat / stack

`cat` 在已有维度拼接，`stack` 在新维度堆叠。

```python
a = torch.randn(2, 3)
b = torch.randn(2, 3)
c = torch.cat([a, b], dim=0)    # 沿行拼接 -> (4, 3)
s = torch.stack([a, b], dim=0)  # 新维度堆叠 -> (2, 2, 3)
```

### split / chunk

按大小或份数切分 Tensor。

```python
x = torch.arange(10)
parts  = torch.split(x, 3)   # 每块大小 3: [0,1,2], [3,4,5], [6,7,8], [9]
chunks = torch.chunk(x, 3)   # 切成 3 块: [0,1,2,3], [4,5,6], [7,8,9]
```

> **注意**：`cat` 要求除拼接维度外其余维度相同；`stack` 要求所有 Tensor 形状完全一致。

---

## 5. 数学与逐元素运算

### 算术运算符

`+ - * /` 逐元素运算，支持广播。

```python
a = torch.tensor([1.0, 2.0, 3.0])
b = torch.tensor([4.0, 5.0, 6.0])
print(a + b)    # tensor([5., 7., 9.])
print(a * b)    # tensor([ 4., 10., 18.])
print(a ** 2)   # tensor([1., 4., 9.])
```

### add / mul / pow (in-place 版 add_ / mul_)

函数形式，带下划线版本为原地操作。

```python
x = torch.tensor([1.0, 2.0])
y = torch.tensor([3.0, 4.0])
print(torch.add(x, y))   # tensor([4., 6.])
x.add_(y)                # 原地: x 变为 [4., 6.]
```

### clamp

将元素值限制在 [min, max] 范围。

```python
x = torch.tensor([-1.0, 0.5, 2.0])
print(torch.clamp(x, min=0, max=1))  # tensor([0.0, 0.5, 1.0])
```

### abs / neg

绝对值与取负。

```python
x = torch.tensor([-1.0, 2.0, -3.0])
print(torch.abs(x))   # tensor([1., 2., 3.])
print(torch.neg(x))   # tensor([ 1., -2.,  3.])
```

### exp / log / sqrt

指数、自然对数、平方根。

```python
x = torch.tensor([0.0, 1.0, 4.0])
print(torch.exp(x))    # tensor([1.0, e, e^4])
print(torch.sqrt(x))   # tensor([0., 1., 2.])
print(torch.log(torch.tensor([1.0, 2.7183])))  # tensor([0., 1.])
```

### sigmoid / tanh

常用激活函数。

```python
x = torch.tensor([-2.0, 0.0, 2.0])
print(torch.sigmoid(x))  # tensor([0.119, 0.5, 0.881])
print(torch.tanh(x))     # tensor([-0.964, 0.0, 0.964])
```

### 取整系列

`floor / ceil / round / trunc / frac`

```python
x = torch.tensor([1.2, 2.7, -0.5, 3.0])
print(torch.floor(x))   # tensor([ 1.,  2., -1.,  3.])
print(torch.ceil(x))    # tensor([ 2.,  3., -0.,  3.])
print(torch.round(x))   # tensor([ 1.,  3., -0.,  3.])
print(torch.trunc(x))   # tensor([ 1.,  2., -0.,  3.]) 截断小数
```

> **注意**：`*` 是逐元素乘法，矩阵乘法用 `@` 或 `torch.mm`。原地操作（`add_` 等）不要对 `requires_grad=True` 的叶子节点使用。

---
## 6. 归约运算

### sum / mean / prod

求和、均值、乘积，可按维度归约。

```python
x = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
print(x.sum())          # tensor(10.) 全局和
print(x.sum(dim=0))     # tensor([4., 6.]) 按列求和
print(x.mean(dim=1))    # tensor([1.5, 3.5]) 按行均值
print(x.prod())         # tensor(24.) 全局乘积
```

### max / min

返回最大/最小值（或按维度返回值+索引）。

```python
x = torch.tensor([[1.0, 3.0], [2.0, 4.0]])
print(x.max())          # tensor(4.)
val, idx = x.max(dim=1) # 每行最大值及索引
print(val)              # tensor([3., 4.])
print(idx)              # tensor([1, 1])
```

### argmax / argmin

返回最大/最小值的索引。

```python
x = torch.tensor([10.0, 30.0, 20.0])
print(x.argmax())       # tensor(1)
print(x.argmin())       # tensor(0)
```

### norm

计算范数，默认 L2 范数。

```python
x = torch.tensor([3.0, 4.0])
print(torch.norm(x))         # tensor(5.) L2 范数
print(torch.norm(x, p=1))    # tensor(7.) L1 范数
m = torch.randn(3, 4)
print(torch.norm(m, dim=1))  # 每行的 L2 范数
```

### cumsum / cumprod

累积求和、累积求积。

```python
x = torch.tensor([1, 2, 3, 4])
print(torch.cumsum(x, dim=0))   # tensor([1, 3, 6, 10])
print(torch.cumprod(x, dim=0))  # tensor([1, 2, 6, 24])
```

### topk

返回前 k 大的值及索引。

```python
x = torch.tensor([3.0, 1.0, 4.0, 1.0, 5.0])
val, idx = torch.topk(x, k=3)
print(val)  # tensor([5., 4., 3.])
print(idx)  # tensor([4, 2, 0])
```

### 按维度归约对比

```python
x = torch.randn(2, 3, 4)
print(x.sum(dim=0).shape)       # torch.Size([3, 4])
print(x.sum(dim=(1, 2)).shape)  # torch.Size([2])  多维同时归约
```

> **注意**：归约时 `keepdim=True` 可保留被归约的维度（大小 1），便于广播。

---

## 7. 矩阵与线性代数

### matmul / mm / bmm

矩阵乘法。`mm` 仅 2D，`bmm` 批量 3D，`matmul` 通用。

```python
A = torch.randn(2, 3)
B = torch.randn(3, 4)
print(torch.mm(A, B).shape)     # torch.Size([2, 4])
print(torch.matmul(A, B).shape) # torch.Size([2, 4])

# 批量矩阵乘法
Ab = torch.randn(5, 2, 3)
Bb = torch.randn(5, 3, 4)
print(torch.bmm(Ab, Bb).shape)  # torch.Size([5, 2, 4])
```

### @ 运算符

等价于 `torch.matmul`，支持广播。

```python
A = torch.randn(2, 3)
B = torch.randn(3, 4)
C = A @ B               # (2, 4)
v = torch.randn(3)
y = A @ v               # (2,) 矩阵乘向量
```

### inverse / solve

矩阵求逆与线性方程组求解（推荐用 `solve` 而非 `inverse`）。

```python
A = torch.randn(3, 3)
print(torch.inverse(A).shape)  # torch.Size([3, 3])

b = torch.randn(3, 1)
x = torch.linalg.solve(A, b)   # 解 Ax = b
print(x.shape)                 # torch.Size([3, 1])
```

### svd / eig

奇异值分解与特征值分解。

```python
A = torch.randn(4, 3)
U, S, Vh = torch.linalg.svd(A)
print(U.shape, S.shape, Vh.shape)
# torch.Size([4, 4]) torch.Size([3]) torch.Size([3, 3])

w = torch.linalg.eigvals(torch.randn(3, 3))  # 特征值
```

### trace / det

矩阵的迹与行列式。

```python
A = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
print(torch.trace(A))    # tensor(5.)
print(torch.det(A))      # tensor(-2.)
```

### einsum

用爱因斯坦求和约定表达复杂运算，简洁高效。

```python
A = torch.randn(2, 3)
B = torch.randn(3, 4)
C = torch.einsum('ik,kj->ij', A, B)  # 矩阵乘法

At = torch.einsum('ij->ji', A)       # 转置
rs = torch.einsum('ij->i', A)        # 按行求和
```

> **注意**：`torch.linalg` 是新版线性代数模块，旧版 `torch.svd` / `torch.eig` 已弃用，优先用 `torch.linalg.*`。

---

## 8. 广播机制

### 广播规则说明

当两个 Tensor 形状不同时，PyTorch 从右向左逐维比较，自动扩展：
- 维度大小相同，或其中一个为 1，则兼容
- 所有维度都兼容后，大小为 1 的维度扩展为对方对应大小

```python
A = torch.randn(3, 1)    # (3, 1)
B = torch.randn(1, 4)    # (1, 4)
C = A + B                # 广播为 (3, 4)
print(C.shape)           # torch.Size([3, 4])
```

### 兼容判断示例

```python
# (2, 3, 4) 与 (3, 4) -> 兼容，后者补为 (1, 3, 4) 再广播
A = torch.randn(2, 3, 4)
B = torch.randn(3, 4)
print((A + B).shape)     # torch.Size([2, 3, 4])

# (2, 3) 与 (2,) -> 不兼容！需先 unsqueeze
a = torch.randn(2, 3)
b = torch.randn(2)       # 会尝试广播为 (1, 2)，与 (2, 3) 不兼容
b2 = b.unsqueeze(1)      # (2, 1) 才能与 (2, 3) 广播
print((a + b2).shape)    # torch.Size([2, 3])
```

### 常见踩坑点

```python
# 坑：列向量与行向量相加 -> 外积效果
col = torch.randn(3, 1)
row = torch.randn(1, 3)
print((col + row).shape)  # (3, 3) 可能不是你想要的

# 标量 Tensor 参与运算 -> 广播到所有元素
s = torch.tensor(5.0)
x = torch.randn(3, 4)
print((x * s).shape)      # (3, 4)
```

> **注意**：广播不复制数据（用 stride 模拟），但结果是新 Tensor。不确定时用 `torch.broadcast_tensors` 检查。

---

## 9. 自动求导 Autograd

### requires_grad

标记 Tensor 需要计算梯度。

```python
x = torch.tensor([2.0, 3.0], requires_grad=True)
y = x ** 2
print(y.requires_grad)  # True
```

### backward()

反向传播计算梯度。

```python
x = torch.tensor([2.0], requires_grad=True)
y = x ** 3          # y = x^3
y.backward()        # dy/dx = 3x^2
print(x.grad)       # tensor([12.])
```

### grad

访问累积的梯度。多次 backward 会累积。

```python
x = torch.tensor([1.0], requires_grad=True)
y = x * 2
y.backward()
print(x.grad)  # tensor([2.])
# 如需再次 backward，先 x.grad.zero_()
```

### no_grad / enable_grad

禁用或启用梯度计算，用于推理或性能优化。

```python
x = torch.tensor([1.0], requires_grad=True)

with torch.no_grad():
    y = x * 2
    print(y.requires_grad)  # False

with torch.enable_grad():
    z = x * 3
    print(z.requires_grad)  # True
```

### detach

从计算图中分离 Tensor，返回共享数据但无 grad 的新 Tensor。

```python
x = torch.tensor([1.0], requires_grad=True)
y = x.detach()
print(y.requires_grad)  # False
```

### retain_graph

默认 backward 后释放计算图。需多次 backward 时设 `retain_graph=True`。

```python
x = torch.tensor([2.0], requires_grad=True)
y = x ** 2
z = x ** 3
y.backward(retain_graph=True)  # 保留图
z.backward()                   # 再次 backward
print(x.grad)                  # tensor([16.]) = 2x + 3x^2 = 4 + 12
```

### 二阶导

```python
x = torch.tensor([1.5], requires_grad=True)
y = x ** 3
g = torch.autograd.grad(y, x, create_graph=True)[0]  # 一阶导 3x^2
g.backward()                                          # 对一阶导再求导 6x
print(x.grad)  # tensor([9.]) = 6 * 1.5
```

> **注意**：梯度默认累积，每次 backward 前需 `optimizer.zero_grad()` 或 `x.grad.zero_()`。`detach()` 共享内存，修改会影响原 Tensor。

---

## 10. 设备管理 CPU/GPU

### cuda.is_available

检查 GPU 是否可用。

```python
print(torch.cuda.is_available())      # True/False
print(torch.cuda.device_count())      # GPU 数量
print(torch.cuda.get_device_name(0))  # GPU 名称
```

### to(device)

将 Tensor 或模型移动到指定设备。

```python
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
x = torch.randn(3, 4).to(device)
model = torch.nn.Linear(4, 2).to(device)
y = model(x)  # 输入和模型必须在同一设备
```

### device context

创建时直接指定设备。

```python
x = torch.randn(2, 3, device='cuda')
y = torch.zeros(2, 3, device=torch.device('cuda:0'))
```

### 多 GPU 概念

使用 `nn.DataParallel` 或 `DistributedDataParallel` 进行多 GPU 训练。

```python
import torch.nn as nn

model = nn.Linear(10, 5)
if torch.cuda.device_count() > 1:
    model = nn.DataParallel(model)  # 简单数据并行
model = model.to('cuda')
```

> **注意**：推荐使用 `DistributedDataParallel`（DDP）而非 `DataParallel`，前者效率更高。

### 显存管理 empty_cache

手动释放缓存的显存（不影响已分配的 Tensor）。

```python
import gc

del large_tensor       # 先删除引用
gc.collect()
torch.cuda.empty_cache()  # 释放缓存显存给系统
```

> **注意**：`empty_cache` 不会释放仍在使用的显存。调试显存问题可配合 `torch.cuda.memory_allocated()` 查看。

---

## 11. 数据加载与预处理

### Dataset 自定义

继承 `torch.utils.data.Dataset`，实现 `__len__` 和 `__getitem__`。

```python
from torch.utils.data import Dataset

class MyDataset(Dataset):
    def __init__(self, data, labels):
        self.data = data
        self.labels = labels

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx], self.labels[idx]

dataset = MyDataset(
    data=torch.randn(100, 10),
    labels=torch.randint(0, 2, (100,))
)
print(len(dataset))   # 100
x, y = dataset[0]
print(x.shape, y)     # torch.Size([10]) tensor(...)
```

### DataLoader

批量加载、打乱、多进程加速。

```python
from torch.utils.data import DataLoader

loader = DataLoader(
    dataset,
    batch_size=16,
    shuffle=True,
    num_workers=2,    # 多进程加载
    drop_last=False
)

for x_batch, y_batch in loader:
    print(x_batch.shape)  # torch.Size([16, 10])
    break
```

### TensorDataset

快速将多个 Tensor 组合为 Dataset，无需自定义类。

```python
from torch.utils.data import TensorDataset, DataLoader

X = torch.randn(50, 5)
Y = torch.randint(0, 3, (50,))
dataset = TensorDataset(X, Y)
loader = DataLoader(dataset, batch_size=10, shuffle=True)
```

### torchvision.transforms 简介

图像预处理流水线，用 `Compose` 串联多个变换。

```python
from torchvision import transforms

transform = transforms.Compose([
    transforms.ToTensor(),                    # PIL/numpy -> Tensor, [0,1] 归一化
    transforms.Normalize(                     # 标准化
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    ),
    transforms.Resize((224, 224)),            # 调整大小
])
# 使用: img_tensor = transform(pil_image)
```

> **注意**：`num_workers > 0` 在 macOS 上可能需要设环境变量或使用 `multiprocessing_context='spawn'`。

---

## 12. 模型构建 nn.Module

### 自定义 Module

继承 `nn.Module`，在 `__init__` 中定义层，在 `forward` 中定义前向计算。

```python
import torch
import torch.nn as nn

class MLP(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_dim, out_dim)

    def forward(self, x):
        x = self.relu(self.fc1(x))
        return self.fc2(x)

model = MLP(10, 32, 2)
x = torch.randn(4, 10)
print(model(x).shape)  # torch.Size([4, 2])
```

### parameters / modules / named_parameters

遍历模型的可训练参数和子模块。

```python
for name, param in model.named_parameters():
    print(name, param.shape)
# fc1.weight torch.Size([32, 10])
# fc1.bias torch.Size([32])
# fc2.weight torch.Size([2, 32])
# fc2.bias torch.Size([2])

print(sum(p.numel() for p in model.parameters()))  # 总参数量
```

### nn.Sequential

链式堆叠多个层，适合顺序模型。

```python
model = nn.Sequential(
    nn.Linear(10, 32),
    nn.ReLU(),
    nn.Dropout(0.5),
    nn.Linear(32, 2)
)
x = torch.randn(4, 10)
print(model(x).shape)  # torch.Size([4, 2])
```

### modules / children

遍历子模块（含嵌套）与直接子模块。

```python
for m in model.modules():   # 递归遍历所有子模块（含自身）
    print(type(m).__name__)

for m in model.children():  # 仅直接子模块
    print(type(m).__name__)
```

> **注意**：`forward` 中不要做参数初始化等副作用操作，只定义前向计算。自定义层和逻辑都放在 `__init__`。

---

## 13. 常用网络层

### Linear

全连接层：`y = xW^T + b`。

```python
layer = nn.Linear(in_features=10, out_features=3, bias=True)
x = torch.randn(5, 10)
print(layer(x).shape)  # torch.Size([5, 3])
```

### Conv2d

二维卷积层，输入形状 `(N, C_in, H, W)`。

```python
conv = nn.Conv2d(
    in_channels=3, out_channels=16,
    kernel_size=3, stride=1, padding=1
)
x = torch.randn(4, 3, 32, 32)  # (N, C, H, W)
print(conv(x).shape)           # torch.Size([4, 16, 32, 32])
```

### BatchNorm / Dropout

批量归一化与随机失活。

```python
bn = nn.BatchNorm2d(16)       # 对 16 通道做 BN
dp = nn.Dropout(p=0.5)        # 训练时 50% 置零

x = torch.randn(4, 16, 8, 8)
y = bn(x)
y = dp(y)
```

### RNN / LSTM

循环神经网络层，输入 `(seq_len, batch, input_size)` 或 `(batch, seq, input)`（设 `batch_first=True`）。

```python
lstm = nn.LSTM(
    input_size=10, hidden_size=20,
    num_layers=1, batch_first=True
)
x = torch.randn(4, 15, 10)  # (batch, seq_len, input_size)
out, (h, c) = lstm(x)
print(out.shape)  # torch.Size([4, 15, 20])
print(h.shape)    # torch.Size([1, 4, 20])
```

### Embedding

将整数索引映射为稠密向量。

```python
emb = nn.Embedding(num_embeddings=1000, embedding_dim=64)
idx = torch.randint(0, 1000, (4, 10))  # (batch, seq_len) 的整数索引
print(emb(idx).shape)  # torch.Size([4, 10, 64])
```

### MaxPool / AvgPool

最大池化与平均池化。

```python
maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
avgpool = nn.AvgPool2d(kernel_size=2, stride=2)
x = torch.randn(4, 16, 32, 32)
print(maxpool(x).shape)  # torch.Size([4, 16, 16, 16])
print(avgpool(x).shape)  # torch.Size([4, 16, 16, 16])
```

### Flatten

将多维输入展平为二维 `(N, -1)`。

```python
flat = nn.Flatten()
x = torch.randn(4, 16, 8, 8)
print(flat(x).shape)  # torch.Size([4, 1024])
```

> **注意**：`Dropout` 在 `model.eval()` 下自动关闭。`BatchNorm` 在 eval 模式下使用训练时的滑动统计量而非当前 batch 统计量。

---

## 14. 损失函数

### CrossEntropyLoss

多分类交叉熵损失（内置 `log_softmax + NLLLoss`）。输入是 logits（未经 softmax）。

```python
criterion = nn.CrossEntropyLoss()
logits = torch.randn(4, 3)   # (batch, num_classes)，未经 softmax
labels = torch.tensor([0, 2, 1, 0])
loss = criterion(logits, labels)
print(loss)  # tensor(scalar)
```

### MSELoss

均方误差损失，用于回归。

```python
criterion = nn.MSELoss()
pred = torch.randn(4, 1)
target = torch.randn(4, 1)
loss = criterion(pred, target)
```

### BCELoss / BCEWithLogitsLoss

二分类交叉熵。`BCEWithLogitsLoss` 输入 logits 更数值稳定，推荐使用。

```python
# BCEWithLogitsLoss（推荐，输入 logits）
criterion = nn.BCEWithLogitsLoss()
logits = torch.randn(4)
target = torch.tensor([1.0, 0.0, 1.0, 0.0])
loss = criterion(logits, target)

# BCELoss（输入需先过 sigmoid）
criterion2 = nn.BCELoss()
probs = torch.sigmoid(logits)
loss2 = criterion2(probs, target)
```

### NLLLoss

负对数似然损失，输入需先过 `log_softmax`。

```python
criterion = nn.NLLLoss()
log_probs = torch.log_softmax(torch.randn(4, 3), dim=1)
labels = torch.tensor([0, 2, 1, 0])
loss = criterion(log_probs, labels)
```

### L1Loss

平均绝对误差损失。

```python
criterion = nn.L1Loss()
pred = torch.randn(4, 1)
target = torch.randn(4, 1)
loss = criterion(pred, target)
```

> **注意**：`CrossEntropyLoss` 不需要手动加 softmax，传入原始 logits 即可。标签为 `LongTensor`（int64）。

---

## 15. 优化器

### SGD（含 momentum）

随机梯度下降，可配 momentum 和 weight_decay。

```python
import torch.optim as optim

model = nn.Linear(10, 2)
optimizer = optim.SGD(
    model.parameters(),
    lr=0.01,
    momentum=0.9,
    weight_decay=1e-4
)
```

### Adam / AdamW

自适应学习率优化器。`AdamW` 修正了权重衰减的实现方式，训练 Transformer 时常用。

```python
optimizer = optim.Adam(model.parameters(), lr=1e-3)
optimizer_w = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
```

### lr_scheduler

动态调整学习率。

```python
from torch.optim.lr_scheduler import StepLR, CosineAnnealingLR

# 每 30 步 lr 乘 0.1
scheduler = StepLR(optimizer, step_size=30, gamma=0.1)

# 余弦退火
scheduler_cos = CosineAnnealingLR(optimizer, T_max=100, eta_min=1e-6)

# 训练循环中每 epoch 调用
# scheduler.step()
```

### zero_grad / step 标准用法

```python
optimizer = optim.Adam(model.parameters(), lr=1e-3)
criterion = nn.MSELoss()

x = torch.randn(8, 10)
y = model(x)
target = torch.randn(8, 2)

optimizer.zero_grad()        # 1. 清空旧梯度
loss = criterion(y, target)  # 2. 计算损失
loss.backward()              # 3. 反向传播
optimizer.step()             # 4. 更新参数
```

> **注意**：`zero_grad()` 必须在 `backward()` 之前调用，否则梯度会累积。PyTorch 2.x 默认 `zero_grad(set_to_none=True)`，将梯度设为 None 而非 0，更省内存。

---

## 16. 训练循环与评估

### 标准训练循环模板

```python
import torch
import torch.nn as nn
import torch.optim as optim

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = nn.Sequential(nn.Linear(10, 32), nn.ReLU(), nn.Linear(32, 2)).to(device)
optimizer = optim.Adam(model.parameters(), lr=1e-3)
criterion = nn.CrossEntropyLoss()

# 假设 train_loader 已定义
model.train()
for epoch in range(num_epochs):
    for x_batch, y_batch in train_loader:
        x_batch, y_batch = x_batch.to(device), y_batch.to(device)

        optimizer.zero_grad()
        logits = model(x_batch)
        loss = criterion(logits, y_batch)
        loss.backward()
        optimizer.step()

    print(f"Epoch {epoch}, Loss: {loss.item():.4f}")
```

### model.train() / eval()

切换训练/评估模式，影响 Dropout 和 BatchNorm 行为。

```python
model.train()   # 启用 Dropout，BatchNorm 用当前 batch 统计
model.eval()    # 关闭 Dropout，BatchNorm 用滑动统计量
```

### 验证循环

评估时禁用梯度计算，节省显存和加速。

```python
model.eval()
correct, total = 0, 0

with torch.no_grad():          # 不记录梯度
    for x_batch, y_batch in val_loader:
        x_batch = x_batch.to(device)
        y_batch = y_batch.to(device)
        logits = model(x_batch)
        preds = logits.argmax(dim=1)
        correct += (preds == y_batch).sum().item()
        total += y_batch.size(0)

accuracy = correct / total
print(f"Val Accuracy: {accuracy:.4f}")
```

### 指标累计

用列表累积 batch 级指标，epoch 结束后汇总。

```python
losses = []
model.train()
for x_batch, y_batch in train_loader:
    optimizer.zero_grad()
    loss = criterion(model(x_batch), y_batch)
    loss.backward()
    optimizer.step()
    losses.append(loss.item())

epoch_loss = sum(losses) / len(losses)
```

> **注意**：验证/推理时务必同时 `model.eval()` + `torch.no_grad()`，缺一不可。`model.eval()` 改变层行为，`no_grad` 关闭 autograd。

---

## 17. 模型保存与加载

### 保存 / 加载 state_dict（推荐）

只保存模型参数，不保存模型结构，最安全灵活。

```python
# 保存
torch.save(model.state_dict(), 'model_weights.pth')

# 加载（需先创建同结构模型）
model = nn.Sequential(nn.Linear(10, 32), nn.ReLU(), nn.Linear(32, 2))
model.load_state_dict(torch.load('model_weights.pth'))
model.eval()  # 加载后记得切到评估模式
```

### 保存整个模型

用 pickle 序列化整个模型对象，依赖类定义的导入路径。

```python
torch.save(model, 'model_full.pth')
loaded = torch.load('model_full.pth')
```

> **注意**：不推荐保存整个模型，反序列化时类定义必须在同一路径，容易出错。

### 加载到 CPU

在无 GPU 的机器上加载 GPU 训练的模型。

```python
model.load_state_dict(torch.load('model_weights.pth', map_location='cpu'))
```

### Checkpoint（含优化器状态）

保存训练检查点，支持断点续训。

```python
# 保存 checkpoint
checkpoint = {
    'epoch': 50,
    'model_state_dict': model.state_dict(),
    'optimizer_state_dict': optimizer.state_dict(),
    'loss': 0.123,
}
torch.save(checkpoint, 'checkpoint.pth')

# 加载 checkpoint
ckpt = torch.load('checkpoint.pth')
model.load_state_dict(ckpt['model_state_dict'])
optimizer.load_state_dict(ckpt['optimizer_state_dict'])
start_epoch = ckpt['epoch']
```

> **注意**：加载 checkpoint 后，学习率调度器状态也需单独保存和恢复（`scheduler.state_dict()`）。

---

## 18. 随机数与复现性

### manual_seed

设置 CPU 随机种子，使结果可复现。

```python
torch.manual_seed(42)
print(torch.rand(3))  # 每次运行相同
```

### cuda.manual_seed

设置 GPU 随机种子。

```python
torch.manual_seed(42)          # CPU
torch.cuda.manual_seed(42)     # 当前 GPU
torch.cuda.manual_seed_all(42) # 所有 GPU
```

### torch.seed

返回当前随机种子，可用于记录实验状态。

```python
seed = torch.seed()
print(seed)  # e.g. 1234567890
torch.manual_seed(seed)  # 恢复
```

### deterministic 模式

启用确定性算法，牺牲一定性能换取完全可复现。

```python
torch.manual_seed(42)
torch.use_deterministic_algorithms(True)  # 强制确定性算法
# 部分操作可能因无确定性实现而报错
# 需配合环境变量: CUBLAS_WORKSPACE_CONFIG=:4096:8
```

### Generator

为特定操作创建独立的随机数生成器，隔离不同部分的随机性。

```python
g = torch.Generator()
g.manual_seed(42)
x = torch.rand(3, generator=g)  # 用独立 generator
```

> **注意**：`DataLoader` 的 `shuffle` 也可通过 `generator` 参数控制随机性。完全可复现还需设 `torch.backends.cudnn.deterministic = True`。

---

## 19. 性能与混合精度

### autocast（混合精度训练）

自动混合精度（AMP），在 GPU 上用 float16 加速、节省显存。

```python
scaler = torch.cuda.amp.GradScaler()

model.train()
for x_batch, y_batch in train_loader:
    x_batch = x_batch.to('cuda')
    y_batch = y_batch.to('cuda')

    optimizer.zero_grad()

    with torch.cuda.amp.autocast():      # 自动选 fp16/fp32
        logits = model(x_batch)
        loss = criterion(logits, y_batch)

    scaler.scale(loss).backward()        # 放大梯度防下溢
    scaler.step(optimizer)               # 反缩放并更新
    scaler.update()                      # 更新缩放因子
```

> **注意**：PyTorch 2.4+ 推荐 `torch.amp.autocast('cuda')` 写法，旧版 `torch.cuda.amp.autocast` 仍可用。

### GradScaler

与 `autocast` 配合，动态调整 loss 缩放因子防止 fp16 梯度下溢。见上例。

### torch.compile 简介

PyTorch 2.0+ 一键编译模型加速，利用 graph capture + 内核融合。

```python
model = torch.compile(model)  # 编译后正常使用
# 首次调用有编译开销，后续推理/训练更快
out = model(torch.randn(8, 10))
```

### DDP 概念说明

`DistributedDataParallel` 是多机多卡训练的推荐方案，比 `DataParallel` 高效。

```python
# 典型 DDP 流程（简化）
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

# 1. 初始化进程组
dist.init_process_group(backend='nccl')
# 2. 模型包裹 DDP
model = model.to(local_rank)
model = DDP(model, device_ids=[local_rank])
# 3. 使用 DistributedSampler 采样
```

> **注意**：DDP 通常配合 `torchrun` 启动器使用，每个进程处理一部分数据。`compile` + DDP 可组合使用获得最大加速。

---

## 20. 常用工具

### tqdm 进度条集成

用 `tqdm` 显示训练进度。

```python
from tqdm import tqdm

model.train()
for x_batch, y_batch in tqdm(train_loader, desc="Training"):
    optimizer.zero_grad()
    loss = criterion(model(x_batch), y_batch)
    loss.backward()
    optimizer.step()
```

### torch.profiler 简介

性能分析工具，定位瓶颈。

```python
from torch.profiler import profile, ProfilerActivity

with profile(activities=[ProfilerActivity.CPU]) as prof:
    model(torch.randn(8, 10))

print(prof.key_averages().table(sort_by='cpu_time_total', row_limit=10))
```

### torchsummary 模型摘要

打印模型结构和参数量（需安装 `torchsummary` 或用 `torchinfo`）。

```python
from torchsummary import summary

model = nn.Sequential(nn.Linear(10, 32), nn.ReLU(), nn.Linear(32, 2))
summary(model, input_size=(10,))
# 输出各层类型、输出形状、参数量
```

### torch.utils 概览

常用子模块速览：

| 模块                          | 用途                     |
|-------------------------------|--------------------------|
| `torch.utils.data`           | Dataset / DataLoader     |
| `torch.utils.tensorboard`    | TensorBoard 日志写入      |
| `torch.utils.checkpoint`     | 梯度检查点（省显存）       |
| `torch.utils.mobile_optimizer` | 移动端部署优化           |

```python
# TensorBoard 示例
from torch.utils.tensorboard import SummaryWriter

writer = SummaryWriter('runs/experiment1')
for epoch in range(10):
    writer.add_scalar('Loss/train', 0.5 / (epoch + 1), epoch)
writer.close()
# 终端运行 tensorboard --logdir=runs 查看
```

> **注意**：`torchinfo` 是 `torchsummary` 的现代替代，支持更多功能（嵌套模型、dict 输入等）。

---
