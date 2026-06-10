# PyTorch 基础训练闭环实践

本项目是个人 AI 学习路线中的第一个 PyTorch 实践项目，目标是通过 FashionMNIST 分类任务，完整跑通 PyTorch 的基础训练流程。

项目重点不是追求最高准确率，而是掌握后续 RAG、Agent、LLM Serving 等 AI 工程项目所需的基础能力，包括 Tensor、Autograd、Dataset/DataLoader、nn.Module、训练循环、模型评估以及模型保存与加载。

---

## 1. 环境说明

- OS: Ubuntu / WSL
- Python: 3.10.20
- PyTorch: 2.12.0
- Device: CPU
- Conda env: ai-roadmap

```bash
conda create -n ai-roadmap python=3.10
conda activate ai-roadmap
pip install -r requirements.txt

## 2. 项目文件说明

| 文件 | 说明 |
|---|---|
| `test_env.py` | 测试 Python 和 PyTorch 环境 |
| `day1_tensor_basic.py` | Tensor 创建、基本属性、索引、reshape 和矩阵运算 |
| `day2_autograd_manual.py` | 手动实现线性回归和梯度下降 |
| `day2_autograd_optimizer.py` | 使用 `nn.Linear` 和 optimizer 实现线性回归 |
| `day3_dataset_dataloader.py` | 使用 Dataset/DataLoader 加载 FashionMNIST |
| `day4_train_mlp.py` | 构建 MLP 模型并完成训练 |
| `day5_eval_save.py` | 增加测试集评估、模型保存和加载 |
| `train_log.csv` | 记录每个 epoch 的 train loss 和 test accuracy |
| `fashionmnist_samples.png` | FashionMNIST 样例图片 |

## 3. 如何运行

激活环境：

bash
conda activate ai-roadmap

例如：
python day5_eval_save.py

markdown
运行 `day5_eval_save.py` 后，会生成：

- `train_log.csv`
- `fashion_mlp.pth`

其中 `fashion_mlp.pth` 是训练后的模型参数文件。


## 4. Tensor 基础

Tensor 是 PyTorch 中的核心数据结构，类似 NumPy array，但支持自动求导和 GPU 加速。

本项目中练习了：

- `torch.tensor()`
- `torch.ones_like()`
- `torch.zeros_like()`
- `shape`
- `dtype`
- `device`
- 索引与切片
- `reshape()`
- 矩阵乘法 `@`

## 5. Autograd 自动求导

PyTorch 通过计算图自动完成反向传播。

训练时的核心三步是：

```python
optimizer.zero_grad()
loss.backward()
optimizer.step()



## 6. Dataset / DataLoader

`Dataset` 负责定义数据集的访问方式，`DataLoader` 负责按 batch 加载数据。

本项目使用 FashionMNIST 数据集：

- 训练集：60000 张图片
- 测试集：10000 张图片
- 图片大小：1 x 28 x 28
- 类别数：10

## 7. MLP 模型结构

模型结构如下：

```python
self.net = nn.Sequential(
    nn.Flatten(),
    nn.Linear(28 * 28, 256),
    nn.ReLU(),
    nn.Linear(256, 128),
    nn.ReLU(),
    nn.Linear(128, 10),
)


## 8. CrossEntropyLoss

多分类任务中，模型最后一层直接输出 logits：

```python
logits = model(images)
loss = criterion(logits, labels)


## 9. 训练流程

每个 batch 的训练流程如下：

```python
logits = model(images)
loss = criterion(logits, labels)

optimizer.zero_grad()
loss.backward()
optimizer.step()


## 10. 评估流程

测试阶段使用：

```python
model.eval()

with torch.no_grad():
    logits = model(images)
    preds = torch.argmax(logits, dim=1)


## 11. 实验结果

训练 5 个 epoch 后结果如下：

```text
Epoch1/5, Loss: 0.5228, Test Acc: 0.8462
Epoch2/5, Loss: 0.3700, Test Acc: 0.8657
Epoch3/5, Loss: 0.3304, Test Acc: 0.8688
Epoch4/5, Loss: 0.3068, Test Acc: 0.8592
Epoch5/5, Loss: 0.2904, Test Acc: 0.8722
Loaded model test acc: 0.8722


## 12. 模型保存与加载

保存模型参数：

```python
torch.save(model.state_dict(), "fashion_mlp.pth")


## 13. 学习总结

通过本项目，完成了 PyTorch 最小训练闭环：

```text
Tensor
↓
Autograd
↓
Dataset / DataLoader
↓
nn.Module
↓
Forward
↓
Loss
↓
Backward
↓
Optimizer
↓
Evaluate
↓
Save / Load Model





