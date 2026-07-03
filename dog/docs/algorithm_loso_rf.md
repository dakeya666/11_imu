# 狗 IMU 行为识别 — 算法原理（Phase A Baseline）

## 1. 整体流程

```mermaid
flowchart LR
  IMU["原始 IMU 时序\n100Hz → 25Hz"] --> Window["滑窗切分\n2s 窗 / 1s 步长"]
  Window --> Feature["特征提取\n(RF) 或 原始波形 (DL)"]
  Feature --> Model["分类器\nRF / 1D-CNN / CNN-LSTM"]
  Model --> Pred["姿态/行为标签"]
  Pred --> LOSO["LOSO 交叉验证\n逐狗留出评估"]
```

**输入**：每只狗颈圈/颈部 IMU 的三轴加速度 `(ax, ay, az)`，重采样到 25 Hz。

**输出**：每个 2 秒窗口对应的姿态类别（standing / sitting / lying down / walking / body shake）。

---

## 2. 滑窗（Windowing）

连续 IMU 信号按固定长度切段：

- 窗长 2 s → 25 Hz × 2 = **50 个时间点 × 3 通道**
- 步长 1 s → 相邻窗口重叠 50%，样本量更大
- 每个窗口的标签：窗内帧标签的**多数投票**（≥80% 一致才保留）

只在**同一姿态的连续片段**内滑窗，并在片段首尾各去掉 0.25 s（减少姿态切换边界的噪声标签）。

---

## 3. Random Forest（RF）

### 原理

RF 是**集成学习**：训练多棵决策树，每棵树在随机子样本 + 随机子特征上生长，最终投票得出类别。

```
窗口 (50×3) → 手工特征向量 (21维) → 200棵决策树投票 → 姿态类别
```

### 手工特征（每个通道 6 个 + 合成模 3 个）

| 特征 | 含义 |
|------|------|
| mean / std | 均值、标准差 |
| min / max | 极值 |
| RMS | 均方根，反映能量 |
| mean \|x\| | 平均绝对值 |
| \|a\| 的 mean/std/max | 三轴合成加速度模的统计量 |

**优点**：可解释、训练快、小样本类有时仍有效。  
**缺点**：特征需人工设计，难以捕获复杂时序模式。

---

## 4. LOSO（Leave-One-Subject-Out）

### 原理

**按狗划分**，而非随机打乱窗口：

```
42 只狗 → 42 折
第 k 折：第 k 只狗的全部窗口做测试，其余 41 只狗做训练
```

```mermaid
flowchart TB
  subgraph fold1 [Fold1_held_out_dog_0]
    Train1["训练: 狗 1..41"]
    Test1["测试: 狗 0"]
  end
  subgraph fold2 [Fold2_held_out_dog_1]
    Train2["训练: 狗 0,2..41"]
    Test2["测试: 狗 1"]
  end
  fold1 --> Merge["合并全部 OOF 预测"]
  fold2 --> Merge
  Merge --> Metrics["macro-F1 / 混淆矩阵"]
```

### 为什么用 LOSO

- 同一只狗的不同窗口**高度相关**，随机划分会导致同狗数据同时出现在 train/test → **指标虚高**
- LOSO 模拟「从未见过的新狗」，更接近项圈产品部署场景
- 与 Mendeley 数据集相关论文（mmarcato、Vehkaoja 2022）评估协议一致

### 指标

- **macro-F1**：各类 F1 的算术平均（对少数类 body shake 更公平）
- **accuracy**：整体正确率（多数类 standing/walking 会主导）

---

## 5. LOSO + RF 合在一起做什么

**LOSO+RF** = 在 LOSO 的每一折上，用 RF 做窗口级姿态分类：

1. 预处理 → 15063 个窗口，42 只狗
2. 对每只 held-out 狗：
   - 从其余 ~14700 窗口提取手工特征，训练 RF（200 棵树）
   - 在 held-out 狗的 ~360 窗口上预测
3. 合并 42 折全部预测，计算一次 macro-F1

全量 42 折 × RF 200 树 ≈ **数分钟到数十分钟**（取决于 CPU），之前 shell 卡住 partly 因为：
- 输出目录不存在导致 `tee` 失败
- 42 折全量 DL 训练更慢（每折 15 epoch）

---

## 6. 深度学习 Baseline（对比用）

| 模型 | 输入 | 结构 |
|------|------|------|
| **1D-CNN** | 原始 (3, 50) 波形 | 3 层 Conv1d + 全局池化 + FC |
| **CNN-LSTM** | 同上 | Conv 前端 + BiLSTM + FC |

同样走 LOSO；网络直接从波形学特征，无需手工特征，但每折需梯度训练，全量更耗时。

---

## 7. Smoke Test vs 全量实验

| 模式 | 折数 | RF 树数 | DL epoch | 用途 |
|------|------|---------|----------|------|
| `--smoke-test` | 2 折 | 10 | 2 | 验证脚本可跑通 |
| 全量 | 42 折 | 200 | 15 | 正式论文结果 |

```bash
# 仅 smoke test（推荐先跑这个）
bash dog/scripts/03_smoke_test.sh
```
