Python版本：3.10.8
CUDA版本：12.1
PyTorch版本：2.1.2+cu121

依赖库文件 requirements.txt 

创建虚拟环境
conda create -n env python=3.10.8
激活虚拟环境
source activate env

训练修改参数
可以运行时
python main5_1.py --dataset helpdesk
也可以直接修改代码中默认参数（在每个main前几行）
parser.add_argument("--dataset", default="BPIC2012_A", type=str, help="dataset name")

其他的参数比如学习率，batch_size，epochs等同理
数据集：
BPIC2012_A
BPIC2012_W
BPIC2012_O
helpdesk(最小)

project7/main5_1.py --MMOE
project7/main5_UWL.py --UWL+PLE
project7/main5_3.1.py --PLE
project7/main5_MMoE_UWL.py --UWL+MMOE
其他main的都是测试或者中间代码可以删除

---

## 训练脚本详细说明

### 1. main5_1.py -- MMoE (固定权重)

模型：MMoE (Multi-gate Mixture-of-Experts)
Loss权重：固定权重
训练方式：model.fit()

核心代码：
```python
# 创建MMoE模型
mmoe_layers = MMoE(
    units=8,
    num_experts=16,
    num_tasks=3
)(merge_feature)

# 为每个任务添加tower层
output_layers = []
for index, task_layer in enumerate(mmoe_layers):
    final_tower_layer = Dense(units=8, activation='relu')(task_layer)
    output_layer = Dense(units=output_info[index][0], name=output_info[index][1])(final_tower_layer)
    output_layers.append(output_layer)

# 编译模型（固定权重）
model.compile(
    optimizer=tf.keras.optimizers.Adam(args.learning_rate),
    loss={
        'out1': tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        "out2": tf.keras.losses.LogCosh(),
        'out3': tf.keras.losses.LogCosh()
    },
    loss_weights={'out1': 0.6, "out2": 2, "out3": 0.3}
)

# 训练模型
model.fit(train_data, train_label,
    epochs=args.epochs, 
    batch_size=args.batch_size, 
    verbose=2)
```

特点：
- 共享专家网络：所有任务共享同一组专家
- 独立门控网络：每个任务有自己的门控网络，动态分配专家权重
- 固定损失权重：手动设置每个任务的权重比例
- 简单高效：使用Keras标准的model.fit()训练

适用场景：
- 任务相关性较高的多任务学习
- 需要快速实现和训练的场景
- 对任务权重有先验知识的场景

---

### 2. main5_UWL.py -- UWL+PLE (动态权重)

模型：PLE (Progressive Layered Extraction)
Loss权重：动态权重 (Uncertainty Weighted Loss)
训练方式：自定义训练循环

核心代码：
```python
# 创建PLE模型
layers_output = PLE(
    dnnInput=merge_feature,
    num_levels=2,
    shared_expert_num=20,
    specific_expert_num=20,
    expert_dnn_hidden_units=(128, 64, 32),
    tower_dnn_hidden_units=(64, 32, 16),
    gate_dnn_hidden_units=(128, 64, 32),
    task_types=['multiclass', 'regression', 'regression'],
    task_names=['out1', 'out2', 'out3']
)

# 定义可训练的任务权重参数
task_weight = [
    tf.Variable(0.0, trainable=True),
    tf.Variable(0.0, trainable=True),
    tf.Variable(0.0, trainable=True)
]

# 自定义训练步骤
@tf.function
def train_step(features, labels, task_types, weight):
    losses = []
    
    with tf.GradientTape() as tape:
        for i, task_type in enumerate(task_types):
            out = model(features, training=True)
            task_loss = loss_func[task_types[i]](labels[i], out[i])
            # UWL公式：exp(-w) * L + w
            losses.append(2 * tf.math.exp(-1 * weight[i]) * task_loss + weight[i])
        
        loss = tf.add_n(losses)
        gradients = tape.gradient(loss, model.trainable_variables + weight)
    
    optimizer.apply_gradients(zip(gradients, model.trainable_variables + weight))
    
    train_loss(loss)
    train_task1_loss(losses[0])
    train_task2_loss(losses[1])
    train_task3_loss(losses[2])
    
    return loss, losses[0], losses[1], losses[2]

# 训练循环
for epoch in tqdm(range(1, epochs+1)):
    for feature, labels in train_ds:
        loss, loss1, loss2, loss3 = train_step(feature, labels, task_types, task_weight)
```

特点：
- 多层CGC结构：多层Customized Gate Control层
- 任务特定专家：每个任务有独立的专家网络
- 共享专家：所有任务共享部分专家网络
- 动态权重：自动学习每个任务的重要性权重
- 自定义训练循环：更灵活的训练控制

适用场景：
- 任务差异较大的多任务学习
- 需要自动平衡任务重要性的场景
- 需要减少负迁移的场景

---

### 3. main5_3.1.py -- PLE (固定权重)

模型：PLE (Progressive Layered Extraction)
Loss权重：固定权重
训练方式：model.fit()

核心代码：
```python
# 创建PLE模型
layers_output = PLE(
    dnnInput=merge_feature,
    num_levels=args.num_levels,
    shared_expert_num=args.shared_expert_num,
    specific_expert_num=args.specific_expert_num,
    expert_dnn_hidden_units=(128, 64),
    tower_dnn_hidden_units=(64, 32),
    gate_dnn_hidden_units=(128, 64),
    task_types=['multiclass', 'regression', 'regression'],
    task_names=['out1', 'out2', 'out3']
)

# 编译模型（固定权重）
model.compile(
    'adam',
    loss=[
        tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        tf.keras.losses.LogCosh(),
        tf.keras.losses.LogCosh()
    ],
    metrics=metric_list,
    loss_weights=[0.01, 2, 0.3]
)

# 训练模型
model.fit(model_input_dir, train_label,
    epochs=args.epochs,
    batch_size=args.batch_size,
    verbose=2)
```

特点：
- 多层CGC结构：多层Customized Gate Control层
- 任务特定专家：每个任务有独立的专家网络
- 共享专家：所有任务共享部分专家网络
- 固定损失权重：手动设置每个任务的权重比例
- 参数可配置：可通过命令行参数调整专家数量和层数

适用场景：
- 任务差异较大的多任务学习
- 需要减少负迁移的场景
- 对模型结构有精细控制需求的场景

---

### 4. main5_MMoE_UWL.py -- UWL+MMoE (动态权重)

模型：MMoE (Multi-gate Mixture-of-Experts)
Loss权重：动态权重 (Uncertainty Weighted Loss)
训练方式：自定义训练循环

核心代码：
```python
# 创建MMoE模型
mmoe_layers = MMoE(
    units=8,
    num_experts=16,
    num_tasks=3
)(merge_feature)

output_layers = []
for index, task_layer in enumerate(mmoe_layers):
    final_tower_layer = Dense(units=8, activation='relu')(task_layer)
    output_layer = Dense(units=output_info[index][0], name=output_info[index][1])(final_tower_layer)
    output_layers.append(output_layer)

model = Model(inputs=[input_layer], outputs=output_layers)

# 定义可训练的任务权重参数
task_weight = [
    tf.Variable(0.0, trainable=True),
    tf.Variable(0.0, trainable=True),
    tf.Variable(0.0, trainable=True)
]

# 自定义训练步骤
@tf.function
def train_step(features, labels, task_types, weight):
    losses = []
    
    with tf.GradientTape() as tape:
        for i, task_type in enumerate(task_types):
            out = model(features, training=True)
            task_loss = loss_func[task_types[i]](labels[i], out[i])
            # UWL公式：exp(-w) * L + w
            losses.append(tf.math.exp(-1 * weight[i]) * task_loss + weight[i])
        
        loss = tf.add_n(losses)
        gradients = tape.gradient(loss, model.trainable_variables + weight)
    
    optimizer.apply_gradients(zip(gradients, model.trainable_variables + weight))
    
    train_loss(loss)
    train_task1_loss(losses[0])
    train_task2_loss(losses[1])
    train_task3_loss(losses[2])
    
    return loss, losses[0], losses[1], losses[2]

# 训练循环
for epoch in tqdm(range(1, epochs+1)):
    for feature, labels in train_ds:
        loss, loss1, loss2, loss3 = train_step(feature, labels, task_types, task_weight)
```

特点：
- 共享专家网络：所有任务共享同一组专家
- 独立门控网络：每个任务有自己的门控网络
- 动态权重：自动学习每个任务的重要性权重
- 自定义训练循环：更灵活的训练控制
- 简洁高效：MMoE结构简单，训练速度快

适用场景：
- 任务相关性较高的多任务学习
- 需要自动平衡任务重要性的场景
- 需要快速训练和部署的场景

---

## UWL (Uncertainty Weighted Loss) 原理详解

### 核心思想

将每个任务的损失权重视为可学习参数，通过最小化总损失来自动调整权重，实现任务间的自动平衡。

### 数学公式

```
L_weighted = exp(-w) * L_original + w
```

其中：
- `w`：可训练的任务权重参数（标量）
- `L_original`：原始任务损失
- `exp(-w)`：损失缩放因子

### 梯度更新

对权重参数 `w` 的梯度：
```
∂L_weighted/∂w = -exp(-w) * L_original + 1
```

对模型参数 `θ` 的梯度：
```
∂L_weighted/∂θ = exp(-w) * ∂L_original/∂θ
```

### 效果分析

1. **损失大的任务**：
   - `L_original` 较大
   - `w` 会增大（因为梯度为正）
   - `exp(-w)` 减小
   - 该任务在总损失中的权重降低

2. **损失小的任务**：
   - `L_original` 较小
   - `w` 会减小（因为梯度为负）
   - `exp(-w)` 增大
   - 该任务在总损失中的权重提高

### 优势

1. **自动平衡**：无需手动调参，自动学习任务权重
2. **动态调整**：训练过程中权重会根据任务表现动态调整
3. **理论保证**：有理论支撑，避免某些任务主导训练
4. **简单实现**：只需添加可训练权重参数，修改损失函数

### 代码实现示例

```python
# 定义可训练权重
task_weight = [tf.Variable(0.0, trainable=True) for _ in range(num_tasks)]

# 在训练步骤中应用UWL
with tf.GradientTape() as tape:
    for i in range(num_tasks):
        task_loss = loss_func[i](labels[i], predictions[i])
        # UWL公式
        weighted_loss = tf.math.exp(-1 * task_weight[i]) * task_loss + task_weight[i]
        losses.append(weighted_loss)
    
    total_loss = tf.add_n(losses)
    # 计算梯度（包括模型参数和权重参数）
    gradients = tape.gradient(total_loss, model.trainable_variables + task_weight)

# 更新参数
optimizer.apply_gradients(zip(gradients, model.trainable_variables + task_weight))
```

---

## 模型对比总结

| 模型 | 文件 | Loss权重 | 专家结构 | 训练方式 | 适用场景 |
|------|------|----------|----------|----------|----------|
| MMoE | main5_1.py | 固定 | 共享专家+任务门控 | model.fit() | 任务相关性高 |
| MMoE+UWL | main5_MMoE_UWL.py | 动态 | 共享专家+任务门控 | 自定义循环 | 任务相关性高+自动平衡 |
| PLE | main5_3.1.py | 固定 | 共享+任务特定专家+多层CGC | model.fit() | 任务差异大 |
| PLE+UWL | main5_UWL.py | 动态 | 共享+任务特定专家+多层CGC | 自定义循环 | 任务差异大+自动平衡 |

---

## 推荐使用

1. **快速实验**：使用 main5_1.py (MMoE固定权重)
2. **任务差异大**：使用 main5_3.1.py (PLE固定权重)
3. **需要自动平衡**：使用 main5_MMoE_UWL.py (MMoE+UWL)
4. **最佳性能**：使用 main5_UWL.py (PLE+UWL)

---

## 其他说明

其他main文件都是测试或者中间代码，可以删除。（不建议）

主要训练脚本：
- main5_1.py
- main5_UWL.py
- main5_3.1.py
- main5_MMoE_UWL.py
