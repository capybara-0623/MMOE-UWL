from tensorflow.keras.layers import Input, Dense, Dropout, LayerNormalization
from tensorflow.keras.models import Model
from mmoe_layers import MMoE
from transformer_layers import TransformerEncoder

# 设置模型参数
num_experts = 8
num_tasks = 3
num_heads = 4
num_layers = 2
hidden_size = 64
input_shape = (50,)

# 输入层
input_layer = Input(shape=input_shape)

# Transformer Encoder层
encoder_layer = TransformerEncoder(num_layers=num_layers, hidden_size=hidden_size, num_heads=num_heads)(input_layer)

# MMoE层
mmoe_layers = MMoE(units=hidden_size, num_experts=num_experts, num_tasks=num_tasks)(encoder_layer)

# 输出层
output_layers = []
for index, task_layer in enumerate(mmoe_layers):
    task_layer = Dropout(rate=0.5)(task_layer)
    task_layer = LayerNormalization()(task_layer)
    task_layer = Dense(units=1, activation='sigmoid')(task_layer)
    output_layers.append(task_layer)

# 编译模型
model = Model(inputs=[input_layer], outputs=output_layers)
model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

# 打印模型结构
model.summary()
