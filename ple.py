import tensorflow as tf
from tensorflow.keras.layers import Layer, Input, Dense, Concatenate
from tensorflow.keras.models import Model

class PLE(Layer):
    def __init__(self,
                 num_levels,
                 num_experts,
                 num_tasks,
                 expert_dnn_hidden_units,
                 tower_dnn_hidden_units,
                 gate_dnn_hidden_units,
                 use_expert_bias=True,
                 use_gate_bias=True,
                 expert_activation='relu',
                 gate_activation='softmax',
                 **kwargs):
        super(PLE, self).__init__(**kwargs)
        self.num_levels = num_levels
        self.num_experts = num_experts
        self.num_tasks = num_tasks
        self.expert_dnn_hidden_units = expert_dnn_hidden_units
        self.tower_dnn_hidden_units = tower_dnn_hidden_units
        self.gate_dnn_hidden_units = gate_dnn_hidden_units
        self.use_expert_bias = use_expert_bias
        self.use_gate_bias = use_gate_bias
        self.expert_activation = expert_activation
        self.gate_activation = gate_activation

    def build(self, input_shape):
        # Placeholder for expert networks
        self.experts = []
        for _ in range(self.num_experts):
            expert = self._build_expert(input_shape)
            self.experts.append(expert)

        # Placeholder for gate networks
        self.gates = []
        for _ in range(self.num_tasks):
            gate = self._build_gate(input_shape)
            self.gates.append(gate)

        # Placeholder for tower networks
        self.towers = []
        for _ in range(self.num_tasks):
            tower = self._build_tower(self.expert_dnn_hidden_units[-1])
            self.towers.append(tower)

        super(PLE, self).build(input_shape)

    
    def _build_expert(self, input_shape):
        expert = Dense(self.expert_dnn_hidden_units[0], activation=self.expert_activation, use_bias=self.use_expert_bias,
                       kernel_initializer='VarianceScaling', name='expert_1', input_shape=input_shape[1:])
        for i in range(1, len(self.expert_dnn_hidden_units)):
            # 直接使用 expert 作为输入
            expert = Dense(self.expert_dnn_hidden_units[i], activation=self.expert_activation, use_bias=self.use_expert_bias,
                           kernel_initializer='VarianceScaling', name=f'expert_{i+1}')(expert)
        return expert
    
    
    
    def _build_gate(self, input_shape):
        gate = Dense(self.num_experts, activation=self.gate_activation, use_bias=self.use_gate_bias,
                     kernel_initializer='VarianceScaling', name='gate', input_shape=input_shape[1:])
        # 注意：通常情况下，门控网络可能只需要一个 Dense 层
        # 但为了保持与 _build_expert 的一致性，这里保留了循环
        for i in range(1, len(self.gate_dnn_hidden_units) + 1):  # 假设 gate_dnn_hidden_units 至少有一个元素
            gate = Dense(self.num_experts if i < len(self.gate_dnn_hidden_units) else self.num_tasks,
                         activation=self.gate_activation, use_bias=self.use_gate_bias,
                         kernel_initializer='VarianceScaling', name=f'gate_{i}')(gate)
        return gate
    def _build_tower(self, input_dim):
        tower = Dense(self.tower_dnn_hidden_units[0], activation='relu', use_bias=True,
                      kernel_initializer='VarianceScaling', name='tower_1')
        for i in range(1, len(self.tower_dnn_hidden_units)):
            tower = Dense(self.tower_dnn_hidden_units[i], activation='relu', use_bias=True,
                          kernel_initializer='VarianceScaling', name=f'tower_{i+1}')(tower)
        return tower
    
    
    
    def call(self, inputs):
        expert_outputs = [expert(inputs) for expert in self.experts]
        gate_outputs = [gate(inputs) for gate in self.gates]

        ple_outputs = []
        for task_index in range(self.num_tasks):
            gate_output = gate_outputs[task_index]
            weighted_experts = []
            for expert_output, gate_weight in zip(expert_outputs, gate_output):
                weighted_expert = expert_output * gate_weight
                weighted_experts.append(weighted_expert)
            concatenated_experts = Concatenate()(weighted_experts)
            tower_output = self.towers[task_index](concatenated_experts)
            ple_outputs.append(tower_output)

        return ple_outputs

    def compute_output_shape(self, input_shape):
        output_shape = list(input_shape)
        output_shape[-1] = self.tower_dnn_hidden_units[-1]
        return [tuple(output_shape) for _ in range(self.num_tasks)]