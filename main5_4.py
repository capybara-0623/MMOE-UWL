import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"

import argparse
import warnings

warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn import metrics
# from tensorflow.keras.layers import Input, Dense, Concatenate
from processtransformer import constants
from processtransformer.data import loader
from processtransformer.models import transformer
from tensorflow.keras.initializers import VarianceScaling
# from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from processtransformer.models import transformer
from tensorflow.python.keras.layers import Input, Dense, Concatenate
from tensorflow.python.keras.models import Model
from DeepCTRmaster.deepctr.models.multitask import PLE
from DeepCTRmaster.deepctr.feature_column import SparseFeat, DenseFeat, DEFAULT_GROUP_NAME
import torch
import torch.nn as nn
import random
import numpy as np

seed = 85
random.seed(seed)
np.random.seed(seed)
tf.random.set_seed(seed)

parser = argparse.ArgumentParser(description="Process Transformer - Next Time Prediction.")

parser.add_argument("--dataset", default="BPIC2012_A", type=str, help="dataset name")

parser.add_argument("--model_dir", default="./models", type=str, help="model directory")

parser.add_argument("--result_dir", default="./results", type=str, help="results directory")

parser.add_argument("--next_act_dir", default="./results/next_activity", type=str, help="next_act directory")

parser.add_argument("--next_time_dir", default="./results/next_time", type=str, help="next_time directory")

parser.add_argument("--remaining_time_dir", default="./results/remaining_time", type=str,
                    help="remaining_time directory")

parser.add_argument("--task", type=constants.Task,
                    default=constants.Task.TIMES, help="task name")

parser.add_argument("--epochs", default=1, type=int, help="number of total epochs")

parser.add_argument("--batch_size", default=4, type=int, help="batch size")

parser.add_argument("--learning_rate", default=0.002, type=float,
                    help="learning rate")

parser.add_argument("--gpu", default=0, type=int,
                    help="gpu id")

args = parser.parse_args()
os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

if __name__ == "__main__":
    # 创建和保存模型
    model_path = f"{args.model_dir}/{args.dataset}"
    if not os.path.exists(model_path):
        os.makedirs(model_path)
    model_path = f"{model_path}/predict_ckpt"

    result_path = f"{args.result_dir}/{args.dataset}"
    if not os.path.exists(result_path):
        os.makedirs(result_path)
    result_path = f"{result_path}/results"

    next_act_path = f"{args.next_act_dir}"
    if not os.path.exists(next_act_path):
        os.makedirs(next_act_path)
    next_act_path = f"{next_act_path}/next_act_predict"

    next_time_path = f"{args.next_time_dir}"
    if not os.path.exists(next_time_path):
        os.makedirs(next_time_path)
    next_time_path = f"{next_time_path}/next_time_predict"

    remaining_time_path = f"{args.remaining_time_dir}"
    if not os.path.exists(remaining_time_path):
        os.makedirs(remaining_time_path)
    remaining_time_path = f"{remaining_time_path}/remaining_time_predict"

    # 创建加载数据对象
    data_loader = loader.LogsDataLoader(name=args.dataset)
    # 加载下一个事件数据
    (train_act_df, test_act_df, x_word_dict, y_word_dict, max_case_length,
     vocab_size, num_output) = data_loader.load_data(constants.Task.NEXT_ACTIVITY)
    # 加载时间任务数据
    (train_time_df, test_time_df, x_word_dict1, y_word_dict1, max_case_length1,
     vocab_size1, num_output1) = data_loader.load_data(constants.Task.TIMES)

    # 准备下一个事件任务数据
    train_token_act_x, train_token_act_y = data_loader.prepare_data_next_activity(train_act_df,
                                                                                  x_word_dict, y_word_dict,
                                                                                  max_case_length)
    # 准备时间任务数据
    (train_token_x, train_time_x,
     train_token_next_time, train_token_rmain, time_scaler, y_scaler, y_scaler1) = data_loader.prepare_data_times(
        train_time_df,
        x_word_dict1, max_case_length1)
    train_data = np.hstack((train_token_x, train_time_x))  # train_token_act_x(17107,15) train_time_x(17107,3)
    def process_data(train_data):
        train_data_frame = pd.DataFrame(train_data)
        # print(train_data_frame)
        dnn_feature_columns = []
        data_type=train_data_frame.loc[0].to_dict()
        for i in train_data_frame.columns.tolist():
            group_name = DEFAULT_GROUP_NAME
            if data_type[i].is_integer():
                dnn_feature_columns.append(
                    SparseFeat('sparse_feature_' + str(i), 20, 4, dtype=tf.int32,
                               group_name=group_name))
            else:
                dnn_feature_columns.append(
                    DenseFeat('dense_feature_' + str(i), 1, dtype=tf.float32,
                              ))
        model_input_dir = {}
        for index, (key, value) in enumerate(train_data_frame.to_dict(orient='list').items()):
            if data_type[int(key)].is_integer():
                model_input_dir['sparse_feature_' + str(key)] = tf.convert_to_tensor(value, dtype=tf.float32)
            else:
                model_input_dir['dense_feature_' + str(key)] = tf.convert_to_tensor(value, dtype=tf.float32)
        return dnn_feature_columns,model_input_dir

    train_label = [train_token_act_y, train_token_next_time, train_token_rmain]
    num_features = train_data.shape[1]
    dict_outputs = {
        'out1': max_case_length,
        'out2': train_token_rmain.shape[1],
        'out3': train_token_rmain.shape[1]
    }
    output_info = [(dict_outputs[key], key) for key in sorted(dict_outputs.keys())]

    input_layer = Input(shape=(num_features,))
    merge_feature = transformer.merge_feature(
        input=input_layer, max_case_length=max_case_length, vocab_size=vocab_size)
    dnn_feature_columns,model_input_dir=process_data(train_data)
    model = PLE(dnn_feature_columns=dnn_feature_columns,num_classes=len(y_word_dict1),
                num_levels=3, 
                expert_dnn_hidden_units=(128, 64,),
                tower_dnn_hidden_units=(64, 32,),
                gate_dnn_hidden_units=(128, 64,),
                task_types=['multiclass', 'regression', 'regression'], task_names=['dense_3', 'dense_4', 'dense_5'])

    
    
    task_types = ["dense_3", "dense_4", "dense_5"]
    optimizer = tf.keras.optimizers.Adam(args.learning_rate)
    losses = []
    
    task_weight = [tf.Variable(0.0, trainable=True), tf.Variable(0.0, trainable=True), tf.Variable(0.0, trainable=True)]
    sess = tf.compat.v1.Session()
    def out1_loss(y_true, y_pred):
        # loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True, )(y_true, y_pred)
        # losses.append(tf.math.exp(-1 * task_weight[0]) * loss + task_weight[0])
        # return loss
        with tf.GradientTape() as tape:
            loss = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True, )(y_true, y_pred)
            loss_n=tf.math.exp(-1 * task_weight[0]) * loss + task_weight[0]
            losses.append(loss_n)
        #optimizer.apply_gradients(zip(gradients, model.trainable_variables + task_weight))
        return loss_n
        


    def out2_loss(y_true, y_pred):
        # loss = tf.keras.losses.LogCosh()(y_true, y_pred)
        # losses.append(tf.math.exp(-1 * task_weight[1]) * loss + task_weight[1])
        # return loss
        with tf.GradientTape() as tape:
            loss = tf.keras.losses.LogCosh()(y_true, y_pred)
            loss_n=tf.math.exp(-1 * task_weight[1]) * loss + task_weight[1]
            losses.append(loss_n)
        #optimizer.apply_gradients(zip(gradients, model.trainable_variables + task_weight))
        return loss_n


    def out3_loss(y_true, y_pred):
        with tf.GradientTape() as tape:
            loss = tf.keras.losses.LogCosh()(y_true, y_pred)
            #tf.div(loss, 2*tf.exp(task_weight[2])) + task_weight[2] / 2
            #tf.math.exp(-1 * task_weight[2]) * loss + task_weight[2]
            loss_n=tf.math.exp(-1 * task_weight[2]) * loss + task_weight[2]
            losses.append(loss_n)

            total_loss = tf.add_n(losses)
            gradients = tape.gradient(total_loss, model.trainable_variables + task_weight)
        global optimizer
        optimizer.apply_gradients(zip(gradients, model.trainable_variables + task_weight))
        losses.clear()
        return loss_n


    loss_func = {"dense_3": out1_loss, "dense_4": out2_loss, "dense_5": out3_loss}
    
    
    
    metric_list = []
    model.compile(optimizer=optimizer,
                  loss=loss_func)
    # Print out model architecture summary
    model.summary()

    model_checkpoint_callback = tf.keras.callbacks.ModelCheckpoint(
        filepath=model_path,
        save_weights_only=True,
        monitor="loss", save_best_only=True)

    # 训练模型
    model.fit(model_input_dir, train_label,
              epochs=args.epochs, batch_size=args.batch_size,
              verbose=2, callbacks=[model_checkpoint_callback])

    ################# check the k-values #########################################
    # 评估模型
    k, accuracies, fscores, precisions, recalls, maes, mses, rmses, maes1, mses1, rmses1 = [], [], [], [], [], [], [], [], [], [], []
    for i in range(max_case_length):
        test_data_subset = test_act_df[test_act_df["k"] == i]
        test_data_subset1 = test_time_df[test_time_df["k"] == i]
        if len(test_data_subset) > 0:
            test_token_act_x, test_y1 = data_loader.prepare_data_next_activity(test_data_subset,
                                                                               x_word_dict, y_word_dict,
                                                                               max_case_length)
            test_token_x, test_time_x, test_y2, test_y3, _, _, _ = data_loader.prepare_data_times(
                test_data_subset1, x_word_dict, max_case_length, time_scaler, y_scaler, y_scaler1, False)

            test_data = np.hstack((test_token_x, test_time_x))
            dnn_feature_columns, model_input_dir = process_data(test_data)
            y_pred = model.predict(model_input_dir)
            # print(y_pred)
            # 下一个事件预测评估
            y_pred1 = np.argmax(y_pred[0], axis=1)  # 获取分类值
            accuracy = metrics.accuracy_score(test_y1, y_pred1)
            precision, recall, fscore, _ = metrics.precision_recall_fscore_support(
                test_y1, y_pred1, average="weighted")
            # 下一个事件时间评估
            y_pred2 = y_pred[1]
            _test_y2 = y_scaler.inverse_transform(test_y2)
            _y_pred2 = y_scaler.inverse_transform(y_pred2)
            # 剩余时间评估
            y_pred3 = y_pred[2]
            _test_y3 = y_scaler1.inverse_transform(test_y3)
            _y_pred3 = y_scaler1.inverse_transform(y_pred3)

            k.append(i)
            # 输出下一个事件结果
            accuracies.append(accuracy)
            fscores.append(fscore)
            precisions.append(precision)
            recalls.append(recall)
            # 输出下一个事件时间结果
            maes.append(metrics.mean_absolute_error(_test_y2, _y_pred2))
            mses.append(metrics.mean_squared_error(_test_y2, _y_pred2))
            rmses.append(np.sqrt(metrics.mean_squared_error(_test_y2, _y_pred2)))
            # 输出剩余时间事件结果
            maes1.append(metrics.mean_absolute_error(_test_y3, _y_pred3))
            mses1.append(metrics.mean_squared_error(_test_y3, _y_pred3))
            rmses1.append(np.sqrt(metrics.mean_squared_error(_test_y3, _y_pred3)))
    k.append(i + 1)
    accuracies.append(np.mean(accuracy))
    fscores.append(np.mean(fscores))
    precisions.append(np.mean(precisions))
    recalls.append(np.mean(recalls))

    maes.append(np.mean(maes))
    mses.append(np.mean(mses))
    rmses.append(np.mean(rmses))

    maes1.append(np.mean(maes1))
    mses1.append(np.mean(mses1))
    rmses1.append(np.mean(rmses1))

    print('Average accuracy across all prefixes:', np.mean(accuracies))
    print('Average f-score across all prefixes:', np.mean(fscores))
    print('Average precision across all prefixes:', np.mean(precisions))
    print('Average recall across all prefixes:', np.mean(recalls))

    print('Average MAE across all prefixes:', np.mean(maes))
    print('Average MSE across all prefixes:', np.mean(mses))
    print('Average RMSE across all prefixes:', np.mean(rmses))

    print('Average MAE1 across all prefixes:', np.mean(maes1))
    print('Average MSE1 across all prefixes:', np.mean(mses1))
    print('Average RMSE1 across all prefixes:', np.mean(rmses1))
    # 写入表格数据
    results_df = pd.DataFrame({"k": k, "accuracy": accuracies, "fscore": fscores,
                               "precision": precisions, "recall": recalls, "mean_absolute_error": maes,
                               "mean_squared_error": mses,
                               "root_mean_squared_error": rmses, "mean_absolute_error1": maes1,
                               "mean_squared_error1": mses1,
                               "root_mean_squared_error1": rmses1})
    results_df.to_csv(result_path + ".csv", index=False)

    test, test1 = data_loader.prepare_data_next_activity(
        test_act_df, x_word_dict, y_word_dict, max_case_length)
    test2, test_time, test3, test4, __, ___, _____ = data_loader.prepare_data_times(
        test_time_df, x_word_dict, max_case_length, time_scaler, y_scaler, y_scaler1, False)
    dnn_feature_columns, model_input_dir = process_data(np.hstack((test, test_time)))
    y_p = model.predict(model_input_dir)
    # 下一个事件预测结果
    y_p1 = np.argmax(y_p[0], axis=1)
    next_act_df = pd.DataFrame({"true value": test1, "predict value": y_p1})
    next_act_df.to_csv(next_act_path + ".csv", index=False)
    # 下一个事件时间预测结果
    y_p2 = y_p[1]
    test3 = y_scaler.inverse_transform(test3)
    y_p2 = y_scaler.inverse_transform(y_p2)
    test3 = test3.tolist()
    y_p2 = y_p2.tolist()
    next_time_df = pd.DataFrame({"true value": test3, "predict value": y_p2})
    next_time_df.to_csv(next_time_path + ".csv", index=False)
    # 剩余时间预测结果
    y_p3 = y_p[2]
    test4 = y_scaler.inverse_transform(test4)
    y_p3 = y_scaler.inverse_transform(y_p3)
    test4 = test4.tolist()
    y_p3 = y_p3.tolist()
    remaining_time_df = pd.DataFrame({"true value": test4, "predict value": y_p3})
    remaining_time_df.to_csv(remaining_time_path + ".csv", index=False)
    
    
    
    
    # ... (之前的代码保持不变)

# 自定义训练循环
# def custom_training_loop(model, optimizer, loss_func, train_data, train_label, epochs, batch_size):
#     num_samples = train_data['sparse_feature_0'].shape[0]  # 假设 'sparse_feature_0' 是第一个特征
#     num_batches = num_samples // batch_size
    
#     for epoch in range(epochs):
#         total_loss = 0.0
        
#         for batch in range(num_batches):
#             start_idx = batch * batch_size
#             end_idx = start_idx + batch_size
#             batch_data = {key: value[start_idx:end_idx] for key, value in train_data.items()}
#             batch_labels = [label[start_idx:end_idx] for label in train_label]
            
#             with tf.GradientTape() as tape:
#                 y_preds = model(batch_data, training=True)
#                 batch_loss = 0.0
#                 for i, (y_true, y_pred) in enumerate(zip(batch_labels, y_preds)):
#                     batch_loss += loss_func[f'dense_{i+3}'](y_true, y_pred)
                
#             gradients = tape.gradient(batch_loss, model.trainable_variables + task_weight)
#             optimizer.apply_gradients(zip(gradients, model.trainable_variables + task_weight))
            
#             total_loss += batch_loss.numpy()
        
#         print(f'Epoch {epoch + 1}, Loss: {total_loss / num_batches}')

# # ... (之前的代码保持不变，直到 model 定义部分)

# # 初始化优化器和任务权重
# optimizer = tf.keras.optimizers.Adam(args.learning_rate)
# task_weight = [tf.Variable(0.0, trainable=True), tf.Variable(0.0, trainable=True), tf.Variable(0.0, trainable=True)]

# # 定义损失函数（简化版，不包含梯度计算）
# def out1_loss(y_true, y_pred):
#     loss = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True)(y_true, y_pred)
#     loss_n = tf.math.exp(-1 * task_weight[0]) * loss + task_weight[0]
#     return loss_n

# def out2_loss(y_true, y_pred):
#     loss = tf.keras.losses.LogCosh()(y_true, y_pred)
#     loss_n = tf.math.exp(-1 * task_weight[1]) * loss + task_weight[1]
#     return loss_n

# def out3_loss(y_true, y_pred):
#     loss = tf.keras.losses.LogCosh()(y_true, y_pred)
#     loss_n = tf.math.exp(-1 * task_weight[2]) * loss + task_weight[2]
#     return loss_n

# loss_func = {"dense_3": out1_loss, "dense_4": out2_loss, "dense_5": out3_loss}

# # 准备训练数据（假设 train_data 已经是一个字典，键为特征名，值为对应的特征数据）
# # train_data = ...

# # 使用自定义训练循环进行训练
# custom_training_loop(model, optimizer, loss_func, train_data, train_label, args.epochs, args.batch_size)

# # ... (之后的代码保持不变)