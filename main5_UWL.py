import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"

import argparse
import warnings

# warnings.filterwarnings("ignore")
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
from tqdm import tqdm

seed = 85
random.seed(seed)
np.random.seed(seed)
tf.random.set_seed(seed)
print(np.__version__ )   
print(torch.version.cuda )
parser = argparse.ArgumentParser(description="Process Transformer - Next Time Prediction.")

parser.add_argument("--dataset", default="helpdesk", type=str, help="dataset name")

parser.add_argument("--model_dir", default="./models", type=str, help="model directory")

parser.add_argument("--result_dir", default="./results", type=str, help="results directory")

parser.add_argument("--next_act_dir", default="./results/next_activity", type=str, help="next_act directory")

parser.add_argument("--next_time_dir", default="./results/next_time", type=str, help="next_time directory")

parser.add_argument("--remaining_time_dir", default="./results/remaining_time", type=str, help="remaining_time directory")

parser.add_argument("--task", type=constants.Task, 
    default=constants.Task.TIMES,  help="task name")

parser.add_argument("--epochs", default=10, type=int, help="number of total epochs")

parser.add_argument("--batch_size", default=8, type=int, help="batch size")

parser.add_argument("--learning_rate", default=0.002, type=float,
                    help="learning rate")

parser.add_argument("--gpu", default=0, type=int, 
                    help="gpu id")

args = parser.parse_args()
os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

if __name__ == "__main__":
    #创建和保存模型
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

    #创建加载数据对象
    data_loader = loader.LogsDataLoader(name = args.dataset)
    #加载下一个事件数据
    (train_act_df, test_act_df, x_word_dict, y_word_dict, max_case_length,
        vocab_size, num_output) = data_loader.load_data(constants.Task.NEXT_ACTIVITY)
    #加载时间任务数据
    (train_time_df, test_time_df, x_word_dict1, y_word_dict1, max_case_length1,
     vocab_size1, num_output1) = data_loader.load_data(constants.Task.TIMES)

    #准备下一个事件任务数据
    train_token_act_x, train_token_act_y = data_loader.prepare_data_next_activity(train_act_df,
                                                                          x_word_dict, y_word_dict, max_case_length)
    #准备时间任务数据
    (train_token_x, train_time_x, 
         train_token_next_time, train_token_rmain, time_scaler, y_scaler,y_scaler1) = data_loader.prepare_data_times(train_time_df,
        x_word_dict1, max_case_length1)
   
    train_data = np.hstack((train_token_x, train_time_x)) # train_token_act_x(17107,15) train_time_x(17107,3)
    train_label  = [train_token_act_y, train_token_next_time, train_token_rmain] 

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

    
    layers_output = PLE(dnnInput = merge_feature,
                num_levels=2, 
                shared_expert_num = 20,
                specific_expert_num= 20,
                expert_dnn_hidden_units=(128,64,32),
                tower_dnn_hidden_units=(64,32,16),
                gate_dnn_hidden_units=(128,64,32),
                task_types=['multiclass', 'regression', 'regression'], task_names=['out1', 'out2', 'out3'])
    
#     Average accuracy across all prefixes: 0.8605246352027418
# Average f-score across all prefixes: 0.8054469731831226
# Average precision across all prefixes: 0.7884195430011715
# Average recall across all prefixes: 0.8497957609875681
# Average MAE across all prefixes: 4.383232
# Average MSE across all prefixes: 53.502464
# Average RMSE across all prefixes: 6.7979465
# Average MAE1 across all prefixes: 4.3850555
# Average MSE1 across all prefixes: 41.51595
# Average RMSE1 across all prefixes: 6.1270113
    output_layers = []

    for index, task_layer in enumerate(layers_output):
        tower_layer = Dense(
            units=8,
            activation='relu',
            kernel_initializer=VarianceScaling())(task_layer)
        output_layer = Dense(
            units=output_info[index][0],
            name=output_info[index][1],
            activation='LeakyReLU',  # LeakyReLU linear elu
            kernel_initializer=VarianceScaling())(tower_layer)
        output_layers.append(output_layer)
    
    #编译模型
    model = Model(inputs=[input_layer], outputs=output_layers)
    
    
    
    train_ds = tf.data.Dataset.from_tensor_slices((train_data,(train_token_act_y, train_token_next_time, train_token_rmain))).batch(args.batch_size)
    
    optimizer = tf.keras.optimizers.Adam(learning_rate=args.learning_rate)
    
    loss_func = {"out1":tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True, ), 
                 "out2":tf.keras.losses.LogCosh(),
                 "out3":tf.keras.losses.LogCosh()}
    train_loss = tf.keras.metrics.Mean(name='train_loss')
    train_task1_loss = tf.keras.metrics.Mean(name='train_task1_loss')
    train_task2_loss = tf.keras.metrics.Mean(name='train_task2_loss')
    train_task3_loss = tf.keras.metrics.Mean(name='train_task3_loss')

    @tf.function
    def train_step(features, labels, task_types, weight):
        losses = []
        gnorms = []

        with tf.GradientTape() as tape:
            for i, task_type in enumerate(task_types):
                out = model(features, training=True)  # 直接使用模型进行预测
                task_loss = loss_func[task_types[i]](labels[i],out[i])
                losses.append(2*tf.math.exp(-1 * weight[i]) * task_loss + weight[i])
            loss = tf.add_n(losses)
            gradients = tape.gradient(loss, model.trainable_variables + weight)

        optimizer.apply_gradients(zip(gradients, model.trainable_variables + weight))

        train_loss(loss)
        train_task1_loss(losses[0])
        train_task2_loss(losses[1])
        train_task3_loss(losses[2])

        return loss, losses[0], losses[1], losses[2]
    def batch_generator(X, y1, y2, y3, batch_size):
        num_batches = len(X) // batch_size

        for i in range(num_batches):
            start = i * batch_size
            end = start + batch_size

            X_batch = X[start:end]
            y1_batch = y1[start:end]
            y2_batch = y2[start:end]
            y3_batch = y3[start:end]

            yield (X_batch, {'out1': y1_batch, 'out2': y2_batch, 'out3': y3_batch})
    
    epochs = args.epochs
    best_test_loss = float('inf')
    task_types = ["out1", "out2", "out3"]

    task_weight = [tf.Variable(0.0, trainable=True), tf.Variable(0.0, trainable=True), tf.Variable(0.0, trainable=True)]
    
    model.summary()

    for epoch in tqdm(range(1, epochs+1)):

        train_loss.reset_states()
        train_task1_loss.reset_states()
        train_task2_loss.reset_states()
        train_task3_loss.reset_states()

        # for feature, labels in batch_generator(train_data,train_token_act_y, train_token_next_time, train_token_rmain,args.batch_size):
        #     loss, loss1, loss2, loss3 = train_step(feature, labels, task_types, task_weight)
        for feature, labels in train_ds:
            loss, loss1, loss2, loss3 = train_step(feature, labels, task_types, task_weight)
        template = 'Epoch {}, Loss: {} - task1: {} - task2: {} - task3: {}'
        print(template.format(epoch, train_loss.result(), 
                              np.mean(loss1), 
                              np.mean(loss2),
                              np.mean(loss3)))


################# check the k-values #########################################
    #评估模型
    k, accuracies,fscores, precisions, recalls, maes, mses, rmses, maes1, mses1, rmses1 = [],[],[],[],[],[],[],[],[],[],[]
    for i in range(max_case_length):
        test_data_subset = test_act_df[test_act_df["k"] == i]
        test_data_subset1 = test_time_df[test_time_df["k"]==i]
        if len(test_data_subset) > 0:
            test_token_act_x, test_y1 = data_loader.prepare_data_next_activity(test_data_subset,
                                                                                x_word_dict, y_word_dict,
                                                                                max_case_length)
            test_token_x, test_time_x, test_y2, test_y3, _, _, _ = data_loader.prepare_data_times(
                test_data_subset1, x_word_dict, max_case_length, time_scaler, y_scaler,y_scaler1, False)

            test_data = np.hstack((test_token_x, test_time_x))
            y_pred = model.predict(test_data)
            #下一个事件预测评估
            y_pred1 = np.argmax(y_pred[0],axis=1) #获取分类值
            accuracy = metrics.accuracy_score(test_y1, y_pred1)
            precision, recall, fscore, _ = metrics.precision_recall_fscore_support(
                test_y1, y_pred1, average="weighted")
            #下一个事件时间评估
            y_pred2 = y_pred[1]
            _test_y2 = y_scaler.inverse_transform(test_y2)
            _y_pred2 = y_scaler.inverse_transform(y_pred2)
            #剩余时间评估
            y_pred3 = y_pred[2]
            _test_y3 = y_scaler1.inverse_transform(test_y3)
            _y_pred3 = y_scaler1.inverse_transform(y_pred3)

            k.append(i)
            #输出下一个事件结果
            accuracies.append(accuracy)
            fscores.append(fscore)
            precisions.append(precision)
            recalls.append(recall)
            #输出下一个事件时间结果
            maes.append(metrics.mean_absolute_error(_test_y2, _y_pred2))
            mses.append(metrics.mean_squared_error(_test_y2, _y_pred2))
            rmses.append(np.sqrt(metrics.mean_squared_error(_test_y2, _y_pred2)))
            #输出剩余时间事件结果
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
    #写入表格数据
    results_df = pd.DataFrame({"k":k, "accuracy":accuracies, "fscore": fscores,
        "precision":precisions, "recall":recalls, "mean_absolute_error":maes,
        "mean_squared_error":mses,
        "root_mean_squared_error":rmses, "mean_absolute_error1":maes1,
        "mean_squared_error1":mses1,
        "root_mean_squared_error1":rmses1})
    results_df.to_csv(result_path+".csv", index=False)

    test, test1 = data_loader.prepare_data_next_activity(
        test_act_df,x_word_dict, y_word_dict,max_case_length)
    test2, test_time, test3, test4, __, ___, _____ = data_loader.prepare_data_times(
        test_time_df, x_word_dict, max_case_length, time_scaler, y_scaler, y_scaler1, False)
    y_p = model.predict(np.hstack((test,test_time)))
    #下一个事件预测结果
    y_p1 = np.argmax(y_p[0],axis=1)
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