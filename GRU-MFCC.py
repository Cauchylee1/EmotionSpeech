import torch
import torch.nn as nn
from torch.nn import init
import numpy as np
import pandas as pd
import torch
import torch.utils.data.dataset as Dataset
import torch.utils.data.dataloader as DataLoader
import numpy as np
import  pickle
from sklearn.model_selection import StratifiedKFold
import joblib
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import accuracy_score,recall_score,f1_score
from sklearn.preprocessing import Normalizer
import torch.nn.init as init
from sklearn.model_selection import train_test_split
file_name = 'IEMOCAP.pkl'
import os
with open(file_name, 'rb') as file:
    iemocap_data = joblib.load(file)
def str_to_float(ensor):
    narry_float = np.zeros((300,13))
    for i in range(0,300):
        for j in range(40,53):
            narry_float[i][j-40]=float(ensor[i][j-40])
    return narry_float
class IEMOCAP_Dataset(Dataset.Dataset):
    #初始化，定义数据内容和标签
    def __init__(self, data_Label):
        self.Data = data_Label[0]
        self.Label = data_Label[1]
    #返回数据集大小
    def __len__(self):
        return len(self.Data)
    #得到数据内容和标签
    def __getitem__(self, index):
        data = torch.Tensor(self.Data[index])
        return data, self.Label[index]
def get_data(source_data):
    data_set = []
    data_label = []
    count=0
    for i in range(0,5531):
        temp_x=np.array(source_data[0][i])
        temp_x = str_to_float(temp_x)
        data_set.append(temp_x)
        if source_data[1][i] == 'fru':
            pass
        else:
            label_index_mapping = {'hap': 0, 'sad': 1, 'ang': 2, 'neu': 3}
            data_label.append(int(label_index_mapping[source_data[1][i]]))


    return data_set,data_label
def get_dataset():
    Data,Label = get_data(iemocap_data)
    data_array = np.array(Data)
    Label = np.array(Label)
    return data_array,Label
class CNN_GRU_Model(nn.Module):
    def __init__(self, input_size=13, hidden_size_gru1=256, hidden_size_gru2=128,
                 output_size=4, dropout_rate=0.5):
        super(CNN_GRU_Model, self).__init__()
        # CNN层 - 1
        self.conv1 = nn.Conv1d(in_channels=input_size, out_channels=128, kernel_size=5, stride=1, padding=2)
        init.normal_(self.conv1.weight, mean=0, std=np.sqrt(2. / input_size))
        self.pool1 = nn.MaxPool1d(kernel_size=2, stride=2)

        # CNN层 - 2
        self.conv2 = nn.Conv1d(in_channels=128, out_channels=256, kernel_size=5, stride=1, padding=2)
        init.normal_(self.conv2.weight, mean=0, std=np.sqrt(2. / 128))
        self.pool2 = nn.MaxPool1d(kernel_size=2, stride=2)

        # CNN层 - 3
        self.conv3 = nn.Conv1d(in_channels=256, out_channels=512, kernel_size=5, stride=1, padding=2)
        init.normal_(self.conv3.weight, mean=0, std=np.sqrt(2. / 256))
        self.pool3 = nn.MaxPool1d(kernel_size=2, stride=2)

        # GRU层 - 1 (双向堆叠)
        self.gru1 = nn.GRU(
            input_size=512,
            hidden_size=hidden_size_gru1,
            num_layers=2,
            bidirectional=True,
            batch_first=True,
            dropout=0.5
        )
        init.normal_(self.gru1.weight_ih_l0, mean=0, std=np.sqrt(2. / 512))  # 初始化输入到隐藏的权重

        # GRU层 - 2 (双向堆叠)
        self.gru2 = nn.GRU(
            input_size=hidden_size_gru1 * 2,  # 双向输出维度翻倍
            hidden_size=hidden_size_gru2,
            num_layers=2,
            bidirectional=True,
            batch_first=True,
            dropout=0.5
        )
        init.normal_(self.gru2.weight_ih_l0, mean=0, std=np.sqrt(2. / (hidden_size_gru1 * 2)))

        # Dropout层
        self.dropout = nn.Dropout(dropout_rate)

        # 全连接层
        self.fc = nn.Linear(hidden_size_gru2 * 2, output_size)  # 双向输出维度翻倍

        # BatchNorm层
        self.bn1 = nn.BatchNorm1d(128)
        self.bn2 = nn.BatchNorm1d(256)
        self.bn3 = nn.BatchNorm1d(512)

    def forward(self, x):
        # 输入x形状: (batch_size, 13, 300) -> (通道数, 特征数, 时间步)
        x = x.permute(0, 2, 1)  # 转换为 (batch_size, 300, 40)

        # CNN部分
        x = self.pool1(torch.relu(self.conv1(x)))  # -> (batch_size, 128, 150)
        x = self.bn1(x)
        x = self.pool2(torch.relu(self.conv2(x)))  # -> (batch_size, 256, 75)
        x = self.bn2(x)
        x = self.pool3(torch.relu(self.conv3(x)))  # -> (batch_size, 512, 37)
        x = self.bn3(x)

        # 调整维度输入GRU
        x = x.permute(0, 2, 1)  # -> (batch_size, 37, 512)

        # GRU部分
        out, _ = self.gru1(x)  # 输出形状: (batch_size, 37, 512)
        out, _ = self.gru2(out)  # 输出形状: (batch_size, 37, 256)

        # 取最后一个时间步
        out = out[:, -1, :]  # -> (batch_size, 256)

        # 分类输出
        out = self.dropout(out)
        out = self.fc(out)  # -> (batch_size, 4)
        return out
if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_mfcc, data_label = get_dataset()
    print(data_mfcc.shape)
    max_accuracy=0
    # 配置交叉验证
    n_splits = 5
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    fold_accuracies = []
    fold_recalls=[]
    fold_f1=[]
    # 超参数配置
    num_epochs = 80
    batch_size = 256
    class_weights = torch.tensor([1.0, 1.0, 1.0, 1.0]).to(device)

    for fold, (train_idx, val_idx) in enumerate(skf.split(data_mfcc, data_label)):
        print(f"\nFold {fold + 1}/{n_splits}")

        # 划分训练集和验证集
        X_train, X_val = data_mfcc[train_idx], data_mfcc[val_idx]
        Y_train, Y_val = data_label[train_idx], data_label[val_idx]

        # 转换为Tensor并移动到设备
        X_train_tensor = torch.tensor(X_train, dtype=torch.float32).to(device)
        y_train_tensor = torch.tensor(Y_train, dtype=torch.long).to(device)
        X_val_tensor = torch.tensor(X_val, dtype=torch.float32).to(device)
        y_val_tensor = torch.tensor(Y_val, dtype=torch.long).to(device)

        # 初始化模型（每个fold使用新模型）
        model = CNN_GRU_Model(input_size=13,
                               hidden_size_gru1=256,
                               hidden_size_gru2=128,
                               output_size=4,dropout_rate=0.6).to(device)
        optimizer = optim.Adam(model.parameters(), lr=0.001,weight_decay=1e-4)
        criterion = nn.CrossEntropyLoss(weight=class_weights)

        # 训练循环
        for epoch in range(num_epochs):
            model.train()
            outputs = model(X_train_tensor)
            loss = criterion(outputs, y_train_tensor)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            if (epoch + 1) % 10 == 0:
                print(f'Epoch [{epoch + 1}/{num_epochs}], Loss: {loss.item():.4f}')

                # 验证评估
            model.eval()
            with torch.no_grad():
                outputs = model(X_val_tensor)
                _, predicted = torch.max(outputs, 1)
                accuracy = accuracy_score(y_val_tensor.cpu().numpy(), predicted.cpu().numpy())
                recall = recall_score(y_val_tensor.cpu().numpy(), predicted.cpu().numpy(), average='macro')
                f1 = f1_score(y_val_tensor.cpu().numpy(), predicted.cpu().numpy(), average='macro')
                fold_accuracies.append(accuracy)
                fold_recalls.append(recall)
                fold_f1.append(f1)
                if (max_accuracy < accuracy):
                    torch.save(model, './GRU-MFCC.pth')
                    max_accuracy = accuracy

        # 输出交叉验证结果
    print(f"\n{'-' * 30}")
    print(f"{n_splits}-Fold Cross Validation Results:")
    print(f"Mean Accuracy: {np.mean(fold_accuracies):.4f}")
    print(f"Mean recall: {np.mean(fold_recalls):.4f}")
    print(f"Mean f1: {np.mean(fold_f1):.4f}")
