# -*- coding: UTF-8 -*-
import joblib
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
import torch.optim as optim
import torch.utils.data.dataloader as DataLoader
import torch.utils.data.dataset as Dataset
from sklearn.metrics import accuracy_score, recall_score, f1_score
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedKFold
from sklearn.utils.class_weight import compute_class_weight
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler, TensorDataset

file_name_text = 'text_data.pkl'
import warnings
with warnings.catch_warnings():
    warnings.simplefilter("ignore", category=DeprecationWarning)
with open(file_name_text, 'rb') as file:
    iemocap_data_text = joblib.load(file)
def text_str_to_float(ensor):
    narry_float = np.zeros(ensor.shape)
    for i in range(narry_float.shape[0]):
        for j in range(narry_float.shape[1]):
            narry_float[i][j]=float(ensor[i][j])
    return narry_float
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
def text_get_data(source_data):
    data_set = []
    data_label = []
    for i in range(0,5531):
        temp_x=np.array(source_data[0][i],dtype=None)
        temp_x = text_str_to_float(temp_x)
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
def text_get_dataset():
    Data,Label = text_get_data(iemocap_data_text)
    data_array = np.array(Data)
    Label = np.array(Label)
    return data_array,Label


class HierarchicalCrossAttention(nn.Module):
    def __init__(self, text_dim=768, audio_dim=13, hidden_dim=128, num_heads=8):
        super().__init__()
        # 文本特征增强
        self.text_proj = nn.Sequential(
            nn.Linear(text_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU()
        )
        self.audio_proj = nn.Sequential(
            nn.Linear(audio_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU()
        )
        self.text_transformer = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model=hidden_dim, nhead=num_heads, dim_feedforward=hidden_dim * 4,
                                       dropout=0.3, batch_first=True),
            num_layers=6,
        )
        # 音频时序编码器
        self.audio_encoder=nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model=hidden_dim, nhead=num_heads, dim_feedforward=hidden_dim * 4,
                                       dropout=0.3, batch_first=True),
            num_layers=6,
        )

        # 跨模态注意力
        self.cross_attn_text_to_audio = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            kdim=hidden_dim,
            vdim=hidden_dim
        )
        self.cross_attn_audio_to_text = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            kdim=hidden_dim,
            vdim=hidden_dim
        )

        # 残差融合
        self.fusion = nn.Sequential(
            nn.Linear(hidden_dim * 4, hidden_dim * 2),
            nn.LayerNorm(hidden_dim * 2),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(hidden_dim * 2, hidden_dim)
        )

    def forward(self, text_feat, audio_feat):


        text_proj = self.text_proj(text_feat)  # (B, 128)
        # 音频时序编码
        audio_proj=self.audio_proj(audio_feat)
        audio_out= self.audio_encoder(audio_proj)  # (B, 300, 128)
        text_out = self.text_transformer(text_proj)
        # 维度对齐
        text_as_query = text_out.unsqueeze(1)  # (B, 1, 128)
        audio_key_value = audio_out.permute(1, 0, 2)  # (300, B, 128)
        # 文本到音频的注意力计算
        attn_out_text_to_audio, _ = self.cross_attn_text_to_audio(
            query=text_as_query.permute(1, 0, 2),  # (1, B, 128)
            key=audio_key_value,
            value=audio_key_value
        )  # (1, B, 256)
        attn_out_text_to_audio = attn_out_text_to_audio.permute(1, 0, 2).squeeze(1)  # (B, 128)

        # 音频到文本的注意力计算
        audio_as_query = audio_out.permute(1, 0, 2)  # (1, B, 128)
        text_key_value = text_out.unsqueeze(0).repeat(audio_feat.size(1), 1, 1)  # (1, B, 128)
        attn_out_audio_to_text, _ = self.cross_attn_audio_to_text(
            query=audio_as_query,
            key=text_key_value,
            value=text_key_value
        )  # (300, B, 256)
        attn_out_audio_to_text = attn_out_audio_to_text.mean(dim=0)  # (B, 128)

        # 残差融合
        fused = torch.cat([attn_out_text_to_audio, attn_out_audio_to_text,text_proj,audio_proj.mean(dim=1)], dim=-1)  # (B, 256)
        return self.fusion(fused)  # (B, 128)


class MultiModalClassifier(nn.Module):

    def __init__(self, num_classes=4):
        super().__init__()
        self.attention_fusion = HierarchicalCrossAttention()


        self.classifier = nn.Sequential(
            nn.Linear(128, 64),
            nn.LayerNorm(64),
            nn.Dropout(0.5),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(64, num_classes))

        # 初始化
        self._init_weights()

    def forward(self, text_feat, audio_feat):
        fused = self.attention_fusion(text_feat, audio_feat)
        return self.classifier(fused)

    def _init_weights(self):

        for name, param in self.attention_fusion.audio_encoder.named_parameters():
            if 'weight_hh' in name:
                nn.init.orthogonal_(param)





def setup(rank, world_size):
    dist.init_process_group(
        backend="nccl",
        init_method="env://",
        rank=rank,
        world_size=world_size
    )
    global data_text, data_mfcc, data_label,labels
    data_text, data_label = text_get_dataset()
    data_mfcc, data_label = get_dataset()
    data_text = data_text.squeeze(1)
    labels = np.array(data_label)
    dist.barrier(device_ids=[rank])  # 确保所有进程都完成初始化




def cleanup():
    dist.destroy_process_group()


def train(rank, world_size,n_splits=5):
    setup(rank, world_size)
    dist.barrier()
    # 固定随机种子保证数据划分一致性
    torch.manual_seed(42)
    # 交叉验证循环
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    fold_accuracies = []
    fold_recalls=[]
    fold_f1=[]
    for fold, (train_idx, val_idx) in enumerate(skf.split(data_mfcc, data_label)):
        if rank == 0:
            print(f"\nFold {fold + 1}/{n_splits}")


        X_audio_train, X_audio_test = data_mfcc[train_idx], data_mfcc[val_idx]
        y_train, y_test = data_label[train_idx], data_label[val_idx]
        X_text_train, X_text_test = data_text[train_idx], data_text[val_idx]

        train_dataset = TensorDataset(
            torch.tensor(X_audio_train, dtype=torch.float32),
            torch.tensor(X_text_train, dtype=torch.float32),
            torch.tensor(y_train, dtype=torch.long)
        )

        # 使用DistributedSampler确保每个GPU获取不同数据子集
        train_sampler = DistributedSampler(train_dataset, shuffle=True,rank=rank)
        train_loader = DataLoader(
            train_dataset,
            batch_size=32,
            sampler=train_sampler,
            num_workers=world_size,
            pin_memory=True
        )


        model = MultiModalClassifier(4).to(rank)
        model = DDP(model, device_ids=[rank])
        class_weights = compute_class_weight(class_weight="balanced", classes=np.unique(labels), y=labels)
        class_weights=torch.tensor(class_weights,dtype=torch.float32).to(rank)
        optimizer = optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-2)
        class_weights[3]*=1.2
        criterion = nn.CrossEntropyLoss(weight=class_weights,label_smoothing=0.2)

        maxaccuracy=0.0
        num_epochs = 64
        for epoch in range(num_epochs):
            model.train()
            train_sampler.set_epoch(epoch)  # 确保每个epoch数据不同

            for X_audio_batch, X_text_batch, y_batch in train_loader:
                X_audio_batch = X_audio_batch.to(rank, non_blocking=True)
                X_text_batch = X_text_batch.to(rank, non_blocking=True)
                y_batch = y_batch.to(rank, non_blocking=True)

                outputs = model(X_text_batch, X_audio_batch)
                loss = criterion(outputs, y_batch)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            if rank == 0 and (epoch + 1) % 10 == 0:
                print(f'Epoch [{epoch + 1}/{num_epochs}], Loss: {loss.item():.4f}')

        if rank == 0:
            model.eval()
            with torch.no_grad():

                X_audio_test_tensor = torch.tensor(X_audio_test, dtype=torch.float32).to(rank)
                X_text_test_tensor = torch.tensor(X_text_test, dtype=torch.float32).to(rank)
                y_test_tensor = torch.tensor(y_test, dtype=torch.long).to(rank)
                X_audio_train_tensor = torch.tensor(X_audio_train, dtype=torch.float32).to(rank)
                X_text_train_tensor = torch.tensor(X_text_train, dtype=torch.float32).to(rank)
                y_train_tensor = torch.tensor(y_train, dtype=torch.long).to(rank)

                outputs = model(X_text_train_tensor, X_audio_train_tensor)
                _, predicted = torch.max(outputs, 1)
                acc = accuracy_score(y_train_tensor.cpu().numpy(), predicted.cpu().numpy())
                print(f'Fold {fold + 1} Train Accuracy: {acc:.4f}')


                outputs = model(X_text_test_tensor, X_audio_test_tensor)
                _, predicted = torch.max(outputs, 1)
                acc = accuracy_score(y_test_tensor.cpu().numpy(), predicted.cpu().numpy())
                recall = recall_score(y_test_tensor.cpu().numpy(), predicted.cpu().numpy(), average='macro')
                f1 = f1_score(y_test_tensor.cpu().numpy(), predicted.cpu().numpy(), average='macro')
                fold_accuracies.append(acc)
                fold_recalls.append(recall)
                fold_f1.append(f1)
                print(f'Fold {fold + 1} Validation Accuracy: {acc:.4f}')
                print(f'Fold {fold + 1} Validation f1: {f1:.4f}')
                print(f'Fold {fold + 1} Validation recall: {recall:.4f}')
                if(acc>maxaccuracy):
                    maxaccuracy=acc
                    torch.save(model.module.state_dict(), './Multihead-Transformer-MFCC_BERT.pth')
                matrix = confusion_matrix(y_true=y_test_tensor.cpu().numpy(), y_pred=predicted.cpu().numpy(),
                                          normalize='true')
                print(matrix)
                plt.imshow(matrix, cmap='Blues')
                plt.title("confusion_matrix")
                label_name = ['hap', 'sad', 'ang', 'neu']
                plt.xlabel("Predict label")
                plt.ylabel("Truth label")
                plt.yticks(range(label_name.__len__()), label_name)
                plt.xticks(range(label_name.__len__()), label_name, rotation=45)
                plt.tight_layout()
                plt.colorbar()
                for i in range(label_name.__len__()):
                    for j in range(label_name.__len__()):
                        color = (1, 0, 1) if i == j else (0, 0, 0)
                        value = float(format('%.2f' % matrix[j, i]))
                        plt.text(i, j, value, verticalalignment='center', horizontalalignment='center', color=color)

                plt.show()
                # 清理显存
                del X_audio_test_tensor, X_text_test_tensor, y_test_tensor
    if(fold == 4):
        if(fold_accuracies!=[]):
            print(f"Mean Accuracy: {np.mean(fold_accuracies):.4f}")
            print(f"Mean recall: {np.mean(fold_recalls):.4f}")
            print(f"Mean f1: {np.mean(fold_f1):.4f}")
    cleanup()


if __name__ == "__main__":
    os.environ['MASTER_ADDR'] = '202.194.33.195'
    os.environ['MASTER_PORT'] = '9000'
    os.environ["NCCL_P2P_DISABLE"] = "1"
    os.environ["TORCH_NCCL_ASYNC_ERROR_HANDLING"] = "1"

    # 启动分布式训练
    world_size = torch.cuda.device_count()
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(str(i) for i in range(world_size))  # 让所有 Rank 可见所有 GPU
    mp.spawn(
        train,
        args=(world_size, ),
        nprocs=world_size,
        join=True,
        daemon=False
    )