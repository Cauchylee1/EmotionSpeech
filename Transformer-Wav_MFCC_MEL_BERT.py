# -*- coding: UTF-8 -*-
import joblib
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torch.utils.data.dataloader as DataLoader
import torch.utils.data.dataset as Dataset
from sklearn.metrics import accuracy_score, recall_score, f1_score
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedKFold
from sklearn.utils.class_weight import compute_class_weight
from torch.nn import CrossEntropyLoss
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim import lr_scheduler
from torch.utils.data import DataLoader, DistributedSampler, TensorDataset
import netron
file_name_text = 'text_data.pkl'
import warnings
with warnings.catch_warnings():
    warnings.simplefilter("ignore", category=DeprecationWarning)
with open(file_name_text, 'rb') as file:
    iemocap_data_text = joblib.load(file)
def str_to_float(ensor):
    narry_float = np.zeros(ensor.shape)
    for i in range(narry_float.shape[0]):
        for j in range(narry_float.shape[1]):
            narry_float[i][j]=float(ensor[i][j])
    return narry_float
def mfcc_str_to_float(ensor):
    narry_float = np.zeros((300,53))
    for i in range(0,300):
        for j in range(0,53):
            narry_float[i][j]=float(ensor[i][j])
    return narry_float
file_name = 'wav2vec.pkl'
mfcc_file='IEMOCAP.pkl'
import os
with open(file_name, 'rb') as file:
    iemocap_data = joblib.load(file)
with open(mfcc_file, 'rb') as file:
    mfcc_data = joblib.load(mfcc_file)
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
    for i in range(0,5531):
        temp_x=np.array(source_data[0][i],dtype=None)
        temp_x=temp_x.reshape(149,768)
        temp_x = str_to_float(temp_x)
        data_set.append(temp_x)
        if source_data[1][i] == 'fru':
            pass
        else:
            label_index_mapping = {'hap': 0, 'sad': 1, 'ang': 2, 'neu': 3}
            data_label.append(int(label_index_mapping[source_data[1][i]]))


    return data_set,data_label
def mfcc_get_data(source_data):
    data_set = []
    data_label = []
    for i in range(0,5531):
        temp_x=np.array(source_data[0][i])
        temp_x = mfcc_str_to_float(temp_x)
        data_set.append(temp_x)
        if source_data[1][i] == 'fru':
            pass
        else:
            label_index_mapping = {'hap': 0, 'sad': 1, 'ang': 2, 'neu': 3}
            data_label.append(int(label_index_mapping[source_data[1][i]]))
    return data_set, data_label
def text_get_data(source_data):
    data_set = []
    data_label = []
    for i in range(0,5531):
        temp_x=np.array(source_data[0][i],dtype=None)
        temp_x = str_to_float(temp_x)
        data_set.append(temp_x)
        if source_data[1][i] == 'fru':
            pass
        else:
            label_index_mapping = {'hap': 0, 'sad': 1, 'ang': 2, 'neu': 3}
            data_label.append(int(label_index_mapping[source_data[1][i]]))


    return data_set,data_label
def mfcc_get_dataset():
    Data,Label = mfcc_get_data(mfcc_data)
    data_array = np.array(Data)
    Label = np.array(Label)
    return data_array,Label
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


class MultiScaleAlignment(nn.Module):
    def __init__(self, input_dim, target_length):

        super(MultiScaleAlignment, self).__init__()
        self.target_length = target_length



        self.con=nn.Sequential(
            nn.Conv1d(in_channels=input_dim, out_channels=128, kernel_size=7, padding=7 // 2),
            nn.ReLU(),
            nn.Conv1d(in_channels=128, out_channels=128, kernel_size=7, padding=7 // 2),
            nn.ReLU()
                )
        self.fc = nn.Linear(128, input_dim)
        self.queries = nn.Parameter(torch.randn(target_length, input_dim))
        self.query_proj = nn.Linear(input_dim, input_dim // 2)
        self.key_proj = nn.Linear(input_dim, input_dim // 2)

    def forward(self, x):
        B, T_in, D = x.size()
        # 转换到 (B, D, T) 以适应 Conv1d
        x_perm = x.transpose(1, 2)  # (B, input_dim, T_in)
        out = self.con(x_perm)  # (B, pd, T_in)
        # 转回 (B, T_in, total_dim)
        out = out.transpose(1, 2)

        fused_features = self.fc(out)
        # 使用自注意力对齐到 target_length
        queries = self.queries.unsqueeze(0).expand(B, -1, -1)  # (B, target_length, input_dim)
        Q = self.query_proj(queries)  # (B, target_length, input_dim//2)
        K = self.key_proj(fused_features)  # (B, T_in, input_dim//2)
        scores = torch.bmm(Q, K.transpose(1, 2))  # (B, target_length, T_in)
        scores = scores / np.sqrt(Q.size(-1))
        attn_weights = F.softmax(scores, dim=-1)  # (B, target_length, T_in)
        aligned = torch.bmm(attn_weights, fused_features)  # (B, target_length, input_dim)
        return aligned



class BiCrossAttention(nn.Module):
    def __init__(self, hidden_dim=256, num_heads=4):
        super().__init__()
        self.attn_text_to_audio = nn.MultiheadAttention(embed_dim=hidden_dim, num_heads=num_heads, batch_first=True)
        self.attn_audio_to_text = nn.MultiheadAttention(embed_dim=hidden_dim, num_heads=num_heads, batch_first=True)

    def forward(self, text_feat, audio_feat):
        """
        text_feat: (B, 1, hidden_dim)
        audio_feat: (B, 149, hidden_dim)
        """

        text_to_audio, _ = self.attn_text_to_audio(query=text_feat, key=audio_feat, value=audio_feat)

        audio_to_text, _ = self.attn_audio_to_text(query=audio_feat, key=text_feat, value=text_feat)

        # 交叉融合
        text_fused = text_feat + text_to_audio  # 残差连接
        audio_fused = audio_feat + audio_to_text  # 残差连接

        return text_fused, audio_fused

class HierarchicalCrossAttention(nn.Module):
    def __init__(self, text_dim=768, audio_dim=768, mfcc_dim=53, hidden_dim=512, num_heads=8):
        super().__init__()
        self.text_proj = nn.Sequential(
            nn.Linear(text_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Dropout(0.4),
            nn.GELU()
        )
        self.audio_proj = nn.Sequential(
            nn.Linear(audio_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Dropout(0.4),
            nn.GELU()
        )
        self.mfcc_proj = nn.Sequential(
            nn.Linear(mfcc_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Dropout(0.4),
            nn.GELU()
        )
        self.mfcc_downsample =MultiScaleAlignment(input_dim=mfcc_dim, target_length=149)

        self.text_transformer = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=hidden_dim, nhead=num_heads,
                dim_feedforward=hidden_dim * 4, dropout=0.3, batch_first=True
            ),
            num_layers=3,
        )
        self.audio_encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=hidden_dim, nhead=num_heads,
                dim_feedforward=hidden_dim * 4, dropout=0.3, batch_first=True
            ),
            num_layers=3,
        )
        self.mfcc_encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=hidden_dim, nhead=num_heads,
                dim_feedforward=hidden_dim * 4, dropout=0.3, batch_first=True,

            ),
            num_layers=3,

        )

        self.audio_gru = nn.GRU(
            input_size=hidden_dim,
            hidden_size=hidden_dim // 2,
            num_layers=3,
            batch_first=True,
            bidirectional=True,
            dropout=0.4
        )
        self.mfcc_gru = nn.GRU(
            input_size=hidden_dim,
            hidden_size=hidden_dim // 2,
            num_layers=3,
            batch_first=True,
            bidirectional=True,
            dropout=0.4
        )
        # 跳跃连接：拼接 Transformer 输出与 GRU 输出，再通过线性层映射回 hidden_dim
        self.audio_skip_linear = nn.Linear(hidden_dim * 2, hidden_dim)
        self.mfcc_skip_linear = nn.Linear(hidden_dim * 2, hidden_dim)

        self.bi_cross_attention = BiCrossAttention(hidden_dim, num_heads)
        self.fusion = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.5),
        )
        self.gate_linear = nn.Sequential(nn.Linear(hidden_dim * 3, hidden_dim),
                                         nn.ReLU())
    def forward(self, text_feat, audio_feat, mfcc_feat):
        print(text_feat.shape)
        print(audio_feat.shape)
        print(mfcc_feat.shape)
        text_proj = self.text_proj(text_feat)

        audio_proj = self.audio_proj(audio_feat)

        mfcc_aligned = self.mfcc_downsample(mfcc_feat)  # (B, 149, mfcc_dim)
        mfcc_proj = self.mfcc_proj(mfcc_aligned)  # (B, 149, hidden_dim)

        # 文本分支 Transformer 编码（扩展为1个时间步）
        text_encoded = self.text_transformer(text_proj.unsqueeze(1))  # (B, 1, hidden_dim)


        audio_encoded = self.audio_encoder(audio_proj)  # (B, 149, hidden_dim)

        audio_gru_out, _ = self.audio_gru(audio_encoded)  # (B, 149, hidden_dim)

        audio_combined = torch.cat([audio_encoded, audio_gru_out], dim=-1)  # (B, 149, 2*hidden_dim)
        audio_final = self.audio_skip_linear(audio_combined)  # (B, 149, hidden_dim)


        mfcc_encoded = self.mfcc_encoder(mfcc_proj)  # (B, 149, hidden_dim)
        mfcc_gru_out, _ = self.mfcc_gru(mfcc_encoded)  # (B, 149, hidden_dim)
        mfcc_combined = torch.cat([mfcc_encoded, mfcc_gru_out], dim=-1)  # (B, 149, 2*hidden_dim)
        mfcc_final = self.mfcc_skip_linear(mfcc_combined)  # (B, 149, hidden_dim)


        text_fused, audio_fused = self.bi_cross_attention(text_encoded, audio_final)
        _, mfcc_fused = self.bi_cross_attention(text_encoded, mfcc_final)

        audio_pooled = torch.mean(audio_fused, dim=1, keepdim=True)  # (B, 1, hidden_dim)
        mfcc_pooled = torch.mean(mfcc_fused, dim=1, keepdim=True)    # (B, 1, hidden_dim)

        fused_output = torch.cat([text_fused, audio_pooled, mfcc_pooled], dim=-1)  # (B, 1, hidden_dim*3)
        gate = torch.sigmoid(self.gate_linear(fused_output))
        fused_output = gate * text_fused + (1 - gate) * (audio_pooled + mfcc_pooled) / 2
        fused_output = self.fusion(fused_output)
        fused_output = fused_output.squeeze(1)  # (B, hidden_dim)
        return fused_output


class MultiModalClassifier(nn.Module):
    def __init__(self, num_classes=4):
        super().__init__()
        self.attention_fusion = HierarchicalCrossAttention()
        self.classifier = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(128, num_classes)
        )
        self._init_weights()

    def forward(self, text_feat, audio_feat, mfcc_feat):
        fused = self.attention_fusion(text_feat, audio_feat, mfcc_feat)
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
    global data_text, data_wav, data_label,labels,data_mfcc
    data_text, data_label = text_get_dataset()
    data_wav, data_label = get_dataset()
    data_mfcc, data_label = mfcc_get_dataset()
    data_text = data_text.squeeze(1)
    labels = np.array(data_label)
    dist.barrier(device_ids=[rank])  # 确保所有进程都完成初始化


def mixup_data(x_text, x_audio, x_mfcc, y, alpha=0.4):
    """
    x_text: (B, feature_dim) 文本特征
    x_audio: (B, T, feature_dim) 音频特征
    x_mfcc: (B, T, feature_dim) MFCC 特征
    y: (B,) 标签
    """
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1
    batch_size = x_text.size()[0]
    index = torch.randperm(batch_size).to(x_text.device)
    mixed_x_text = lam * x_text + (1 - lam) * x_text[index]
    mixed_x_audio = lam * x_audio + (1 - lam) * x_audio[index]
    mixed_x_mfcc = lam * x_mfcc + (1 - lam) * x_mfcc[index]
    y_a, y_b = y, y[index]
    return mixed_x_text, mixed_x_audio, mixed_x_mfcc, y_a, y_b, lam

def mixup_loss(criterion, pred, y_a, y_b, lam):
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)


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
    fold_recall=[]
    fold_f1=[]
    for fold, (train_idx, val_idx) in enumerate(skf.split(data_wav, data_label)):
        if rank == 0:
            print(f"\nFold {fold + 1}/{n_splits}")


        X_audio_train, X_audio_test = data_wav[train_idx], data_wav[val_idx]
        X_mfcc_train, X_mfcc_test = data_mfcc[train_idx], data_mfcc[val_idx]
        y_train, y_test = data_label[train_idx], data_label[val_idx]
        X_text_train, X_text_test = data_text[train_idx], data_text[val_idx]

        train_dataset = TensorDataset(
            torch.tensor(X_audio_train, dtype=torch.float32),
            torch.tensor(X_text_train, dtype=torch.float32),
            torch.tensor(X_mfcc_train, dtype=torch.float32),
            torch.tensor(y_train, dtype=torch.long)
        )

        # 使用DistributedSampler确保每个GPU获取不同数据子集
        train_sampler = DistributedSampler(train_dataset, shuffle=True,rank=rank)
        train_loader = DataLoader(
            train_dataset,
            batch_size=64,
            sampler=train_sampler,
            num_workers=world_size,
            pin_memory=True
        )


        model = MultiModalClassifier(4).to(rank)
        model = DDP(model, device_ids=[rank])
        class_weights = compute_class_weight(class_weight="balanced", classes=np.unique(labels), y=labels)
        class_weights=torch.tensor(class_weights,dtype=torch.float32).to(rank)
        class_weights[3]*=1.25
        optimizer = optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-2)
        criterion = CrossEntropyLoss(weight=class_weights,label_smoothing=0.2)

        num_epochs =64
        maxaccuracy=0.0
        for epoch in range(num_epochs):
            model.train()
            train_sampler.set_epoch(epoch)  # 确保每个epoch数据不同

            for X_audio_batch, X_text_batch, X_mfcc_batch,y_batch in train_loader:
                X_audio_batch = X_audio_batch.to(rank, non_blocking=True)
                X_text_batch = X_text_batch.to(rank, non_blocking=True)
                y_batch = y_batch.to(rank, non_blocking=True)
                X_mfcc_batch = X_mfcc_batch.to(rank, non_blocking=True)

                # 应用 Mixup 数据增强
                X_text_batch, X_audio_batch, X_mfcc_batch, y_a, y_b, lam = mixup_data(X_text_batch, X_audio_batch,
                                                                                      X_mfcc_batch, y_batch, alpha=0.2)

                outputs = model(X_text_batch, X_audio_batch, X_mfcc_batch)
                loss = mixup_loss(criterion, outputs, y_a, y_b, lam)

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
                X_mfcc_train_tensor=torch.tensor(X_mfcc_train,dtype=torch.float32).to(rank)
                X_mfcc_test_tensor = torch.tensor(X_mfcc_test, dtype=torch.float32).to(rank)
                outputs = model(X_text_train_tensor, X_audio_train_tensor,X_mfcc_train_tensor)
                _, predicted = torch.max(outputs, 1)
                acc = accuracy_score(y_train_tensor.cpu().numpy(), predicted.cpu().numpy())
                print(f'Fold {fold + 1} Train Accuracy: {acc:.4f}')


                outputs = model(X_text_test_tensor, X_audio_test_tensor,X_mfcc_test_tensor)
                _, predicted = torch.max(outputs, 1)
                acc = accuracy_score(y_test_tensor.cpu().numpy(), predicted.cpu().numpy())
                recall = recall_score(y_test_tensor.cpu().numpy(), predicted.cpu().numpy(), average='weighted')
                f1 = f1_score(y_test_tensor.cpu().numpy(), predicted.cpu().numpy(), average='weighted')
                print(f'Fold {fold + 1} Validation Accuracy: {acc:.4f}')
                print(f'Fold {fold + 1} Validation f1: {f1:.4f}')
                print(f'Fold {fold + 1} Validation recall: {recall:.4f}')
                if (acc > maxaccuracy):
                    maxaccuracy = acc
                    torch.save(model.module.state_dict(), './Transformer-Wav_MFCC_MEL_BERT.pth')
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
            fold_recall.append(recall)
            fold_f1.append(f1)
            fold_accuracies.append(acc)
    if(fold==4):
        if (fold_accuracies != []):
            print(f"Mean Accuracy: {np.mean(fold_accuracies):.4f}")
            print(f"Mean recall: {np.mean(fold_recall):.4f}")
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