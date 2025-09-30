import librosa
from flask import  Flask,render_template,request
import wave
import python_speech_features as ps
import numpy as np
import pickle
import torch
import os
from scipy.fftpack import dct
import joblib
import torch.nn as nn
import torch.nn.init as init
import joblib
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.data.dataset as Dataset
from transformers import Wav2Vec2Processor, Wav2Vec2ForCTC
from transformers import Wav2Vec2Model
from transformers import BertTokenizer, BertModel
import speech_recognition as sr
app =Flask(__name__)
file_name_text = 'text_data.pkl'
import warnings
def read_wavefile(filename):
    #开始读取wav文件
    file = wave.open(filename,'r')
    params = file.getparams() #获取得到的所有参数
    n_channels, samp_with, fram_rate, wav_length = params[:4]
    str_data = file.readframes(wav_length)
    wave_data = np.frombuffer(str_data,dtype=np.short)
    time = np.arange(0,wav_length)*(1.0/fram_rate)
    file.close()
    return wave_data, time,fram_rate
with warnings.catch_warnings():
    warnings.simplefilter("ignore", category=DeprecationWarning)

def get_audio_features(audio_input):
    model_name = "../wav2vec2"
    processor = Wav2Vec2Processor.from_pretrained(model_name)
    input_values = processor(audio_input, sampling_rate=16000, return_tensors="pt").input_values
    model = Wav2Vec2Model.from_pretrained(model_name,trust_remote_code=True)
    model.eval()
    for param in model.parameters():
        param.requires_grad = False
    with torch.no_grad():
        wav2vec2 = model(input_values).last_hidden_state
    return wav2vec2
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


def recognize_audio(wav_file_path):
    recognizer = sr.Recognizer()

    with sr.AudioFile(wav_file_path) as source:
        audio_data = recognizer.record(source)
    try:
        # 识别语音
        text = recognizer.recognize_google(audio_data, language='en-US')  # 根据需要设置语言
        return text
    except sr.UnknownValueError:
        print("Google Web Speech API无法理解音频")
    except sr.RequestError as e:
        print(f"无法从Google Web Speech API获得结果; {e}")

def extract_features(text):
    # 加载预训练的 BERT 模型和分词器
    model_name = "../BERT"
    tokenizer = BertTokenizer.from_pretrained(model_name)
    model = BertModel.from_pretrained(model_name)  # 用于提取文本特征
    # 将模型设置为评估模式
    model.eval()
    # 对输入文本进行分词和编码
    sentence = " ".join(text)
    inputs = tokenizer(sentence, return_tensors="pt", padding=True, truncation=True, max_length=128)
    # 获取模型的输出
    with torch.no_grad():
        outputs = model(**inputs)

    # 获取 [CLS] token 的输出作为句子的特征表示
    cls_embedding = outputs.last_hidden_state[:, 0, :]

    return cls_embedding


@app.route("/",methods=["GET"])
def test():
    return render_template("admin.html")



@app.route("/",methods=["POST"])
def upload():
    file=request.files['file']
    file.save("test.wav")
    data, time, rate = read_wavefile("./test.wav")
    mfcc_spec = ps.logfbank(data, rate, nfilt=40)  # 滤波器的个数为40个
    time = mfcc_spec.shape[0]
    if time <= 300:
        padding_data = mfcc_spec
        # 后面补充0
        # padding_data=np.pad(padding_data,((0,300-padding_data.shape[0]),(0,0)),'constant',constant_value=0)
        padding_data = np.pad(padding_data, ((0, 300 - padding_data.shape[0]), (0, 0)), 'constant',
                              constant_values=0)
        mfcc_feature = dct(padding_data, type=2, axis=1, norm='ortho')[:, :13]
        audio_feature = np.concatenate((padding_data, mfcc_feature), axis=1)
    else:
        begin = 0
        end = 300
        padding_data = mfcc_spec[begin:end, :]
        mfcc_feature = dct(padding_data, type=2, axis=1, norm='ortho')[:, :13]
        audio_feature = np.concatenate((padding_data, mfcc_feature), axis=1)

    text=recognize_audio("test.wav")
    text_feature=extract_features(text)
    data,_ =librosa.load("test.wav", sr=16000)
    if len(data) <= 3 * rate:
        # 后面补充0
        data = np.pad(data, (0, 3 * rate - len(data)), mode='constant',
                              constant_values=0)
    else:
        data = data[:3 * rate]
    audio_features = get_audio_features(data)
    model = MultiModalClassifier(4)
    # 加载状态字典
    state_dict = torch.load('Transformer-Wav_MFCC_MEL_BERT.pth')
    model.load_state_dict(state_dict)


    model.eval()
    # 使用模型进行预测
    audio_feature=audio_feature.reshape((1,300,53))
    audio_features=audio_features.reshape((1,149,768))

    with torch.no_grad():  # 关闭梯度计算（推理阶段）
        outputs = model(text_feature.to(torch.float32),audio_features.to(torch.float32),torch.tensor(audio_feature).to(torch.float32))  # (batch_size, num_classes)
        _, predicted = torch.max(outputs, 1)
    os.remove("test.wav")
    result = ['高兴','伤心','生气','中性']
    index=predicted.item()
    index=int(index)
    return render_template("admin.html",result=result[index])
if __name__=='__main__':
    app.run()