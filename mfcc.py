import os
import glob
import wave
import python_speech_features as ps
import numpy as np
import pickle
import torch
from transformers import BertTokenizer, BertModel
from scipy.fftpack import dct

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
def read_IEMocap():
    #设置数据库的路径
    data_DIR = "../IEMOCAP"
    #设置训练数据和标签
    train_data = []
    train_label = []
    text_data=[]
    #开始对数据库进行遍历过程
    for speaker in os.listdir(data_DIR):
        if speaker[0] == 'S':
        #因为还有其他的不是所需要的文件所以直接进行排除
            speech_subdir = os.path.join(data_DIR,speaker,"sentences\\wav")
            speech_labledir = os.path.join(data_DIR,speaker,"dialog\\EmoEvaluation")
            speech_textdir = os.path.join(data_DIR,speaker,"dialog\\transcriptions")
            #将训练文件夹也保存
            speech_file_dir = []
            for sess  in os.listdir(speech_subdir):
              if(sess!=".DS_Store"):
                #sess 代表的是每个单独的文件夹 里面包含着每个单独的txt文件所以需要单独读取
                lable_text = speech_labledir+"\\"+sess+".txt"
                speech_textfile=speech_textdir+"\\"+sess+".txt"   #文本所在的文件夹
                #获取到了 然后开始读取，这时要知道 读取文件需要用个list 或者是字典来进行存取
                emotion_lable = {}
                speech_text={}
                with open(speech_textfile,'r') as txt_read:
                    while True:
                        line = txt_read.readline()
                        if not line:
                            break
                        t = line.split()
                        if(len(t) > 2):
                            speech_text[t[0]]=t[2:len(t)]
                with open(lable_text,'r') as txt_read:
                    while True:
                        line = txt_read.readline()
                        if not line:
                            break
                        if (line[0] == '['):
                            t = line.split()
                            emotion_lable[t[3]] = t[4]
                #--------------------------------------------------------#
                wava_file = os.path.join(speech_subdir,sess,'*wav')
                files= glob.glob(wava_file)#glob 主要是将目标的所有 来进行返回一个list集合
                for filename in files:
                    #开始读取speech文件内的信息了 文件标签 存储数据内容
                    wavaname = filename.split("\\")[-1][:-4] #得到文件名
                    emotion = emotion_lable[wavaname] #通过对应来得到情感的对应标记
                    if emotion in ['hap','ang','neu','sad','exc']:
                        if emotion == 'exc':#兴奋与开心合并
                            emotion='hap'
                        data, time, rate = read_wavefile(filename)
                        mfcc_spec = ps.logfbank(data, rate, nfilt = 40)#滤波器的个数为40个
                        time = mfcc_spec.shape[0]

                        print("开始对{}文件的计算".format(filename))

                        text_data.append(extract_features(speech_text[wavaname]))
                        if time <=300:
                            padding_data = mfcc_spec
                            #后面补充0
                            #padding_data=np.pad(padding_data,((0,300-padding_data.shape[0]),(0,0)),'constant',constant_value=0)
                            padding_data = np.pad(padding_data, ((0, 300 - padding_data.shape[0]), (0, 0)), 'constant',
                                          constant_values=0)
                            mfcc_feature = dct(padding_data, type=2, axis=1, norm='ortho')[:, :13]
                            audio_feature =  np.concatenate((padding_data, mfcc_feature), axis=1)
                            train_data.append(audio_feature)
                            train_label.append(emotion)
                            speech_file_dir.append(filename)
                        else:
                            begin = 0
                            end = 300
                            padding_data = mfcc_spec[begin:end,:]
                            mfcc_feature = dct(padding_data, type=2, axis=1, norm='ortho')[:, :13]
                            audio_feature = np.concatenate((padding_data, mfcc_feature), axis=1)
                            train_data.append(audio_feature)
                            train_label.append(emotion)
                            speech_file_dir.append(filename)

    #写入pkl文件中
    print("开始写入文件中")
    f = open('./IEMOCAP.pkl', 'wb')
    #将数据 放入pickle中保存
    pickle.dump((train_data,train_label,speech_file_dir),f)
    f.close()
    f=open('./text_data.pkl', 'wb')
    pickle.dump((text_data,train_label,speech_file_dir),f)
    f.close()
    print("写入完毕")
    pass
def read_picklefile():
    f = open('./IEMOCAP.pkl','rb')
    train_data,train_lable,speech_file = pickle.load(f)
    print(len(train_lable))
def read_textfile():
    f = open('./text_data.pkl','rb')
    text_data,train_lable,speech_file = pickle.load(f)
    print(text_data)
if __name__ == "__main__":
    read_IEMocap()
    # read_picklefile()
