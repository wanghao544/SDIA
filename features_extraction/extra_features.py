"""
MM-ORIENT 额外特征提取脚本
包含：NRCLex 情感、Stanford Sentiment、RoBERTa Toxicity

功能：
- NRCLex 情感特征: 10维 (anger, anticipation, disgust, fear, joy, negative, positive, sadness, surprise, trust)
- Stanford SST5 Sentiment: 5维 (5分类概率)
- RoBERTa Toxicity: 769维 (768 CLS embedding + 1 toxic probability)

依赖：
- nrclex
- transformers
- torch
- nltk
"""

import os
import pandas as pd
import numpy as np
import nltk
from tqdm import tqdm
from nrclex import NRCLex
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch

# ================== 配置路径 ==================
BASE_DIR = "/data/Lab105/shenxiaole_wanghao/shenxiaole/MM_ORIENT_UP"

# NLTK 数据路径
LOCAL_NLTK_DATA_PATH = os.path.join(BASE_DIR, "models/nltk_data")

# 训练集配置
TRAIN_CSV_PATH = os.path.join(BASE_DIR, "data/csv/train_csv/train_aug_balanced.csv")
TRAIN_OUTPUT_DIR = os.path.join(BASE_DIR, "data/features/train")

# 测试集配置
# TEST_CSV_PATH = os.path.join(BASE_DIR, "/data/Lab105/shenxiaole_wanghao/shenxiaole/MM_ORIENT_UP/data/csv/test_csv/test_clean.csv")
# TEST_OUTPUT_DIR = os.path.join(BASE_DIR, "data/features/test")

# # 验证集配置
# VAL_CSV_PATH = os.path.join(BASE_DIR, "data/csv/val_csv/clean_csv/val_clean.csv")
# VAL_OUTPUT_DIR = os.path.join(BASE_DIR, "data/features/val")

# 模型路径
STANFORD_MODEL_PATH = os.path.join(BASE_DIR, "models/Sentiment_sst5_distilbert")
TOXIC_MODEL_PATH = os.path.join(BASE_DIR, "models/roberta_toxicity_classifier")

# 文本列名
TEXT_COLUMN_TRAIN = "rephrased_text"  # 训练集使用增强后的文本
TEXT_COLUMN_DEFAULT = "text_cleaned"  # 测试集/验证集使用清理后的文本


def setup_nltk():
    """设置 NLTK 数据路径"""
    if not os.path.exists(LOCAL_NLTK_DATA_PATH):
        os.makedirs(LOCAL_NLTK_DATA_PATH, exist_ok=True)
        print(f"创建 NLTK 数据目录: {LOCAL_NLTK_DATA_PATH}")
        print("请下载 NLTK 数据: nltk.download('punkt_tab', download_dir=LOCAL_NLTK_DATA_PATH)")
    
    if LOCAL_NLTK_DATA_PATH not in nltk.data.path:
        nltk.data.path.append(LOCAL_NLTK_DATA_PATH)
        print(f"已添加 nltk_data 路径: {LOCAL_NLTK_DATA_PATH}")
    
    try:
        nltk.data.find('tokenizers/punkt_tab')
        print("✅ NLTK 资源正常")
        return True
    except LookupError:
        print("⚠️ 未找到 punkt_tab，尝试下载...")
        try:
            nltk.download('punkt_tab', download_dir=LOCAL_NLTK_DATA_PATH)
            nltk.download('punkt', download_dir=LOCAL_NLTK_DATA_PATH)
            return True
        except:
            print("❌ NLTK 下载失败，NRCLex 可能无法正常工作")
            return False


def extract_nrclex_features(texts, output_path):
    """
    提取 NRCLex 情感特征 (10维)
    
    情感维度: anger, anticipation, disgust, fear, joy, 
              negative, positive, sadness, surprise, trust
    """
    print("\n" + "="*50)
    print("提取 NRCLex 情感特征 (10维)...")
    print("="*50)
    
    emotion_features = []
    
    for text in tqdm(texts, desc="NRCLex"):
        try:
            if not text or not text.strip():
                emotion_features.append([0] * 10)
                continue
            emo = NRCLex(str(text))
            raw = emo.raw_emotion_scores
            feature = [
                raw.get('anger', 0),
                raw.get('anticipation', 0),
                raw.get('disgust', 0),
                raw.get('fear', 0),
                raw.get('joy', 0),
                raw.get('negative', 0),
                raw.get('positive', 0),
                raw.get('sadness', 0),
                raw.get('surprise', 0),
                raw.get('trust', 0)
            ]
            emotion_features.append(feature)
        except Exception as e:
            print(f"NRCLex 错误: {e}")
            emotion_features.append([0] * 10)
    
    emotion_features = np.array(emotion_features, dtype=np.float32)
    np.save(output_path, emotion_features)
    print(f"✅ NRCLex 特征已保存: {output_path}")
    print(f"   形状: {emotion_features.shape}")
    
    return emotion_features


def extract_stanford_sentiment_features(texts, output_path):
    """
    提取 Stanford SST5 Sentiment 特征 (5维)
    
    5分类: very negative, negative, neutral, positive, very positive
    """
    print("\n" + "="*50)
    print("提取 Stanford Sentiment 特征 (5维)...")
    print("="*50)
    
    # 检查模型是否存在
    if not os.path.exists(STANFORD_MODEL_PATH):
        print(f"⚠️ 模型不存在: {STANFORD_MODEL_PATH}")
        print("请下载模型: distilbert-base-uncased-finetuned-sst-5-sentiment")
        print("使用零向量替代...")
        sentiment_features = np.zeros((len(texts), 5), dtype=np.float32)
        np.save(output_path, sentiment_features)
        return sentiment_features
    
    # 加载模型
    print(f"加载模型: {STANFORD_MODEL_PATH}")
    tokenizer = AutoTokenizer.from_pretrained(STANFORD_MODEL_PATH, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        STANFORD_MODEL_PATH, local_files_only=True
    )
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")
    model = model.to(device).eval()
    
    sentiment_features = []
    
    with torch.no_grad():
        for text in tqdm(texts, desc="Stanford Sentiment"):
            try:
                if not text or not text.strip():
                    sentiment_features.append(np.zeros(5))
                    continue
                inputs = tokenizer(
                    str(text),
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=128
                )
                inputs = {k: v.to(device) for k, v in inputs.items()}
                
                logits = model(**inputs).logits
                probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
                sentiment_features.append(probs)
            except Exception as e:
                print(f"Sentiment 错误: {e}")
                sentiment_features.append(np.zeros(5))
    
    sentiment_features = np.array(sentiment_features, dtype=np.float32)
    np.save(output_path, sentiment_features)
    print(f"✅ Sentiment 特征已保存: {output_path}")
    print(f"   形状: {sentiment_features.shape}")
    
    return sentiment_features


def extract_toxicity_features(texts, output_path):
    """
    提取 RoBERTa Toxicity 特征 (769维)
    
    768维 CLS embedding + 1维 toxic probability
    """
    print("\n" + "="*50)
    print("提取 RoBERTa Toxicity 特征 (769维)...")
    print("="*50)
    
    # 检查模型是否存在
    if not os.path.exists(TOXIC_MODEL_PATH):
        print(f"⚠️ 模型不存在: {TOXIC_MODEL_PATH}")
        print("请下载模型: s-nlp/roberta_toxicity_classifier")
        print("使用零向量替代...")
        toxicity_features = np.zeros((len(texts), 769), dtype=np.float32)
        np.save(output_path, toxicity_features)
        return toxicity_features
    
    # 加载模型
    print(f"加载模型: {TOXIC_MODEL_PATH}")
    tokenizer = AutoTokenizer.from_pretrained(TOXIC_MODEL_PATH, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        TOXIC_MODEL_PATH, local_files_only=True
    )
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")
    model = model.to(device).eval()
    
    toxicity_features = []
    
    with torch.no_grad():
        for text in tqdm(texts, desc="Toxicity"):
            try:
                if not text or not text.strip():
                    toxicity_features.append(np.zeros(769))
                    continue
                inputs = tokenizer(
                    str(text),
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=128
                )
                inputs = {k: v.to(device) for k, v in inputs.items()}
                
                # 获取 RoBERTa encoder 输出，提取 CLS embedding (768维)
                roberta_out = model.roberta(**inputs)
                cls_emb = roberta_out.last_hidden_state[:, 0, :].cpu().numpy()[0]
                
                # 获取分类输出，取 toxic 概率 (1维)
                logits = model(**inputs).logits
                probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
                toxic_prob = probs[1]  # toxic 类别概率
                
                # 拼接 768 + 1 = 769
                feature = np.concatenate([cls_emb, [toxic_prob]])
                toxicity_features.append(feature)
            except Exception as e:
                print(f"Toxicity 错误: {e}")
                toxicity_features.append(np.zeros(769))
    
    toxicity_features = np.array(toxicity_features, dtype=np.float32)
    np.save(output_path, toxicity_features)
    print(f"✅ Toxicity 特征已保存: {output_path}")
    print(f"   形状: {toxicity_features.shape}")
    
    return toxicity_features


def process_dataset(csv_path, output_dir, dataset_name="dataset", text_column=None):
    """处理单个数据集"""
    print("\n" + "="*60)
    print(f"处理 {dataset_name}")
    print("="*60)
    
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 读取数据
    print(f"读取 CSV: {csv_path}")
    df = pd.read_csv(csv_path)
    
    # 确定使用的文本列
    if text_column is None:
        text_column = TEXT_COLUMN_DEFAULT
    print(f"使用文本列: {text_column}")
    
    # 处理缺失值：将 NaN 转为空字符串，避免 "nan" 字符串
    texts = df[text_column].fillna('').astype(str).tolist()
    texts = ['' if t.strip().lower() == 'nan' else t for t in texts]
    
    empty_count = sum(1 for t in texts if not t.strip())
    if empty_count > 0:
        print(f"⚠️  警告: {empty_count} 条记录文本为空，将使用零向量")
    print(f"数据量: {len(texts)} 条")
    
    # 提取各类特征
    extract_nrclex_features(
        texts, 
        os.path.join(output_dir, f"nrclex_{dataset_name.lower()}.npy")
    )
    
    extract_stanford_sentiment_features(
        texts,
        os.path.join(output_dir, f"sentiment_{dataset_name.lower()}.npy")
    )
    
    extract_toxicity_features(
        texts,
        os.path.join(output_dir, f"toxicity_{dataset_name.lower()}.npy")
    )


def main():
    """主函数"""
    print("="*60)
    print("MM-ORIENT 额外特征提取")
    print("NRCLex + Stanford Sentiment + RoBERTa Toxicity")
    print("="*60)
    
    # 设置 NLTK
    setup_nltk()
    
    # # 处理训练集
    process_dataset(
        csv_path=TRAIN_CSV_PATH,
        output_dir=TRAIN_OUTPUT_DIR,
        dataset_name="Train",
        text_column=TEXT_COLUMN_TRAIN
    )
    
    # 处理测试集
    # process_dataset(
    #     csv_path=TEST_CSV_PATH,
    #     output_dir=TEST_OUTPUT_DIR,
    #     dataset_name="Test",
    #     text_column=TEXT_COLUMN_DEFAULT
    # )
    
    # # 处理验证集
    # process_dataset(
    #     csv_path=VAL_CSV_PATH,
    #     output_dir=VAL_OUTPUT_DIR,
    #     dataset_name="Val",
    #     text_column=TEXT_COLUMN_DEFAULT
    # )
    
    print("\n" + "="*60)
    print("🎯 所有额外特征提取完成!")
    print("="*60)
    print(f"训练集特征: {TRAIN_OUTPUT_DIR}")
    # print(f"测试集特征: {TEST_OUTPUT_DIR}")


if __name__ == "__main__":
    main()

