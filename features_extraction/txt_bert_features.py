"""
MM-ORIENT BERT 文本特征提取脚本 (优化版 - 批处理 + GPU)
基于原作者代码复现

功能：
- 使用 BERT-base-uncased 提取文本特征
- 输出形状: (N, 128, 768) - N个样本，128个token，768维特征
- 批处理加速
- GPU 加速

依赖：
- transformers
- torch
- pandas
- numpy
"""

import pandas as pd
import numpy as np
import torch
import os
from transformers import AutoTokenizer, BertModel
from tqdm import tqdm

# ================== 配置路径 ==================
BASE_DIR = "/data/Lab105/shenxiaole_wanghao/shenxiaole/MM_ORIENT_UP"

# 训练集配置
TRAIN_CSV_PATH = os.path.join(BASE_DIR, "data/csv/train_csv/train_aug_balanced.csv")
TRAIN_FEATURE_PATH = os.path.join(BASE_DIR, "data/features/train/bert_text_train.npy")

# 测试集配置
# TEST_CSV_PATH = os.path.join(BASE_DIR, "data/csv/test_csv/test_clean.csv")
# TEST_FEATURE_PATH = os.path.join(BASE_DIR, "data/features/test/bert_text_test.npy")


# BERT 模型路径（优先使用本地模型）
BERT_MODEL_LOCAL_PATH = os.path.join(BASE_DIR, "models/bert-base-uncased")
BERT_MODEL_NAME = "bert-base-uncased"  # 如果本地不存在，使用这个
MAX_LENGTH = 128

# 文本列名（默认值，可在调用时覆盖）
# TEXT_COLUMN = "text_cleaned"

# 批处理大小
BATCH_SIZE = 64


def extract_bert_features(csv_path, output_path, dataset_name="dataset", text_column=None):
    """
    提取 BERT 文本特征 (批处理 + GPU 加速)
    
    Args:
        csv_path: CSV 文件路径
        output_path: 特征保存路径
        dataset_name: 数据集名称（用于显示）
        text_column: 文本列名（如果为 None，则使用默认的 TEXT_COLUMN）
    """
    print(f"\n{'='*60}")
    print(f"提取 {dataset_name} BERT 特征 (批处理优化版)")
    print(f"{'='*60}")
    
    # 创建输出目录
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # 检查 GPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    
    # 加载数据
    df = pd.read_csv(csv_path)
    print(f"数据量: {len(df)} 条")
    print(f"批大小: {BATCH_SIZE}")
    
    # 确定使用的文本列名
    if text_column is None:
        text_column = TEXT_COLUMN
    
    print(f"使用文本列: {text_column}")
    
    # 获取文本
    texts = df[text_column].tolist()
    
    # 加载 BERT 模型（优先使用本地路径）
    if os.path.exists(BERT_MODEL_LOCAL_PATH) and os.path.exists(os.path.join(BERT_MODEL_LOCAL_PATH, "config.json")):
        print(f"加载本地 BERT 模型: {BERT_MODEL_LOCAL_PATH}")
        tokenizer = AutoTokenizer.from_pretrained(BERT_MODEL_LOCAL_PATH, local_files_only=True)
        model = BertModel.from_pretrained(BERT_MODEL_LOCAL_PATH, local_files_only=True)
    else:
        print(f"加载在线 BERT 模型: {BERT_MODEL_NAME}")
        tokenizer = AutoTokenizer.from_pretrained(BERT_MODEL_NAME)
        model = BertModel.from_pretrained(BERT_MODEL_NAME)
    
    # 移动模型到 GPU
    model = model.to(device)
    model.eval()
    
    # 初始化特征数组
    total = len(texts)
    bert_features = np.zeros((total, MAX_LENGTH, 768), dtype=np.float32)
    
    # 批处理提取特征
    print("开始批处理提取特征...")
    num_batches = (total + BATCH_SIZE - 1) // BATCH_SIZE
    
    with torch.no_grad():
        for batch_idx in tqdm(range(num_batches), desc=f"处理 {dataset_name}"):
            start_idx = batch_idx * BATCH_SIZE
            end_idx = min(start_idx + BATCH_SIZE, total)
            
            # 准备批次文本（过滤 NaN 和 "nan" 字符串）
            batch_texts = []
            for i in range(start_idx, end_idx):
                text = texts[i]
                if pd.notna(text) and str(text).strip().lower() != "nan":
                    batch_texts.append(str(text))
                else:
                    batch_texts.append("")
            
            try:
                # Tokenize 批次
                inputs = tokenizer(
                    batch_texts,
                    return_tensors="pt",
                    truncation=True,
                    max_length=MAX_LENGTH,
                    padding="max_length"
                )
                
                # 移动到设备
                inputs = {k: v.to(device) for k, v in inputs.items()}
                
                # 提取特征
                outputs = model(**inputs)
                
                # last_hidden_state: (batch_size, 128, 768)
                features = outputs.last_hidden_state.cpu().numpy()
                
                # 存储特征
                bert_features[start_idx:end_idx] = features
                
            except Exception as e:
                print(f"批次 {batch_idx} 处理错误: {e}")
                # 保持零向量
    
    print(f"\nBERT 特征形状: {bert_features.shape}")
    print(f"非零特征数量: {np.count_nonzero(np.any(bert_features != 0, axis=(1,2)))}/{total}")
    
    # 保存特征
    np.save(output_path, bert_features)
    print(f"特征已保存: {output_path}")
    
    return bert_features


def main():
    """主函数"""
    print("=" * 60)
    print("MM-ORIENT BERT 文本特征提取 (批处理优化版)")
    print("=" * 60)
    
    # 提取训练集特征（使用 rephrased_text 列）
    extract_bert_features(
        csv_path=TRAIN_CSV_PATH,
        output_path=TRAIN_FEATURE_PATH,
        dataset_name="训练集",
        text_column="rephrased_text"
    )
    
    # 提取测试集特征（使用 text_cleaned 列）
    # extract_bert_features(
    #     csv_path=TEST_CSV_PATH,
    #     output_path=TEST_FEATURE_PATH,
    #     dataset_name="测试集",
    #     text_column="text_cleaned"
    # )
    
    
    print("\n" + "=" * 60)
    print("BERT 特征提取完成!")
    print("=" * 60)


if __name__ == "__main__":
    main()
