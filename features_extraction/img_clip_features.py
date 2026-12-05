"""
MM-ORIENT CLIP 图像和文本特征提取脚本
基于原作者代码复现

功能：
- 使用 CLIP (openai/clip-vit-base-patch32) 提取图像和文本特征
- 图像特征维度: 512
- 文本特征维度: 512
- 批处理加速
- GPU 加速
- 按 CSV 的 image_name 列顺序提取，确保与其他特征对齐

依赖：
- transformers
- torch
- torchvision
- Pillow
- pandas
- numpy
"""

import os
import numpy as np
import torch
from tqdm import tqdm
import pandas as pd
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

# ================== 配置路径 ==================
BASE_DIR = "/data/Lab105/shenxiaole_wanghao/shenxiaole/MM_ORIENT_UP"

# 训练集配置
TRAIN_CSV_PATH = os.path.join(BASE_DIR, "data/csv/train_csv/train_aug_balanced.csv")
TRAIN_IMAGE_DIR = os.path.join(BASE_DIR, "data/images/train_aug_balanced_images")
TRAIN_IMAGE_FEATURE_PATH = os.path.join(BASE_DIR, "data/features/aug_images/clip_image_train.npy")
TRAIN_TEXT_FEATURE_PATH = os.path.join(BASE_DIR, "data/features/aug_images/clip_text_train.npy")

# # 测试集配置
# TEST_CSV_PATH = os.path.join(BASE_DIR, "data/csv/test_csv/test_clean.csv")
# TEST_IMAGE_DIR = os.path.join(BASE_DIR, "data/images/test_images_inpaint")
# TEST_IMAGE_FEATURE_PATH = os.path.join(BASE_DIR, "data/features/test/clip_image_test.npy")
# TEST_TEXT_FEATURE_PATH = os.path.join(BASE_DIR, "data/features/test/clip_text_test.npy")

# 图像列名和文本列名
IMAGE_COLUMN = "image_name"
TEXT_COLUMN_TRAIN = "rephrased_text"  # 训练集使用增强后的文本
# TEXT_COLUMN_TEST = "text_cleaned"      # 测试集使用清理后的文本

# CLIP 模型配置（优先使用本地模型）
CLIP_MODEL_LOCAL_PATH = os.path.join(BASE_DIR, "models/clip-vit-base-patch32")
CLIP_MODEL_NAME = "openai/clip-vit-base-patch32"  # 如果本地不存在，使用这个
FEATURE_DIM = 512  # CLIP 特征维度

# GPU 配置
GPU_ID = 0  # 使用 GPU 0（CLIP 模型较小，单 GPU 即可）

# 批处理大小
BATCH_SIZE = 64


def generate_augmented_image_name(original_name, occurrence_index, max_aug_versions=5):
    """
    根据原始图像名称和出现索引生成增强后的图像名称
    
    Args:
        original_name: 原始图像名称（如 image_1.jpg）
        occurrence_index: 该图像在 CSV 中出现的顺序索引（从0开始）
        max_aug_versions: 增强图像的最大版本数（默认为5，即 aug_0 到 aug_4）
    
    Returns:
        增强后的图像名称（如 aug_0_image_1.jpg）
        
    Note:
        当 occurrence_index >= max_aug_versions 时，使用取模运算循环使用增强版本
    """
    aug_index = occurrence_index % max_aug_versions
    return f"aug_{aug_index}_{original_name}"


def find_image_path(image_name, image_dirs, is_augmented=False):
    """
    在多个目录中查找图像文件
    
    Args:
        image_name: 图像文件名（可能包含或不包含扩展名）
        image_dirs: 图像目录列表
        is_augmented: 是否为增强后的图像名称（如果是，则直接查找，不尝试添加 aug_ 前缀）
    
    Returns:
        图像完整路径，如果未找到返回 None
    """
    # 常见图像扩展名
    image_extensions = ['', '.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG']
    
    for image_dir in image_dirs:
        # 如果 image_name 已经包含扩展名，先尝试直接查找
        if '.' in os.path.basename(image_name):
            full_path = os.path.join(image_dir, image_name)
            if os.path.exists(full_path):
                return full_path
        
        # 尝试添加各种扩展名
        for ext in image_extensions:
            if ext:  # 跳过空字符串（已经在上面尝试过了）
                full_path = os.path.join(image_dir, image_name + ext)
                if os.path.exists(full_path):
                    return full_path
    
    return None


def extract_clip_features(csv_path, image_dirs, image_output_path, text_output_path, 
                          dataset_name="dataset", use_augmented_names=True, text_column=None):
    """
    提取 CLIP 图像和文本特征（批处理 + GPU 加速）
    
    Args:
        csv_path: CSV 文件路径
        image_dirs: 图像目录列表
        image_output_path: 图像特征保存路径
        text_output_path: 文本特征保存路径
        dataset_name: 数据集名称（用于显示）
        use_augmented_names: 是否使用增强后的图像名称（训练集为 True，测试集为 False）
        text_column: 文本列名（如果为 None，则根据 use_augmented_names 自动选择）
    """
    print(f"\n{'='*60}")
    print(f"提取 {dataset_name} CLIP 特征 (批处理优化版)")
    print(f"{'='*60}")
    
    # 创建输出目录
    os.makedirs(os.path.dirname(image_output_path), exist_ok=True)
    os.makedirs(os.path.dirname(text_output_path), exist_ok=True)
    
    # 检查 GPU
    device = torch.device(f"cuda:{GPU_ID}" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(GPU_ID)}")
    
    # 加载数据
    df = pd.read_csv(csv_path)
    print(f"数据量: {len(df)} 条")
    print(f"批大小: {BATCH_SIZE}")
    
    # 确定使用的文本列名
    if text_column is None:
        text_column = TEXT_COLUMN_TRAIN if use_augmented_names else TEXT_COLUMN_TEST
    
    print(f"使用文本列: {text_column}")
    print(f"使用图像列: {IMAGE_COLUMN}")
    
    # 获取图像名称和文本
    original_image_names = df[IMAGE_COLUMN].tolist()
    texts = df[text_column].tolist()
    
    # 处理图像名称（训练集需要生成增强名称）
    if use_augmented_names:
        image_name_to_count = {}
        image_names = []
        
        for orig_name in original_image_names:
            if orig_name not in image_name_to_count:
                image_name_to_count[orig_name] = 0
            else:
                image_name_to_count[orig_name] += 1
            
            aug_name = generate_augmented_image_name(orig_name, image_name_to_count[orig_name])
            image_names.append(aug_name)
    else:
        image_names = original_image_names
    
    total = len(image_names)
    
    # 加载 CLIP 模型（优先使用本地路径）
    if os.path.exists(CLIP_MODEL_LOCAL_PATH) and os.path.exists(os.path.join(CLIP_MODEL_LOCAL_PATH, "config.json")):
        print(f"\n加载本地 CLIP 模型: {CLIP_MODEL_LOCAL_PATH}")
        model = CLIPModel.from_pretrained(CLIP_MODEL_LOCAL_PATH, local_files_only=True)
        processor = CLIPProcessor.from_pretrained(CLIP_MODEL_LOCAL_PATH, local_files_only=True)
    else:
        print(f"\n加载在线 CLIP 模型: {CLIP_MODEL_NAME}")
        model = CLIPModel.from_pretrained(CLIP_MODEL_NAME)
        processor = CLIPProcessor.from_pretrained(CLIP_MODEL_NAME)
    
    # 移动模型到 GPU
    model = model.to(device)
    model.eval()
    
    # 初始化特征数组
    image_features = []
    text_features = []
    
    # 批处理提取特征
    print("开始批处理提取特征...")
    num_batches = (total + BATCH_SIZE - 1) // BATCH_SIZE
    missing_count = 0
    
    with torch.no_grad():
        for batch_idx in tqdm(range(num_batches), desc=f"处理 {dataset_name}"):
            start_idx = batch_idx * BATCH_SIZE
            end_idx = min(start_idx + BATCH_SIZE, total)
            
            # 准备批次数据
            batch_images = []
            batch_texts = []
            valid_indices = []
            
            for i in range(start_idx, end_idx):
                # 查找图像路径
                img_path = find_image_path(image_names[i], image_dirs, is_augmented=use_augmented_names)
                
                if img_path is None:
                    missing_count += 1
                    if missing_count <= 5:
                        print(f"  ⚠️ 图像未找到: {image_names[i]}")
                    continue
                
                try:
                    # 加载图像
                    image = Image.open(img_path).convert("RGB")
                    batch_images.append(image)
                    batch_texts.append(str(texts[i]) if pd.notna(texts[i]) else "")
                    valid_indices.append(i)
                except Exception as e:
                    missing_count += 1
                    if missing_count <= 5:
                        print(f"  ⚠️ 图像加载错误 ({image_names[i]}): {e}")
                    continue
            
            if len(batch_images) == 0:
                continue
            
            try:
                # 处理批次
                inputs = processor(
                    text=batch_texts,
                    images=batch_images,
                    return_tensors="pt",
                    padding=True,
                    truncation=True
                )
                
                # 移动到设备
                inputs = {k: v.to(device) for k, v in inputs.items()}
                
                # 提取特征
                outputs = model(**inputs)
                
                # 获取特征
                batch_img_features = outputs.image_embeds.cpu().numpy()
                batch_text_features = outputs.text_embeds.cpu().numpy()
                
                # 存储特征（按原始顺序）
                for idx, orig_idx in enumerate(valid_indices):
                    # 如果该索引已经有特征，跳过（理论上不应该发生）
                    while len(image_features) <= orig_idx:
                        image_features.append(None)
                        text_features.append(None)
                    
                    image_features[orig_idx] = batch_img_features[idx]
                    text_features[orig_idx] = batch_text_features[idx]
                    
            except Exception as e:
                print(f"批次 {batch_idx} 处理错误: {e}")
                # 为这批数据填充零向量
                for idx in range(start_idx, end_idx):
                    while len(image_features) <= idx:
                        image_features.append(None)
                        text_features.append(None)
                    if image_features[idx] is None:
                        image_features[idx] = np.zeros(FEATURE_DIM, dtype=np.float32)
                        text_features[idx] = np.zeros(FEATURE_DIM, dtype=np.float32)
    
    # 处理缺失的特征（填充零向量）
    print(f"\n处理缺失特征...")
    
    # 确保列表长度正确
    while len(image_features) < total:
        image_features.append(None)
        text_features.append(None)
    
    # 将所有 None 替换为零向量
    for i in range(total):
        if image_features[i] is None:
            image_features[i] = np.zeros(FEATURE_DIM, dtype=np.float32)
        if text_features[i] is None:
            text_features[i] = np.zeros(FEATURE_DIM, dtype=np.float32)
    
    # 转换为 numpy 数组
    image_features = np.stack(image_features[:total], axis=0).astype(np.float32)
    text_features = np.stack(text_features[:total], axis=0).astype(np.float32)
    
    print(f"\nCLIP 图像特征形状: {image_features.shape}")
    print(f"CLIP 文本特征形状: {text_features.shape}")
    print(f"非零图像特征数量: {np.count_nonzero(np.any(image_features != 0, axis=1))}/{total}")
    print(f"非零文本特征数量: {np.count_nonzero(np.any(text_features != 0, axis=1))}/{total}")
    if missing_count > 0:
        print(f"⚠️ 缺失图像: {missing_count} 张")
    
    # 保存特征
    np.save(image_output_path, image_features)
    np.save(text_output_path, text_features)
    print(f"\n图像特征已保存: {image_output_path}")
    print(f"文本特征已保存: {text_output_path}")
    
    return image_features, text_features


def main():
    """主函数"""
    print("=" * 60)
    print("MM-ORIENT CLIP 图像和文本特征提取 (批处理优化版)")
    print("=" * 60)
    
    # 提取训练集特征（使用增强后的图像名称和文本）
    extract_clip_features(
        csv_path=TRAIN_CSV_PATH,
        image_dirs=[TRAIN_IMAGE_DIR],
        image_output_path=TRAIN_IMAGE_FEATURE_PATH,
        text_output_path=TRAIN_TEXT_FEATURE_PATH,
        dataset_name="训练集",
        use_augmented_names=True,
        text_column=TEXT_COLUMN_TRAIN
    )
    
    # 提取测试集特征（使用原始图像名称和清理后的文本）
    # extract_clip_features(
    #     csv_path=TEST_CSV_PATH,
    #     image_dirs=[TEST_IMAGE_DIR],
    #     image_output_path=TEST_IMAGE_FEATURE_PATH,
    #     text_output_path=TEST_TEXT_FEATURE_PATH,
    #     dataset_name="测试集",
    #     use_augmented_names=False,
    #     text_column=TEXT_COLUMN_TEST
    # )
    
    print("\n" + "=" * 60)
    print("✅ CLIP 特征提取完成!")
    print("=" * 60)


if __name__ == "__main__":
    main()

