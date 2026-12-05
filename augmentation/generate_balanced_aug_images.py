"""
根据 train_aug_balanced.csv 生成对应数量的增强图像

功能：
- 读取 train_aug_balanced.csv，按 CSV 行顺序处理
- 对每张图像生成增强版本
- 每个版本使用不同的随机增强组合，确保多样性

增强策略：
- 随机亮度调整 (0.7 - 1.3)
- 随机对比度调整 (0.7 - 1.3)
- 随机饱和度调整 (0.7 - 1.3)
- 随机色调调整 (-0.1 - 0.1)
- 随机水平翻转 (50% 概率)
- 随机轻微旋转 (-15 到 15 度)

输出：
- data/images/train_aug_balanced_images/
- 命名格式: 完全序号命名 (1.jpg, 2.jpg, 3.jpg...)

使用方式：
    python scripts/augmentation/generate_balanced_aug_images.py
"""

import os
import sys
import numpy as np
import pandas as pd
from PIL import Image, ImageEnhance
from collections import Counter
from tqdm import tqdm
import random
import argparse

# 配置路径
BASE_DIR = "/data/Lab105/shenxiaole_wanghao/shenxiaole/MM_ORIENT_UP"
CSV_PATH = os.path.join(BASE_DIR, "data/csv/train_csv/train_aug_balanced.csv")
INPUT_IMAGE_DIR = os.path.join(BASE_DIR, "data/images/train_inpaint_images")
OUTPUT_IMAGE_DIR = os.path.join(BASE_DIR, "data/images/train_aug_balanced_images")

# 随机种子
SEED = 42


def set_seed(seed):
    """设置随机种子"""
    random.seed(seed)
    np.random.seed(seed)


def get_extension(filename):
    """获取文件扩展名"""
    from pathlib import Path
    ext = Path(filename).suffix.lower()
    return ext if ext else '.jpg'


def find_image_path(image_name, image_dir):
    """
    在目录中查找图像文件
    
    Args:
        image_name: 图像文件名（可能包含或不包含扩展名）
        image_dir: 图像目录
    
    Returns:
        图像完整路径，如果未找到返回 None
    """
    # 常见图像扩展名
    image_extensions = ['', '.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG']
    
    # 如果 image_name 已经包含扩展名，先尝试直接查找
    if '.' in os.path.basename(image_name):
        full_path = os.path.join(image_dir, image_name)
        if os.path.exists(full_path):
            return full_path
    
    # 尝试添加各种扩展名
    for ext in image_extensions:
        if ext:
            full_path = os.path.join(image_dir, image_name + ext)
            if os.path.exists(full_path):
                return full_path
    
    return None


def augment_image(image, aug_index, total_versions, conservative=True):
    """
    对图像进行随机增强
    
    Args:
        image: PIL Image 对象
        aug_index: 当前增强版本索引 (0-based)
        total_versions: 该图像需要的总版本数
        conservative: 是否使用保守增强策略（适用于情绪分析任务）
    
    Returns:
        增强后的 PIL Image 对象
    
    增强策略说明:
        保守模式 (conservative=True): 
            - 适用于情绪/情感分析任务
            - 避免大幅改变亮度和饱和度（可能影响情绪感知）
            - 亮度: 0.85-1.15 (±15%)
            - 饱和度: 0.85-1.15 (±15%)
            - 对比度: 0.8-1.2 (±20%)
            - 旋转: ±10°
        
        激进模式 (conservative=False):
            - 原始增强范围
            - 亮度/饱和度: 0.7-1.3 (±30%)
            - 旋转: ±15°
    """
    # 使用 aug_index 作为随机种子的一部分，确保同一图像的不同版本有不同的增强
    random.seed(SEED + aug_index * 1000 + hash(str(image.size)) % 10000)
    
    # 复制图像
    img = image.copy()
    
    if conservative:
        # 保守增强范围（适用于情绪分析）
        brightness_range = (0.85, 1.15)   # ±15%
        contrast_range = (0.8, 1.2)       # ±20%
        saturation_range = (0.85, 1.15)   # ±15%
        rotation_range = (-10, 10)         # ±10°
    else:
        # 激进增强范围（通用）
        brightness_range = (0.7, 1.3)     # ±30%
        contrast_range = (0.7, 1.3)       # ±30%
        saturation_range = (0.7, 1.3)     # ±30%
        rotation_range = (-15, 15)         # ±15°
    
    # 1. 随机亮度调整
    brightness_factor = random.uniform(*brightness_range)
    enhancer = ImageEnhance.Brightness(img)
    img = enhancer.enhance(brightness_factor)
    
    # 2. 随机对比度调整
    contrast_factor = random.uniform(*contrast_range)
    enhancer = ImageEnhance.Contrast(img)
    img = enhancer.enhance(contrast_factor)
    
    # 3. 随机饱和度调整
    saturation_factor = random.uniform(*saturation_range)
    enhancer = ImageEnhance.Color(img)
    img = enhancer.enhance(saturation_factor)
    
    # 4. 随机水平翻转 (50% 概率)
    if random.random() > 0.5:
        img = img.transpose(Image.FLIP_LEFT_RIGHT)
    
    # 5. 随机轻微旋转
    rotation_angle = random.uniform(*rotation_range)
    img = img.rotate(rotation_angle, resample=Image.BICUBIC, expand=False, fillcolor=(128, 128, 128))
    
    return img


def main():
    global SEED
    
    parser = argparse.ArgumentParser(description='根据 train_aug_balanced.csv 生成增强图像')
    parser.add_argument('--seed', type=int, default=SEED, help='随机种子 (默认: 42)')
    parser.add_argument('--workers', type=int, default=4, help='并行工作数 (默认: 4)')
    parser.add_argument('--conservative', action='store_true', default=True,
                        help='使用保守增强策略，适用于情绪分析任务 (默认: True)')
    parser.add_argument('--aggressive', action='store_true', 
                        help='使用激进增强策略 (覆盖 --conservative)')
    args = parser.parse_args()
    
    SEED = args.seed
    set_seed(SEED)
    
    # 确定增强模式
    use_conservative = args.conservative and not args.aggressive
    
    print("=" * 60)
    print("根据 train_aug_balanced.csv 生成增强图像")
    print("=" * 60)
    print()
    if use_conservative:
        print("📌 增强模式: 保守 (适用于情绪分析任务)")
        print("   亮度: ±15%, 饱和度: ±15%, 对比度: ±20%, 旋转: ±10°")
    else:
        print("📌 增强模式: 激进 (通用)")
        print("   亮度: ±30%, 饱和度: ±30%, 对比度: ±30%, 旋转: ±15°")
    print()
    
    # 创建输出目录
    os.makedirs(OUTPUT_IMAGE_DIR, exist_ok=True)
    print(f"输入目录: {INPUT_IMAGE_DIR}")
    print(f"输出目录: {OUTPUT_IMAGE_DIR}")
    print()
    
    # 读取 CSV
    print("读取 CSV 文件...")
    df = pd.read_csv(CSV_PATH)
    print(f"  总记录数: {len(df)}")
    print(f"  唯一图像数: {df['image_name'].nunique()}")
    print()
    
    # 统计
    total_images_to_generate = len(df)
    unique_images = df['image_name'].nunique()
    
    print(f"需要生成的图像统计:")
    print(f"  唯一原图数: {unique_images}")
    print(f"  需要生成的总图像数: {total_images_to_generate}")
    print(f"  命名格式: 1.jpg, 2.jpg, 3.jpg ... (完全序号)")
    print()
    
    # 检查已存在的图像（支持断点续传）
    existing_files = set()
    if os.path.exists(OUTPUT_IMAGE_DIR):
        existing_files = set(os.listdir(OUTPUT_IMAGE_DIR))
    print(f"输出目录中已存在 {len(existing_files)} 个文件")
    print()
    
    # 生成增强图像（按 CSV 行顺序，使用完全序号命名）
    print("开始生成增强图像...")
    
    generated_count = 0
    skipped_count = 0
    missing_count = 0
    error_count = 0
    
    # 缓存已加载的图像，避免重复加载
    image_cache = {}
    
    for idx, row in tqdm(df.iterrows(), total=len(df), desc="处理图像"):
        image_name = row['image_name']
        global_idx = idx + 1  # 序号从 1 开始
        ext = get_extension(image_name)
        output_name = f"{global_idx}{ext}"
        output_path = os.path.join(OUTPUT_IMAGE_DIR, output_name)
        
        # 检查是否已存在（断点续传）
        if output_name in existing_files:
            skipped_count += 1
            continue
        
        # 找到原图
        if image_name not in image_cache:
            src_path = find_image_path(image_name, INPUT_IMAGE_DIR)
            if src_path is None:
                missing_count += 1
                if missing_count <= 5:
                    print(f"\n  ⚠️ 原图不存在: {image_name}")
                continue
            try:
                image_cache[image_name] = Image.open(src_path).convert('RGB')
            except Exception as e:
                error_count += 1
                if error_count <= 5:
                    print(f"\n  ❌ 加载错误 ({image_name}): {e}")
                continue
        
        try:
            original_image = image_cache[image_name]
            
            # 增强图像（使用全局索引作为版本号）
            augmented = augment_image(original_image, global_idx, total_images_to_generate, 
                                      conservative=use_conservative)
            
            # 保存
            augmented.save(output_path, quality=95)
            generated_count += 1
            
        except Exception as e:
            error_count += 1
            if error_count <= 5:
                print(f"\n  ❌ 处理错误 ({image_name}): {e}")
    
    print()
    print("=" * 60)
    print("生成完成!")
    print("=" * 60)
    print(f"  新生成: {generated_count}")
    print(f"  已跳过 (已存在): {skipped_count}")
    print(f"  缺失原图: {missing_count}")
    print(f"  处理错误: {error_count}")
    print(f"  输出目录: {OUTPUT_IMAGE_DIR}")
    print()
    
    # 验证
    output_files = os.listdir(OUTPUT_IMAGE_DIR)
    print(f"输出目录文件数: {len(output_files)}")
    print(f"预期文件数: {total_images_to_generate}")
    
    if len(output_files) == total_images_to_generate:
        print("✅ 文件数匹配!")
    else:
        print(f"⚠️ 文件数不匹配，差异: {total_images_to_generate - len(output_files)}")


if __name__ == "__main__":
    main()

