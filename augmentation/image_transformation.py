"""
MM-ORIENT 图像增强脚本（与原作者代码保持一致）

流程：
1. 读取包含重述文本的 CSV（train_aug.csv / test_aug.csv）
2. 对同一张图片按在 CSV 中出现的次数生成对应数量的增强图像
3. 使用完全序号命名（1.jpg, 2.jpg, 3.jpg...），按 CSV 行顺序
4. 生成新的 CSV（train_aug_images.csv），包含 parent_image、增强后的 image_name 以及各标签
"""

import argparse
import os
import cv2
import pandas as pd
import tensorflow as tf
from tqdm import tqdm

# ================== 配置路径 ==================
BASE_DIR = "/data/Lab105/shenxiaole_wanghao/shenxiaole/MM_ORIENT_UP"

DEFAULT_INPUT_DIR = os.path.join(BASE_DIR, "data/images/train_inpaint_images")
DEFAULT_OUTPUT_DIR = os.path.join(BASE_DIR, "data/images/train_aug_images")
DEFAULT_INPUT_CSV = os.path.join(BASE_DIR, "data/csv/train_csv/train_aug.csv")
DEFAULT_OUTPUT_CSV = os.path.join(BASE_DIR, "data/csv/train_csv/train_aug_images.csv")


def parse_args():
    parser = argparse.ArgumentParser(description="MM-ORIENT 图像增强（复现原作者流程）")
    parser.add_argument("--input_dir", default=DEFAULT_INPUT_DIR,
                        help="原始图像目录")
    parser.add_argument("--output_dir", default=DEFAULT_OUTPUT_DIR,
                        help="增强图像输出目录")
    parser.add_argument("--input_csv", default=DEFAULT_INPUT_CSV,
                        help="含文本重述的 CSV（例如 train_aug.csv）")
    parser.add_argument("--output_csv", default=DEFAULT_OUTPUT_CSV,
                        help="写回增强图像名称后的 CSV")
    parser.add_argument("--overwrite", action="store_true",
                        help="若目标文件存在是否覆盖")
    return parser.parse_args()


def get_extension(filename):
    """获取文件扩展名"""
    from pathlib import Path
    return Path(filename).suffix.lower() or '.jpg'


def augment_image(image_path):
    """
    对单张图像进行增强
    基于原作者代码
    """
    try:
        # 读取图像
        image = cv2.imread(image_path)
        if image is None:
            print(f"无法读取图像: {image_path}")
            return False
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        tensor = tf.convert_to_tensor(image, dtype=tf.float32)

        tensor = tf.image.random_flip_left_right(tensor)
        tensor = tf.image.random_brightness(tensor, max_delta=0.5)
        tensor = tf.image.random_contrast(tensor, lower=0.2, upper=1.8)
        tensor = tf.image.random_hue(tensor, 0.2)
        tensor = tf.image.random_saturation(tensor, 5, 10)

        tensor = tf.clip_by_value(tensor, 0, 255)
        return tf.keras.preprocessing.image.array_to_img(tensor.numpy())
    except Exception as e:
        print(f"增强失败 {image_path}: {e}")
        return None


def augment_all(args):
    if not os.path.exists(args.input_dir):
        print(f"输入图像目录不存在: {args.input_dir}")
        return
    os.makedirs(args.output_dir, exist_ok=True)

    if not os.path.exists(args.input_csv):
        print(f"输入 CSV 不存在: {args.input_csv}")
        return

    df = pd.read_csv(args.input_csv, encoding="utf-8-sig")
    if "image_name" not in df.columns:
        print("CSV 中缺少 image_name 列，无法处理")
        return

    # 使用完全序号命名，按 CSV 行顺序
    names = []
    count = 0
    fail = 0
    global_idx = 0  # 全局序号，从 0 开始（对应第 1 张图）

    for idx, row in tqdm(df.iterrows(), total=len(df), desc="增强图像"):
        img = row["image_name"]
        input_path = os.path.join(args.input_dir, img)
        
        global_idx += 1  # 序号从 1 开始
        ext = get_extension(img)
        aug_name = f"{global_idx}{ext}"
        output_path = os.path.join(args.output_dir, aug_name)
        
        if not os.path.exists(input_path):
            print(f"警告: 找不到原图 {img}，跳过")
            names.append(aug_name)  # 仍然记录名称以保持对应
            fail += 1
            continue
            
        if (not args.overwrite) and os.path.exists(output_path):
            names.append(aug_name)
            count += 1
            continue
            
        aug_img = augment_image(input_path)
        if aug_img is None:
            names.append(aug_name)  # 仍然记录名称
            fail += 1
            continue
            
        aug_img.save(output_path)
        names.append(aug_name)
        count += 1

    print(f"增强完成：成功 {count}，失败 {fail}，输出目录: {args.output_dir}")

    df_sorted = df.copy()
    df_sorted.rename(columns={"image_name": "parent_image"}, inplace=True)
    if len(names) != len(df_sorted):
        print("警告: 生成数量与 CSV 行数不一致，将按最小长度对齐。")
    df_sorted = df_sorted.iloc[:len(names)].reset_index(drop=True)
    df_sorted["image_name"] = names[:len(df_sorted)]
    
    # 已经按 CSV 原始顺序处理，不需要重新排序

    keep_cols = ["parent_image", "image_name", "original_text", "rephrased_text",
                 "humour", "sarcasm", "offensive", "motivational", "overall_sentiment"]
    for col in keep_cols:
        if col not in df_sorted.columns:
            df_sorted[col] = ""

    df_sorted = df_sorted[keep_cols].reset_index(drop=True)
    os.makedirs(os.path.dirname(args.output_csv), exist_ok=True)
    df_sorted.to_csv(args.output_csv, index=False, encoding="utf-8-sig")
    print(f"已写入增强 CSV: {args.output_csv}")


def main():
    args = parse_args()
    augment_all(args)


if __name__ == "__main__":
    main()
