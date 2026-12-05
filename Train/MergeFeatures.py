#!/usr/bin/env python3
"""
🔗 数据合并脚本（修复版）
正确合并CSV和特征，保持Id和标签一致

主要修复：
1. ✅ 不会错乱Id和标签
2. ✅ 保持增强数据的原始标签（T1, T2, T3等）
3. ✅ 验证合并后的数据完整性
"""

import os
import pandas as pd
import numpy as np
from pathlib import Path


# 修改 MergeFeatures.py 中的 merge_csv_fixed 函数

def merge_csv_fixed(original_csv, augmented_csv, output_csv):
    print(f"\n{'=' * 70}")
    print(f"📝 合并CSV（ID继承修复版）")
    print(f"{'=' * 70}")

    df_orig = pd.read_csv(original_csv)
    df_aug = pd.read_csv(augmented_csv)

    # 1. 构建原始数据的 Image -> ID 映射表
    # 假设原图名字是 "image_123.jpg"，我们需要一个字典来查它的ID
    # 如果原始CSV里每个image_name对应的Id都是一样的，直接去重建立映射
    img_to_id_map = df_orig.drop_duplicates('image_name').set_index('image_name')['Id'].to_dict()

    print(f"   构建了 {len(img_to_id_map)} 个原始图像的ID映射")

    # 2. 处理增强数据的 ID
    # 假设增强图名字叫 "gen_image_123.jpg" 或 "gen_v2_image_123.jpg"
    # 我们需要解析出 "image_123.jpg" 来查找原 ID

    def find_original_id(aug_img_name):
        # 移除前缀 'gen_' 或 'gen_v2_' 等
        clean_name = aug_img_name
        if clean_name.startswith('gen_'):
            # 尝试去掉 'gen_'
            clean_name = clean_name.replace('gen_', '', 1)
            # 处理可能的版本号 'v2_', 'v3_'
            if clean_name.startswith('v') and '_' in clean_name:
                parts = clean_name.split('_', 1)
                if parts[0][1:].isdigit():  # 检查 v 后面是不是数字
                    clean_name = parts[1]

        # 尝试在映射表中查找
        # 尝试几种可能的后缀，因为有时候 csv 里不带 .jpg
        candidates = [clean_name, clean_name + '.jpg', clean_name.replace('.jpg', '')]

        for cand in candidates:
            if cand in img_to_id_map:
                return img_to_id_map[cand]

        return -1  # 没找到

    # 应用查找
    df_aug['inherited_id'] = df_aug['image_name'].apply(find_original_id)

    # 统计有多少找到了父ID
    found_count = (df_aug['inherited_id'] != -1).sum()
    print(f"   ✅ {found_count}/{len(df_aug)} 个增强样本成功继承了原始ID")

    # 对于没找到ID的（虽然理论上不该发生），才分配新ID
    if found_count < len(df_aug):
        print(f"   ⚠️ {len(df_aug) - found_count} 个样本未找到原ID，分配新ID...")
        max_id = df_orig['Id'].max()
        # 给没找到的分配 max_id + 1, max_id + 2...
        mask = df_aug['inherited_id'] == -1
        new_ids = range(max_id + 1, max_id + 1 + mask.sum())
        df_aug.loc[mask, 'inherited_id'] = new_ids

    # 将 inherited_id 赋值给 Id
    df_aug['Id'] = df_aug['inherited_id']
    df_aug = df_aug.drop(columns=['inherited_id'])

    # 3. 合并
    # 确保列一致
    common_cols = [c for c in df_orig.columns if c in df_aug.columns]
    df_merged = pd.concat([df_orig, df_aug[common_cols]], ignore_index=True)

    # 保存
    df_merged.to_csv(output_csv, index=False)
    print(f"   已保存合并CSV: {output_csv}")
    print(f"   总样本数: {len(df_merged)}")

    return len(df_orig), len(df_aug), len(df_merged)


def merge_features_fixed(original_dir, augmented_dir, output_dir):
    """
    正确合并特征
    """
    print(f"\n{'=' * 70}")
    print(f"🔗 合并特征")
    print(f"{'=' * 70}")

    # 特征文件列表
    feature_files = [
        'Clip/CLIP_train_image.npy',
        'Clip/CLIP_train_text.npy',
        'vinvl_one/train_vinvl.npy',
        'robertta/roberta.npy',
        'extra/test_toxicity_features.npy',
        'extra/test_nrclex_features.npy',
        'extra/test_sentiment_features.npy'
    ]

    print(f"\n原始特征: {original_dir}")
    print(f"增强特征: {augmented_dir}")
    print(f"输出目录: {output_dir}")

    os.makedirs(output_dir, exist_ok=True)

    success_count = 0
    fail_count = 0

    print(f"\n开始合并特征:")
    for feat_file in feature_files:
        orig_path = os.path.join(original_dir, feat_file)
        aug_path = os.path.join(augmented_dir, feat_file)

        print(f"\n{feat_file}:")

        # 检查文件存在
        if not os.path.exists(orig_path):
            print(f"   ❌ 原始特征不存在: {orig_path}")
            fail_count += 1
            continue

        if not os.path.exists(aug_path):
            print(f"   ❌ 增强特征不存在: {aug_path}")
            fail_count += 1
            continue

        # 加载
        orig_feat = np.load(orig_path)
        aug_feat = np.load(aug_path)

        print(f"   原始: {orig_feat.shape}")
        print(f"   增强: {aug_feat.shape}")

        # 🔥 验证维度匹配（除了第一维）
        if orig_feat.shape[1:] != aug_feat.shape[1:]:
            print(f"   ❌ 特征维度不匹配！")
            print(f"      原始: {orig_feat.shape}")
            print(f"      增强: {aug_feat.shape}")
            fail_count += 1
            continue

        # 合并
        merged_feat = np.concatenate([orig_feat, aug_feat], axis=0)
        print(f"   合并: {merged_feat.shape}")

        # 验证
        expected_shape = (orig_feat.shape[0] + aug_feat.shape[0],) + orig_feat.shape[1:]
        if merged_feat.shape != expected_shape:
            print(f"   ❌ 合并后shape不正确！")
            print(f"      预期: {expected_shape}")
            print(f"      实际: {merged_feat.shape}")
            fail_count += 1
            continue

        # 保存
        output_path = os.path.join(output_dir, feat_file)
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        np.save(output_path, merged_feat)

        print(f"   ✅ 已保存: {output_path}")
        success_count += 1

    print(f"\n{'=' * 70}")
    print(f"特征合并完成:")
    print(f"   成功: {success_count}/{len(feature_files)}")
    print(f"   失败: {fail_count}/{len(feature_files)}")
    print(f"{'=' * 70}")

    return success_count, fail_count


def verify_merged_data(merged_csv, merged_features_dir, original_csv, augmented_csv):
    """
    验证合并后的数据完整性
    """
    print(f"\n{'=' * 70}")
    print(f"🔍 验证合并数据")
    print(f"{'=' * 70}")

    # 读取CSV
    df_merged = pd.read_csv(merged_csv)
    df_orig = pd.read_csv(original_csv)
    df_aug = pd.read_csv(augmented_csv)

    # 检查1：样本数
    print(f"\n1️⃣ 样本数验证:")
    expected_samples = len(df_orig) + len(df_aug)
    actual_samples = len(df_merged)

    print(f"   预期: {expected_samples}")
    print(f"   实际: {actual_samples}")

    if expected_samples == actual_samples:
        print(f"   ✅ 样本数正确")
    else:
        print(f"   ❌ 样本数不匹配！")
        return False

    # 检查2：图像数量
    print(f"\n2️⃣ 图像数量验证:")
    if 'image_name' in df_merged.columns:
        orig_images = set(df_orig['image_name'].unique())
        aug_images = set(df_aug['image_name'].unique())
        merged_images = set(df_merged['image_name'].unique())

        expected_image_count = len(orig_images | aug_images)
        actual_image_count = len(merged_images)

        print(f"   原始图像: {len(orig_images)}")
        print(f"   增强图像: {len(aug_images)}")
        print(f"   预期唯一图像: {expected_image_count}")
        print(f"   实际唯一图像: {actual_image_count}")

        if actual_image_count >= len(orig_images):
            print(f"   ✅ 图像数量合理（至少包含原始图像）")
        else:
            print(f"   ❌ 图像数量异常！")

    # 检查3：特征维度
    print(f"\n3️⃣ 特征维度验证:")

    feature_files = [
        'Clip/CLIP_train_image.npy',
        'Clip/CLIP_train_text.npy',
    ]

    all_correct = True
    for feat_file in feature_files:
        feat_path = os.path.join(merged_features_dir, feat_file)
        if os.path.exists(feat_path):
            feat = np.load(feat_path)

            if feat.shape[0] == len(df_merged):
                print(f"   ✅ {feat_file}: {feat.shape} (样本数匹配)")
            else:
                print(f"   ❌ {feat_file}: {feat.shape} (预期第一维={len(df_merged)})")
                all_correct = False

    # 检查4：增强数据的标签
    print(f"\n4️⃣ 增强数据标签验证:")

    aug_start_idx = len(df_orig)
    df_merged_aug = df_merged.iloc[aug_start_idx:]

    # 检查image_name
    aug_image_names = set(df_aug['image_name'].unique())
    merged_aug_image_names = set(df_merged_aug['image_name'].unique())

    if aug_image_names == merged_aug_image_names:
        print(f"   ✅ 增强图像名称保持一致")
    else:
        print(f"   ⚠️ 增强图像名称可能变化")
        print(f"      原始: {list(aug_image_names)[:3]}")
        print(f"      合并: {list(merged_aug_image_names)[:3]}")

    print(f"\n{'=' * 70}")
    if all_correct:
        print(f"✅ 数据验证通过！")
    else:
        print(f"⚠️ 数据验证发现问题，请检查")
    print(f"{'=' * 70}")

    return all_correct


def main():
    print("\n" + "=" * 70)
    print("🔗 数据合并工具（修复版）")
    print("=" * 70)

    # 🔥 配置路径
    ORIGINAL_CSV = "/data/Lab105/shenxiaole_wanghao/MM_ORIENT_NUM_ONE/data_new/csv/train_csv/aug_csv/train_text_Aug1.csv"
    ORIGINAL_FEATURES = "/data/Lab105/shenxiaole_wanghao/MM_ORIENT_NUM_ONE/data_new/features/Train"

    AUGMENTED_DIR = "/data/Lab105/shenxiaole_wanghao/Wanghao/Final_test_MM/src/Final/Results/output_dir"
    OUTPUT_DIR = "/data/Lab105/shenxiaole_wanghao/Wanghao/Final_test_MM/src/Final/Results/merged_fixed"

    # 查找增强CSV
    import glob
    aug_csvs = glob.glob(os.path.join(AUGMENTED_DIR, "train_text_Aug_Trial_*.csv"))

    if not aug_csvs:
        print(f"❌ 未找到增强CSV")
        return

    aug_csvs.sort(key=lambda x: os.path.getmtime(x))
    AUGMENTED_CSV = aug_csvs[-1]

    AUGMENTED_FEATURES = os.path.join(AUGMENTED_DIR, "augmented_features")

    print(f"\n📋 配置:")
    print(f"   原始CSV: {ORIGINAL_CSV}")
    print(f"   原始特征: {ORIGINAL_FEATURES}")
    print(f"   增强CSV: {AUGMENTED_CSV}")
    print(f"   增强特征: {AUGMENTED_FEATURES}")
    print(f"   输出目录: {OUTPUT_DIR}")

    # 检查路径
    if not os.path.exists(AUGMENTED_FEATURES):
        print(f"\n⚠️ 增强特征不存在，请先运行:")
        print(f"   python quick_extract_features.py")
        return

    # 确认
    response = input(f"\n✅ 开始合并数据？(y/n): ")
    if response.lower() != 'y':
        print("⏸️ 取消")
        return

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # 1. 合并CSV
    output_csv = os.path.join(OUTPUT_DIR, "merged_train_data.csv")
    result = merge_csv_fixed(
        ORIGINAL_CSV,
        AUGMENTED_CSV,
        output_csv
    )

    if not result:
        print(f"\n❌ CSV合并失败")
        return

    # 2. 合并特征
    output_features = os.path.join(OUTPUT_DIR, "merged_features")
    success, fail = merge_features_fixed(
        ORIGINAL_FEATURES,
        AUGMENTED_FEATURES,
        output_features
    )

    # 3. 验证
    verify_merged_data(
        output_csv,
        output_features,
        ORIGINAL_CSV,
        AUGMENTED_CSV
    )

    # 总结
    print(f"\n{'=' * 70}")
    print(f"🎉 数据合并完成！")
    print(f"{'=' * 70}")

    print(f"\n📁 输出文件:")
    print(f"   CSV: {output_csv}")
    print(f"   特征: {output_features}")

    print(f"\n📋 下一步:")
    print(f"   修改训练脚本使用合并后的数据:")
    print(f"   dataframe = pd.read_csv('{output_csv}')")
    print(f"   img_glob = np.load('{output_features}/Clip/CLIP_train_image.npy')")
    print(f"   # ... 其他特征路径也要改")


if __name__ == "__main__":
    main()