"""
基于 CSV Id 列的分组工具 - 精简版（适用于原始 Test 集，不再增强）
核心功能：
1. group_aware_split_by_csv_id：训练集防泄露分组划分
2. validate_split_by_csv_id：验证是否泄露
3. compute_group_mask_by_csv_id：为 GNN 生成同 Id 样本可连接的掩码
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

# 如果你在主程序中已导入 label_utils，可取消注释
# from label_utils import get_train_labels


def group_aware_split_by_csv_id(dataframe, task='A', category=None,
                                 test_size=0.15, random_state=42):
    """
    【仅用于训练集】基于 CSV 的 'Id' 列进行分组划分，防止同一张图的多个增强变体泄露到验证集
    """
    # 获取标签（这里假设你已在主程序导入 get_train_labels）
    # 如果未导入，请在主程序中确保可用
    try:
        from label_utils import get_train_labels
    except ImportError:
        raise ImportError("Please ensure 'label_utils.get_train_labels' is available.")

    if task == 'A':
        labels = get_train_labels(dataframe, 'A')
    else:
        labels = get_train_labels(dataframe, task, category)

    labels_int = np.argmax(labels, axis=1)

    if 'Id' not in dataframe.columns:
        raise ValueError("DataFrame must have 'Id' column for group-aware split!")

    unique_ids = sorted(dataframe['Id'].unique())
    n_groups = len(unique_ids)

    print(f"  [Train Split] Detected from CSV:")
    print(f"    Total samples: {len(dataframe)}")
    print(f"    Unique Ids: {n_groups}")

    # 每组取第一个样本的标签用于分层
    group_labels = []
    for id_val in unique_ids:
        mask = dataframe['Id'] == id_val
        first_idx = dataframe[mask].index[0]
        group_labels.append(labels_int[first_idx])
    group_labels = np.array(group_labels)

    # 组级别划分
    try:
        train_ids, val_ids = train_test_split(
            unique_ids,
            test_size=test_size,
            random_state=random_state,
            stratify=group_labels
        )
    except ValueError:
        print("  ⚠️ Stratification failed (rare class), falling back to random split.")
        train_ids, val_ids = train_test_split(
            unique_ids,
            test_size=test_size,
            random_state=random_state
        )

    train_idx = dataframe[dataframe['Id'].isin(train_ids)].index.tolist()
    val_idx = dataframe[dataframe['Id'].isin(val_ids)].index.tolist()

    print(f"  ✅ Split by CSV Id:")
    print(f"     Train: {len(train_ids)} groups ({len(train_idx)} samples)")
    print(f"     Val:   {len(val_ids)} groups ({len(val_idx)} samples)")

    return train_idx, val_idx


def validate_split_by_csv_id(dataframe, train_idx, val_idx):
    """
    验证 train 和 val 是否有相同的 Id（仅用于训练集划分）
    """
    if 'Id' not in dataframe.columns:
        print("  ⚠️ No 'Id' column, skipping leakage validation.")
        return False, 0

    train_ids = set(dataframe.loc[train_idx, 'Id'].unique())
    val_ids = set(dataframe.loc[val_idx, 'Id'].unique())
    overlap = train_ids.intersection(val_ids)

    if len(overlap) == 0:
        print(f"  ✅ No Id leakage detected.")
        return False, 0
    else:
        print(f"  ❌ LEAKAGE DETECTED: {len(overlap)} overlapping Ids!")
        return True, len(overlap)


def compute_group_mask_by_csv_id(dataframe):
    """
    为 GNN 生成同 Id 样本之间可连接的掩码（包括自环）
    - Train：增强样本之间需要连接
    - Test：如果没有增强，则为对角矩阵（每个样本独立）
    """
    n_samples = len(dataframe)

    if 'Id' not in dataframe.columns:
        print("  ⚠️ No 'Id' column found. Returning identity mask (no cross-sample edges).")
        return np.eye(n_samples, dtype=bool)

    group_ids = dataframe['Id'].values
    mask = group_ids[:, None] == group_ids[None, :]

    # 确保自环
    np.fill_diagonal(mask, True)

    extra_edges = mask.sum() - n_samples
    print(f"  📊 Group Mask Created:")
    print(f"     Total samples: {n_samples}")
    print(f"     Unique Ids: {len(np.unique(group_ids))}")
    print(f"     Augmentation edges (non-self): {extra_edges}")

    return mask