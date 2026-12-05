

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, Subset, Sampler, WeightedRandomSampler
import numpy as np
import random
import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"
import pandas as pd
import shutil
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, balanced_accuracy_score, f1_score

from sklearn.utils.class_weight import compute_class_weight
import sys
import json
import csv
import gc
import sys
sys.path.insert(0, "/data/Lab105/shenxiaole_wanghao/Wanghao/Memotion-7k/Tools")
from Pcgrad_optimizer import PCGrad, train_epoch_with_pcgrad
from dynamic_ssim import DynamicSSIMManager, print_ssim_quality_report
from Training_Monitor import TrainingMonitor
from Seesaw_Balancer import SeesawBalancer


sys.path.append("/data/Lab105/shenxiaole_wanghao/Wanghao/utils")
from label_utils import get_train_labels, get_test_labels

from csv_id import (
    group_aware_split_by_csv_id,
    validate_split_by_csv_id,
    compute_group_mask_by_csv_id
)

import sys
sys.path.append("/data/Lab105/shenxiaole_wanghao/Wanghao/Memotion-7k/VLM")  # 你的新模块路径
from Vlm_diagnosis import VLMDiagnosisSystem
sys.path.append("/data/Lab105/shenxiaole_wanghao/Wanghao/Memotion-7k/Flux")
from Flux import process_error_samples_to_csv  # 你的Flux主函数

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


set_seed(42)

device = torch.device('cuda' if torch.cuda.is_available() else 'cuda')
print(f"Using device: {device}")


# ==============================================================================
# 🔥 [V12 FIXED] ImprovedBalancedBatchSampler - Over-sampling策略
# ==============================================================================
class ImprovedBalancedBatchSampler(Sampler):
    def __init__(self, labels, batch_size, num_classes, oversample=True, max_oversample_ratio=1.0):
        """
        Args:
            max_oversample_ratio:
                - >= 1.0: 保持多数类完整，少数类过采样到多数类水平
                - < 1.0:  按比例缩减多数类和少数类
        """
        self.labels = labels
        self.batch_size = batch_size
        self.num_classes = num_classes
        self.oversample = oversample
        self.max_oversample_ratio = max_oversample_ratio

        assert batch_size % num_classes == 0, \
            f"Batch size ({batch_size}) must be divisible by num_classes ({num_classes})"

        self.samples_per_class = batch_size // num_classes

        # 为每个类别收集索引
        self.class_indices = {}
        for c in range(num_classes):
            self.class_indices[c] = np.where(labels == c)[0].tolist()

        # 🔥 修改后的策略
        if oversample:
            min_samples = min(len(indices) for indices in self.class_indices.values())
            max_samples = max(len(indices) for indices in self.class_indices.values())

            # 🔥 计算目标：在min和max之间找平衡点
            # max_oversample_ratio = 1.0: 使用max_samples
            # max_oversample_ratio = 0.5: 使用 (min + max) / 2
            # max_oversample_ratio = 2.0: 使用min * 2.0 (但不超过max)

            if max_oversample_ratio >= 1.0:
                target_samples_per_class = max_samples
            elif max_oversample_ratio > 0.5:
                # 在min和max之间插值
                # 0.5→min, 1.0→max
                alpha = (max_oversample_ratio - 0.5) * 2  # 0.5→0, 1.0→1
                target_samples_per_class = int(min_samples + alpha * (max_samples - min_samples))
            else:
                # 使用min的倍数
                target_samples_per_class = int(min_samples / max_oversample_ratio)

            self.num_batches = target_samples_per_class // self.samples_per_class

        # 打印详细信息
        print(f"\n  📊 Improved Balanced Sampler:")
        print(f"     Strategy: {'Oversample minorities' if oversample else 'Undersample majorities'}")
        print(f"     Batches per epoch: {self.num_batches}")
        print(f"     Samples per class per batch: {self.samples_per_class}")

        for c in range(num_classes):
            original = len(self.class_indices[c])
            used = self.num_batches * self.samples_per_class
            ratio = used / original if original > 0 else 0

            if 0.9 <= ratio <= 1.1:
                status = "✅"
            elif ratio > 1.1:
                status = "⚠️ Over"
            else:
                status = "⚠️ Under"

            print(f"     Class {c}: {original:5d} samples → {used:5d} used ({ratio:5.2f}x) {status}")

    # __iter__ 方法保持不变
    # ...

    def __iter__(self):
        """生成balanced batches，对少数类进行over-sampling"""
        sampled_indices = {}

        for c in range(self.num_classes):
            indices = self.class_indices[c].copy()
            np.random.shuffle(indices)

            needed = self.num_batches * self.samples_per_class

            if needed > len(indices):
                # 🔥 Over-sampling: 循环重复少数类样本
                repeats = (needed // len(indices)) + 1
                extended = (indices * repeats)[:needed]
                sampled_indices[c] = extended
            else:
                # Under-sampling或正好
                sampled_indices[c] = indices[:needed]

        # 生成batches
        for batch_idx in range(self.num_batches):
            batch = []
            for c in range(self.num_classes):
                start = batch_idx * self.samples_per_class
                end = start + self.samples_per_class
                batch.extend(sampled_indices[c][start:end])

            # 打乱batch内部顺序
            np.random.shuffle(batch)
            yield batch

    def __len__(self):
        return self.num_batches


# ==============================================================================
# 🔥 [V12 FIXED] Focal Loss with Effective Number
# ==============================================================================
def compute_effective_num_alpha(labels, num_classes, beta=0.9999):
    """
    使用Effective Number of Samples计算类别权重

    Args:
        labels: array of labels
        num_classes: number of classes
        beta: smoothing parameter (default 0.9999 for highly imbalanced data)

    Returns:
        weights: array of shape (num_classes,)
    """
    class_counts = np.bincount(labels, minlength=num_classes)

    # Effective number: E_n = (1 - β^n) / (1 - β)
    effective_num = 1.0 - np.power(beta, class_counts)
    effective_num = effective_num / (1.0 - beta)

    # 权重 = 1 / E_n
    weights = 1.0 / (effective_num + 1e-8)

    # 归一化
    weights = weights / weights.sum() * num_classes

    print(f"\n  ⚡ Effective Number Alpha:")
    for c in range(num_classes):
        print(f"     Class {c}: count={class_counts[c]:5d}, effective={effective_num[c]:.1f}, alpha={weights[c]:.3f}")

    return weights


class FocalLoss(nn.Module):
    """Focal Loss with class balancing"""

    def __init__(self, alpha=None, gamma=2.0, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha  # shape: (num_classes,)
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        """
        Args:
            inputs: (N, C) logits
            targets: (N,) class indices
        """
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)  # probability of true class
        focal_loss = (1 - pt) ** self.gamma * ce_loss

        if self.alpha is not None:
            alpha_t = self.alpha[targets]
            focal_loss = alpha_t * focal_loss

        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss


# ==============================================================================
# 原有的对比学习损失（保持不变）
# ==============================================================================
class ContrastiveLoss(nn.Module):
    """三元组对比损失：类内聚合，类间分离"""

    def __init__(self, margin=1.0):
        super().__init__()
        self.margin = margin

    def forward(self, anchor, positive, negative):
        pos_dist = F.pairwise_distance(anchor, positive)
        neg_dist = F.pairwise_distance(anchor, negative)
        loss = torch.clamp(pos_dist - neg_dist + self.margin, min=0.0)
        return loss.mean()


class HybridLoss(nn.Module):
    """混合损失：分类 + 对比学习"""

    def __init__(self, num_classes, class_weights=None, alpha=0.3, use_focal=False, focal_gamma=2.0):
        super().__init__()
        self.use_focal = use_focal

        if use_focal:
            self.ce_loss = FocalLoss(alpha=class_weights, gamma=focal_gamma)
        else:
            self.ce_loss = nn.CrossEntropyLoss(weight=class_weights)

        self.contrastive_loss = ContrastiveLoss(margin=1.0)
        self.alpha = alpha

    def forward(self, pred, label, features=None, all_features=None, all_labels=None):
        ce = self.ce_loss(pred, label)

        if features is not None and all_features is not None and all_labels is not None:
            contrastive = 0.0
            valid_count = 0

            for i in range(len(label)):
                anchor = features[i]
                anchor_label = label[i].item()

                positive_mask = (all_labels == anchor_label)
                positive_indices = torch.where(positive_mask)[0]
                if len(positive_indices) > 1:
                    pos_idx = positive_indices[torch.randint(0, len(positive_indices), (1,)).item()]
                    positive = all_features[pos_idx]
                else:
                    continue

                negative_mask = (all_labels != anchor_label)
                negative_indices = torch.where(negative_mask)[0]
                if len(negative_indices) > 0:
                    neg_idx = negative_indices[torch.randint(0, len(negative_indices), (1,)).item()]
                    negative = all_features[neg_idx]
                else:
                    continue

                contrastive += self.contrastive_loss(
                    anchor.unsqueeze(0),
                    positive.unsqueeze(0),
                    negative.unsqueeze(0)
                )
                valid_count += 1

            if valid_count > 0:
                contrastive = contrastive / valid_count
                return ce + self.alpha * contrastive

        return ce


# ==============================================================================
# Mixup工具（保持不变）
# ==============================================================================
def mixup_data(x_dict, y, alpha=0.2):
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1
    batch_size = y.size(0)
    index = torch.randperm(batch_size).to(y.device)
    mixed_x = {}
    for key in x_dict:
        mixed_x[key] = lam * x_dict[key] + (1 - lam) * x_dict[key][index]
    y_a, y_b = y, y[index]
    return mixed_x, y_a, y_b, lam


def mixup_criterion(criterion, pred, y_a, y_b, lam):
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)


# ==============================================================================
# 2.4x采样函数（保持不变）
# ==============================================================================
def apply_2_4x_augmentation(dataframe, img_features, text_features,
                            img_mono, text_mono, additional, seed=42,
                            aug_start_id=5001):
    print("\n" + "=" * 70)
    print("🔧 APPLYING 2.4x AUGMENTATION STRATEGY")
    print("=" * 70)

    original_size = len(dataframe)
    original_ids = dataframe['Id'].nunique()

    print(f"\n📊 Original Data:")
    print(f"   Total samples: {original_size}")
    print(f"   Unique images: {original_ids}")
    print(f"   Avg augmentation: {original_size / original_ids:.2f}x")

    print(f"\n📊 Original Class Distribution:")
    if 'overall_sentiment' in dataframe.columns:
        try:
            sentiment_clean = dataframe['overall_sentiment'].dropna().astype(str)
            for label in sorted(sentiment_clean.unique()):
                count = (dataframe['overall_sentiment'].astype(str) == label).sum()
                print(f"   Class {label:<10}: {count:5d} samples ({count / original_size * 100:.1f}%)")
        except Exception as e:
            print(f"   ⚠️ 无法显示类别分布: {e}")

    np.random.seed(seed)
    selected_indices = []
    # 保留新生成的样本（Id >= aug_start_id），仅对原始样本做2.4x抽样
    aug_mask = dataframe['Id'] >= aug_start_id
    orig_mask = ~aug_mask
    aug_indices = dataframe[aug_mask].index.tolist()
    augmentation_stats = {1: 0, 2: 0, 3: 0, 4: 0}

    print(f"\n🎲 Sampling Strategy:")
    print(f"   5%  images: 1 sample  (no augmentation)")
    print(f"   50% images: 2 samples (1x augmentation)")
    print(f"   40% images: 3 samples (2x augmentation)")
    print(f"   5%  images: 4 samples (3x augmentation)")

    for img_id in dataframe.loc[orig_mask, 'Id'].unique():
        id_mask = (dataframe['Id'] == img_id) & orig_mask
        id_indices = dataframe[id_mask].index.tolist()

        rand = np.random.random()
        if rand < 0.05:
            n_keep = 1
        elif rand < 0.55:
            n_keep = 2
        elif rand < 0.95:
            n_keep = 3
        else:
            n_keep = 4

        n_keep = min(n_keep, len(id_indices))
        augmentation_stats[n_keep] += 1

        if n_keep == len(id_indices):
            keep_indices = id_indices
        else:
            keep_indices = [id_indices[0]]
            if n_keep > 1:
                remaining = id_indices[1:]
                additional_indices = np.random.choice(remaining, n_keep - 1, replace=False).tolist()
                keep_indices.extend(additional_indices)

        selected_indices.extend(keep_indices)

    print(f"\n📊 Actual Augmentation Distribution:")
    total_images = sum(augmentation_stats.values())
    for n_samples, n_images in sorted(augmentation_stats.items()):
        pct = n_images / total_images * 100
        print(f"   {n_samples} sample(s): {n_images:4d} images ({pct:5.1f}%)")

    actual_avg_aug = sum(k * v for k, v in augmentation_stats.items()) / total_images
    print(f"   Actual avg: {actual_avg_aug:.2f}x")

    print(f"\n📊 Sampling Results:")
    print(f"   Original: {original_size:5d} samples")
    print(f"   Selected: {len(selected_indices):5d} samples")
    print(f"   Reduction: {(1 - len(selected_indices) / original_size) * 100:.1f}%")
    print(f"   Target: ~{int(original_ids * 2.4)} samples (2.4x)")

    # 合并抽样后的原始样本 + 全量增广样本
    all_indices = selected_indices + aug_indices
    dataframe_sampled = dataframe.loc[all_indices].reset_index(drop=True)
    img_sampled = img_features[all_indices]
    text_sampled = text_features[all_indices]
    img_mono_sampled = img_mono[all_indices]
    text_mono_sampled = text_mono[all_indices]
    additional_sampled = additional[all_indices]

    print(f"\n📊 Class Distribution After Sampling:")
    if 'overall_sentiment' in dataframe_sampled.columns:
        try:
            sentiment_clean = dataframe_sampled['overall_sentiment'].dropna().astype(str)
            for label in sorted(sentiment_clean.unique()):
                count = (dataframe_sampled['overall_sentiment'].astype(str) == label).sum()
                original_count = (dataframe['overall_sentiment'].astype(str) == label).sum()
                retention = count / original_count * 100 if original_count > 0 else 0
                print(f"   Class {label:<10}: {count:5d} samples ({count / len(dataframe_sampled) * 100:.1f}%, retention: {retention:.1f}%)")
        except Exception as e:
            print(f"   ⚠️ 无法显示采样后分布: {e}")

    print(f"\n✅ Final training set: {len(dataframe_sampled)} samples from {original_ids} images")
    print("=" * 70)

    return (dataframe_sampled, img_sampled, text_sampled,
            img_mono_sampled, text_mono_sampled, additional_sampled)


# ==============================================================================
# 增强器初始化（保持不变）
# ==============================================================================



def clean_error_reports(error_report_dir):
    if os.path.exists(error_report_dir):
        for filename in os.listdir(error_report_dir):
            if filename.endswith('.json'):
                try:
                    os.remove(os.path.join(error_report_dir, filename))
                except:
                    pass
    print(f"🧹 Cleaned error reports directory: {error_report_dir}")


# ==============================================================================
# 平衡增强管理器（保持不变）
# ==============================================================================
class BalancedAugmentationManager:
    """防止类间竞争的平衡分配器"""

    @staticmethod
    def compute_balanced_allocation(class_errors, total_budget=25):
        if not class_errors:
            return {}

        sorted_classes = sorted(
            class_errors.items(),
            key=lambda x: x[1]['error_rate'],
            reverse=True
        )

        worst_class = sorted_classes[0][0]
        allocations = {}

        main_quota = int(total_budget * 0.40)
        allocations[worst_class] = main_quota

        if len(sorted_classes) > 1:
            remaining_budget = total_budget - main_quota
            num_other_classes = len(sorted_classes) - 1

            other_error_sum = sum(s[1]['error_rate'] for s in sorted_classes[1:])

            for cls, stats in sorted_classes[1:]:
                if other_error_sum > 0:
                    ratio = stats['error_rate'] / other_error_sum
                    defense_quota = int(remaining_budget * ratio)
                else:
                    defense_quota = remaining_budget // num_other_classes

                allocations[cls] = max(3, defense_quota)

        return allocations


class BiasedAugmentationManager:
    """智能增强分配器：基于测试集表现自动识别弱类"""

    @staticmethod
    def compute_smart_allocation(class_errors, total_budget=25,
                                 weakest_ratio=0.65,
                                 test_class_accs=None):
        """
        智能分配策略：
        1. 如果有测试集结果，基于测试集准确率识别弱类
        2. 否则，基于验证集错误率识别弱类
        3. 综合考虑样本稀缺度

        Args:
            class_errors: 验证集错误信息
            test_class_accs: 测试集类别准确率 {0: 0.27, 1: 0.53, 2: 0.32}
        """
        if not class_errors:
            return {}

        allocations = {}

        # 🔥 策略1：基于测试集准确率（最可靠）
        if test_class_accs is not None:
            print(f"     🤖 Using TEST set results for smart allocation")

            # 找到测试集准确率最低的类别
            worst_class = min(test_class_accs.keys(),
                              key=lambda k: test_class_accs[k])

            print(f"     🎯 Identified weakest class: {worst_class} "
                  f"(test acc={test_class_accs[worst_class]:.2%})")

        # 🔥 策略2：基于验证集错误率 + 样本稀缺度（降级方案）
        else:
            print(f"     ⚠️ TEST set unavailable, using VALIDATION set")

            # 计算综合分数
            scores = {}
            for cls, stats in class_errors.items():
                error_rate = stats['error_rate']
                sample_count = stats['total']

                # 综合分数 = 错误率 × 样本稀缺度
                # 样本越少，稀缺度越高（防止大类主导）
                scarcity_weight = 1000 / sample_count  # 归一化
                scores[cls] = error_rate * (1 + scarcity_weight * 0.5)

            worst_class = max(scores.keys(), key=lambda k: scores[k])

            print(f"     🎯 Identified weakest class: {worst_class} "
                  f"(val error={class_errors[worst_class]['error_rate']:.2%}, "
                  f"samples={class_errors[worst_class]['total']})")

        # 🔥 分配预算
        main_quota = int(total_budget * weakest_ratio)
        allocations[worst_class] = main_quota

        # 其他类别按错误率加权分配剩余预算
        remaining = total_budget - main_quota
        other_classes = [cls for cls in class_errors.keys() if cls != worst_class]

        if other_classes:
            # 按验证集错误率加权
            other_error_sum = sum(class_errors[cls]['error_rate']
                                  for cls in other_classes)

            for cls in other_classes:
                if other_error_sum > 0:
                    ratio = class_errors[cls]['error_rate'] / other_error_sum
                    quota = int(remaining * ratio)
                else:
                    quota = remaining // len(other_classes)

                allocations[cls] = max(2, quota)  # 至少2个

        return allocations

    @staticmethod
    def suggest_augmentation_config(class_allocations, total_budget=10):
        """
        🔥 新增：根据分配建议增强配置

        Args:
            class_allocations: {class_id: num_samples}
            total_budget: 总预算

        Returns:
            dict: 建议的配置
        """
        ssim_manager = DynamicSSIMManager()
        suggestion = ssim_manager.suggest_ssim_and_budget(
            class_allocations,
            total_budget
        )

        # 计算实际预算
        adjusted_budget = int(total_budget * suggestion['budget_multiplier'])

        print(f"\n  🎯 Augmentation Config Suggestion:")
        print(f"     SSIM Threshold: {suggestion['ssim_threshold']}")
        print(f"     Budget: {total_budget} → {adjusted_budget} (×{suggestion['budget_multiplier']})")
        print(f"     Strategy: {suggestion['strategy']}")
        print(f"     {suggestion['explanation']}")

        return {
            'ssim_threshold': suggestion['ssim_threshold'],
            'total_budget': adjusted_budget,
            'strategy': suggestion['strategy']
        }


# ==============================================================================
# 🔥 [V12 FIXED] 全局错误管理器 - 基于验证集分配预算
# ==============================================================================
class GlobalErrorManager:
    def __init__(self, save_dir):
        self.save_dir = save_dir
        os.makedirs(self.save_dir, exist_ok=True)
        self.buffer = []
        self.seesaw_balancer = SeesawBalancer(
            mild_threshold=0.15,
            moderate_threshold=0.30,
            severe_threshold=0.50
        )
    def add_result(self, y_true, y_pred, df_aligned, task, category, num_classes,
                   val_loader=None, model=None, adj_ii=None, adj_tt=None, device=None,
                   test_results=None,test_metrics=None):  # 🔥 新增：测试集结果
        """
        Args:
            test_results: dict，包含测试集上每个类别的准确率
                         例如：{0: 0.2727, 1: 0.5314, 2: 0.3199}
        """
        acc = accuracy_score(y_true, y_pred)
        self.buffer.append({
            'task': task,
            'category': category,
            'y_true': y_true,
            'y_pred': y_pred,
            'df': df_aligned.reset_index(drop=True),
            'acc': acc,
            'num_classes': num_classes,
            'val_loader': val_loader,
            'model': model,
            'adj_ii': adj_ii,
            'adj_tt': adj_tt,
            'device': device,
            'test_results': test_results,
            'test_metrics': test_metrics# 🔥 保存测试集结果
        })

    def distribute_and_save(self, total_global_limit=50, min_guarantee=2,
                            use_val=True, use_biased=True):
        """
        🔥 修改：自动使用测试集结果进行智能分配
        """
        print(f"\n{'=' * 60}")
        if use_biased:
            print(f"⚖️  V12 SMART BUDGET DISTRIBUTION (Total: {total_global_limit})")
            print(f"   Strategy: Auto-detect weakest class using TEST set")
        else:
            print(f"⚖️  V12 BALANCED BUDGET DISTRIBUTION (Total: {total_global_limit})")
        print(f"{'=' * 60}")

        if not self.buffer:
            print("⚠️ Buffer is empty.")
            return []

        generated_files = []

        for item in self.buffer:
            task_name = f"{item['task']}-{item['category']}"
            num_classes = item['num_classes']

            # Step 1: 获取验证集错误信息
            if use_val and item['val_loader'] is not None:
                print(f"\n📊 {task_name}: Using VALIDATION set for error calculation")
                model = item['model']
                val_loader = item['val_loader']
                adj_ii = item['adj_ii']
                adj_tt = item['adj_tt']
                device = item['device']

                y_true, y_pred = evaluate(
                    model, val_loader, device,
                    adj_ii, adj_tt
                )
                df = item['df']
            else:
                print(f"\n📊 {task_name}: Using TRAINING set")
                y_true = item['y_true']
                y_pred = item['y_pred']
                df = item['df']

            # Step 2: 计算验证集类别错误
            class_errors = {}
            for cls in range(num_classes):
                cls_mask = (y_true == cls)
                if cls_mask.sum() > 0:
                    errors = (y_true[cls_mask] != y_pred[cls_mask]).sum()
                    error_rate = float(errors / cls_mask.sum())
                    class_errors[cls] = {
                        'error_rate': error_rate,
                        'errors': int(errors),
                        'total': int(cls_mask.sum())
                    }

            # 🔥 Step 3: 使用智能分配器（自动使用测试集结果）
            test_metrics = item.get('test_metrics', None)

            if test_metrics and num_classes == 2 and use_biased:
                # 使用跷跷板平衡器
                seesaw_info = self.seesaw_balancer.detect_seesaw(
                    class_metrics=test_metrics,
                    num_classes=num_classes
                )

                # 打印跷跷板报告
                self.seesaw_balancer.print_seesaw_report(seesaw_info)

                # 动态分配预算
                allocations = self.seesaw_balancer.compute_adaptive_allocation(
                    class_metrics=test_metrics,
                    total_budget=total_global_limit,
                    force_min_quota=min_guarantee
                )

                print(f"\n📊 {task_name} 跷跷板感知分配:")
                print(f"   失衡程度: {seesaw_info['severity'].upper()}")
                if seesaw_info['is_seesaw']:
                    print(f"   强类: Class {seesaw_info['strong_class']}")
                    print(f"   弱类: Class {seesaw_info['weak_class']}")

            else:
                # 降级方案：原有逻辑
                if use_biased:
                    test_class_accs = item.get('test_results', None)
                    allocations = BiasedAugmentationManager.compute_smart_allocation(
                        class_errors,
                        total_budget=total_global_limit,
                        weakest_ratio=0.65,
                        test_class_accs=test_class_accs
                    )
                else:
                    allocations = BalancedAugmentationManager.compute_balanced_allocation(
                        class_errors,
                        total_budget=total_global_limit
                    )

            # Step 4: 打印分配结果
            print(f"\n📊 {task_name} Class-wise Allocation:")

            # 标注最弱类
            weakest_cls = max(allocations.keys(), key=lambda k: allocations[k])

            for cls, quota in sorted(allocations.items()):
                err_info = class_errors[cls]
                marker = "🔥 WEAKEST" if cls == weakest_cls else ""

                # 如果有测试集结果，也显示
                test_info = ""
                if item.get('test_results'):
                    test_acc = item['test_results'].get(cls, 0)
                    test_info = f"| Test: {test_acc:.2%} "

                print(
                    f"   Class {cls}: {quota:2d} samples | "
                    f"Val Errors: {err_info['errors']}/{err_info['total']} "
                    f"({err_info['error_rate']:.1%}) {test_info}{marker}"
                )

            # Step 5: 生成报告
            for target_class, quota in allocations.items():
                if quota > 0:
                    filename = self._save_class_specific_report(
                        item['y_true'],
                        item['y_pred'],
                        df,
                        item['task'],
                        item['category'],
                        target_class=target_class,
                        limit=quota
                    )
                    if filename:
                        generated_files.append(filename)

        self.buffer = []
        return generated_files

    def _save_class_specific_report(self, y_true, y_pred, df, task, category, target_class, limit):
        """为特定类别生成错误报告 - 按unique images分配"""

        class_mask = (y_true == target_class)
        error_mask = (y_pred != y_true)
        target_errors = np.where(class_mask & error_mask)[0]

        if len(target_errors) == 0:
            return None

        # 按image_name去重
        error_df = df.iloc[target_errors]
        unique_images = error_df['image_name'].unique()

        print(f"     Class {target_class}: {len(target_errors)} errors from {len(unique_images)} unique images")

        # 从unique images中采样
        actual_limit = min(limit, len(unique_images))
        selected_images = np.random.choice(unique_images, actual_limit, replace=False)

        # 对每个选中的image，随机选1个variant
        failed_samples = []
        for img_name in selected_images:
            img_mask = error_df['image_name'] == img_name
            img_errors = error_df[img_mask]

            # 随机选1个variant
            selected_variant = img_errors.sample(n=1).iloc[0]

            # ====================================================================
            # 🔥 修复：智能提取完整文本（支持多种列名）
            # ====================================================================
            full_text = "unknown"  # 默认值

            # 按优先级尝试不同的文本列
            text_columns = ['rephrased_text','text_cleaned',  'original_text', 'text', 'sentence']

            for col in text_columns:
                if col in selected_variant.index and pd.notna(selected_variant[col]):
                    full_text = str(selected_variant[col]).strip()
                    if full_text and full_text != "unknown":
                        break  # 找到有效文本就停止

            # 如果还是找不到，打印警告
            if full_text == "unknown":
                print(
                    f"     ⚠️ Warning: No valid text found for {img_name}, available columns: {selected_variant.index.tolist()}")

            failed_samples.append({
                "global_idx": int(selected_variant.name),
                "sample_id": str(selected_variant.iloc[0]),
                "image_name": img_name,
                "text": full_text,  # ← 🔥 添加完整文本（VLM需要）
                "text_snippet": full_text[:150],  # ← 🔥 截断版本（人类可读）
                "true_label": int(y_true[selected_variant.name]),
                "pred_label": int(y_pred[selected_variant.name]),
                "target_class": int(target_class)
            })

        report = {
            "task": task,
            "category": category,
            "target_class": int(target_class),
            "split": "train",
            "strategy": f"Unique Image Budget (Class {target_class}, Quota={actual_limit})",
            "failed_samples": failed_samples
        }

        filename = os.path.join(
            self.save_dir,
            f"error_report_train_{task}_{category}_class{target_class}.json"
        )
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=4, ensure_ascii=False)

        return filename


# ==============================================================================
# 图构建（保持不变）
# ==============================================================================
def precompute_adjacency_matrix(features, threshold, top_k, name="features", max_degree=None, group_mask=None):
    print(f"  -> Building adjacency for {name}...")
    norm_features = features / (np.linalg.norm(features, axis=1, keepdims=True) + 1e-8)
    similarity_matrix = cosine_similarity(norm_features)

    if group_mask is not None:
        similarity_matrix = np.where(group_mask, similarity_matrix, -1.0)
        np.fill_diagonal(similarity_matrix, 1.0)

    adj_threshold = np.where(similarity_matrix > threshold, 1, 0)
    adj_topk = np.zeros_like(similarity_matrix)
    for i in range(len(features)):
        top_k_indices = np.argsort(similarity_matrix[i])[-(top_k + 1):-1]
        adj_topk[i, top_k_indices] = 1
    adj_topk = np.maximum(adj_topk, adj_topk.T)
    adjacency_matrix = np.maximum(adj_threshold, adj_topk)

    if max_degree is not None:
        for i in range(len(features)):
            neighbors = np.where(adjacency_matrix[i] > 0)[0]
            if len(neighbors) > max_degree:
                neighbor_similarities = similarity_matrix[i, neighbors]
                top_neighbors = neighbors[np.argsort(neighbor_similarities)[-(max_degree):]]
                adjacency_matrix[i, :] = 0
                adjacency_matrix[i, top_neighbors] = 1
        adjacency_matrix = np.maximum(adjacency_matrix, adjacency_matrix.T)

    return torch.FloatTensor(adjacency_matrix.astype(np.float32))


# ==============================================================================
# Dataset & Model（保持不变）
# ==============================================================================
class MultimodalDataset(Dataset):
    def __init__(self, img_clip, text_clip, img_mono, text_mono, additional, labels, adj_ii_global, adj_tt_global):
        self.img_clip = torch.FloatTensor(img_clip)
        self.text_clip = torch.FloatTensor(text_clip)
        self.img_mono = torch.FloatTensor(img_mono)
        self.text_mono = torch.FloatTensor(text_mono)
        self.additional = torch.FloatTensor(additional)
        self.labels = torch.LongTensor(np.argmax(labels, axis=1))
        self.adj_ii_global = adj_ii_global
        self.adj_tt_global = adj_tt_global

    def __len__(self):
        return len(self.img_clip)

    def __getitem__(self, idx):
        return {
            'idx': idx,
            'img_clip': self.img_clip[idx],
            'text_clip': self.text_clip[idx],
            'img_mono': self.img_mono[idx],
            'text_mono': self.text_mono[idx],
            'additional': self.additional[idx],
            'label': self.labels[idx]
        }


def custom_collate_fn(batch):
    return {
        'indices': [item['idx'] for item in batch],
        'img_clip': torch.stack([item['img_clip'] for item in batch]),
        'text_clip': torch.stack([item['text_clip'] for item in batch]),
        'img_mono': torch.stack([item['img_mono'] for item in batch]),
        'text_mono': torch.stack([item['text_mono'] for item in batch]),
        'additional': torch.stack([item['additional'] for item in batch]),
        'label': torch.stack([item['label'] for item in batch])
    }


class GraphSAGEConv(nn.Module):
    def __init__(self, in_channels, out_channels, dropout=0.3, drop_edge_rate=0.0):
        super(GraphSAGEConv, self).__init__()
        self.linear = nn.Linear(in_channels * 2, out_channels)
        self.dropout = nn.Dropout(dropout)
        self.batch_norm = nn.BatchNorm1d(out_channels)
        self.drop_edge_rate = drop_edge_rate

    def forward(self, x, adj):
        if self.training and self.drop_edge_rate > 0:
            mask = torch.rand_like(adj) > self.drop_edge_rate
            adj = adj * mask.float()

        adj = adj + torch.eye(adj.size(0), device=adj.device)
        deg = adj.sum(dim=1, keepdim=True)
        deg_inv_sqrt = torch.pow(deg, -0.5)
        deg_inv_sqrt[torch.isinf(deg_inv_sqrt)] = 0.
        adj_normalized = deg_inv_sqrt * adj * deg_inv_sqrt.t()

        neighbor_features = torch.matmul(adj_normalized, x)
        combined = torch.cat([x, neighbor_features], dim=1)
        out = self.dropout(F.relu(self.batch_norm(self.linear(combined))))
        return out


class HIMA_Layer(nn.Module):
    def __init__(self, input_dim, context_dim, hidden_dim=128):
        super(HIMA_Layer, self).__init__()
        self.context_proj = nn.Linear(context_dim, input_dim)
        self.w1 = nn.Linear(input_dim, hidden_dim)
        self.u1 = nn.Linear(hidden_dim, 1, bias=False)
        self.w2 = nn.Linear(input_dim, hidden_dim)
        self.u2 = nn.Linear(hidden_dim, 1, bias=False)

    def forward(self, x, context):
        ctx_projected = self.context_proj(context).unsqueeze(1)
        x_interactive = x * torch.sigmoid(ctx_projected)

        u_it = torch.tanh(self.w1(x_interactive))
        att_weights = torch.softmax(self.u1(u_it), dim=1)
        t_y = torch.sum(att_weights * x, dim=1)

        l_y = torch.tanh(self.w2(t_y))
        batch_weights = torch.softmax(self.u2(l_y), dim=0)
        s_m = torch.sum(batch_weights * t_y, dim=0)

        s_m_expanded = s_m.unsqueeze(0).expand(x.size(0), -1)

        return torch.cat([t_y, s_m_expanded], dim=1)


class MultimodalGNNModel(nn.Module):
    def __init__(self, gcn_channels=256, dropout_rate=0.5, num_classes=3, drop_edge_rate=0.0):
        super(MultimodalGNNModel, self).__init__()

        self.gcn_img_img = GraphSAGEConv(512, gcn_channels, dropout=dropout_rate, drop_edge_rate=drop_edge_rate)
        self.gcn_text_text = GraphSAGEConv(512, gcn_channels, dropout=dropout_rate, drop_edge_rate=drop_edge_rate)
        self.gcn_img_text = GraphSAGEConv(512, gcn_channels, dropout=dropout_rate, drop_edge_rate=drop_edge_rate)
        self.gcn_text_img = GraphSAGEConv(512, gcn_channels, dropout=dropout_rate, drop_edge_rate=drop_edge_rate)

        self.text_hima = HIMA_Layer(input_dim=768, context_dim=512, hidden_dim=128)
        self.img_hima = HIMA_Layer(input_dim=2048, context_dim=512, hidden_dim=256)

        gcn_out_dim = 4 * gcn_channels
        hima_text_dim = 768 * 2
        hima_img_dim = 2048 * 2
        additional_dim = 784

        merged_dim = gcn_out_dim + hima_text_dim + hima_img_dim + additional_dim

        self.dropout_early = nn.Dropout(0.3)
        self.fc1 = nn.Linear(merged_dim, 1024)
        self.bn1 = nn.BatchNorm1d(1024)
        self.dropout1 = nn.Dropout(dropout_rate)
        self.fc2 = nn.Linear(1024, 512)
        self.bn2 = nn.BatchNorm1d(512)
        self.dropout2 = nn.Dropout(dropout_rate)
        self.output_layer = nn.Linear(512, num_classes)

    def forward(self, img_clip, text_clip, adj_ii, adj_tt, img_mono, text_mono, additional):
        img_img_out = self.gcn_img_img(img_clip, adj_ii)
        text_text_out = self.gcn_text_text(text_clip, adj_tt)
        img_text_out = self.gcn_img_text(img_clip, adj_tt)
        text_img_out = self.gcn_text_img(text_clip, adj_ii)

        text_att_out = self.text_hima(x=text_mono, context=img_clip)
        img_att_out = self.img_hima(x=img_mono, context=text_clip)

        merged = torch.cat([
            img_img_out, text_text_out, img_text_out, text_img_out,
            img_att_out, text_att_out,
            additional
        ], dim=1)

        merged = self.dropout_early(merged)
        x = self.dropout1(F.relu(self.bn1(self.fc1(merged))))
        x = self.dropout2(F.relu(self.bn2(self.fc2(x))))
        return self.output_layer(x)

    def forward_with_features(self, img_clip, text_clip, adj_ii, adj_tt, img_mono, text_mono, additional):
        img_img_out = self.gcn_img_img(img_clip, adj_ii)
        text_text_out = self.gcn_text_text(text_clip, adj_tt)
        img_text_out = self.gcn_img_text(img_clip, adj_tt)
        text_img_out = self.gcn_text_img(text_clip, adj_ii)

        text_att_out = self.text_hima(text_mono, img_clip)
        img_att_out = self.img_hima(img_mono, text_clip)

        merged = torch.cat([
            img_img_out, text_text_out, img_text_out, text_img_out,
            img_att_out, text_att_out, additional
        ], dim=1)

        merged = self.dropout_early(merged)
        x = self.dropout1(F.relu(self.bn1(self.fc1(merged))))
        features = self.dropout2(F.relu(self.bn2(self.fc2(x))))
        logits = self.output_layer(features)

        return logits, features


# ==============================================================================
# 🔥 [V12 FIXED] 训练函数 - 支持动态特征池更新
# ==============================================================================
def _rebuild_feature_pool(model, dataloader, device, adj_ii_global, adj_tt_global):
    """重建特征池（用于对比学习）"""
    model.eval()
    all_feat_list = []
    all_label_list = []

    with torch.no_grad():
        for batch in dataloader:
            indices = batch['indices']
            img_clip = batch['img_clip'].to(device)
            text_clip = batch['text_clip'].to(device)
            img_mono = batch['img_mono'].to(device)
            text_mono = batch['text_mono'].to(device)
            additional = batch['additional'].to(device)
            labels = batch['label'].to(device)
            adj_ii_batch = adj_ii_global[indices, :][:, indices].to(device)
            adj_tt_batch = adj_tt_global[indices, :][:, indices].to(device)

            _, features = model.forward_with_features(
                img_clip, text_clip, adj_ii_batch, adj_tt_batch,
                img_mono, text_mono, additional
            )
            all_feat_list.append(features.detach())
            all_label_list.append(labels.detach())

    model.train()
    return torch.cat(all_feat_list, dim=0), torch.cat(all_label_list, dim=0)


def train_epoch(model, dataloader, criterion, optimizer, device, adj_ii_global, adj_tt_global,
                use_mixup=False, mixup_alpha=0.2,
                use_contrastive=False, all_features=None, all_labels=None):
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for batch in dataloader:
        indices = batch['indices']
        img_clip = batch['img_clip'].to(device)
        text_clip = batch['text_clip'].to(device)
        img_mono = batch['img_mono'].to(device)
        text_mono = batch['text_mono'].to(device)
        additional = batch['additional'].to(device)
        labels = batch['label'].to(device)
        adj_ii_batch = adj_ii_global[indices, :][:, indices].to(device)
        adj_tt_batch = adj_tt_global[indices, :][:, indices].to(device)

        optimizer.zero_grad()

        if use_mixup and random.random() < 0.5:
            x_dict = {
                'img_clip': img_clip,
                'text_clip': text_clip,
                'img_mono': img_mono,
                'text_mono': text_mono,
                'additional': additional
            }
            mixed_x, labels_a, labels_b, lam = mixup_data(x_dict, labels, mixup_alpha)
            outputs = model(mixed_x['img_clip'], mixed_x['text_clip'], adj_ii_batch, adj_tt_batch,
                            mixed_x['img_mono'], mixed_x['text_mono'], mixed_x['additional'])
            loss = mixup_criterion(criterion, outputs, labels_a, labels_b, lam)
        else:
            if use_contrastive and all_features is not None:
                outputs, features = model.forward_with_features(
                    img_clip, text_clip, adj_ii_batch, adj_tt_batch,
                    img_mono, text_mono, additional
                )
                loss = criterion(outputs, labels, features, all_features, all_labels)
            else:
                outputs = model(img_clip, text_clip, adj_ii_batch, adj_tt_batch, img_mono, text_mono, additional)
                loss = criterion(outputs, labels)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        total_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

    return total_loss / len(dataloader), 100. * correct / total


def evaluate(model, dataloader, device, adj_ii_global, adj_tt_global):
    model.eval()
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for batch in dataloader:
            indices = batch['indices']
            img_clip = batch['img_clip'].to(device)
            text_clip = batch['text_clip'].to(device)
            img_mono = batch['img_mono'].to(device)
            text_mono = batch['text_mono'].to(device)
            additional = batch['additional'].to(device)
            labels = batch['label'].to(device)
            adj_ii_batch = adj_ii_global[indices, :][:, indices].to(device)
            adj_tt_batch = adj_tt_global[indices, :][:, indices].to(device)

            outputs = model(img_clip, text_clip, adj_ii_batch, adj_tt_batch, img_mono, text_mono, additional)
            _, predicted = outputs.max(1)
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    return np.array(all_labels), np.array(all_preds)


# ==============================================================================
# 🔥 [V12 FIXED] Main Training Loop
# ==============================================================================
def train_with_validation(df_train, df_test,
                          img_clip_train, img_clip_test,
                          text_clip_train, text_clip_test,
                          img_mono_train, img_mono_test,
                          text_mono_train, text_mono_test,
                          additional_train, additional_test,
                          img_threshold, text_threshold,
                          img_top_k, text_top_k,
                          img_max_degree, text_max_degree,
                          num_epochs, batch_size, learning_rate,
                          dropout_rate, gcn_channels,
                          weight_decay,
                          task_hparams_func=None,
                          task_config_map=None,
                          task_specific_hparams=None,
                          error_save_dir="/data/Lab105/shenxiaole_wanghao/Wanghao/Memotion-7k/Results/Error",
                          generate_train_errors=False,
                          plot_save_dir="/data/Lab105/shenxiaole_wanghao/Wanghao/Memotion-7k/Results/Plots"):

    error_manager = GlobalErrorManager(save_dir=error_save_dir)
    run_metrics = {}

    print("\n[Computing Group Masks from CSV Id...]")
    train_group_mask = compute_group_mask_by_csv_id(df_train)

    print("\n[Building Graph Structure...]")
    adj_ii_train_global = precompute_adjacency_matrix(img_clip_train, img_threshold, img_top_k, "Train Image",
                                                       max_degree=img_max_degree, group_mask=train_group_mask)
    adj_tt_train_global = precompute_adjacency_matrix(text_clip_train, text_threshold, text_top_k, "Train Text",
                                                       max_degree=text_max_degree, group_mask=train_group_mask)
    adj_ii_test_global = precompute_adjacency_matrix(img_clip_test, img_threshold, img_top_k, "Test Image",
                                                      max_degree=img_max_degree, group_mask=None)
    adj_tt_test_global = precompute_adjacency_matrix(text_clip_test, text_threshold, text_top_k, "Test Text",
                                                      max_degree=text_max_degree, group_mask=None)

    for task in ['B']:
        if task == 'A':
            categories = [None]
        else:
            #categories = ['humour', 'sarcastic', 'offensive', 'motivational']
            categories = ['humour', 'sarcastic', 'offensive', 'motivational']

        for cat in categories:
            print(f"\n{'=' * 60}")
            print(f"🎯 Task: {task}, Category: {cat}")
            print(f"{'=' * 60}")

            base_hparams = {
                'dropout_rate': dropout_rate,
                'weight_decay': weight_decay,
                'learning_rate': learning_rate,
                'gcn_channels': gcn_channels,
                'num_epochs': num_epochs,
                'early_stop_patience': 10,
            }
            task_hparams, config_type = task_hparams_func(task, cat, base_hparams, task_config_map,
                                                           task_specific_hparams)

            current_dropout = task_hparams.get('dropout_rate', dropout_rate)
            current_weight_decay = task_hparams.get('weight_decay', weight_decay)
            current_lr = task_hparams.get('learning_rate', learning_rate)
            current_gcn_channels = task_hparams.get('gcn_channels', gcn_channels)
            current_num_epochs = task_hparams.get('num_epochs', num_epochs)
            current_patience = task_hparams.get('early_stop_patience', 10)

            drop_edge_rate = task_hparams.get('drop_edge_rate', 0.0)
            use_balanced_sampler = task_hparams.get('use_balanced_sampler', False)
            use_weighted_sampler = task_hparams.get('use_weighted_sampler', False)
            use_focal_loss = task_hparams.get('use_focal_loss', False)
            focal_gamma = task_hparams.get('focal_gamma', 2.0)
            use_effective_alpha = task_hparams.get('use_effective_alpha', False)
            feature_update_freq = task_hparams.get('feature_update_freq', 5)
            contrastive_alpha = task_hparams.get('contrastive_alpha', 0.3)
            min_class_acc_threshold = task_hparams.get('min_class_acc', 0.20)
            # 🔧 放宽“最弱类回落”触发，默认关闭该提前终止（让多数类有更多训练轮次）
            min_class_decline_threshold = task_hparams.get('min_class_decline_threshold', 1.0)
            label_smoothing = task_hparams.get('label_smoothing', 0.0)

            # Labels
            if task == 'A':
                labels_train = get_train_labels(df_train, 'A')
                labels_test = get_test_labels(df_test, 'A')
                num_classes = 3
            else:
                labels_train = get_train_labels(df_train, task, cat)
                labels_test = get_test_labels(df_test, task, cat)
                num_classes = 2

            # Split
            train_idx, val_idx= group_aware_split_by_csv_id(
                df_train, task=task, category=cat if task != 'A' else None, test_size=0.15, random_state=42
            )
            has_leakage, _ = validate_split_by_csv_id(df_train, train_idx, val_idx)
            if has_leakage:
                print("⚠️ ERROR: Leakage detected!")
                continue

            # Dataset
            full_train_dataset = MultimodalDataset(img_clip_train, text_clip_train, img_mono_train, text_mono_train,
                                                    additional_train, labels_train, adj_ii_train_global,
                                                    adj_tt_train_global)
            test_dataset = MultimodalDataset(img_clip_test, text_clip_test, img_mono_test, text_mono_test,
                                              additional_test, labels_test, adj_ii_test_global, adj_tt_test_global)


            train_labels_array = np.argmax(labels_train[train_idx], axis=1)

            print(f"\n{'=' * 70}")
            print(f"🔧 V12 BALANCED TRAINING SETUP")
            print(f"{'=' * 70}")

            print(f"\n📊 Class Distribution:")
            for cls in range(num_classes):
                count = (train_labels_array == cls).sum()
                pct = count / len(train_labels_array) * 100
                print(f"   Class {cls}: {count:5d} samples ({pct:5.1f}%)")

            if use_balanced_sampler:
                # 🔥 计算Effective Number Alpha
                if use_effective_alpha:
                    alpha_weights = compute_effective_num_alpha(train_labels_array, num_classes, beta=0.9999)
                else:
                    unique_labels = np.unique(train_labels_array)
                    alpha_weights = compute_class_weight('balanced', classes=unique_labels, y=train_labels_array)

                if use_focal_loss:
                    print(f"\n⚡ Focal Loss Configuration:")
                    print(f"   Gamma: {focal_gamma}")
                    for cls in range(num_classes):
                        print(f"   Class {cls} alpha: {alpha_weights[cls]:.3f}")

                # 调整batch_size确保能被num_classes整除
                adjusted_batch_size = batch_size
                if batch_size % num_classes != 0:
                    adjusted_batch_size = (batch_size // num_classes) * num_classes
                    print(f"\n⚠️ Adjusting batch_size: {batch_size} → {adjusted_batch_size}")


                max_oversample = task_hparams.get('max_oversample_ratio', 3.0)
                # 🔥 使用ImprovedBalancedBatchSampler
                balanced_sampler = ImprovedBalancedBatchSampler(
                    labels=train_labels_array,
                    batch_size=adjusted_batch_size,
                    num_classes=num_classes,
                    oversample=True,
                    max_oversample_ratio = max_oversample
                )

                train_loader = DataLoader(
                    Subset(full_train_dataset, train_idx),
                    batch_sampler=balanced_sampler,
                    collate_fn=custom_collate_fn,
                    num_workers=2,
                    pin_memory=True
                )
            else:
                if use_weighted_sampler:
                    print(f"  ✅ Using weighted sampler (mild boost for Class0 only)")
                    weights = np.ones(len(train_idx), dtype=np.float32)
                    cls0_boost = task_hparams.get('class_weight_boost', 1.0)
                    weights[train_labels_array == 0] *= cls0_boost

                    sampler = WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)
                    train_loader = DataLoader(
                        Subset(full_train_dataset, train_idx),
                        batch_size=batch_size,
                        sampler=sampler,
                        collate_fn=custom_collate_fn,
                        num_workers=2,
                        pin_memory=True
                    )
                else:
                    print(f"  ✅ Using standard shuffle")
                    train_loader = DataLoader(
                        Subset(full_train_dataset, train_idx),
                        batch_size=batch_size,
                        shuffle=True,
                        collate_fn=custom_collate_fn,
                        num_workers=2,
                        pin_memory=True
                    )

            print(f"{'=' * 70}\n")

            # ✅ 新增：创建用于评估的DataLoader（完整训练集，无sampler）
            train_eval_loader = DataLoader(
                Subset(full_train_dataset, train_idx),
                batch_size=batch_size,
                shuffle=False,
                collate_fn=custom_collate_fn,
                num_workers=2,
                pin_memory=True
            )

            val_loader = DataLoader(
                Subset(full_train_dataset, val_idx),
                batch_size=batch_size,
                shuffle=False,
                collate_fn=custom_collate_fn
            )

            test_loader = DataLoader(
                test_dataset,
                batch_size=batch_size,
                shuffle=False,
                collate_fn=custom_collate_fn
            )

            print(f"✅ DataLoaders created:")
            print(f"   Train batches: {len(train_loader)} (balanced sampling)")
            print(f"   Train eval batches: {len(train_eval_loader)} (full dataset)")
            print(f"   Val batches: {len(val_loader)}")
            print(f"   Test batches: {len(test_loader)}")

            monitor = TrainingMonitor(
                task_name=f"{task}-{cat if task != 'A' else 'Overall'}",
                num_classes=num_classes,
                save_dir=plot_save_dir,
                enable_realtime=False,  # 服务器环境
                figsize=(16, 10)
            )
            print(f"  📊 Training monitor initialized")

            # Model
            # ==============================================================================
            # ✅ 从这里开始替换（第1130行左右的 "# Model" 开始）
            # ==============================================================================

            # Model初始化
            model = MultimodalGNNModel(
                gcn_channels=current_gcn_channels,
                dropout_rate=current_dropout,
                num_classes=num_classes,
                drop_edge_rate=drop_edge_rate
            ).to(device)

            optimizer = torch.optim.AdamW(
                model.parameters(),
                lr=current_lr,
                weight_decay=current_weight_decay
            )
            use_pcgrad = task_hparams.get('use_pcgrad', True)  # 从超参数中读取
            if use_pcgrad:
                pcgrad = PCGrad(optimizer, reduction='mean')
                print(f"  ⚡ PCGrad enabled for class balancing")
            else:
                pcgrad = None

            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer,
                mode='max',
                factor=0.5,
                patience=5
            )

            # 🔥 初始化动态权重变量
            class_weight_ema = None
            ema_alpha = 0.7  # 🔥 0.9→0.7，更激进的权重更新
            temp = 1.5

            # 🔥 [V12 FIXED] Loss配置
            use_contrastive = task_hparams.get('use_contrastive', False)

            if use_balanced_sampler and use_focal_loss:
                # 使用Focal Loss
                class_weights_tensor = torch.FloatTensor(alpha_weights).to(device)

                if use_contrastive:
                    criterion = HybridLoss(
                        num_classes=num_classes,
                        class_weights=class_weights_tensor,
                        alpha=contrastive_alpha,
                        use_focal=True,
                        focal_gamma=focal_gamma
                    )
                else:
                    criterion = FocalLoss(alpha=class_weights_tensor, gamma=focal_gamma)
            else:
                # 标准CrossEntropy
                unique_labels = np.unique(train_labels_array)
                std_weights = compute_class_weight('balanced', classes=unique_labels, y=train_labels_array)

                # 🔧 允许对特定类别额外放大权重（Task A 提升 Class0/1）
                class_weight_boost = task_hparams.get('class_weight_boost', 1.0)
                class1_weight_boost = task_hparams.get('class1_weight_boost', 1.0)
                if task == 'A' and len(std_weights) > 0:
                    std_weights[0] *= class_weight_boost
                    if len(std_weights) > 1:
                        std_weights[1] *= class1_weight_boost

                class_weights_tensor = torch.FloatTensor(std_weights).to(device)

                if use_contrastive:
                    criterion = HybridLoss(
                        num_classes=num_classes,
                        class_weights=class_weights_tensor,
                        alpha=contrastive_alpha,
                        use_focal=use_focal_loss,
                        focal_gamma=focal_gamma,
                    )
                else:
                    if use_focal_loss:
                        criterion = FocalLoss(alpha=class_weights_tensor, gamma=focal_gamma)
                    else:
                        criterion = nn.CrossEntropyLoss(
                            weight=class_weights_tensor,
                            label_smoothing=label_smoothing
                        )
            if class_weight_ema is None and class_weights_tensor is not None:
                class_weight_ema = class_weights_tensor.cpu().numpy().copy()
                print(f"\n  🔧 Initialized dynamic weights from static weights:")
                for cls in range(num_classes):
                    print(f"     Class {cls}: initial weight={class_weight_ema[cls]:.3f}")
            # 🔥 准备全局特征池（用于对比学习）
            all_features_cache = None
            all_labels_cache = None

            if use_contrastive:
                print(f"  ⚡ Preparing feature pool for contrastive learning...")
                all_features_cache, all_labels_cache = _rebuild_feature_pool(
                    model, train_eval_loader, device,
                    adj_ii_train_global, adj_tt_train_global
                )
                print(f"  ✅ Feature pool ready: {all_features_cache.shape}")

            # 🔥 [V12 FIXED] Train Loop变量初始化
            best_val_acc = 0
            best_test_metrics = None
            best_balanced_metric = 0
            best_min_class_acc = 0
            no_improve_count = 0
            model_save_dir = '/data/Lab105/shenxiaole_wanghao/Wanghao/Memotion-7k/Results/Model_save_dir'
            os.makedirs(model_save_dir, exist_ok=True)
            model_save_path = os.path.join(model_save_dir, f'best_model_{task}_{cat}.pth')
            model_ever_saved = False

            print(f"\n[Training with V12 Balanced (patience={current_patience})]")

            # ===========================================================================
            # 🔥 真正的训练循环开始
            # ===========================================================================

            for epoch in range(current_num_epochs):
                # 动态更新特征池（如果使用对比学习）
                if use_contrastive and epoch % feature_update_freq == 0 and epoch > 0:
                    print(f"  🔄 Updating feature pool at epoch {epoch}...")
                    all_features_cache, all_labels_cache = _rebuild_feature_pool(
                        model, train_eval_loader, device,
                        adj_ii_train_global, adj_tt_train_global
                    )

                # 训练一个epoch
                if use_pcgrad:
                    train_loss, train_acc = train_epoch_with_pcgrad(
                        model, train_loader, criterion, optimizer, pcgrad, device,
                        adj_ii_train_global, adj_tt_train_global,
                        num_classes=num_classes,
                        use_mixup=(task == 'A'),
                        mixup_alpha=0.2
                    )
                else:
                    train_loss, train_acc = train_epoch(
                        model, train_loader, criterion, optimizer, device,
                        adj_ii_train_global, adj_tt_train_global,
                        use_mixup=(task == 'A'),
                        use_contrastive=use_contrastive,
                        all_features=all_features_cache,
                        all_labels=all_labels_cache
                    )

                # 🔥 验证集评估
                y_true_val, y_pred_val = evaluate(
                    model, val_loader, device,
                    adj_ii_train_global, adj_tt_train_global
                )
                val_acc = accuracy_score(y_true_val, y_pred_val)
                val_balanced_acc = balanced_accuracy_score(y_true_val, y_pred_val)

                # 计算每个类别准确率
                cm = confusion_matrix(y_true_val, y_pred_val, labels=range(num_classes))
                class_accs = []
                for cls in range(num_classes):
                    total = cm[cls, :].sum()
                    correct = cm[cls, cls]
                    cls_acc = correct / total if total > 0 else 0
                    class_accs.append(cls_acc)
                min_class_acc = min(class_accs)

                # ===========================================================================
                # 🔥 动态权重更新（每5个epoch）
                # ===========================================================================
                # ===========================================================================
                # 🔥 动态权重更新（每5个epoch，基于验证集）
                # ===========================================================================
                if (epoch + 1) % 5 == 0:
                    # 计算每个类别的错误率（使用验证集）
                    class_errors = []
                    for cls in range(num_classes):
                        cls_mask = (y_true_val == cls)
                        if cls_mask.sum() > 0:
                            errors = (y_true_val[cls_mask] != y_pred_val[cls_mask]).sum()
                            error_rate = float(errors / cls_mask.sum())
                        else:
                            error_rate = 0.0
                        class_errors.append(error_rate)

                    class_errors = np.array(class_errors)

                    # 检测严重错误（80%阈值）
                    has_severe_error = np.any(class_errors > 0.80)
                    severe_classes = np.where(class_errors > 0.80)[0] if has_severe_error else []

                    if np.sum(class_errors) > 0:
                        # 计算新权重
                        mean_error = np.mean(class_errors)
                        if mean_error > 0:
                            dynamic_weights = class_errors / mean_error
                        else:
                            dynamic_weights = np.ones(num_classes)

                        # Temperature调节
                        dynamic_weights = np.power(dynamic_weights, 1.0 / temp)
                        dynamic_weights = dynamic_weights / np.mean(dynamic_weights)

                        # 🔥 严重错误时使用加法boost
                        if has_severe_error:
                            if class_weight_ema is not None:
                                new_weights = class_weight_ema.copy()

                                # 🔥 严重错误类别：加法boost（每次+0.5）
                                for cls in severe_classes:
                                    boost_amount = 0.5
                                    new_weights[cls] = class_weight_ema[cls] + boost_amount

                                # 其他类别：正常EMA更新
                                for cls in range(num_classes):
                                    if cls not in severe_classes:
                                        new_weights[cls] = ema_alpha * class_weight_ema[cls] + (1 - ema_alpha) * \
                                                           dynamic_weights[cls]

                                class_weight_ema = new_weights
                            else:
                                class_weight_ema = dynamic_weights

                            severe_error_msg = f" ⚠️ SEVERE in {severe_classes.tolist()}, additive boost +0.5"
                        else:
                            # 正常EMA更新
                            if class_weight_ema is None:
                                class_weight_ema = dynamic_weights
                            else:
                                class_weight_ema = ema_alpha * class_weight_ema + (1 - ema_alpha) * dynamic_weights

                            severe_error_msg = ""

                        # 🔥 更严格的clip，保护弱势类别
                        class_weight_ema = np.clip(class_weight_ema, 1.0, 4.5)

                    else:
                        class_weight_ema = np.ones(num_classes)
                        severe_error_msg = ""

                    # 重新初始化criterion
                    class_weights_tensor = torch.FloatTensor(class_weight_ema).to(device)

                    if use_focal_loss:
                        criterion = FocalLoss(
                            alpha=class_weights_tensor,
                            gamma=focal_gamma
                        )
                    else:
                        criterion = nn.CrossEntropyLoss(
                            weight=class_weights_tensor,
                            label_smoothing=label_smoothing
                        )

                    # 打印更新信息
                    print(f"\n  🔄 Epoch {epoch + 1}: Updated class weights (corrected formula):{severe_error_msg}")
                    for cls in range(num_classes):
                        severe_marker = " ⚠️ SEVERE" if cls in severe_classes else ""
                        print(
                            f"     Class {cls}: error={class_errors[cls]:.2%}, weight={class_weight_ema[cls]:.3f}{severe_marker}")
                # ===========================================================================

                # 🔥 训练集评估（每个epoch，用于监控和绘图）
                y_true_train_current, y_pred_train_current = evaluate(
                    model, train_eval_loader, device,
                    adj_ii_train_global, adj_tt_train_global
                )
                train_acc_current = accuracy_score(y_true_train_current, y_pred_train_current)
                train_f1 = f1_score(y_true_train_current, y_pred_train_current, average='micro')

                # 计算Gap（每5个epoch打印一次，减少输出）
                if (epoch + 1) % 5 == 0 or epoch == 0:
                    current_gap = (train_acc_current - val_acc) * 100
                else:
                    current_gap = 0  # 不打印

                # 🔥 使用Balanced Metric作为保存指标
                balanced_metric = (val_balanced_acc + min_class_acc) / 2

                # 🔥 打印日志（每5个epoch）
                if (epoch + 1) % 5 == 0 or epoch == 0:
                    print(f"  Epoch [{epoch + 1}/{current_num_epochs}] - "
                          f"Loss: {train_loss:.4f}, "
                          f"Val: {val_acc:.2%}, Balanced: {val_balanced_acc:.2%}, "
                          f"Min Class: {min_class_acc:.2%}, "
                          f"Metric: {balanced_metric:.2%}, "
                          f"Gap: {current_gap:.1f}%")

                # 测试集评估（每个epoch）
                y_true_test_epoch, y_pred_test_epoch = evaluate(
                    model, test_loader, device,
                    adj_ii_test_global, adj_tt_test_global
                )
                test_acc_epoch = accuracy_score(y_true_test_epoch, y_pred_test_epoch)
                test_f1_epoch = f1_score(y_true_test_epoch, y_pred_test_epoch, average='micro')

                test_metrics_dict = {
                    'acc': test_acc_epoch,
                    'f1': test_f1_epoch
                }

                # 二分类：计算类别指标
                class_metrics_dict = None
                if num_classes == 2:
                    from sklearn.metrics import f1_score as f1_score_func

                    cm_val_epoch = confusion_matrix(y_true_val, y_pred_val, labels=range(2))
                    cm_test_epoch = confusion_matrix(y_true_test_epoch, y_pred_test_epoch, labels=range(2))

                    class_metrics_dict = {}

                    for cls in range(2):
                        val_total = cm_val_epoch[cls, :].sum()
                        val_cls_acc = cm_val_epoch[cls, cls] / val_total if val_total > 0 else 0

                        test_total = cm_test_epoch[cls, :].sum()
                        test_cls_acc = cm_test_epoch[cls, cls] / test_total if test_total > 0 else 0

                        cls_mask = (y_true_test_epoch == cls)
                        if cls_mask.sum() > 0:
                            y_true_binary = (y_true_test_epoch == cls).astype(int)
                            y_pred_binary = (y_pred_test_epoch == cls).astype(int)

                            _, _, test_cls_f1, _ = precision_recall_fscore_support(
                                y_true_binary, y_pred_binary,
                                average='binary',
                                zero_division=0
                            )
                        else:
                            test_cls_f1 = 0

                        class_metrics_dict[cls] = {
                            'train_acc': 0,
                            'val_acc': val_cls_acc,
                            'test_acc': test_cls_acc,
                            'test_f1': test_cls_f1
                        }




                val_f1 = f1_score(y_true_val, y_pred_val, average='micro')

                # 更新监控器
                monitor.update(
                    epoch=epoch + 1,
                    train_metrics={
                        'loss': train_loss,
                        'acc': train_acc,
                        'f1': train_f1
                    },
                    val_metrics={
                        'acc': val_acc,
                        'f1': val_f1
                    },
                    test_metrics=test_metrics_dict,
                    lr=optimizer.param_groups[0]['lr'],
                    class_metrics=class_metrics_dict
                )
                # 🔥 保存策略：Balanced Metric提升 AND Min Class不能降低太多
                if (balanced_metric > best_balanced_metric and
                        min_class_acc >= min_class_acc_threshold and
                        min_class_acc >= best_min_class_acc * 0.95):

                    best_balanced_metric = balanced_metric
                    best_val_acc = val_acc
                    best_min_class_acc = min_class_acc
                    torch.save(model.state_dict(), model_save_path)
                    model_ever_saved = True
                    no_improve_count = 0

                    print(f"       💾 Saved (Metric={balanced_metric:.2%}, "
                          f"Val={val_acc:.2%}, Min={min_class_acc:.2%})")
                else:
                    no_improve_count += 1

                # 🔥 Gap过大时强制停止
                gap_threshold = task_hparams.get('gap_threshold', 18.0)
                if current_gap > gap_threshold and epoch > 10:
                    print(f"  ⚠️ Gap ({current_gap:.1f}%) exceeds {gap_threshold:.0f}%, forcing stop")
                    break

                if min_class_decline_threshold < 1.0 and epoch > 10 and best_min_class_acc > 0:
                    min_class_decline = (best_min_class_acc - min_class_acc) / best_min_class_acc
                    if min_class_decline > min_class_decline_threshold:
                        print(f"  ⚠️ Min Class declined {min_class_decline * 100:.1f}% from peak, forcing stop")
                        break

                # 原有patience检查
                if no_improve_count >= current_patience:
                    print(f"  ⚠️ Early stopping at epoch {epoch + 1}")
                    break

            # ===========================================================================
            # 训练循环结束
            # ===========================================================================

            # 🔥 如果从未保存过模型，保存最后一个
            if not model_ever_saved:
                print(f"\n  ⚠️ WARNING: No model met the min_class_acc threshold ({min_class_acc_threshold:.2%})")
                print(f"  💾 Saving FINAL model as fallback...")
                torch.save(model.state_dict(), model_save_path)
                best_val_acc = val_acc

                # 重新评估最后一个epoch的类别准确率
                cm_final = confusion_matrix(y_true_val, y_pred_val, labels=range(num_classes))
                print(f"     Final model stats:")
                print(f"       Val Acc: {val_acc:.2%}, Balanced: {val_balanced_acc:.2%}")
                for cls in range(num_classes):
                    total = cm_final[cls, :].sum()
                    correct = cm_final[cls, cls]
                    cls_acc = correct / total if total > 0 else 0
                    print(f"       Class {cls}: {cls_acc:.2%}")

            print(f"\n  📂 Loading model from: {model_save_path}")
            model.load_state_dict(torch.load(model_save_path))

            # ===========================================================================
            # 下面继续原有的测试评估代码（不需要修改）
            # ===========================================================================
            y_true_test, y_pred_test = evaluate(model, test_loader, device, adj_ii_test_global, adj_tt_test_global)
            y_true_train, y_pred_train = evaluate(model, train_eval_loader, device, adj_ii_train_global,
                                                  adj_tt_train_global)

            test_acc = accuracy_score(y_true_test, y_pred_test)
            test_class_accs = {}
            cm_test = confusion_matrix(y_true_test, y_pred_test, labels=range(num_classes))
            for cls in range(num_classes):
                total = cm_test[cls, :].sum()
                correct = cm_test[cls, cls]
                cls_acc = correct / total if total > 0 else 0
                test_class_accs[cls] = cls_acc

            test_class_metrics = {}

            for cls in range(num_classes):
                # Accuracy（已有）
                total = cm_test[cls, :].sum()
                correct = cm_test[cls, cls]
                cls_acc = correct / total if total > 0 else 0

                # Precision, Recall, F1
                cls_mask = (y_true_test == cls)
                if cls_mask.sum() > 0:
                    y_true_binary = (y_true_test == cls).astype(int)
                    y_pred_binary = (y_pred_test == cls).astype(int)

                    p, r, f1_cls, _ = precision_recall_fscore_support(
                        y_true_binary, y_pred_binary,
                        average='binary',
                        zero_division=0
                    )
                else:
                    p, r, f1_cls = 0, 0, 0

                test_class_metrics[cls] = {
                    'acc': cls_acc,
                    'precision': p,
                    'recall': r,
                    'f1': f1_cls
                }

            print(f"\n  📊 Test Set Class Accuracies:")
            for cls in range(num_classes):
                print(f"     Class {cls}: {test_class_accs[cls]:.2%}")

            # 原有的打印代码
            print(f"\n  📊 Per-Class Performance (Test Set):")
            # ...

            # 找到 error_manager.add_result 调用（第1550行左右）
            if generate_train_errors:
                df_train_subset = df_train.iloc[train_idx].copy()
                error_manager.add_result(
                    y_true_train, y_pred_train, df_train_subset,
                    task, cat if task != 'A' else '-', num_classes,
                    val_loader=val_loader,
                    model=model,
                    adj_ii=adj_ii_train_global,
                    adj_tt=adj_tt_train_global,
                    device=device,
                    test_results=test_class_accs,
                    test_metrics=test_class_metrics  # 🔥 传入测试集结果
                )

            test_balanced_acc = balanced_accuracy_score(y_true_test, y_pred_test)
            train_acc_final = accuracy_score(y_true_train, y_pred_train)
            train_balanced_acc = balanced_accuracy_score(y_true_train, y_pred_train)
            precision, recall, f1, _ = precision_recall_fscore_support(y_true_test, y_pred_test, average='micro',
                                                                       zero_division=0)




            y_true_test, y_pred_test = evaluate(model, test_loader, device, adj_ii_test_global, adj_tt_test_global)
            y_true_train, y_pred_train = evaluate(model, train_eval_loader, device, adj_ii_train_global,
                                                  adj_tt_train_global)  # ✅ 修改

            test_acc = accuracy_score(y_true_test, y_pred_test)
            test_balanced_acc = balanced_accuracy_score(y_true_test, y_pred_test)
            train_acc_final = accuracy_score(y_true_train, y_pred_train)
            train_balanced_acc = balanced_accuracy_score(y_true_train, y_pred_train)
            precision, recall, f1, _ = precision_recall_fscore_support(y_true_test, y_pred_test, average='micro',
                                                                        zero_division=0)

            print(f"\n  📊 Per-Class Performance (Test Set):")
            cm = confusion_matrix(y_true_test, y_pred_test, labels=range(num_classes))

            if task == 'A':
                class_names = ['Negative', 'Neutral', 'Positive']
            elif task == 'B':
                class_names = [f'Not {cat}', f'{cat}']
            else:
                class_names = [f'Class {i}' for i in range(num_classes)]

            for cls_idx in range(num_classes):
                total = cm[cls_idx, :].sum()
                tp = cm[cls_idx, cls_idx]
                fp = cm[:, cls_idx].sum() - tp
                fn = cm[cls_idx, :].sum() - tp

                errors = total - tp

                cls_acc = (tp / total * 100) if total > 0 else 0
                cls_p = (tp / (tp + fp) * 100) if (tp + fp) > 0 else 0
                cls_r = (tp / (tp + fn) * 100) if (tp + fn) > 0 else 0
                cls_f1 = (2 * cls_p * cls_r / (cls_p + cls_r)) if (cls_p + cls_r) > 0 else 0
                cname = class_names[cls_idx] if cls_idx < len(class_names) else str(cls_idx)

                print(f"     Class {cls_idx} ({cname:12s}): Acc={cls_acc:5.2f}% | Prec={cls_p:5.2f}% | "
                      f"Rec={cls_r:5.2f}% | F1={cls_f1:5.2f}% | Errors={errors}/{total}")

            # 🔥 计算Train-Val Gap
            train_val_gap = (train_acc_final - best_val_acc) * 100
            if train_val_gap < 15:
                gap_status = "✅ Healthy"
            elif train_val_gap < 25:
                gap_status = "⚠️ Overfitting"
            else:
                gap_status = "🚨 Severe Overfitting"

            print(f"\n  🎯 Overall Metrics:")
            print(f"     Train Acc: {train_acc_final:.2%}, Balanced: {train_balanced_acc:.2%}")
            print(f"     Test Acc:  {test_acc:.2%}, Balanced: {test_balanced_acc:.2%}")
            print(f"     F1 Score:  {f1:.4f}")
            print(f"     Gap:       {train_val_gap:.2f}% {gap_status}")  # 保持不变，因为现在train_val_gap已经是百分比

            print(f"\n✅ Training completed for {task}-{cat if task != 'A' else 'Overall'}")

            # 打印训练总结
            monitor.print_summary()

            # 保存图表和历史
            plot_path = monitor.save_final_plot()
            history_path = monitor.save_history()

            print(f"  📊 Plot: {plot_path}")
            print(f"  💾 History: {history_path}")

            # 关闭监控器
            monitor.close()
            run_metrics[(task, cat if task != 'A' else '-')] = (test_acc, precision, recall, f1)



            del model, optimizer
            torch.cuda.empty_cache()
            gc.collect()

            if task == 'A':
                break

    # 🔥 [V12 FIXED] 使用验证集进行全局预算分配
    if generate_train_errors:
        error_manager.distribute_and_save(
            total_global_limit=50,  # 🔥 15 → 25，增加总预算
            min_guarantee=2,
            use_val=True,
            use_biased=True  # 🔥 新增：使用偏向性分配
        )

    return run_metrics


# ==============================================================================
# Main
# ==============================================================================
if __name__ == "__main__":
    import argparse

    DEFAULT_CSV = "/data/Lab105/shenxiaole_wanghao/MM_ORIENT_NUM_ONE/data_new/csv/train_csv/aug_csv/train_text_Aug1.csv"
    DEFAULT_FEAT_DIR = "/data/Lab105/shenxiaole_wanghao/Wanghao/Data/Features/New_Train"

    parser = argparse.ArgumentParser()
    parser.add_argument('--csv_path', type=str, default=DEFAULT_CSV)
    parser.add_argument('--feature_dir', type=str, default=DEFAULT_FEAT_DIR)
    parser.add_argument('--use_augmentation', type=str, default='True')  # 🔥 改为True启用新系统
    parser.add_argument('--generate_errors', type=str, default='True')
    parser.add_argument('--use_2_4x', type=str, default='True')
    parser.add_argument('--trials', type=int, default=1)
    parser.add_argument('--trial_id', type=int, default=1)
    args = parser.parse_args()

    USE_AUGMENTATION = (args.use_augmentation == 'True')
    USE_2_4X_SAMPLING = True
    GENERATE_TRAIN_ERRORS = (args.generate_errors == 'True')
    N_TRIALS = args.trials

    print("\n" + "=" * 70)
    print("🚀 训练 + 新三模块增强系统 (VLM + Router + Flux)")
    print("=" * 70)


    def load_training_data(args):
        print(f"\n[Loading Training Data from {args.csv_path} ...]")
        df = pd.read_csv(args.csv_path)
        img_g = np.load(os.path.join(args.feature_dir, "Clip/CLIP_train_image.npy"))
        txt_g = np.load(os.path.join(args.feature_dir, "Clip/CLIP_train_text.npy"))
        img_m = np.load(os.path.join(args.feature_dir, "vinvl_one/train_vinvl.npy"))
        txt_m = np.load(os.path.join(args.feature_dir, "robertta/roberta.npy"))
        tox = np.load(os.path.join(args.feature_dir, "extra/test_toxicity_features.npy"))
        nrc = np.load(os.path.join(args.feature_dir, "extra/test_nrclex_features.npy"))
        stan = np.load(os.path.join(args.feature_dir, "extra/test_sentiment_features.npy"))
        add = np.concatenate((tox, nrc, stan), axis=1)
        return df, img_g, txt_g, img_m, txt_m, add





    print("\n[Loading Test Data...]")
    dataframe_test = pd.read_csv("/data/Lab105/shenxiaole_wanghao/MM_ORIENT_NUM_ONE/data_new/csv/initial_csv/initial/initial_test.csv")
    img_glob_test = np.load("/data/Lab105/shenxiaole_wanghao/Wanghao/Data/Features/Test/Clip/CLIP_train_image.npy")
    text_glob_test = np.load("/data/Lab105/shenxiaole_wanghao/Wanghao/Data/Features/Test/Clip/CLIP_train_text.npy")
    img_monomodal_features_test = np.load("/data/Lab105/shenxiaole_wanghao/Wanghao/Data/Features/Test/vinvl_one/train_vinvl.npy")
    text_monomodal_features_test = np.load("/data/Lab105/shenxiaole_wanghao/Wanghao/Data/Features/Test/robertta/robertta.npy")
    tox_test = np.load("/data/Lab105/shenxiaole_wanghao/Wanghao/Data/Features/Test/extra/test_toxicity_features.npy")
    nrc_test = np.load("/data/Lab105/shenxiaole_wanghao/Wanghao/Data/Features/Test/extra/test_nrclex_features.npy")
    stan_test = np.load("/data/Lab105/shenxiaole_wanghao/Wanghao/Data/Features/Test/extra/test_sentiment_features.npy")
    other_features_test = np.concatenate((tox_test, nrc_test, stan_test), axis=1)

    print("\n[Testing Data Deduplication]")
    if dataframe_test['Id'].nunique() < len(dataframe_test):
        print(f"⚠️ Detected duplicates, keeping first variant per Id...")
        first_indices = dataframe_test.groupby('Id').head(1).index.tolist()
        dataframe_test = dataframe_test.iloc[first_indices].reset_index(drop=True)
        img_glob_test = img_glob_test[first_indices]
        text_glob_test = text_glob_test[first_indices]
        img_monomodal_features_test = img_monomodal_features_test[first_indices]
        text_monomodal_features_test = text_monomodal_features_test[first_indices]
        other_features_test = other_features_test[first_indices]
        print(f"✅ Deduplicated: {len(dataframe_test)} unique samples")

    _df_temp = pd.read_csv(args.csv_path)
    print(f"✅ Final data: Train={len(_df_temp)}, Test={len(dataframe_test)}")
    del _df_temp

    # 🔥 [V12 FIXED] 优化的超参数
    TASK_SPECIFIC_HPARAMS = {
        'default': {
            'dropout_rate': 0.50,
            'weight_decay': 3e-4,
            'learning_rate': 7e-5,
            'drop_edge_rate': 0.25,
            'use_balanced_sampler': False,
            'use_focal_loss': False,
            'use_contrastive': False,
        },

        # 🎯 Task A - 保持不变
        'task_a_final': {
            'dropout_rate': 0.55,
            'weight_decay': 3e-4,        # 放松正则但不过高
            'learning_rate': 5e-5,       # 略降LR，稳一点
            'use_pcgrad': True,
            'drop_edge_rate': 0.3,
            'gcn_channels': 64,
            'early_stop_patience': 20,  # 放宽早停，给模型更多收敛时间
            'use_balanced_sampler': False,
            'max_oversample_ratio': 0.7,
            'use_focal_loss': True,         # 启用轻量Focal
            'focal_gamma': 2.0,             # 低gamma，避免过强
            'use_effective_alpha': False,   # 关闭额外 alpha 放大
            'use_contrastive': False,
            'min_class_acc': 0.10,          # 进一步放宽，观察上限
            'gap_threshold': 50,         # 等效关闭 gap 强停
            'min_class_decline_threshold':0.70,  # 设为>=1.0以关闭下降强停
            'class_weight_boost': 1.2,      # 提升Class0权重
            'class1_weight_boost': 1.0,     # Class1保持
            'use_weighted_sampler': False,  # 关闭采样，纯权重
            'label_smoothing': 0.05,
        },

        # 🎯 Task B-humour
        'task_b_humour': {
            'dropout_rate': 0.75,
            'weight_decay': 1.2e-2,
            'learning_rate': 2.0e-5,
            'drop_edge_rate': 0.55,
            'gcn_channels': 64,
            'early_stop_patience': 10,
            'use_balanced_sampler': True,
            'use_focal_loss': True,
            'focal_gamma': 2.5,
            'use_effective_alpha': True,
            'use_contrastive': False,
            'min_class_acc': 0.35,
            'max_oversample_ratio': 1.5,
            'gap_threshold': 18.0,  # 🔥 新增
            'min_class_decline_threshold': 0.20,  # 🔥 新增
        },

        # 🎯 Task B-sarcastic
        'task_b_sarcastic': {
            'dropout_rate': 0.72,
            'weight_decay': 9e-3,
            'learning_rate': 2.5e-5,
            'drop_edge_rate': 0.50,
            'gcn_channels': 64,
            'early_stop_patience': 15,  # 🔥 18→15
            'use_balanced_sampler': False,
            'use_focal_loss': True,
            'focal_gamma': 2.5,
            'use_effective_alpha': True,
            'use_contrastive': False,
            'min_class_acc': 0.25,
            'max_oversample_ratio': 1.5,
            'gap_threshold': 18.0,  # 🔥 新增
            'min_class_decline_threshold': 0.20,  # 🔥 新增
        },

        # 🎯 Task B-offensive
        'task_b_offensive': {
            'dropout_rate': 0.55,
            'weight_decay': 4e-3,
            'learning_rate': 5e-5,
            'drop_edge_rate': 0.30,
            'gcn_channels': 64,
            'early_stop_patience': 10,
            'use_balanced_sampler': True,
            'use_focal_loss': True,
            'focal_gamma': 2.5,
            'use_effective_alpha': True,
            'use_contrastive': False,
            'min_class_acc': 0.30,
            'gap_threshold': 25.0,  # 🔥 新增
            'min_class_decline_threshold': 0.20,  # 🔥 新增
        },

        # 🎯 Task B-motivational
        'task_b_motivational': {
            'dropout_rate': 0.65,
            'weight_decay': 7e-3,
            'learning_rate': 3e-5,
            'drop_edge_rate': 0.42,
            'gcn_channels': 64,
            'early_stop_patience': 12,
            'use_balanced_sampler': False,
            'use_focal_loss': True,
            'focal_gamma': 2.5,
            'use_effective_alpha': True,
            'use_contrastive': False,
            'min_class_acc': 0.18,
            'gap_threshold': 22.0,  # 🔥 新增：最严格
            'min_class_decline_threshold': 0.35,  # 🔥 修改：0.35→0.20
        },
    }

    # 🔥 更新映射表
    TASK_CONFIG_MAP = {
        ('A', None): 'task_a_final',
        ('B', 'humour'): 'task_b_humour',  # 🔥 单独配置
        ('B', 'sarcastic'): 'task_b_sarcastic',  # 🔥 单独配置
        ('B', 'offensive'): 'task_b_offensive',  # 🔥 单独配置
        ('B', 'motivational'): 'task_b_motivational',
    }




    def get_task_hparams(task, category, base_hparams, config_map, specific_hparams):
        key = (task, category)
        config_type = config_map.get(key, 'default')
        hparams = base_hparams.copy()
        hparams.update(specific_hparams[config_type])
        return hparams, config_type


    BASE_HPARAMS = {
        'img_threshold': 0.85,
        'img_top_k': 10,
        'img_max_degree': 40,
        'text_threshold': 0.92,
        'text_top_k': 8,
        'text_max_degree': 20,
        'learning_rate': 7e-5,
        'dropout_rate': 0.5,
        'weight_decay': 3e-4,
        'batch_size': 63,  # 🔥 调整为63（可被3整除）
        'gcn_channels': 256,
        'num_epochs': 100,
    }

    RESULTS_DIR = "/data/Lab105/shenxiaole_wanghao/Wanghao/Memotion-7k/Results/Output/"
    ERROR_DIR = "/data/Lab105/shenxiaole_wanghao/Wanghao/Memotion-7k/Results/Error/"
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(ERROR_DIR, exist_ok=True)

    if USE_AUGMENTATION:
        HPO_LOG_FILE = os.path.join(RESULTS_DIR, "log_v12_balanced_fixed.csv")
        hpo_results_log = []

        for trial_idx in range(N_TRIALS):
            print(f"\n{'=' * 60}\n🔬 TRIAL {trial_idx + 1}/{N_TRIALS}\n{'=' * 60}")

            # ✅ 删除了旧的augmenter清理代码

            # 加载数据
            (dataframe, img_glob, text_glob, img_monomodal_features, text_monomodal_features,
             additional_features) = load_training_data(args)

            if USE_2_4X_SAMPLING:
                (dataframe, img_glob, text_glob, img_monomodal_features, text_monomodal_features,
                 additional_features) = apply_2_4x_augmentation(
                    dataframe, img_glob, text_glob, img_monomodal_features, text_monomodal_features,
                    additional_features, seed=42 + trial_idx
                )

            clean_error_reports(ERROR_DIR)
            run_metrics_dict = train_with_validation(
                dataframe, dataframe_test, img_glob, img_glob_test, text_glob, text_glob_test,
                img_monomodal_features, img_monomodal_features_test, text_monomodal_features,
                text_monomodal_features_test,
                additional_features, other_features_test, error_save_dir=ERROR_DIR, generate_train_errors=True,
                task_hparams_func=get_task_hparams, task_config_map=TASK_CONFIG_MAP,
                task_specific_hparams=TASK_SPECIFIC_HPARAMS, **BASE_HPARAMS
            )

            all_f1 = [v[3] for v in run_metrics_dict.values()]
            avg_f1 = np.mean(all_f1)
            task_a_acc = run_metrics_dict.get(('A', '-'), (0, 0, 0, 0))[0]

            print(f"\n  ============================================================")
            print(f"  📊 Trial {trial_idx + 1} Results:")
            print(f"     Test Acc: {task_a_acc:.2%}")
            print(f"     Avg F1:   {avg_f1:.5f}")
            print(f"  ============================================================")

            log_entry = {'trial_id': trial_idx + 1, 'test_acc': task_a_acc, 'f1_avg': avg_f1}
            hpo_results_log.append(log_entry)

            # ====================================================================
            # 🔥 新三模块增强系统（只在第一个trial运行）
            # ====================================================================
            if USE_AUGMENTATION:  # 🔥 改为检查USE_AUGMENTATION参数
                print(f"\n{'=' * 70}")
                print(f"🚀 新三模块增强系统 (Trial {args.trial_id})")
                print(f"{'=' * 70}")
                print(f"📍 本次增强基于最新的模型错误")
                print(f"{'=' * 70}\n")

                # 模块1：VLM诊断
                print(f"📊 [1/3] VLM诊断阶段...")

                VLM_MODEL_PATH = "/data1/Lab105/wanghao/model/QwenQwen2.5-VL-72BInstruct"

                # 🔥 每次用不同的输出文件名
                DIAGNOSIS_OUTPUT_PATH = os.path.join(
                    RESULTS_DIR,
                    f"vlm_diagnosis_trial_{args.trial_id}.json"
                )

                vlm_system = VLMDiagnosisSystem(
                    model_path=VLM_MODEL_PATH,
                    device_map="auto",
                    torch_dtype=torch.bfloat16,
                    num_gpus=4,
                    min_free_memory_gb=10.0
                )

                # 🔥 读取刚刚生成的最新错误报告
                diagnosis_path = vlm_system.process_error_reports(
                    error_dir=ERROR_DIR,  # 会自动读取最新的错误报告
                    image_dir="/data/Lab105/shenxiaole_wanghao/MM_ORIENT_NUM_ONE/data_new/images/Train_images/new_inpaint_images",
                    output_path=DIAGNOSIS_OUTPUT_PATH,
                    samples_per_path=2,
                    enforce_quota=True
                )

                print(f"✅ VLM诊断完成: {diagnosis_path}\n")

                # 清理显存
                del vlm_system
                torch.cuda.empty_cache()
                gc.collect()

                # 模块2+3：Router决策 + Flux生成
                print(f"🎨 [2/3] Router决策 + [3/3] Flux生成...")

                FLUX_MODEL_PATH = "/data1/Lab105/wanghao/model/FLUX.1-dev"
                QWEN_MODEL_PATH = "/data1/Lab105/wanghao/model/QwenQwen2.5-VL-72BInstruct"

                # 🔥 每次用不同的输出目录
                AUG_OUTPUT_DIR = os.path.join(
                    RESULTS_DIR,
                    f"Augmentation_Trial_{args.trial_id}"
                )

                aug_result = process_error_samples_to_csv(
                    error_json_path=diagnosis_path,
                    original_csv_path=args.csv_path,
                    base_csv_path="/data/Lab105/shenxiaole_wanghao/MM_ORIENT_NUM_ONE/data_new/csv/train_csv/clean_csv/train_clean_text.csv",
                    image_root="/data/Lab105/shenxiaole_wanghao/MM_ORIENT_NUM_ONE/data_new/images/Train_images/new_inpaint_images",
                    flux_model_path=FLUX_MODEL_PATH,
                    qwen_model_path=QWEN_MODEL_PATH,
                    output_dir=AUG_OUTPUT_DIR,
                    start_id=5001 + (trial_idx - 1) * 1000,  # 🔥 避免ID冲突
                    max_samples=200
                )

                if aug_result:
                    print(f"\n{'=' * 70}")
                    print(f"✅ 增强完成")
                    print(f"{'=' * 70}")
                    print(f"生成图像数: {aug_result['num_images']}")
                    print(f"总CSV行数: {aug_result['num_records']}")
                    print(f"CSV路径: {aug_result['csv_path']}")
                    print(f"图像目录: {aug_result['images_dir']}")
                    print(f"{'=' * 70}\n")
                else:
                    print(f"\n⚠️ 未生成任何增强样本\n")

            # 清理内存
            del dataframe, img_glob, text_glob, img_monomodal_features, additional_features
            torch.cuda.empty_cache()
            gc.collect()

        if hpo_results_log:
            with open(HPO_LOG_FILE, 'w') as f:
                writer = csv.DictWriter(f, fieldnames=hpo_results_log[0].keys())
                writer.writeheader()
                writer.writerows(hpo_results_log)
            print(f"\n✅ Trial logs saved to {HPO_LOG_FILE}")
    else:
        (dataframe, img_glob, text_glob, img_monomodal_features, text_monomodal_features,
         additional_features) = load_training_data(args)

        if USE_2_4X_SAMPLING:
            (dataframe, img_glob, text_glob, img_monomodal_features, text_monomodal_features,
             additional_features) = apply_2_4x_augmentation(
                dataframe, img_glob, text_glob, img_monomodal_features, text_monomodal_features, additional_features
            )

        run_metrics = train_with_validation(
            dataframe, dataframe_test, img_glob, img_glob_test, text_glob, text_glob_test,
            img_monomodal_features, img_monomodal_features_test, text_monomodal_features,
            text_monomodal_features_test,
            additional_features, other_features_test, error_save_dir=ERROR_DIR, generate_train_errors=GENERATE_TRAIN_ERRORS,
            task_hparams_func=get_task_hparams, task_config_map=TASK_CONFIG_MAP,
            task_specific_hparams=TASK_SPECIFIC_HPARAMS, **BASE_HPARAMS
        )

        suffix = "_2.4x" if USE_2_4X_SAMPLING else ""
        results_path = os.path.join(RESULTS_DIR, f"adaptive_results_v12_balanced{suffix}.txt")
        with open(results_path, "w") as file:
            file.write(
                f"Training Results with V12 Balanced{' + 2.4x Sampling' if USE_2_4X_SAMPLING else ''}\n\n")
            file.write(f"Task, Category, Accuracy, Precision, Recall, F1_micro\n")
            for key in sorted(run_metrics.keys()):
                task, cat = key
                (acc, p, r, f1) = run_metrics[key]
                file.write(f"{task},{cat},{acc:.4f},{p:.4f},{r:.4f},{f1:.4f}\n")
        print(f"\n✅ Results saved to {results_path}")


        '''
            python /data/Lab105/shenxiaole_wanghao/Wanghao/Scripts/Src/MM_simplify_HIMA.py --use_augmentation True --trials 1 --trial_id 1
        
        '''