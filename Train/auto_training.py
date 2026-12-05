#!/usr/bin/env python3
"""
🔄 完整的自动化训练闭环 (VLM + Router + Flux版)
集成新的三模块增强系统

工作流程：
1. 训练模型 → 生成错误报告
2. VLM诊断 + Router决策 + Flux生成新数据
3. 自动提取新数据的特征
4. 合并新旧数据和特征
5. 用合并后的数据进行下一轮训练
"""

import os
import sys
import subprocess
import pandas as pd
import numpy as np
import json
import torch
import shutil
from datetime import datetime
from pathlib import Path

# 添加特征提取器路径
sys.path.append("/data/Lab105/shenxiaole_wanghao/Wanghao/Memotion-7k/Extractor")
from Feature_Extractor import FeatureExtractor


class AutoTrainingLoop:
    """自动化训练闭环控制器"""

    def __init__(self, base_config=None):
        """
        初始化配置

        Args:
            base_config: 基础配置字典（可选）
        """
        # ========== 基础路径 ==========
        self.base_dir = '/data/Lab105/shenxiaole_wanghao/Wanghao/Memotion-7k'
        self.data_root = '/data/Lab105/shenxiaole_wanghao/MM_ORIENT_NUM_ONE/data_new'

        # 训练脚本
        self.train_script = os.path.join(self.base_dir, 'Src/MM_simplify_HIMA(2).py')

        # 错误报告和结果目录（必须与训练脚本一致）
        self.error_dir = '/data/Lab105/shenxiaole_wanghao/Wanghao/Memotion-7k/Results/Error'
        self.results_dir =  '/data/Lab105/shenxiaole_wanghao/Wanghao/Memotion-7k/Results/Output'

        # 原始数据
        self.original_csv = os.path.join(
            self.data_root,
            'csv/train_csv/aug_csv/train_text_Aug1.csv'
        )
        self.original_features = '/data/Lab105/shenxiaole_wanghao/Wanghao/Data/Features/New_Train'

        # 原始图像目录（特征提取需要）
        self.image_root = os.path.join(
            self.data_root,
            'images/Train_images/new_inpaint_images'
        )

        # ========== 工作目录 ==========
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        self.work_dir = os.path.join(self.results_dir, f'loop_{timestamp}')
        os.makedirs(self.work_dir, exist_ok=True)

        # ========== 初始化组件 ==========
        print(f"\n{'=' * 70}")
        print(f"🚀 初始化自动化训练闭环")
        print(f"{'=' * 70}")

        # 特征提取器
        print(f"⏳ 加载特征提取器...")
        self.feature_extractor = FeatureExtractor()

        # ========== 迭代记录 ==========
        self.iterations = []

        print(f"\n✅ 系统初始化完成")
        print(f"   工作目录: {self.work_dir}")
        print(f"   训练脚本: {self.train_script}")
        print(f"   原始CSV: {self.original_csv}")
        print(f"{'=' * 70}\n")

    # ====================================================================
    # Phase 1: 训练 + VLM + Router + Flux
    # ====================================================================

    def phase1_train_and_augment(self, csv_path, features_dir, iteration):
        """
        Phase 1: 训练模型并自动触发增强

        🔥 增强版：实时输出 + 保存日志
        """
        print(f"\n{'=' * 70}")
        print(f"📚 PHASE 1: 训练 + VLM + Router + Flux (Iteration {iteration})")
        print(f"{'=' * 70}")

        print(f"\n🔧 配置:")
        print(f"   输入CSV: {csv_path}")
        print(f"   特征目录: {features_dir}")
        print(f"   Trial ID: {iteration}")

        # 构建训练命令
        cmd = [
            'python', self.train_script,
            '--csv_path', csv_path,
            '--feature_dir', features_dir,
            '--use_augmentation', 'True',
            '--generate_errors', 'True',
            '--use_2_4x', 'False',
            '--trials', '1',
            '--trial_id', str(iteration)
        ]

        # 日志文件
        log_file = os.path.join(self.work_dir, f'training_log_iter{iteration}.txt')

        print(f"\n🚀 启动训练（实时输出 + 保存日志）...")
        print(f"   命令: {' '.join(cmd)}")
        print(f"   日志: {log_file}")
        print(f"\n{'─' * 70}")
        print(f"📺 训练日志 (实时):")
        print(f"{'─' * 70}\n")

        # 🔥 同时输出到终端和文件
        import subprocess
        import sys

        try:
            with open(log_file, 'w', encoding='utf-8') as log_f:
                # 启动子进程
                process = subprocess.Popen(
                    cmd,
                    cwd=self.base_dir,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,  # 合并 stderr 到 stdout
                    universal_newlines=True,
                    bufsize=1  # 行缓冲
                )

                # 🔥 实时读取并双写（终端 + 文件）
                for line in iter(process.stdout.readline, ''):
                    if line:
                        print(line, end='')  # 输出到终端
                        log_f.write(line)  # 写入文件
                        log_f.flush()  # 立即刷新

                # 等待完成
                returncode = process.wait()

            print(f"\n{'─' * 70}")
            print(f"📺 训练日志结束")
            print(f"{'─' * 70}\n")

            # 检查返回码
            if returncode != 0:
                print(f"\n❌ 训练脚本执行失败！")
                print(f"   返回码: {returncode}")
                print(f"   详细日志: {log_file}")
                return None

            print(f"\n✅ 训练脚本执行完成")
            print(f"   完整日志: {log_file}")

        except KeyboardInterrupt:
            print(f"\n\n⚠️ 用户中断训练 (Ctrl+C)")
            process.terminate()
            process.wait()
            return None

        except Exception as e:
            print(f"\n❌ 执行出错: {e}")
            import traceback
            traceback.print_exc()
            return None

        # 查找增强结果
        return self._find_augmentation_results(iteration)

    def _find_augmentation_results(self, iteration):
        """查找增强结果"""
        print(f"\n🔍 查找增强结果...")

        # 查找CSV（可能的文件名）
        possible_csv_names = [
            f'Augmentation_Trial_{iteration}/train_text_Aug_Router_Flux.csv',
            f'augmentation_trial_{iteration}/train_text_Aug_Router_Flux.csv',
            # Fallback
            'train_text_Aug_Router_Flux.csv'
        ]

        aug_csv = None
        for csv_name in possible_csv_names:
            csv_path = os.path.join(self.results_dir, csv_name)
            if os.path.exists(csv_path):
                aug_csv = csv_path
                break

        if not aug_csv:
            print(f"❌ 未找到增强CSV！")
            print(f"   尝试过的路径:")
            for name in possible_csv_names:
                print(f"      {os.path.join(self.results_dir, name)}")
            return None

        print(f"   ✅ 找到CSV: {aug_csv}")

        # 读取CSV统计
        df_aug = pd.read_csv(aug_csv)
        num_samples = len(df_aug)
        num_images = df_aug['image_name'].nunique() if 'image_name' in df_aug.columns else num_samples

        # 查找图像目录
        csv_dir = os.path.dirname(aug_csv)
        image_dir = os.path.join(csv_dir, 'images')

        if not os.path.exists(image_dir):
            print(f"⚠️ 图像目录不存在: {image_dir}")
            # 尝试父目录
            image_dir = csv_dir

        print(f"   图像目录: {image_dir}")
        print(f"   生成样本: {num_samples} 个")
        print(f"   唯一图像: {num_images} 张")

        return {
            'csv': aug_csv,
            'images': image_dir,
            'num_samples': num_samples,
            'num_images': num_images
        }

    # ====================================================================
    # Phase 2: 特征提取
    # ====================================================================

    def phase2_extract_features(self, csv_path, image_dir, iteration):
        """
        Phase 2: 为新数据提取特征

        Returns:
            str: 特征输出目录
        """
        print(f"\n{'=' * 70}")
        print(f"🎯 PHASE 2: 特征提取 (Iteration {iteration})")
        print(f"{'=' * 70}")

        # 输出目录
        features_output = os.path.join(
            self.work_dir,
            f'augmented_features_iter{iteration}'
        )
        os.makedirs(features_output, exist_ok=True)

        print(f"\n📊 配置:")
        print(f"   输入CSV: {csv_path}")
        print(f"   图像目录: {image_dir}")
        print(f"   输出目录: {features_output}")

        try:
            # 调用特征提取器
            print(f"\n🔄 开始提取特征...")

            feature_paths = self.feature_extractor.extract_all_features(
                csv_path=csv_path,
                image_folder=image_dir,
                output_dir=features_output,
                text_column='rephrased_text',  # 使用改写后的文本
                image_column='image_name',
                extract_vinvl=True,  # 提取VinVL特征
                vinvl_env='MM_vinvl'  # VinVL环境名
            )

            print(f"\n✅ 特征提取完成！")
            print(f"   输出目录: {features_output}")

            # 验证特征文件
            self._verify_features(features_output, csv_path)

            return features_output

        except Exception as e:
            print(f"\n❌ 特征提取失败: {e}")
            import traceback
            traceback.print_exc()
            return None

    def _verify_features(self, features_dir, csv_path):
        """验证特征文件"""
        print(f"\n🔍 验证特征文件...")

        df = pd.read_csv(csv_path)
        expected_samples = len(df)

        # 检查关键特征
        key_features = [
            'Clip/CLIP_train_image.npy',
            'Clip/CLIP_train_text.npy',
            'robertta/roberta.npy',
            'vinvl_one/train_vinvl.npy'
        ]

        all_ok = True
        for feat_file in key_features:
            feat_path = os.path.join(features_dir, feat_file)

            if not os.path.exists(feat_path):
                print(f"   ❌ 缺失: {feat_file}")
                all_ok = False
                continue

            try:
                feat = np.load(feat_path)
                if feat.shape[0] == expected_samples:
                    print(f"   ✅ {feat_file}: {feat.shape}")
                else:
                    print(f"   ⚠️ {feat_file}: {feat.shape} (预期第一维={expected_samples})")
                    all_ok = False
            except Exception as e:
                print(f"   ❌ {feat_file}: 加载失败 - {e}")
                all_ok = False

        if all_ok:
            print(f"✅ 特征验证通过")
        else:
            print(f"⚠️ 特征验证发现问题")

    # ====================================================================
    # Phase 3: 数据合并
    # ====================================================================

    def phase3_merge_data(self, orig_csv, orig_features, aug_csv, aug_features, iteration):
        """
        Phase 3: 合并原始数据和增强数据

        Returns:
            tuple: (merged_csv, merged_features)
        """
        print(f"\n{'=' * 70}")
        print(f"🔗 PHASE 3: 数据合并 (Iteration {iteration})")
        print(f"{'=' * 70}")

        # --- Step A: 合并CSV ---
        merged_csv = self._merge_csv(orig_csv, aug_csv, iteration)
        if not merged_csv:
            return None, None

        # --- Step B: 合并特征 ---
        merged_features = self._merge_features(orig_features, aug_features, iteration)
        if not merged_features:
            return None, None

        # --- Step C: 验证 ---
        self._verify_merged_data(merged_csv, merged_features)

        return merged_csv, merged_features

    def _merge_csv(self, orig_csv, aug_csv, iteration):
        """合并CSV（带ID继承）"""
        print(f"\n📝 Step A: 合并CSV...")

        # 读取（保留T1/T2/T3的字符串格式）
        dtype_map = {'T1': str, 'T2': str, 'T3': str}
        df_orig = pd.read_csv(orig_csv, dtype=dtype_map)
        df_aug = pd.read_csv(aug_csv, dtype=dtype_map)

        print(f"   原始数据: {len(df_orig)} 行")
        print(f"   增强数据: {len(df_aug)} 行")

        # === ID继承逻辑 ===
        print(f"\n🔄 处理ID继承...")

        # 1. 建立原图ID映射
        img_to_id_map = df_orig.drop_duplicates('image_name').set_index('image_name')['Id'].to_dict()
        print(f"   构建了 {len(img_to_id_map)} 个原图ID映射")

        # 2. 解析增强图名，找到原图ID
        def find_original_id(aug_img_name):
            """
            gen_image_123.jpg → image_123.jpg → 查找ID
            """
            clean_name = str(aug_img_name)

            # 去除 'gen_' 前缀
            if clean_name.startswith('gen_'):
                clean_name = clean_name.replace('gen_', '', 1)

                # 处理版本号 (gen_v2_xxx, gen_v3_xxx)
                if clean_name.startswith('v') and '_' in clean_name:
                    parts = clean_name.split('_', 1)
                    if parts[0][1:].isdigit():  # v2, v3, ...
                        clean_name = parts[1]

            # 尝试匹配
            candidates = [
                clean_name,
                clean_name + '.jpg',
                clean_name.replace('.jpg', '')
            ]

            for cand in candidates:
                if cand in img_to_id_map:
                    return img_to_id_map[cand]

            return -1  # 未找到

        # 3. 应用ID继承
        df_aug['inherited_id'] = df_aug['image_name'].apply(find_original_id)

        # 4. 统计
        found_mask = df_aug['inherited_id'] != -1
        found_count = found_mask.sum()

        print(f"   ✅ {found_count}/{len(df_aug)} 个样本继承了原图ID")

        # 5. 处理未找到ID的情况
        if found_count < len(df_aug):
            print(f"   ⚠️ {len(df_aug) - found_count} 个样本未找到原图ID，分配新ID...")

            max_id = df_orig['Id'].max()
            new_ids = range(max_id + 1, max_id + 1 + (~found_mask).sum())
            df_aug.loc[~found_mask, 'inherited_id'] = list(new_ids)

        # 6. 更新ID列
        df_aug['Id'] = df_aug['inherited_id']
        df_aug = df_aug.drop(columns=['inherited_id'])

        # 7. 合并
        common_cols = [c for c in df_orig.columns if c in df_aug.columns]
        df_merged = pd.concat([df_orig, df_aug[common_cols]], ignore_index=True)

        # 8. 保存
        merged_csv = os.path.join(self.work_dir, f'merged_data_iter{iteration}.csv')
        df_merged.to_csv(merged_csv, index=False)

        print(f"\n✅ CSV合并完成")
        print(f"   合并后: {len(df_merged)} 行")
        print(f"   输出: {merged_csv}")

        return merged_csv

    def _merge_features(self, orig_features, aug_features, iteration):
        """合并特征"""
        print(f"\n🔗 Step B: 合并特征...")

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

        # 输出目录
        merged_features_dir = os.path.join(
            self.work_dir,
            f'merged_features_iter{iteration}'
        )

        success_count = 0

        for feat_file in feature_files:
            orig_path = os.path.join(orig_features, feat_file)
            aug_path = os.path.join(aug_features, feat_file)

            # 检查文件存在
            if not os.path.exists(orig_path):
                print(f"   ⚠️ 原始特征缺失: {feat_file}")
                continue

            if not os.path.exists(aug_path):
                print(f"   ⚠️ 增强特征缺失: {feat_file}")
                continue

            try:
                # 加载
                orig_feat = np.load(orig_path)
                aug_feat = np.load(aug_path)

                # 验证维度（第二维之后要一致）
                if orig_feat.shape[1:] != aug_feat.shape[1:]:
                    print(f"   ❌ {feat_file}: 维度不匹配")
                    print(f"      原始: {orig_feat.shape}")
                    print(f"      增强: {aug_feat.shape}")
                    continue

                # 合并
                merged_feat = np.concatenate([orig_feat, aug_feat], axis=0)

                # 保存
                output_path = os.path.join(merged_features_dir, feat_file)
                os.makedirs(os.path.dirname(output_path), exist_ok=True)
                np.save(output_path, merged_feat)

                print(f"   ✅ {feat_file}: {merged_feat.shape}")
                success_count += 1

            except Exception as e:
                print(f"   ❌ {feat_file}: 合并失败 - {e}")
                continue

        print(f"\n✅ 特征合并完成: {success_count}/{len(feature_files)}")
        print(f"   输出: {merged_features_dir}")

        return merged_features_dir

    def _verify_merged_data(self, merged_csv, merged_features):
        """验证合并后的数据"""
        print(f"\n🔍 Step C: 验证合并结果...")

        df = pd.read_csv(merged_csv)
        expected_samples = len(df)

        print(f"   CSV样本数: {expected_samples}")

        # 检查关键特征
        key_features = [
            'Clip/CLIP_train_image.npy',
            'Clip/CLIP_train_text.npy'
        ]

        all_ok = True
        for feat_file in key_features:
            feat_path = os.path.join(merged_features, feat_file)

            if os.path.exists(feat_path):
                feat = np.load(feat_path)
                if feat.shape[0] == expected_samples:
                    print(f"   ✅ {feat_file}: {feat.shape}")
                else:
                    print(f"   ❌ {feat_file}: {feat.shape} (预期第一维={expected_samples})")
                    all_ok = False
            else:
                print(f"   ❌ {feat_file}: 文件缺失")
                all_ok = False

        if all_ok:
            print(f"✅ 验证通过")
        else:
            print(f"⚠️ 验证发现问题")

    # ====================================================================
    # 主控制流程
    # ====================================================================

    def run_iteration(self, iteration, current_csv, current_features):
        """运行一次完整迭代"""
        print(f"\n{'=' * 70}")
        print(f"🔄 ITERATION {iteration}")
        print(f"{'=' * 70}")

        # Phase 1: 训练 + 增强
        aug_data = self.phase1_train_and_augment(current_csv, current_features, iteration)

        if not aug_data:
            print(f"\n❌ Phase 1 失败，迭代中断")
            return None

        # Phase 2: 特征提取
        aug_features = self.phase2_extract_features(
            aug_data['csv'],
            aug_data['images'],
            iteration
        )

        if not aug_features:
            print(f"\n❌ Phase 2 失败，迭代中断")
            return None

        # Phase 3: 数据合并
        merged_csv, merged_features = self.phase3_merge_data(
            current_csv,
            current_features,
            aug_data['csv'],
            aug_features,
            iteration
        )

        if not merged_csv or not merged_features:
            print(f"\n❌ Phase 3 失败，迭代中断")
            return None

        # 记录结果
        result = {
            'iteration': iteration,
            'augmented_samples': aug_data['num_samples'],
            'augmented_images': aug_data['num_images'],
            'merged_csv': merged_csv,
            'merged_features': merged_features,
            'total_samples': len(pd.read_csv(merged_csv))
        }

        self.iterations.append(result)

        print(f"\n{'=' * 70}")
        print(f"✅ Iteration {iteration} 完成")
        print(f"{'=' * 70}")
        print(f"   新增样本: {aug_data['num_samples']}")
        print(f"   总样本数: {result['total_samples']}")

        return result

    def run(self, num_iterations=3):
        """运行多次迭代"""
        print(f"\n{'=' * 70}")
        print(f"🚀 开始自动化训练闭环")
        print(f"{'=' * 70}")
        print(f"   迭代次数: {num_iterations}")
        print(f"   起始CSV: {self.original_csv}")
        print(f"   起始特征: {self.original_features}")

        # 初始数据
        current_csv = self.original_csv
        current_features = self.original_features

        # 运行迭代
        for i in range(1, num_iterations + 1):
            result = self.run_iteration(i, current_csv, current_features)

            if not result:
                print(f"\n❌ 迭代 {i} 失败，停止循环")
                break

            # 更新为下一轮的输入
            current_csv = result['merged_csv']
            current_features = result['merged_features']

        # 保存日志
        self._save_log()

        # 打印总结
        self._print_summary()

        # 清理
        self.feature_extractor.unload_models()

        print(f"\n🎉 训练闭环完成！")

    def _save_log(self):
        """保存运行日志"""
        log_path = os.path.join(self.work_dir, 'training_loop_log.json')

        log_data = {
            'start_time': datetime.now().isoformat(),
            'original_csv': self.original_csv,
            'original_features': self.original_features,
            'iterations': self.iterations
        }

        with open(log_path, 'w') as f:
            json.dump(log_data, f, indent=2)

        print(f"\n💾 日志已保存: {log_path}")

    def _print_summary(self):
        """打印总结"""
        print(f"\n{'=' * 70}")
        print(f"📊 训练闭环总结")
        print(f"{'=' * 70}")

        if not self.iterations:
            print(f"   无成功的迭代")
            return

        print(f"\n迭代详情:")
        for res in self.iterations:
            print(f"   Iteration {res['iteration']}:")
            print(f"      新增样本: {res['augmented_samples']}")
            print(f"      新增图像: {res['augmented_images']}")
            print(f"      累计样本: {res['total_samples']}")

        # 最终统计
        final_result = self.iterations[-1]
        original_samples = len(pd.read_csv(self.original_csv))
        total_added = final_result['total_samples'] - original_samples

        print(f"\n总体统计:")
        print(f"   原始样本: {original_samples}")
        print(f"   新增样本: {total_added}")
        print(f"   最终样本: {final_result['total_samples']}")
        print(f"   增长率: {total_added / original_samples * 100:.1f}%")

        print(f"\n最终数据路径:")
        print(f"   CSV: {final_result['merged_csv']}")
        print(f"   特征: {final_result['merged_features']}")


# ====================================================================
# 使用入口
# ====================================================================

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description='自动化训练闭环')
    parser.add_argument('--iterations', type=int, default=3,
                        help='迭代次数 (default: 3)')

    args = parser.parse_args()

    # 创建控制器
    loop = AutoTrainingLoop()

    # 运行
    loop.run(num_iterations=args.iterations)

    print(f"\n✨ 完成！")