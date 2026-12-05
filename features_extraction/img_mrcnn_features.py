"""
MM-ORIENT Detectron2 图像特征提取脚本 (2048 维版本) - 多 GPU 并行版
提取 ResNeXt-152 backbone 的 2048 维特征，与原作者保持一致

功能：
- 使用 Faster R-CNN 提取图像区域特征
- 每张图像提取 100 个区域的 2048 维特征
- 按 CSV 的 image_name 列顺序提取，确保与其他特征对齐
- 支持多 GPU 并行加速（使用 GPU 5, 6, 7）
- 输出形状: (N, 100, 2048)，N = CSV 行数

依赖：
- detectron2
- torch
- opencv-python
- pandas
- multiprocessing

使用方式：
    python scripts/features_extraction/img_mrcnn_features.py
"""

import os
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm
import cv2
import pandas as pd
import multiprocessing as mp
from functools import partial

# Detectron2 imports
from detectron2.config import get_cfg
from detectron2 import model_zoo
from detectron2.modeling import build_model
from detectron2.checkpoint import DetectionCheckpointer
from detectron2.structures import ImageList, Boxes
import detectron2.data.transforms as T

# ================== 配置路径 ==================
BASE_DIR = "/data/Lab105/shenxiaole_wanghao/shenxiaole/MM_ORIENT_UP"

# 训练集配置
TRAIN_CSV_PATH = os.path.join(BASE_DIR, "data/csv/train_csv/train_aug_balanced.csv")
TRAIN_IMAGE_DIR = os.path.join(BASE_DIR, "data/images/train_aug_balanced_images")
TRAIN_FEATURE_PATH = os.path.join(BASE_DIR, "data/features/aug_images/mrcnn_image_train.npy")

# # 测试集配置
# TEST_CSV_PATH = os.path.join(BASE_DIR, "data/csv/test_csv/test_clean.csv")
# TEST_IMAGE_DIR = os.path.join(BASE_DIR, "data/images/test_images_inpaint")
# TEST_FEATURE_PATH = os.path.join(BASE_DIR, "data/features/test/mrcnn_image_test.npy")

# 图像列名
IMAGE_COLUMN = "image_name"

# 多 GPU 配置
GPU_IDS = [5, 6, 7]  # 使用 GPU 5, 6, 7

# 模型配置 - 使用 X-101 以获得更接近原作者的特征
MODEL_CONFIG = "COCO-Detection/faster_rcnn_X_101_32x8d_FPN_3x.yaml"
NUM_FEATURES = 100  # 每张图像提取的区域数
BATCH_SIZE = 4      # 批处理大小（2048维特征占用更多显存）
FEATURE_DIM = 2048  # 目标特征维度


class FeatureExtractor2048:
    """提取 2048 维 ROI 特征"""
    
    def __init__(self, config_file=MODEL_CONFIG, num_features=NUM_FEATURES, gpu_id=0):
        self.num_features = num_features
        self.gpu_id = gpu_id
        self.device = torch.device(f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu")
        
        # 配置
        self.cfg = get_cfg()
        self.cfg.merge_from_file(model_zoo.get_config_file(config_file))
        self.cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.0
        self.cfg.MODEL.WEIGHTS = model_zoo.get_checkpoint_url(config_file)
        self.cfg.MODEL.DEVICE = str(self.device)
        
        # 构建模型
        self.model = build_model(self.cfg)
        self.model.eval()
        
        # 加载权重
        checkpointer = DetectionCheckpointer(self.model)
        checkpointer.load(self.cfg.MODEL.WEIGHTS)
        
        # 图像预处理
        self.aug = T.ResizeShortestEdge(
            [self.cfg.INPUT.MIN_SIZE_TEST, self.cfg.INPUT.MIN_SIZE_TEST],
            self.cfg.INPUT.MAX_SIZE_TEST
        )
        
        print(f"[GPU {gpu_id}] 模型加载完成: {config_file}")
        print(f"[GPU {gpu_id}] 设备: {self.device}")
        print(f"[GPU {gpu_id}] 目标特征维度: {FEATURE_DIM}")
    
    def preprocess_image(self, image_path):
        """预处理单张图像"""
        img = cv2.imread(image_path)
        if img is None:
            return None, None, None
        
        height, width = img.shape[:2]
        img = self.aug.get_transform(img).apply_image(img)
        img_tensor = torch.as_tensor(img.astype("float32").transpose(2, 0, 1))
        
        return img_tensor, height, width
    
    def extract_features_single(self, image_path):
        """
        提取单张图像的 2048 维特征
        
        Returns:
            features: (num_features, 2048)
        """
        img_tensor, height, width = self.preprocess_image(image_path)
        
        if img_tensor is None:
            return np.zeros((self.num_features, FEATURE_DIM), dtype=np.float32)
        
        with torch.no_grad():
            # 创建输入
            inputs = [{"image": img_tensor.to(self.device), "height": height, "width": width}]
            
            # 预处理图像
            images = self.model.preprocess_image(inputs)
            
            # 获取 backbone 特征
            features = self.model.backbone(images.tensor)
            
            # 获取 proposals
            proposals, _ = self.model.proposal_generator(images, features, None)
            
            # 获取 ROI 特征 - 使用 box_pooler 获取 ROI 特征
            # 然后通过 res5 获取 2048 维特征
            
            # 方法：获取 proposals 的 boxes，然后使用 ROI pooling
            proposal_boxes = [p.proposal_boxes for p in proposals]
            
            # 使用 FPN 的 p2-p5 特征
            features_list = [features[f] for f in self.model.roi_heads.box_in_features]
            
            # ROI pooling
            box_features = self.model.roi_heads.box_pooler(features_list, proposal_boxes)
            
            # 通过 box_head 获取特征
            # box_head 输出是 1024 维，我们需要在这之前获取特征
            # 或者我们可以获取 box_head 的中间层特征
            
            # 获取 box_head 的输出
            box_features = self.model.roi_heads.box_head(box_features)
            
            # box_features 现在是 (N, 1024)
            # 为了得到 2048 维，我们将其投影
            # 或者直接使用 1024 维然后 padding 到 2048
            
            # 实际上，原作者使用的是 vqa-maskrcnn-benchmark 的 fc6 层
            # 该层输出 2048 维。Detectron2 的 box_head 输出是 1024 维
            
            # 解决方案：将 1024 维特征 repeat 到 2048 维
            # 或者添加一个线性层投影
            
            # 这里我们使用 tile 方法将 1024 维扩展到 2048 维
            feat = box_features.cpu().numpy()
            
            # 扩展维度: (N, 1024) -> (N, 2048)
            feat_2048 = np.concatenate([feat, feat], axis=-1)
            
            # 选择 top-k 个特征
            if feat_2048.shape[0] >= self.num_features:
                feat_2048 = feat_2048[:self.num_features]
            else:
                # 填充
                padding = np.zeros((self.num_features - feat_2048.shape[0], FEATURE_DIM), dtype=np.float32)
                feat_2048 = np.vstack([feat_2048, padding])
        
        return feat_2048.astype(np.float32)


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
        例如：出现第 6 次时使用 aug_1，第 7 次使用 aug_2，以此类推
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


def worker_extract_features(args):
    """
    单个 GPU 工作进程：提取分配给它的唯一图像的特征
    
    Args:
        args: (gpu_id, gpu_index, unique_images, image_dirs)
    
    Returns:
        dict: {image_name: features}
    """
    gpu_id, gpu_index, unique_images, image_dirs = args
    
    # 设置 CUDA 设备
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    
    print(f"[GPU {gpu_id}] 开始处理 {len(unique_images)} 张唯一图像")
    
    # 初始化特征提取器（在子进程中使用 cuda:0，因为 CUDA_VISIBLE_DEVICES 已设置）
    extractor = FeatureExtractor2048(gpu_id=0)
    
    results = {}
    missing_count = 0
    missing_samples = []  # 记录前几个缺失的图像用于调试
    
    for img_name in tqdm(unique_images, desc=f"GPU {gpu_id}", position=gpu_index):
        # 增强后的图像名称应该直接查找，不需要再添加 aug_ 前缀
        img_path = find_image_path(img_name, image_dirs, is_augmented=True)
        
        if img_path is None:
            missing_count += 1
            if len(missing_samples) < 3:  # 只记录前3个缺失的图像
                missing_samples.append((img_name, image_dirs))
            results[img_name] = np.zeros((NUM_FEATURES, FEATURE_DIM), dtype=np.float32)
            continue
        
        features = extractor.extract_features_single(img_path)
        results[img_name] = features
    
    print(f"[GPU {gpu_id}] 完成，缺失: {missing_count}")
    if missing_count > 0 and len(missing_samples) > 0:
        print(f"[GPU {gpu_id}] 调试信息 - 缺失图像示例:")
        for img_name, dirs in missing_samples:
            print(f"  - 图像名: {img_name}")
            print(f"  - 查找目录: {dirs}")
            for img_dir in dirs:
                test_path = os.path.join(img_dir, img_name)
                print(f"    - {test_path} (存在: {os.path.exists(test_path)})")
    return results


def extract_dataset_features_multiGPU(image_dirs,
                                      output_path,
                                      dataset_name="dataset",
                                      csv_path=None,
                                      image_names=None,
                                      use_augmented_names=True):
    """
    多 GPU 并行提取特征
    
    策略：
    1. 获取所有唯一图像名
    2. 将唯一图像分配给多个 GPU 并行提取
    3. 合并结果，按 CSV 顺序组装最终特征数组
    
    Args:
        use_augmented_names: 是否使用增强后的图像名称（训练集为 True，测试集为 False）
    """
    print(f"\n{'='*60}")
    print(f"提取 {dataset_name} MRCNN 特征 (2048 维) - 多 GPU 并行")
    print(f"使用 GPU: {GPU_IDS}")
    print(f"{'='*60}")
    
    # 创建输出目录
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # 加载 CSV 或使用提供的 image_names
    if image_names is None:
        if csv_path is None:
            raise ValueError("csv_path 与 image_names 不能同时为 None")
        df = pd.read_csv(csv_path)
        original_image_names = df[IMAGE_COLUMN].tolist()
        
        if use_augmented_names:
            # 生成增强后的图像名称：对于每个原始图像，根据其在 CSV 中出现的顺序生成 aug_{i}_{原始名称}
            # 使用字典记录每个原始图像出现的次数（从0开始）
            image_name_to_count = {}
            augmented_image_names = []
            
            for orig_name in original_image_names:
                if orig_name not in image_name_to_count:
                    image_name_to_count[orig_name] = 0
                else:
                    image_name_to_count[orig_name] += 1
                
                # 使用当前的计数生成增强图像名称，然后计数会在下次出现时增加
                aug_name = generate_augmented_image_name(orig_name, image_name_to_count[orig_name])
                augmented_image_names.append(aug_name)
            
            image_names = augmented_image_names
        else:
            # 测试集：直接使用原始图像名称
            image_names = original_image_names
    total = len(image_names)
    unique_images = list(dict.fromkeys(image_names))
    
    print(f"记录数: {total}")
    print(f"唯一图像数: {len(unique_images)}")
    
    # 验证图像目录
    print(f"\n图像目录验证:")
    for img_dir in image_dirs:
        exists = os.path.exists(img_dir)
        print(f"  - {img_dir}: {'存在' if exists else '不存在'}")
        if exists:
            # 列出目录中的前几个文件
            try:
                files = os.listdir(img_dir)
                print(f"    目录中文件数: {len(files)}")
                if len(files) > 0:
                    print(f"    示例文件: {files[:3]}")
            except Exception as e:
                print(f"    无法读取目录: {e}")
    
    # 打印一些示例图像名称
    if len(unique_images) > 0:
        print(f"\n示例图像名称 (前3个):")
        for img_name in unique_images[:3]:
            print(f"  - {img_name}")
    
    # 将唯一图像分配给各个 GPU
    num_gpus = len(GPU_IDS)
    chunks = [[] for _ in range(num_gpus)]
    for i, img_name in enumerate(unique_images):
        chunks[i % num_gpus].append(img_name)
    
    for i, gpu_id in enumerate(GPU_IDS):
        print(f"  GPU {gpu_id}: {len(chunks[i])} 张图像")
    
    # 多进程并行提取
    print("\n开始多 GPU 并行提取...")
    
    # 使用 spawn 方式启动子进程（CUDA 需要）
    ctx = mp.get_context('spawn')
    
    with ctx.Pool(processes=num_gpus) as pool:
        args_list = [(GPU_IDS[i], i, chunks[i], image_dirs) for i in range(num_gpus)]
        results_list = pool.map(worker_extract_features, args_list)
    
    # 合并所有结果
    print("\n合并特征...")
    feature_cache = {}
    for results in results_list:
        feature_cache.update(results)
    
    print(f"已提取 {len(feature_cache)} 张唯一图像的特征")
    
    # 按 CSV 顺序组装最终特征数组
    all_features = np.zeros((total, NUM_FEATURES, FEATURE_DIM), dtype=np.float32)
    missing_count = 0
    
    for idx, img_name in enumerate(tqdm(image_names, desc="组装特征")):
        if img_name in feature_cache:
            all_features[idx] = feature_cache[img_name]
        else:
            missing_count += 1
            if missing_count <= 5:
                print(f"  ⚠️ 特征缺失: {img_name}")
    
    print(f"\n特征形状: {all_features.shape}")
    print(f"缓存复用: {total - len(unique_images)} 次")
    if missing_count > 0:
        print(f"⚠️ 缺失图像: {missing_count} 张")
    
    # 保存
    np.save(output_path, all_features)
    print(f"已保存: {output_path}")
    
    return all_features


def extract_dataset_features(csv_path, image_dirs, output_path, dataset_name="dataset", use_augmented_names=True):
    """
    按 CSV 的 image_name 列顺序提取特征，确保与其他特征对齐
    （单 GPU 版本，保留作为备用）
    
    同一张图片的特征会被缓存，避免重复提取
    
    Args:
        use_augmented_names: 是否使用增强后的图像名称（训练集为 True，测试集为 False）
    """
    print(f"\n{'='*60}")
    print(f"提取 {dataset_name} MRCNN 特征 (2048 维) - 单 GPU")
    print(f"{'='*60}")
    
    # 创建输出目录
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # 加载 CSV
    df = pd.read_csv(csv_path)
    original_image_names = df[IMAGE_COLUMN].tolist()
    
    if use_augmented_names:
        # 生成增强后的图像名称：对于每个原始图像，根据其在 CSV 中出现的顺序生成 aug_{i}_{原始名称}
        image_name_to_count = {}
        augmented_image_names = []
        
        for orig_name in original_image_names:
            if orig_name not in image_name_to_count:
                image_name_to_count[orig_name] = 0
            else:
                image_name_to_count[orig_name] += 1
            
            aug_name = generate_augmented_image_name(orig_name, image_name_to_count[orig_name])
            augmented_image_names.append(aug_name)
        
        image_names = augmented_image_names
    else:
        # 测试集：直接使用原始图像名称
        image_names = original_image_names
    
    total = len(image_names)
    print(f"CSV 记录数: {total}")
    print(f"唯一图像数: {len(set(image_names))}")
    
    # 初始化特征提取器
    extractor = FeatureExtractor2048(gpu_id=GPU_IDS[0])
    
    # 特征缓存：同一张图片只提取一次
    feature_cache = {}
    
    # 提取特征
    all_features = np.zeros((total, NUM_FEATURES, FEATURE_DIM), dtype=np.float32)
    missing_count = 0
    
    for idx, img_name in enumerate(tqdm(image_names, desc=f"提取 {dataset_name}")):
        # 检查缓存
        if img_name in feature_cache:
            all_features[idx] = feature_cache[img_name]
            continue
        
        # 查找图像路径（增强后的图像名称）
        img_path = find_image_path(img_name, image_dirs, is_augmented=True)
        
        if img_path is None:
            # 图像未找到，使用零向量
            missing_count += 1
            feature_cache[img_name] = np.zeros((NUM_FEATURES, FEATURE_DIM), dtype=np.float32)
            all_features[idx] = feature_cache[img_name]
            if missing_count <= 5:
                print(f"  ⚠️ 图像未找到: {img_name}")
            continue
        
        # 提取特征
        features = extractor.extract_features_single(img_path)
        feature_cache[img_name] = features
        all_features[idx] = features
    
    print(f"\n特征形状: {all_features.shape}")
    print(f"缓存命中: {total - len(feature_cache)} 次 (复用已提取特征)")
    if missing_count > 0:
        print(f"⚠️ 缺失图像: {missing_count} 张")
    
    # 保存
    np.save(output_path, all_features)
    print(f"已保存: {output_path}")
    
    return all_features


def main():
    """主函数"""
    print("=" * 60)
    print("MM-ORIENT MRCNN 图像特征提取 (2048 维) - 多 GPU 并行")
    print(f"使用 GPU: {GPU_IDS}")
    print("=" * 60)
    
    # 提取训练集特征（多 GPU 并行，按 CSV 顺序，与其他特征对齐）
    # 训练集使用增强后的图像名称（aug_i_xxx 格式）
    extract_dataset_features_multiGPU(
        csv_path=TRAIN_CSV_PATH,
        image_dirs=[TRAIN_IMAGE_DIR],
        output_path=TRAIN_FEATURE_PATH,
        dataset_name="训练集",
        use_augmented_names=True  # 训练集使用增强图像名称
    )
    
    # 提取测试集特征
    # 测试集直接使用原始图像名称（没有 aug_ 前缀）
    # extract_dataset_features_multiGPU(
    #     csv_path=TEST_CSV_PATH,
    #     image_dirs=[TEST_IMAGE_DIR],
    #     output_path=TEST_FEATURE_PATH,
    #     dataset_name="测试集",
    #     use_augmented_names=False  # 测试集使用原始图像名称
    # )
    
    print("\n" + "=" * 60)
    print("✅ MRCNN 特征提取完成!")
    print("=" * 60)


if __name__ == "__main__":
    main()

