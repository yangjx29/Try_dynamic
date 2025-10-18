"""
知识库构建模块
用于构建快慢思考细粒度图像识别的知识检索库

包含功能：
1. 构建图像知识库：包含原始图像、增强图像等
2. 构建文本知识库：包含类别描述、属性描述等
3. 支持多种数据增强策略
4. 提供检索接口
"""

import os
import sys
# 当前项目路径（Try_dynamic）插入到 sys.path 最前面
project_root = "/data/yjx/MLLM/Try_dynamic"
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import json
from utils.util import is_similar
import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageFilter
import random
from typing import Dict, List, Tuple, Optional
from tqdm import tqdm
import requests
from bs4 import BeautifulSoup
import re
from collections import defaultdict

from agents.mllm_bot import MLLMBot
from retrieval.multimodal_retrieval import MultimodalRetrieval
from utils.fileios import dump_json, load_json


class KnowledgeBaseBuilder:
    """知识库构建器"""
    
    def __init__(self, 
                 image_encoder_name="/home/Dataset/Models/Clip/clip-vit-base-patch32",
                 text_encoder_name="/home/Dataset/Models/Clip/clip-vit-base-patch32", 
                 device="cuda" if torch.cuda.is_available() else "cpu",
                 cfg=None):
        """
        初始化知识库构建器
        
        Args:
            image_encoder_name: 图像编码器名称
            text_encoder_name: 文本编码器名称  
            device: 设备
            cfg: 配置参数
        """
        self.device = device
        self.cfg = cfg
        
        # 初始化检索模块
        self.retrieval = MultimodalRetrieval(
            image_encoder_name=image_encoder_name,
            text_encoder_name=text_encoder_name,
            fusion_method='weighted',
            device=device
        )
        
        # 知识库存储
        self.image_knowledge_base = {}  # {category: [image_features]} - 全局图像知识库
        self.image_knowledge_codebook = {}  # {category: [image_features]} - 细粒度知识库
        self.text_knowledge_base = {}   # {category: [text_features]} - 全局文本知识库
        self.category_descriptions = {} # {category: description}
        self.retrieval.clip_model.vision_model.config.output_hidden_states = True
        # 树状知识库结构
        self.tree_knowledge_base = {}   # {category: tree_structure}
        self.codebook = {}          # {idx: feature}
        # 树结构: {
        #   "root": {
        #     "global_feature": np.array,  # 全局特征
        #     "children": {
        #       "region_1": {
        #         "region_name": "eyes",
        #         "region_features": [np.array, ...],  # 该区域的特征列表
        #         "region_description": "description",
        #         "children": {}  # 可以继续细分
        #       },
        #       "region_2": {...}
        #     }
        #   }
        # }
    
    def _normalize_feature(self, feat: np.ndarray) -> np.ndarray:
        """对特征进行L2归一化。"""
        if feat is None:
            return None
        norm = float(np.linalg.norm(feat)) + 1e-12
        return feat / norm

    def _weighted_merge_feature(self, old_feat: Optional[np.ndarray], new_feat: np.ndarray, weight: float) -> np.ndarray:
        """
        以权重方式合并新旧特征，返回归一化后的新特征。
        weight: 用于新特征的权重，old权重为(1-weight)
        """
        new_feat = self._normalize_feature(new_feat)
        if old_feat is None:
            return new_feat
        merged = (1.0 - weight) * old_feat + weight * new_feat
        return self._normalize_feature(merged)

    def _confidence_to_weight(self, confidence: float, min_w: float = 0.05, max_w: float = 0.5, beta: float = 0.5) -> float:
        """
        将置信度映射为更新权重，避免错误预测对知识库造成过大冲击。
        映射: w = clip(beta * confidence, [min_w, max_w])
        """
        w = beta * float(max(0.0, min(1.0, confidence)))
        return float(max(min_w, min(max_w, w)))

    def _compute_update_weight(self, base_confidence: float, signals: Optional[Dict] = None,
                               min_w: float = 0.03, max_w: float = 0.6) -> float:
        """
        结合多种信号计算增量更新权重，降低错误写入风险：
        - base_confidence: 来自最终决策的置信度（0-1）
        - signals: 可选的辅助信号，包括：
          {
            'lcb': float in [0,1],
            'fast_slow_consistent': bool,
            'fused_top1_prob': float,
            'fused_margin': float,
            'rank_in_fast_topk': int or None,
            'rank_in_enhanced_topk': int or None
          }
        """
        w = self._confidence_to_weight(base_confidence, min_w=min_w, max_w=max_w, beta=0.6)
        if not signals or not isinstance(signals, dict):
            return w

        # LCB因子：线性放大（0.5~1.2倍）
        lcb = float(max(0.0, min(1.0, signals.get('lcb', 0.5))))
        f_lcb = 0.5 + 0.7 * lcb  # 0.5~1.2

        # 快慢一致性：一致 ×1.1；不一致 ×0.9
        f_agree = 1.1 if bool(signals.get('fast_slow_consistent', False)) else 0.9

        # 融合概率与margin：增强稳定样本（各0.5~1.2倍）
        p = float(max(0.0, min(1.0, signals.get('fused_top1_prob', 0.5))))
        m = float(max(0.0, min(1.0, signals.get('fused_margin', 0.1))))
        f_prob = 0.5 + 0.7 * p
        f_margin = 0.5 + 0.7 * min(1.0, m / 0.2)  # margin>=0.2 视为很大

        # 候选排名因子：在fast/enhanced top-k越靠前，权重越高
        r_fast = signals.get('rank_in_fast_topk')
        r_enh = signals.get('rank_in_enhanced_topk')
        def rank_factor(r):
            if r is None:
                return 0.9
            return 1.15 if r <= 1 else (1.05 if r <= 3 else 0.95)
        f_rfast = rank_factor(r_fast)
        f_renh = rank_factor(r_enh)

        w_final = w * f_lcb * f_agree * f_prob * f_margin * f_rfast * f_renh
        # 软截断，避免过大/过小
        w_final = float(max(min_w, min(max_w, w_final)))

        # 安全阈：若综合证据很弱，则最小写入或跳过
        if (lcb < 0.3 and p < 0.5 and m < 0.05 and (r_fast is None) and (r_enh is None)):
            w_final = min_w
        return w_final

    def update_text_knowledge(self, category: str, description: str, confidence: float, weight_override: Optional[float] = None) -> None:
        """
        基于置信度加权更新文本知识库中的类别特征与描述。
        - 文本特征采用加权滑动平均
        - 类别描述保留最近一次的结构化描述片段（可扩展为多段聚合）
        """
        text_feat = self.retrieval.extract_text_feat(description)
        text_feat = self._normalize_feature(text_feat)

        weight = weight_override if weight_override is not None else self._confidence_to_weight(confidence)
        old = self.text_knowledge_base.get(category)
        merged = self._weighted_merge_feature(old, text_feat, weight)
        self.text_knowledge_base[category] = merged

        # 简单策略：以高置信度时覆盖描述；否则仅在空缺时写入
        prev_desc = self.category_descriptions[0].get(category, "")
        if confidence >= 0.7 or not prev_desc:
            self.category_descriptions[0][category] = description

    def update_global_image_feature(self, category: str, image_path: str, confidence: float, weight_override: Optional[float] = None) -> None:
        """
        基于置信度加权更新全局图像特征（image_knowledge_base）。
        """
        img_feat = self.retrieval.extract_image_feat(image_path)
        img_feat = self._normalize_feature(img_feat)

        weight = weight_override if weight_override is not None else self._confidence_to_weight(confidence)
        old = self.image_knowledge_base.get(category)
        merged = self._weighted_merge_feature(old, img_feat, weight)
        self.image_knowledge_base[category] = merged

        # 同时若存在树状库，更新该类别root的global_feature
        # if self.tree_knowledge_base.get(category):
        #     root = self.tree_knowledge_base[category].get("root", {})
        #     old_root = root.get("global_feature")
        #     merged_root = self._weighted_merge_feature(old_root, img_feat, weight)
        #     root["global_feature"] = merged_root
        #     self.tree_knowledge_base[category]["root"] = root

    def update_tree_regions(self, category: str, image_path: str, key_regions: List[str], mllm_bot: MLLMBot, confidence: float) -> None:
        """
        基于关键区域与置信度，增量更新树状知识库的叶子节点。
        - 优先检测区域；如检测结果名称与key_regions有交集则更新对应节点
        - 对每个区域：追加样本特征，并对avg_feature进行加权更新
        """
        if not self.tree_knowledge_base.get(category):
            # 初始化该类别的树结构
            self.tree_knowledge_base[category] = {"root": {"global_feature": None, "children": {}}}

        try:
            detected = self.detect_regions(image_path, category, mllm_bot)
        except Exception as e:
            print(f"区域检测失败（更新阶段） {category}: {e}")
            detected = {"global": [(0, 0, 1, 1)]}

        # 若提供了key_regions，则进行名称过滤，保留与其相似/匹配的键
        regions_to_use = {}
        if key_regions:
            lower_keys = {k.lower(): k for k in detected.keys()}
            for kr in key_regions:
                key = kr.lower()
                # 精确匹配或简单近似匹配
                if key in lower_keys:
                    regions_to_use[lower_keys[key]] = detected[lower_keys[key]]
                else:
                    # 简单前缀/包含匹配
                    for lk, orig in lower_keys.items():
                        if key in lk or lk in key:
                            regions_to_use[orig] = detected[orig]
        else:
            regions_to_use = detected

        region_feats_map = self.extract_region_features(image_path, regions_to_use)

        weight = self._confidence_to_weight(confidence)
        root = self.tree_knowledge_base[category]["root"]
        if "children" not in root:
            root["children"] = {}

        for region_name, feats in region_feats_map.items():
            if not feats:
                continue
            # 合并该区域的平均特征
            feats = [self._normalize_feature(f) for f in feats]
            region_avg_new = self._normalize_feature(np.mean(np.stack(feats, axis=0), axis=0))

            # 若子节点不存在则创建
            if region_name not in root["children"]:
                root["children"][region_name] = {
                    "region_name": region_name,
                    "region_features": feats[:],
                    "region_avg_feature": region_avg_new,
                    "region_description": root["children"].get(region_name, {}).get("region_description", f"region {region_name}"),
                    "children": {}
                }
            else:
                node = root["children"][region_name]
                # 限制样本数，避免无限增长（例如保留最近的200条）
                node["region_features"] = (node.get("region_features", []) + feats)[:200]
                old_avg = node.get("region_avg_feature")
                node["region_avg_feature"] = self._weighted_merge_feature(old_avg, region_avg_new, weight)
                root["children"][region_name] = node

        # 写回
        self.tree_knowledge_base[category]["root"] = root

    def incremental_update(self, category: str, image_path: str, structured_description: str, key_regions: List[str], confidence: float, mllm_bot: MLLMBot,save_dir: Optional[str] = None,signals: Optional[Dict] = None) -> None:
        """
        对知识库进行一次增量更新（文本特征、全局图像特征、树状区域特征）。
        根据置信度映射出的权重进行加权更新；可选地立即保存。
        """
        weight = self._compute_update_weight(confidence, signals)
        self.update_text_knowledge(category, structured_description, confidence, weight_override=weight)
        self.update_global_image_feature(category, image_path, confidence, weight_override=weight)
        # self.update_tree_regions(category, image_path, key_regions, mllm_bot, confidence)
        if save_dir is not None:
            self.save_knowledge_base(save_dir)
    
    def incremental_update_static(self, category: str, image_path: str, structured_description: str, confidence: float, save_dir: Optional[str] = None) -> None:
        """
        对知识库进行一次增量更新（文本特征、全局图像特征、树状区域特征）。
        根据置信度映射出的权重进行加权更新；可选地立即保存。
        """
        self.update_text_knowledge(category, structured_description, confidence, weight_override=0.05)
        self.update_global_image_feature(category, image_path, confidence, weight_override=0.05)
        # self.update_tree_regions(category, image_path, key_regions, mllm_bot, confidence)
        if save_dir is not None:
            self.save_knowledge_base(save_dir)

    def detect_regions(self, image_path: str, category_name: str, mllm_bot: MLLMBot) -> Dict[str, List[Tuple[int, int, int, int]]]:
        """
        检测图像中的关键区域
        
        Args:
            image_path: 图像路径
            category_name: 类别名称
            mllm_bot: MLLM模型
            
        Returns:
            Dict[str, List[Tuple[int, int, int, int]]]: {region_name: [bbox_list]}
        """
        try:
            from PIL import Image
            image = Image.open(image_path).convert("RGB")
            
            # 使用MLLM检测关键区域
            prompt = f"""You are an expert in fine-grained dog breed recognition.

            Your task: analyze this {category_name} image and identify the most discriminative visual regions that can help distinguish this breed from other visually similar breeds.

            Focus strictly on morphological and structural cues such as:
            - Head shape and muzzle proportion
            - Ear position, length, and orientation
            - Tail shape and curvature
            - Fur color distribution and texture
            - Body proportions (leg length, torso shape, neck thickness)
            - Distinctive markings or color boundaries (e.g., face mask, chest spot)

            Output Format (strictly follow, no explanations, no extra text):
            <region_name>: [x1, y1, x2, y2]
            <region_name>: [x1, y1, x2, y2]
            ...

            Example:
            head: [34, 78, 142, 195]
            ears: [50, 40, 130, 90]
            tail: [200, 150, 270, 250]
            """
            
            # 获取图像尺寸
            width, height = image.size
            
            # 使用MLLM分析图像
            reply, _ = mllm_bot.describe_attribute([image], prompt)
            print(f'MLLM reply bounding box: {reply}')
            # 解析MLLM返回的区域信息
            regions = self._parse_region_response(reply[0], width, height)
            print(f'MLLM regions: {regions}')
            return regions
            
        except Exception as e:
            print(f"区域检测失败 {image_path}: {e}")
            # 返回默认区域（整个图像）
            return {"global": [(0, 0, image.size[0], image.size[1])]}
    
    def _parse_region_response(self, reply: str, width: int, height: int) -> Dict[str, List[Tuple[int, int, int, int]]]:
        """
        解析MLLM返回的区域信息
        
        Args:
            reply: MLLM回复
            width: 图像宽度
            height: 图像高度
            
        Returns:
            Dict[str, List[Tuple[int, int, int, int]]]: 解析后的区域信息
        """
        regions = {}
        
        try:
            lines = reply.split('\n')
            for line in lines:
                if ':' in line:
                    parts = line.split(':', 1)
                    region_name = parts[0].strip()
                    bbox_str = parts[1].strip()
                    
                    # 解析边界框坐标
                    bbox_match = re.findall(r'\[(\d+),\s*(\d+),\s*(\d+),\s*(\d+)\]', bbox_str)
                    if bbox_match:
                        bbox_list = []
                        for match in bbox_match:
                            x1, y1, x2, y2 = map(int, match)
                            # 确保坐标在图像范围内
                            x1 = max(0, min(x1, width))
                            y1 = max(0, min(y1, height))
                            x2 = max(0, min(x2, width))
                            y2 = max(0, min(y2, height))
                            bbox_list.append((x1, y1, x2, y2))
                        regions[region_name] = bbox_list
        except Exception as e:
            print(f"解析区域信息失败: {e}")
            # 返回默认区域
            regions = {"global": [(0, 0, width, height)]}
        
        return regions
    
    def extract_region_features(self, image_path: str, regions: Dict[str, List[Tuple[int, int, int, int]]]) -> Dict[str, List[np.ndarray]]:
        """
        提取区域特征
        
        Args:
            image_path: 图像路径
            regions: 区域信息
            
        Returns:
            Dict[str, List[np.ndarray]]: {region_name: [features]}
        """
        try:
            from PIL import Image
            image = Image.open(image_path).convert("RGB")
            region_features = {}
            
            for region_name, bbox_list in regions.items():
                features = []
                for bbox in bbox_list:
                    x1, y1, x2, y2 = bbox
                    
                    # 裁剪区域
                    region_image = image.crop((x1, y1, x2, y2))
                    
                    # 保存临时区域图像
                    temp_path = f"temp_region_{region_name}_{x1}_{y1}.jpg"
                    region_image.save(temp_path)
                    
                    try:
                        # 提取特征
                        feat = self.retrieval.extract_image_feat(temp_path)
                        features.append(feat)
                    except Exception as e:
                        print(f"提取区域特征失败 {temp_path}: {e}")
                    finally:
                        # 清理临时文件
                        if os.path.exists(temp_path):
                            os.remove(temp_path)
                
                if features:
                    region_features[region_name] = features
            
            return region_features
            
        except Exception as e:
            print(f"提取区域特征失败 {image_path}: {e}")
            return {}
    
    def build_tree_knowledge_base(self, mllm_bot: MLLMBot, train_samples: Dict[str, List[str]]) -> Dict[str, Dict]:
        """
        构建树状知识库
        
        Args:
            mllm_bot: MLLM模型
            train_samples: {category: [image_paths]} 训练样本
            
        Returns:
            Dict[str, Dict]: {category: tree_structure}
        """
        print("构建树状知识库...")
        tree_kb = {}
        
        for category, image_paths in tqdm(train_samples.items()):
            print(f"处理类别: {category}")
            
            # 初始化树结构
            tree_structure = {
                "root": {
                    "global_feature": None,
                    "children": {}
                }
            }
            
            # 收集所有区域特征
            all_region_features = defaultdict(list)
            global_features = []
            
            for img_path in image_paths:  # 限制处理图像数量
                try:
                    # 检测区域
                    regions = self.detect_regions(img_path, category, mllm_bot)
                    # 区域特征裁剪
                    region_features = self.extract_region_features(img_path, regions)
                    # 收集特征
                    for region_name, features in region_features.items():
                        all_region_features[region_name].extend(features)
                    
                    # 提取全局特征
                    global_feat = self.retrieval.extract_image_feat(img_path)
                    global_features.append(global_feat)
                    
                except Exception as e:
                    print(f"处理图像失败 {img_path}: {e}")
                    continue
            
            # 构建树结构
            if global_features:
                # 计算全局特征的平均值
                global_avg = np.mean(global_features, axis=0)
                tree_structure["root"]["global_feature"] = global_avg
            
            # 为每个区域创建子节点
            for region_name, features in all_region_features.items():
                if features:
                    # 计算区域特征的平均值
                    region_avg = np.mean(features, axis=0)
                    
                    # 生成区域描述
                    region_description = self._generate_region_description(category, region_name, mllm_bot)
                    
                    tree_structure["root"]["children"][region_name] = {
                        "region_name": region_name,
                        "region_features": features,
                        "region_avg_feature": region_avg,
                        "region_description": region_description,
                        "children": {}  # 可以继续细分
                    }
            
            tree_kb[category] = tree_structure
            print(f"类别 {category} 树结构构建完成，包含 {len(tree_structure['root']['children'])} 个区域")
        
        self.tree_knowledge_base = tree_kb
        return tree_kb
    
    def initialize_lcb_stats_with_labels(self, train_samples: Dict[str, List[str]], 
                                       fast_thinking_module, top_k: int = 5) -> Dict:
        """
        使用有标签的训练集初始化LCB统计参数
        
        Args:
            train_samples: {category: [image_paths]} 训练样本
            fast_thinking_module: 快思考模块实例
            top_k: 检索top-k结果
            
        Returns:
            Dict: 初始化统计结果
        """
        print("开始初始化LCB统计参数...")
        
        stats_summary = {
            "total_samples": 0,
            "correct_predictions": 0,
            "category_stats": {},
            "initialization_accuracy": 0.0
        }
        
        # 重置统计量
        fast_thinking_module.category_stats = defaultdict(lambda: {"n": 0, "m": 0})
        fast_thinking_module.total_predictions = 0
        
        correct_count = 0
        total_count = 0
        
        print(f'test train_samples:{train_samples}')
        for category, image_paths in train_samples.items():
            print(f"处理类别: {category} ({len(image_paths)} 张图像)")
            category_correct = 0
            category_total = 0
            # print(f'image_paths:{image_paths}')
            for img_path in image_paths:
                try:
                    # 执行快思考流程
                    
                    print(f'path test: {img_path}')
                    result = fast_thinking_module.fast_thinking_pipeline(img_path, top_k)
                    
                    # 获取预测结果
                    predicted_category = result.get("fused_top1", "unknown")
                    
                    # 判断预测是否正确
                    is_correct = is_similar(predicted_category, category, threshold=0.5)
                    
                    # 更新统计量
                    fast_thinking_module.update_stats(category, is_correct)
                    
                    if is_correct:
                        correct_count += 1
                        category_correct += 1
                    
                    total_count += 1
                    category_total += 1
                    
                except Exception as e:
                    print(f"处理图像失败 {img_path}: {e}")
                    continue
            
            # 记录类别统计
            stats_summary["category_stats"][category] = {
                "total_samples": category_total,
                "correct_predictions": category_correct,
                "accuracy": category_correct / category_total if category_total > 0 else 0.0
            }
            
            print(f"类别 {category}: {category_correct}/{category_total} 正确")
        
        # 计算整体统计
        stats_summary["total_samples"] = total_count
        stats_summary["correct_predictions"] = correct_count
        stats_summary["initialization_accuracy"] = correct_count / total_count if total_count > 0 else 0.0
        
        # 保存统计量
        fast_thinking_module.save_stats()
        
        print(f"LCB统计参数初始化完成!")
        print(f"总样本数: {total_count}")
        print(f"正确预测: {correct_count}")
        print(f"初始化准确率: {stats_summary['initialization_accuracy']:.4f}")
        print(f"总预测次数: {fast_thinking_module.total_predictions}")
        
        return stats_summary
    
    def _generate_region_description(self, category: str, region_name: str, mllm_bot: MLLMBot) -> str:
        """
        生成区域描述
        
        Args:
            category: 类别名称
            region_name: 区域名称
            mllm_bot: MLLM模型
            
        Returns:
            str: 区域描述
        """
        try:
            prompt = f"""Generate a detailed description of the {region_name} region for {category} category. 
            Focus on distinctive characteristics that help distinguish this category from similar categories.
            The description should be concise but informative for fine-grained visual recognition.
            """
            
            reply, description = mllm_bot.describe_attribute([], prompt)
            if isinstance(description, list):
                description = " ".join(description)
            
            return description
            
        except Exception as e:
            print(f"生成区域描述失败 {category}-{region_name}: {e}")
            return f"Description for {region_name} region of {category}"
        
    def augment_image(self, image_path: str, augmentation_type: str = "all") -> List[str]:
        """
        对图像进行数据增强
        
        Args:
            image_path: 原始图像路径
            augmentation_type: 增强类型 ("all", "rotation", "brightness", "contrast", "blur", "flip")
            
        Returns:
            List[str]: 增强后图像路径列表
        """
        image = Image.open(image_path).convert("RGB")
        augmented_paths = []
        
        # 保存原始图像
        base_name = os.path.splitext(os.path.basename(image_path))[0]
        base_dir = os.path.dirname(image_path)
        
        if augmentation_type in ["all", "rotation"]:
            # 旋转增强
            for angle in [90, 180, 270]:
                rotated = image.rotate(angle, expand=True)
                rotated_path = os.path.join(base_dir, f"{base_name}_rot_{angle}.jpg")
                rotated.save(rotated_path)
                augmented_paths.append(rotated_path)
        
        if augmentation_type in ["all", "brightness"]:
            # 亮度增强
            for factor in [0.7, 1.3]:
                enhancer = ImageEnhance.Brightness(image)
                bright = enhancer.enhance(factor)
                bright_path = os.path.join(base_dir, f"{base_name}_bright_{factor}.jpg")
                bright.save(bright_path)
                augmented_paths.append(bright_path)
        
        if augmentation_type in ["all", "contrast"]:
            # 对比度增强
            for factor in [0.8, 1.2]:
                enhancer = ImageEnhance.Contrast(image)
                contrast = enhancer.enhance(factor)
                contrast_path = os.path.join(base_dir, f"{base_name}_contrast_{factor}.jpg")
                contrast.save(contrast_path)
                augmented_paths.append(contrast_path)
        
        if augmentation_type in ["all", "blur"]:
            # 模糊增强
            for radius in [1, 2]:
                blurred = image.filter(ImageFilter.GaussianBlur(radius=radius))
                blur_path = os.path.join(base_dir, f"{base_name}_blur_{radius}.jpg")
                blurred.save(blur_path)
                augmented_paths.append(blur_path)
        
        if augmentation_type in ["all", "flip"]:
            # 翻转增强
            flipped_h = image.transpose(Image.FLIP_LEFT_RIGHT)
            flip_h_path = os.path.join(base_dir, f"{base_name}_flip_h.jpg")
            flipped_h.save(flip_h_path)
            augmented_paths.append(flip_h_path)
            
            flipped_v = image.transpose(Image.FLIP_TOP_BOTTOM)
            flip_v_path = os.path.join(base_dir, f"{base_name}_flip_v.jpg")
            flipped_v.save(flip_v_path)
            augmented_paths.append(flip_v_path)
        
        return augmented_paths
    
    def get_wiki_description(self, category_name: str) -> str:
        """
        从Wikipedia获取类别描述
        
        Args:
            category_name: 类别名称
            
        Returns:
            str: Wikipedia描述
        """
        try:
            # 构建Wikipedia URL
            url = f"https://en.wikipedia.org/wiki/{category_name.replace('_', ' ').replace('-', ' ')}"
            response = requests.get(url, timeout=10)
            soup = BeautifulSoup(response.content, 'html.parser')
            
            # 提取第一段描述
            paragraphs = soup.find_all('p')
            for p in paragraphs:
                text = p.get_text().strip()
                if len(text) > 100 and category_name.lower() in text.lower():
                    return text
            
            return f"Information about {category_name} from Wikipedia."
        except:
            return f"Description for {category_name} category."
    
    def generate_category_description(self, mllm_bot: MLLMBot, category_name: str, 
                                   sample_images: List[str] = None) -> str:
        """
        使用MLLM生成类别描述
        
        Args:
            mllm_bot: MLLM模型
            category_name: 类别名称
            sample_images: 样本图像路径列表
            
        Returns:
            str: 生成的类别描述
        """
        # 首先尝试从Wikipedia获取
        wiki_desc = self.get_wiki_description(category_name)
        print(f'wiki desc: {wiki_desc}')
        if sample_images and len(sample_images) > 0:
            # 使用样本图像生成更准确的描述
            prompt = f"""You are assisting a fine-grained visual recognition task.
            Given the provided images of {category_name}, describe this category **only in terms of its visually discriminative traits** that help distinguish it from similar categories.

            Strictly focus on:
            1. Shape, structure, and distinctive parts (e.g., beak shape, tail pattern, wheel design)
            2. Color and texture differences compared to close categories
            3. Key visual attributes used in recognition (size ratio, contour, marking contrast)

            Do NOT include:
            - Habitat, behavior, or non-visual characteristics
            - Generic or encyclopedic facts
            - Emotional or anthropomorphic language

            Output a concise, technical description optimized for visual classification.
            """
            
            # 加载图像
            images = [Image.open(img_path).convert("RGB") for img_path in sample_images] 
            
            try:
                reply, description = mllm_bot.describe_attribute(images, prompt)
                if isinstance(description, list):
                    description = " ".join(description)
                print(f'MLLM description: {description}')
                return description
            except:
                return wiki_desc
        else:
            return wiki_desc
    
    def build_image_knowledge_base(self, train_samples: Dict[str, List[str]], codebook,
                                 augmentation: bool = True) -> Dict[str, np.ndarray]:
        """
        构建图像知识库
        
        Args:
            train_samples: {category: [image_paths]} 训练样本
            augmentation: 是否进行数据增强
            
        Returns:
            Dict[str, np.ndarray]: {category: image_features}
        """
        print("构建图像知识库...")
        image_kb = {}
        
        for category, image_paths in tqdm(train_samples.items()):
            print(f"处理类别: {category}")
            category_features = []
            
            for img_path in image_paths:
            # 提取原始图像特征
                feat = self.retrieval.extract_image_feat(img_path)
                category_features.append(feat)
            
            # 数据增强
            # if augmentation:
            #     augmented_paths = self.augment_image(img_path, "all")
            #     for aug_path in augmented_paths:
            #         aug_feat = self.retrieval.extract_image_feat(aug_path)
            #         category_features.append(aug_feat)
            #         # 清理临时文件
            #         if os.path.exists(aug_path):
            #             os.remove(aug_path)
            
            if category_features:
                # 计算类别平均特征
                category_features = np.array(category_features)
                avg_feature = np.mean(category_features, axis=0)
                image_kb[category] = avg_feature
                print(f"类别 {category} 图像特征维度: {avg_feature.shape}")
            else:
                print(f"警告: 类别 {category} 没有有效的图像特征")
        
        self.image_knowledge_base = image_kb
        return image_kb
    
    def build_image_knowledge_base_codebook(self, train_samples: Dict[str, List[str]], codebook,
                                 augmentation: bool = False) -> Dict[str, np.ndarray]:
        print("构建基于Codebook的图像知识库...")
        image_kb = {}
        K = len(codebook) 
        # 转换为np形式
        centers = np.stack([codebook[i] for i in range(len(codebook))])
        for category, image_paths in tqdm(train_samples.items()):
            # print(f"处理类别: {category}")
            category_features = []
            # print(f'image_paths{image_paths}')
            for img_path in image_paths:
                # --- Step 1. 提取patch特征 ---
                patch_feats = self.retrieval.extract_patch_features(img_path)  # [N, D]
                print(f'patch_feats:{patch_feats.shape}')
                # --- Step 2. 与codebook计算相似度 ---
                # sim: [N, K]，每个patch对每个cluster的相似度
                assert np.allclose(np.linalg.norm(patch_feats, axis=1), 1.0, atol=1e-3)
                assert np.allclose(np.linalg.norm(centers, axis=1), 1.0, atol=1e-3)
                sim = np.dot(patch_feats, centers.T)
                # soft assignment,将相似度转换为 概率分布
                weights = np.exp(sim) / (np.sum(np.exp(sim), axis=1, keepdims=True) + 1e-8)

                # --- Step 3. 聚合为patch-level重构embedding ---
                # 对每个patch:  Σ_k (w_k * c_k)
                weighted_patch_embeds = weights @ centers  # [N, D]

                # --- Step 4. 聚合所有patch为图像embedding ---
                img_embed = weighted_patch_embeds.mean(axis=0)
                img_embed = img_embed / (np.linalg.norm(img_embed) + 1e-12)
                category_features.append(img_embed)

                if augmentation:
                    augmented_paths = self.augment_image(img_path, "all")
                    for aug_path in augmented_paths:
                        aug_patch_feats = self.retrieval.extract_patch_feat(aug_path)
                        if aug_patch_feats is not None and len(aug_patch_feats) > 0:
                            sim = np.dot(aug_patch_feats, codebook.T)
                            weights = np.exp(sim) / (np.sum(np.exp(sim), axis=1, keepdims=True) + 1e-8)
                            weighted_patch_embeds = weights @ codebook
                            aug_img_embed = weighted_patch_embeds.mean(axis=0)
                            aug_img_embed = aug_img_embed / (np.linalg.norm(aug_img_embed) + 1e-12)
                            category_features.append(aug_img_embed)
                        # 清理临时文件
                        if os.path.exists(aug_path):
                            os.remove(aug_path)

            # --- Step 6. 类别特征聚合 ---
            if category_features:
                category_features = np.array(category_features)
                avg_feature = np.mean(category_features, axis=0)
                avg_feature = avg_feature / (np.linalg.norm(avg_feature) + 1e-12)
                image_kb[category] = avg_feature
                print(f"类别 {category} 图像特征维度: {avg_feature.shape}")
            else:
                print(f"警告: 类别 {category} 没有有效的图像特征")

        self.image_knowledge_codebook = image_kb
        return image_kb
    
    def build_text_knowledge_base(self, mllm_bot: MLLMBot, train_samples: Dict[str, List[str]]) -> Dict[str, np.ndarray]:
        """
        构建文本知识库
        
        Args:
            mllm_bot: MLLM模型
            train_samples: {category: [image_paths]} 训练样本
            
        Returns:
            Dict[str, np.ndarray]: {category: text_features}
        """
        print("构建文本知识库...")
        text_kb = {}
        
        for category, image_paths in tqdm(train_samples.items()):
            print(f"处理类别: {category}")
            
            # 生成类别描述
            description = self.generate_category_description(mllm_bot, category, image_paths)
            self.category_descriptions[category] = description
            
            # 提取文本特征
            try:
                text_feat = self.retrieval.extract_text_feat(description)
                text_kb[category] = text_feat
                print(f"类别 {category} 文本特征维度: {text_feat.shape}")
                print(f"描述: {description[:100]}...")
            except Exception as e:
                print(f"提取文本特征失败 {category}: {e}")
                continue
        
        self.text_knowledge_base = text_kb
        return text_kb
    
    def build_knowledge_base(self, mllm_bot: MLLMBot, train_samples: Dict[str, List[str]], codebook,
                           augmentation: bool = True, build_tree: bool = True) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], Dict[str, Dict]]:
        """
        构建完整知识库（包括全局知识库和树状知识库）
        
        Args:
            mllm_bot: MLLM模型
            train_samples: 训练样本
            augmentation: 是否进行数据增强
            build_tree: 是否构建树状知识库
            
        Returns:
            Tuple: (image_kb, text_kb, tree_kb)
        """
        print("开始构建知识库...")
        
        # 构建全局图像知识库和基于codebook的细粒度图像知识库
        image_kb_codebook = self.build_image_knowledge_base_codebook(train_samples, codebook)
        image_kb =  self.build_image_knowledge_base(train_samples, codebook)
        # # 构建全局文本知识库
        text_kb = {}
        # text_kb = self.build_text_knowledge_base(mllm_bot, train_samples)
        
        # 构建树状知识库
        tree_kb = {}
        # if build_tree:
        #     tree_kb = self.build_tree_knowledge_base(mllm_bot, train_samples)
        
        print("知识库构建完成!")
        # print(f"全局图像知识库包含 {len(image_kb)} 个类别")
        # print(f"全局文本知识库包含 {len(text_kb)} 个类别")
        # if build_tree:
        #     print(f"树状知识库包含 {len(tree_kb)} 个类别")
        
        return image_kb, text_kb, image_kb_codebook
    
    def save_knowledge_base(self, save_dir: str):
        """
        保存知识库到文件（包括全局知识库和树状知识库）
        
        Args:
            save_dir: 保存目录
        """
        os.makedirs(save_dir, exist_ok=True)
        
        # 保存图像知识库
        image_kb_path = os.path.join(save_dir, "image_knowledge_base.json")
        image_kb_to_save = {cat: feat.tolist() for cat, feat in self.image_knowledge_base.items()}
        dump_json(image_kb_path, image_kb_to_save)
        
        image_kb_codebook_path = os.path.join(save_dir, "image_knowledge_codebook.json")
        image_kb_codebook_to_save = {cat: feat.tolist() for cat, feat in self.image_knowledge_codebook.items()}
        dump_json(image_kb_codebook_path, image_kb_codebook_to_save)
        # 保存全局文本知识库
        # text_kb_path = os.path.join(save_dir, "text_knowledge_base.json")
        # text_kb_to_save = {cat: feat.tolist() for cat, feat in self.text_knowledge_base.items()}
        # dump_json(text_kb_path, text_kb_to_save)
        
        # # 保存类别描述
        # desc_path = os.path.join(save_dir, "category_descriptions.json")
        # dump_json(desc_path, self.category_descriptions)
        
        # 保存树状知识库
        if self.tree_knowledge_base:
            tree_kb_path = os.path.join(save_dir, "tree_knowledge_base.json")
            tree_kb_to_save = self._serialize_tree_knowledge_base()
            dump_json(tree_kb_path, tree_kb_to_save)
        
        print(f"知识库已保存到: {save_dir}")
    
    def _serialize_tree_knowledge_base(self) -> Dict:
        """
        序列化树状知识库为可保存的格式
        
        Returns:
            Dict: 序列化后的树状知识库
        """
        serialized_tree = {}
        
        for category, tree_structure in self.tree_knowledge_base.items():
            serialized_tree[category] = self._serialize_tree_node(tree_structure["root"])
        
        return serialized_tree
    
    def _serialize_tree_node(self, node: Dict) -> Dict:
        """
        递归序列化树节点
        
        Args:
            node: 树节点
            
        Returns:
            Dict: 序列化后的节点
        """
        serialized_node = {}
        
        # 序列化全局特征
        if node.get("global_feature") is not None:
            serialized_node["global_feature"] = node["global_feature"].tolist()
        
        # 序列化子节点
        if "children" in node:
            serialized_children = {}
            for region_name, child_node in node["children"].items():
                serialized_children[region_name] = {
                    "region_name": child_node["region_name"],
                    "region_features": [feat.tolist() for feat in child_node["region_features"]],
                    "region_avg_feature": child_node["region_avg_feature"].tolist(),
                    "region_description": child_node["region_description"],
                    "children": self._serialize_tree_node(child_node)["children"] if child_node["children"] else {}
                }
            serialized_node["children"] = serialized_children
        
        return serialized_node
    
    def load_knowledge_base(self, load_dir: str):
        """
        从文件加载知识库（包括全局知识库和树状知识库）
        
        Args:
            load_dir: 加载目录
        """
        # 加载全局图像知识库
        image_kb_path = os.path.join(load_dir, "image_knowledge_base.json")
        if os.path.exists(image_kb_path):
            image_kb_data = load_json(image_kb_path)
            self.image_knowledge_base = {cat: np.array(feat) for cat, feat in image_kb_data[0].items()}
        
        image_kb_codebook_path = os.path.join(load_dir, "image_knowledge_codebook.json")
        if os.path.exists(image_kb_codebook_path):
            image_kb_codebook_data = load_json(image_kb_codebook_path)
            self.image_knowledge_codebook = {cat: np.array(feat) for cat, feat in image_kb_codebook_data[0].items()}

        # 加载全局文本知识库
        text_kb_path = os.path.join(load_dir, "text_knowledge_base.json")
        if os.path.exists(text_kb_path):
            text_kb_data = load_json(text_kb_path)
            self.text_knowledge_base = {cat: np.array(feat) for cat, feat in text_kb_data[0].items()}
        
        # 加载类别描述
        desc_path = os.path.join(load_dir, "category_descriptions.json")
        if os.path.exists(desc_path):
            self.category_descriptions = load_json(desc_path)
        
        # 加载树状知识库
        tree_kb_path = os.path.join(load_dir, "tree_knowledge_base.json")
        if os.path.exists(tree_kb_path):
            tree_kb_data = load_json(tree_kb_path)
            self.tree_knowledge_base = self._deserialize_tree_knowledge_base(tree_kb_data[0])
        
        print(f"知识库已从 {load_dir} 加载")
        if self.tree_knowledge_base:
            print(f"树状知识库包含 {len(self.tree_knowledge_base)} 个类别")
    
    def load_knowledge_codebook(self, load_dir: str):
        codebook_path = os.path.join(load_dir, "codebook.json")
        if os.path.exists(codebook_path):
            codebook = load_json(codebook_path)
            # 转换为: Dict[int, np.ndarray]
            self.codebook = {
                int(k): np.array(v, dtype=np.float32)
                for k, v in codebook[0].items()
            }


    def _deserialize_tree_knowledge_base(self, serialized_tree: Dict) -> Dict:
        """
        反序列化树状知识库
        
        Args:
            serialized_tree: 序列化后的树状知识库
            
        Returns:
            Dict: 反序列化后的树状知识库
        """
        tree_kb = {}
        
        for category, serialized_root in serialized_tree.items():
            tree_kb[category] = {
                "root": self._deserialize_tree_node(serialized_root)
            }
        
        return tree_kb
    
    def _deserialize_tree_node(self, serialized_node: Dict) -> Dict:
        """
        递归反序列化树节点
        
        Args:
            serialized_node: 序列化后的节点
            
        Returns:
            Dict: 反序列化后的节点
        """
        node = {}
        
        # 反序列化全局特征
        if "global_feature" in serialized_node:
            node["global_feature"] = np.array(serialized_node["global_feature"])
        
        # 反序列化子节点
        if "children" in serialized_node:
            node["children"] = {}
            for region_name, serialized_child in serialized_node["children"].items():
                node["children"][region_name] = {
                    "region_name": serialized_child["region_name"],
                    "region_features": [np.array(feat) for feat in serialized_child["region_features"]],
                    "region_avg_feature": np.array(serialized_child["region_avg_feature"]),
                    "region_description": serialized_child["region_description"],
                    "children": self._deserialize_tree_node(serialized_child)["children"] if serialized_child["children"] else {}
                }
        
        return node
    
    def image_retrieval(self, query_image_path: str, top_k: int = 5) -> List[Tuple[str, float]]:
        """
        图像检索
        
        Args:
            query_image_path: 查询图像路径
            top_k: 返回top-k结果
            
        Returns:
            List[Tuple[str, float]]: [(category, similarity_score), ...]
        """
        if not self.image_knowledge_base:
            raise ValueError("图像知识库为空，请先构建知识库")
        
        # 提取查询图像特征
        query_feat = self.retrieval.extract_image_feat(query_image_path)
        
        # 计算相似度
        similarities = []
        for category, feat in self.image_knowledge_base.items():
            sim = np.dot(query_feat, feat)  # 余弦相似度
            similarities.append((category, sim))
        
        # 排序并返回top-k
        similarities.sort(key=lambda x: x[1], reverse=True)
        return similarities[:top_k]
    
    def image_retrieval_codebook(self, query_image_path: str, top_k: int = 5) -> List[Tuple[str, float]]:
        """
        图像检索
        
        Args:
            query_image_path: 查询图像路径
            top_k: 返回top-k结果
            
        Returns:
            List[Tuple[str, float]]: [(category, similarity_score), ...]
        """
        if not self.image_knowledge_base:
            raise ValueError("图像知识库为空，请先构建知识库")
        
        # 提取查询图像特征 改用patch-level
        #==========new version==========
        # 1. 提取query图像的patch特征
        patch_feat = self.retrieval.extract_patch_features(query_image_path)
        if patch_feat is None or len(patch_feat) == 0:
            raise ValueError(f"无法提取patch特征: {query_image_path}")

        # 2. Codebook归一化
        if isinstance(self.codebook, dict):
            centers = np.stack(list(self.codebook.values()))  # [K, D]
        else:
            centers = np.array(self.codebook)

        # 3. 相似度与soft-assignment
        # tau = 0.07
        # sim = np.dot(patch_feat, centers.T)
        # weights = np.exp(sim / tau)
        # weights = weights / (np.sum(weights, axis=1, keepdims=True) + 1e-8)

        # # 4. 计算patch-level weighted embedding
        # weighted_patch_embeds = weights @ centers  # [N, D]
        # patch_weights = np.max(weights, axis=1, keepdims=True)
        # img_embed = (weighted_patch_embeds * patch_weights).sum(axis=0)
        # img_embed /= (np.sum(patch_weights) + 1e-8)
        # query_feat = img_embed / (np.linalg.norm(img_embed) + 1e-12)
        query_feat = self.caculate_image_feature_with_codebook(patch_feat)
        # 5. 与知识库比对
        similarities = [(category, np.dot(query_feat, feat)) for category, feat in self.image_knowledge_base.items()]
        similarities.sort(key=lambda x: x[1], reverse=True)
        return similarities[:top_k]
    
    def caculate_image_feature_with_codebook(self, patch_feat, tau = 0.07):
        if isinstance(self.codebook, dict):
            centers = np.stack(list(self.codebook.values()))  # [K, D]
        else:
            centers = np.array(self.codebook)
        sim = np.dot(patch_feat, centers.T)
        weights = np.exp(sim / tau)
        weights = weights / (np.sum(weights, axis=1, keepdims=True) + 1e-8)

        # 4. 计算patch-level weighted embedding
        weighted_patch_embeds = weights @ centers  # [N, D]
        patch_weights = np.max(weights, axis=1, keepdims=True)
        img_embed = (weighted_patch_embeds * patch_weights).sum(axis=0)
        img_embed /= (np.sum(patch_weights) + 1e-8)
        query_feat = img_embed / (np.linalg.norm(img_embed) + 1e-12)
        return query_feat

    def text_retrieval(self, query_text: str, top_k: int = 5) -> List[Tuple[str, float]]:
        """
        文本检索
        
        Args:
            query_text: 查询文本
            top_k: 返回top-k结果
            
        Returns:
            List[Tuple[str, float]]: [(category, similarity_score), ...]
        """
        if not self.text_knowledge_base:
            raise ValueError("文本知识库为空，请先构建知识库")
        
        # 提取查询文本特征
        query_feat = self.retrieval.extract_text_feat(query_text)
        
        # 计算相似度
        similarities = []
        for category, feat in self.text_knowledge_base.items():
            sim = np.dot(query_feat, feat)  # 余弦相似度
            similarities.append((category, sim))
        
        # 排序并返回top-k
        similarities.sort(key=lambda x: x[1], reverse=True)
        return similarities[:top_k]
    
    def tree_retrieval(self, query_image_path: str, top_k: int = 5, region_weight: float = 0.7) -> List[Tuple[str, float, Dict]]:
        """
        树状知识库检索
        
        Args:
            query_image_path: 查询图像路径
            top_k: 返回top-k结果
            region_weight: 区域特征权重（全局特征权重 = 1 - region_weight）
            
        Returns:
            List[Tuple[str, float, Dict]]: [(category, similarity_score, region_scores), ...]
        """
        if not self.tree_knowledge_base:
            raise ValueError("树状知识库为空，请先构建树状知识库")
        
        # 提取查询图像特征
        query_feat = self.retrieval.extract_image_feat(query_image_path)
        
        similarities = []
        
        for category, tree_structure in self.tree_knowledge_base.items():
            root_node = tree_structure["root"]
            
            # 计算全局相似度
            global_sim = 0.0
            if root_node.get("global_feature") is not None:
                global_sim = np.dot(query_feat, root_node["global_feature"])
            
            # 计算区域相似度
            region_scores = {}
            region_sims = []
            
            for region_name, region_node in root_node.get("children", {}).items():
                if region_node.get("region_avg_feature") is not None:
                    region_sim = np.dot(query_feat, region_node["region_avg_feature"])
                    region_scores[region_name] = region_sim
                    region_sims.append(region_sim)
            
            # 计算加权相似度
            if region_sims:
                avg_region_sim = np.mean(region_sims)
                weighted_sim = region_weight * avg_region_sim + (1 - region_weight) * global_sim
            else:
                weighted_sim = global_sim
            
            similarities.append((category, weighted_sim, region_scores))
        
        # 排序并返回top-k
        similarities.sort(key=lambda x: x[1], reverse=True)
        return similarities[:top_k]
    
    def hierarchical_retrieval(self, query_image_path: str, top_k: int = 5) -> List[Tuple[str, float, Dict]]:
        """
        分层检索：先进行全局检索，再进行区域检索
        
        Args:
            query_image_path: 查询图像路径
            top_k: 返回top-k结果
            
        Returns:
            List[Tuple[str, float, Dict]]: [(category, similarity_score, retrieval_info), ...]
        """
        # 1. 全局检索
        global_results = self.image_retrieval(query_image_path, top_k * 2)
        
        # 2. 树状检索
        tree_results = self.tree_retrieval(query_image_path, top_k * 2)
        
        # 3. 融合结果
        category_scores = {}
        
        # 添加全局检索结果
        for category, score in global_results:
            if category not in category_scores:
                category_scores[category] = {"global": score, "tree": 0.0, "regions": {}}
            else:
                category_scores[category]["global"] = score
        
        # 添加树状检索结果
        for category, score, region_scores in tree_results:
            if category not in category_scores:
                category_scores[category] = {"global": 0.0, "tree": score, "regions": region_scores}
            else:
                category_scores[category]["tree"] = score
                category_scores[category]["regions"] = region_scores
        
        # 4. 计算最终分数（全局和树状检索的加权平均）
        final_results = []
        for category, scores in category_scores.items():
            final_score = 0.6 * scores["global"] + 0.4 * scores["tree"]
            final_results.append((category, final_score, scores))
        
        # 排序并返回top-k
        final_results.sort(key=lambda x: x[1], reverse=True)
        return final_results[:top_k]
    
    def build_codebook(self, image_paths: List[str], num_clusters: int = 10) -> Dict[int, np.ndarray]:
        """
        生成图像知识库的 Codebook。

        Args:
            image_paths: 图像路径列表。
            num_clusters: 聚类的数量（即 codebook 的大小）。

        Returns:
            Dict[int, np.ndarray]: {cluster_id: cluster_center_embedding}
        """
        from sklearn.cluster import KMeans

        print("开始生成 Codebook")

        # 提取所有图像的 patch token 特征
        all_patch_features = []
        for img_paths in tqdm(image_paths, desc="building codebook"):
            for img_path in img_paths:
            # print(f'Processing image for codebook: {img_path}')
                # 提取图像的 patch token 特征
                # import inspect
                # cls = type(self.retrieval)
                # print("Class defined in:", inspect.getfile(cls))
                # print(f'sys.path:{sys.path}')
                patch_features = self.retrieval.extract_patch_features(img_path)
                all_patch_features.append(patch_features)
        # 合并所有 patch 特征
        all_patch_features = np.vstack(all_patch_features)
        print(f"提取的 patch 特征维度: {all_patch_features.shape}")

        # 使用 KMeans 聚类
        print("开始聚类")
        kmeans = KMeans(n_clusters=num_clusters, random_state=42)
        kmeans.fit(all_patch_features)

        # 获取聚类中心
        codebook = {i: center for i, center in enumerate(kmeans.cluster_centers_)}
        # print(f'codebook:{codebook}')
        print(f"Codebook 生成完成，包含 {len(codebook)} 个聚类中心")

        self.codebook = codebook
        return codebook

    def save_codebook(self, codebook, save_path):
        """
        保存生成的 Codebook。

        Args:
            codebook: 生成的 Codebook。
            save_path: 保存路径。
        """
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        codebook_to_save = {k: v.tolist() for k, v in codebook.items()}
        dump_json(save_path, codebook_to_save)
        print(f"Codebook 已保存到 {save_path}")
    

# 示例使用
if __name__ == "__main__":
    # 初始化
    builder = KnowledgeBaseBuilder()
    mllm_bot = MLLMBot(model_tag="Qwen2.5-VL-7B", model_name="Qwen2.5-VL-7B", device="cuda")
    
    # 示例训练样本
    train_samples = {
        "Chihuahua": ["path/to/chihuahua1.jpg", "path/to/chihuahua2.jpg"],
        "Shiba Inu": ["path/to/shiba1.jpg", "path/to/shiba2.jpg"]
    }
    
    # 构建知识库（包括全局知识库和树状知识库）
    image_kb, text_kb, tree_kb = builder.build_knowledge_base(mllm_bot, train_samples, build_tree=True)
    
    # 保存知识库
    builder.save_knowledge_base("./knowledge_base")
    
    # 测试检索功能
    query_image = "path/to/test_image.jpg"
    
    # 全局检索
    global_results = builder.image_retrieval(query_image, top_k=3)
    print("全局检索结果:", global_results)
    
    # 树状检索
    tree_results = builder.tree_retrieval(query_image, top_k=3)
    print("树状检索结果:", tree_results)
    
    # 分层检索
    hierarchical_results = builder.hierarchical_retrieval(query_image, top_k=3)
    print("分层检索结果:", hierarchical_results)
    
    print("知识库构建完成!")
