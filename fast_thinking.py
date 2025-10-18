"""
快思考模块
实现基于CLIP的双模态检索和触发器机制

功能：
1. 图像-图像检索
2. 图像-文本检索  
3. 触发器机制判断是否需要慢思考
4. 结果融合和归一化
"""

import numpy as np
import torch
from typing import List, Tuple, Dict, Optional
from collections import Counter, defaultdict
import json
import os
import math

from knowledge_base_builder import KnowledgeBaseBuilder
from utils.util import is_similar


class FastThinking:
    """快思考模块"""
    
    def __init__(self, knowledge_base_builder: KnowledgeBaseBuilder, 
                 confidence_threshold: float = 0.8,
                 similarity_threshold: float = 0.7,
                 # 这两个值调过了，应该是最优区间
                 fusion_weight: float = 0.05,
                 softmax_temp: float = 0.07,
                 #====
                 fused_conf_threshold: float = 0.6,
                 fused_margin_threshold: float = 0.12,
                 per_modality_conf_threshold: float = 0.5,
                 consider_topk_overlap: bool = True,
                 topk_for_overlap: int = 3,
                 # LCB动态阈值参数
                 lcb_eta: float = 1.0,  # LCB公式中的η参数
                 lcb_alpha: float = 0.1,  # LCB公式中的α参数
                 lcb_epsilon: float = 1e-6,  # 避免除零的小常数
                 lcb_tau: float = 0.5,  # LCB阈值τ
                 #====
                 stats_file: str = "/data/yjx/MLLM/Try_dynamic/experiments/dog120/knowledge_base/stats.json",  # 统计量存储文件
                 # 先验平滑（避免冷启动LCB过度保守）
                 prior_strength: float = 5.0,
                 prior_p: float = 0.5):
        """
        初始化快思考模块
        
        Args:
            knowledge_base_builder: 知识库构建器
            confidence_threshold: 置信度阈值，超过此值直接返回结果
            similarity_threshold: 相似度阈值，用于判断两个模态结果是否一致
            lcb_eta: LCB公式中的η参数，控制置信区间宽度
            lcb_alpha: LCB公式中的α参数，控制标准差影响
            lcb_epsilon: 避免除零的小常数
            lcb_tau: LCB阈值τ，超过此值直接采用检索结果
            stats_file: 统计量存储文件路径
        """
        self.kb_builder = knowledge_base_builder
        self.confidence_threshold = confidence_threshold
        self.similarity_threshold = similarity_threshold
        self.fusion_weight = fusion_weight
        # 温度越小，分布越尖锐；对Top-1更友好
        self.softmax_temp = max(1e-6, softmax_temp)
        # 触发器增强参数
        self.fused_conf_threshold = fused_conf_threshold
        self.fused_margin_threshold = fused_margin_threshold
        self.per_modality_conf_threshold = per_modality_conf_threshold
        self.consider_topk_overlap = consider_topk_overlap
        self.topk_for_overlap = max(1, topk_for_overlap)
        
        # LCB动态阈值参数
        self.lcb_eta = lcb_eta
        self.lcb_alpha = lcb_alpha
        self.lcb_epsilon = lcb_epsilon
        self.lcb_tau = lcb_tau
        self.stats_file = stats_file
        self.prior_strength = prior_strength
        self.prior_p = prior_p
        
        # 历史统计量，需要持久化存储
        self.category_stats = defaultdict(lambda: {"n": 0, "m": 0})  # n: 检索命中次数, m: 预测正确次数
        self.total_predictions = 0  # 系统总预测次数
        
        # 加载历史统计量
        self.load_stats()
    
    def load_stats(self):
        """加载历史统计量"""
        try:
            if os.path.exists(self.stats_file):
                with open(self.stats_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    self.category_stats = defaultdict(lambda: {"n": 0, "m": 0}, data.get("category_stats", {}))
                    self.total_predictions = data.get("total_predictions", 0)
                print(f"已加载历史统计量: {self.total_predictions} 次预测")
            else:
                print("未找到历史统计量文件，将从头开始")
        except Exception as e:
            print(f"加载统计量失败: {e}")
            self.category_stats = defaultdict(lambda: {"n": 0, "m": 0})
            self.total_predictions = 0
    
    def save_stats(self):
        """保存统计量到文件"""
        try:
            data = {
                "category_stats": dict(self.category_stats),
                "total_predictions": self.total_predictions
            }
            with open(self.stats_file, 'w', encoding='utf-8') as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
        except Exception as e:
            print(f"保存统计量失败: {e}")
    
    def calculate_lcb(self, category: str, confidence_scores: List[float]) -> float:
        """
        计算类别的LCB (Lower Confidence Bound)
        
        Args:
            category: 类别名称
            confidence_scores: 当前检索结果的置信度分数列表
            
        Returns:
            float: LCB值
        """
        stats = self.category_stats[category]
        n_raw = stats["n"]  # 历史命中次数
        m_raw = stats["m"]  # 历史正确次数
        
        # Beta先验平滑，缓解冷启动保守：
        n = n_raw + self.prior_strength
        m = m_raw + self.prior_p * self.prior_strength
        p_hat = m / (n + self.lcb_epsilon)
        
        # 计算置信度标准差
        if len(confidence_scores) > 1:
            sigma_s = np.std(confidence_scores)
        else:
            sigma_s = 0.0
        
        # LCB公式: LCB = p̂ - η * sqrt(ln(N)/(2*n+1)) + α * σ_s
        if n_raw > 0:
            confidence_term = self.lcb_eta * math.sqrt(math.log(max(1, self.total_predictions)) / (2 * n + 1))
        else:
            confidence_term = self.lcb_eta * math.sqrt(math.log(max(1, self.total_predictions)))
        
        lcb = p_hat - confidence_term + self.lcb_alpha * sigma_s
        
        return max(0.0, min(1.0, lcb))  # 限制在[0,1]范围内
    
    def update_stats(self, category: str, is_correct: bool):
        """
        更新统计量
        
        Args:
            predicted_category: 预测的类别
            is_correct: 预测是否正确
            n 为命中次数， m为正确次数
        """
        self.category_stats[category]["n"] += 1
        if is_correct:
            self.category_stats[category]["m"] += 1
        
        self.total_predictions += 1
        
        self.save_stats()
    
    def get_category_accuracy(self, category: str) -> float:
        """获取类别的历史准确率"""
        stats = self.category_stats[category]
        if stats["n"] == 0:
            return 0.0
        return stats["m"] / stats["n"]
        
    def image_to_image_retrieval(self, query_image_path: str, top_k: int = 5, use_tree: bool = False) -> Tuple[str, float, List[Tuple[str, float]]]:
        """
        图像到图像检索
        
        Args:
            query_image_path: 查询图像路径
            top_k: 返回top-k结果
            use_tree: 是否使用树状知识库
            
        Returns:
            Tuple[str, float, List[Tuple[str, float]]]: (最佳匹配类别, 最高相似度, 所有结果)
        """
        results = self.kb_builder.image_retrieval(query_image_path, top_k)
        formatted_results = results
        
        if not formatted_results:
            return "unknown", 0.0, []
        
        best_category, best_score = formatted_results[0]
        return best_category, best_score, formatted_results
    
    def image_to_image_retrieval_codebook(self, query_image_path: str, top_k: int = 5, use_tree: bool = False) -> Tuple[str, float, List[Tuple[str, float]]]:
        """
        用codebook去检索
        """
        results = self.kb_builder.image_retrieval(query_image_path, top_k)
        formatted_results = results
        
        if not formatted_results:
            return "unknown", 0.0, []
        
        best_category, best_score = formatted_results[0]
        return best_category, best_score, formatted_results
    
    def image_to_text_retrieval(self, query_image_path: str, top_k: int = 5) -> Tuple[str, float, List[Tuple[str, float]]]:
        """
        图像到文本检索
        通过图像生成描述，然后检索文本知识库
        
        Args:
            query_image_path: 查询图像路径
            top_k: 返回top-k结果
            
        Returns:
            Tuple[str, float, List[Tuple[str, float]]]: (最佳匹配类别, 最高相似度, 所有结果)
        """
        # 使用CLIP提取图像特征，然后与文本知识库比较
        query_img_feat = self.kb_builder.retrieval.extract_image_feat(query_image_path)

        # 测试模态对齐了没
        # patch_feat = self.kb_builder.retrieval.extract_patch_features(query_image_path)
        # query_img_feat = self.kb_builder.caculate_image_feature_with_codebook(patch_feat)
        
        # 计算与文本知识库的相似度
        similarities = []
        for category, text_feat in self.kb_builder.text_knowledge_base.items():
            # 使用图像特征与文本特征计算相似度
            sim = np.dot(query_img_feat, text_feat)
            similarities.append((category, sim))
        
        # 排序并返回top-k
        similarities.sort(key=lambda x: x[1], reverse=True)
        results = similarities[:top_k]
        
        if not results:
            return "unknown", 0.0, []
        
        best_category, best_score = results[0]
        return best_category, best_score, results
    
    def image_to_text_retrieval_patch(self, query_image_path, top_k= 5):
        patch_feat = self.kb_builder.retrieval.extract_patch_features(query_image_path)
        img_feat = self.kb_builder.caculate_image_feature_with_codebook(patch_feat)
        visual_proj_matrix = self.kb_builder.retrieval.clip_model.visual_projection.weight.T.detach().cpu().numpy()
        img_feat = img_feat @ visual_proj_matrix
        img_text_similarities = []
        for category, text_feat in self.kb_builder.text_knowledge_base.items():
            sim = np.dot(img_feat, text_feat)
            img_text_similarities.append((category, sim))
        img_text_similarities.sort(key=lambda x: x[1], reverse=True)
        img_text_results = img_text_similarities[:top_k]
        best_category, best_score = img_text_results[0]
        return best_category, best_score, img_text_results
    

    def normalize_scores(self, img_results: List[Tuple[str, float]], 
                        text_results: List[Tuple[str, float]]) -> Tuple[Dict[str, float], Dict[str, float]]:
        """
        归一化两个模态的相似度分数
        
        Args:
            img_results: 图像检索结果
            text_results: 文本检索结果
            
        Returns:
            Tuple[Dict[str, float], Dict[str, float]]: (归一化图像分数, 归一化文本分数)
        """
        # 提取分数
        img_scores = [score for _, score in img_results]
        text_scores = [score for _, score in text_results]
        
        # 归一化到[0, 1]
        if img_scores:
            img_min, img_max = min(img_scores), max(img_scores)
            if img_max > img_min:
                img_scores = [(score - img_min) / (img_max - img_min) for score in img_scores]
            else:
                img_scores = [1.0] * len(img_scores)
        else:
            img_scores = []
        
        if text_scores:
            text_min, text_max = min(text_scores), max(text_scores)
            if text_max > text_min:
                text_scores = [(score - text_min) / (text_max - text_min) for score in text_scores]
            else:
                text_scores = [1.0] * len(text_scores)
        else:
            text_scores = []
        
        # 构建类别到分数的映射
        img_scores_dict = {category: score for (category, _), score in zip(img_results, img_scores)}
        text_scores_dict = {category: score for (category, _), score in zip(text_results, text_scores)}
        
        return img_scores_dict, text_scores_dict

    def _to_probs(self, results: List[Tuple[str, float]]) -> Dict[str, float]:
        """
        将相似度分数转换为概率（按类聚合后softmax）。
        """
        if not results:
            return {}
        # 先收集并聚合同类（取最大分数）
        class_to_score = {}
        for cname, score in results:
            if cname not in class_to_score:
                class_to_score[cname] = score
            else:
                class_to_score[cname] = max(class_to_score[cname], score)
        # 温度缩放softmax
        scores = np.array(list(class_to_score.values()), dtype=np.float32)
        scores = scores / self.softmax_temp
        # 数值稳定
        scores = scores - scores.max()
        exps = np.exp(scores)
        probs = exps / (exps.sum() + 1e-12)
        return {c: float(p) for c, p in zip(class_to_score.keys(), probs)}

    def _rrf(self, results: List[Tuple[str, float]], k: int = 60) -> Dict[str, float]:
        """
        Reciprocal Rank Fusion，对一个排序列表生成RRF分数。
        
        k: 常数，通常取60。
        """
        rrf = {}
        for rank, (cname, _) in enumerate(results, start=1):
            rrf[cname] = rrf.get(cname, 0.0) + 1.0 / (k + rank)
        return rrf
    
    def fuse_results(self, img_results: List[Tuple[str, float]], 
                    text_results: List[Tuple[str, float]], 
                    fusion_weight: Optional[float] = None) -> List[Tuple[str, float]]:
        """
        融合两个模态的检索结果
        
        Args:
            img_results: 图像检索结果
            text_results: 文本检索结果
            fusion_weight: 融合权重
            
        Returns:
            List[Tuple[str, float]]: 融合后的结果
        """
        # 使用概率融合 + RRF 融合，稳健性更好
        alpha = self.fusion_weight if fusion_weight is None else fusion_weight
        img_probs = self._to_probs(img_results)
        text_probs = self._to_probs(text_results)
        img_rrf = self._rrf(img_results)
        text_rrf = self._rrf(text_results)

        categories = set(img_probs.keys()) | set(text_probs.keys()) | set(img_rrf.keys()) | set(text_rrf.keys())
        fused = []
        for c in categories:
            p_img = img_probs.get(c, 0.0)
            p_txt = text_probs.get(c, 0.0)
            rrf_img = img_rrf.get(c, 0.0)
            rrf_txt = text_rrf.get(c, 0.0)
            # 概率融合（主）+ RRF 辅助
            score = alpha * p_img + (1 - alpha) * p_txt + 0.1 * (rrf_img + rrf_txt)
            fused.append((c, float(score)))
        fused.sort(key=lambda x: x[1], reverse=True)
        return fused
    
    def trigger_mechanism2(self,
                           fused_results: List[Tuple[str, float]],
                           fused_probs: np.ndarray,
                           topk_overlap: bool,
                           fused_top1_prob: Optional[float] = None,
                           fused_margin: Optional[float] = None,
                           name_soft_agree: bool = False) -> Tuple[bool, str, float, Dict[str, float]]:
        """
        基于 fused_topk 的 LCB 动态触发器：
        - 对 top-k 候选逐一计算 LCB
        - 选择 LCB 最高的类别作为预测
        - 若其 LCB 达到阈值(或 overlap 放宽)则跳过慢思考
        
        Returns:
            (need_slow_thinking, predicted_category, predicted_confidence, lcb_per_cat)
        """
        if not fused_results:
            return True, "conflict", 0.0, {}

        # 组织候选: 使用融合后的 softmax 概率作为当前轮置信来源
        cats = [c for c, _ in fused_results[:max(1, self.topk_for_overlap)]]
        probs = fused_probs[:len(cats)] if fused_probs is not None and fused_probs.size >= len(cats) else np.ones((len(cats),), dtype=np.float32) / max(1, len(cats))

        lcb_per_cat: Dict[str, float] = {}
        best_cat = cats[0]
        best_lcb = -1.0
        best_prob = float(probs[0])

        for c, p in zip(cats, probs):
            lcb = self.calculate_lcb(c, [float(p)])
            lcb_per_cat[c] = lcb
            if lcb > best_lcb:
                best_lcb = lcb
                best_cat = c
                best_prob = float(p)

        # print(f"LCB候选: {[(c, round(lcb_per_cat[c],4)) for c in cats]}; 选择: {best_cat} (LCB={best_lcb:.4f}, prob={best_prob:.4f})")

        # —— 早期接受：高置信+大margin，且一致性良好（避免全部进入慢思考）——
        p1 = float(probs[0]) if probs.size > 0 else (fused_top1_prob or 0.0)
        m1 = float(probs[0] - probs[1]) if probs.size > 1 else (fused_margin or p1)
        agree_flag = bool(topk_overlap or name_soft_agree)
        if p1 >= max(0.65, self.fused_conf_threshold) and (m1 >= max(0.10, self.fused_margin_threshold) or agree_flag):
            return False, cats[0], p1, lcb_per_cat

        # 冷启动放宽：历史n很少时不过度保守
        stats_best = self.category_stats[cats[0]]
        if stats_best["n"] < 3 and p1 >= 0.70:
            return False, cats[0], p1, lcb_per_cat

        # —— 基于LCB的接受 ——
        # A. LCB 达阈值 => 直接通过
        if best_lcb >= self.lcb_tau:
            return False, best_cat, best_prob, lcb_per_cat
        # B. 有 top-k 重叠，且 LCB 接近阈值，放宽接受
        if topk_overlap and best_lcb >= (self.lcb_tau * 0.9):
            return False, best_cat, best_prob, lcb_per_cat
        # C. 如果 top-1 概率较高且次高差距大，同时 LCB 接近阈值也接受
        margin = m1
        if best_cat == cats[0] and best_prob >= self.fused_conf_threshold and margin >= self.fused_margin_threshold and best_lcb >= (self.lcb_tau * 0.85):
            return False, best_cat, best_prob, lcb_per_cat

        # 其他情况进入慢思考
        return True, best_cat, best_prob, lcb_per_cat
    
    def trigger_mechanism(self,
                      img_category, text_category,
                      img_confidence, text_confidence,
                      fused_top1, fused_top1_prob, fused_margin,
                      topk_overlap, name_soft_agree,
                      confidence_scores=None):
        """
        Unified trigger mechanism based on combined certainty score.
        """
        # 1. 计算模态一致性（融合两个信号）
        semantic_agree = float(topk_overlap or name_soft_agree)
        hard_match = is_similar(img_category, text_category, threshold=self.similarity_threshold)
        consistency_score = 0.7 * semantic_agree + 0.3 * float(hard_match)

        # 2. 计算LCB（动态置信界）
        lcb_fused = self.calculate_lcb(fused_top1, confidence_scores)

        # 3. 综合决策分数（带权融合）
        decision_score = (
            0.4 * fused_top1_prob +
            0.2 * fused_margin +
            0.2 * consistency_score +
            0.2 * lcb_fused
        )

        print(f"[Trigger] {fused_top1}: p={fused_top1_prob:.3f}, margin={fused_margin:.3f}, "
            f"agree={consistency_score:.2f}, LCB={lcb_fused:.3f} -> Decision={decision_score:.3f}")

        # 4. 单阈值判断
        if decision_score >= self.trigger_threshold:
            print(f"✓ Fast-thinking accepted (score={decision_score:.3f} ≥ τ={self.trigger_threshold})")
            return False, fused_top1, fused_top1_prob
        else:
            print(f"✗ Entering slow-thinking (score={decision_score:.3f} < τ={self.trigger_threshold})")
            avg_conf = (img_confidence + text_confidence) / 2
            return True, "conflict", avg_conf
        
    def fast_thinking_pipeline(self, query_image_path: str, top_k: int = 5, use_tree: bool = False) -> Dict:
        """
        快思考完整流程（支持树状知识库）
        
        Args:
            query_image_path: 查询图像路径
            top_k: 检索top-k结果
            use_tree: 是否使用树状知识库
            
        Returns:
            Dict: 包含预测结果、置信度、是否需要慢思考等信息
        """
        # 1. 图像到图像检索
        img_category, img_confidence, img_results = self.image_to_image_retrieval(query_image_path, top_k, use_tree)
        print(f"图像检索结果: {img_category} (置信度: {img_confidence:.4f})")
        
        # 2. 图像到文本检索
        text_category, text_confidence, text_results = self.image_to_text_retrieval(query_image_path, top_k)
        print(f"文本检索结果: {text_category} (置信度: {text_confidence:.4f})")
        
        # 3. 融合结果（概率+RRF）判断是否调用MLLM
        fused_results = self.fuse_results(img_results, text_results)
        print(f"融合结果: {fused_results}")
        fused_top1 = fused_results[0][0] if fused_results else img_category
        # 计算融合的softmax概率与margin
        top_k_category = [s for s,_ in fused_results]
        fused_scores = np.array([s for _, s in fused_results], dtype=np.float32) if fused_results else np.array([1.0], dtype=np.float32)
        fused_scaled = fused_scores / self.softmax_temp
        fused_scaled = fused_scaled - fused_scaled.max()
        fused_exps = np.exp(fused_scaled)
        fused_probs = fused_exps / (fused_exps.sum() + 1e-12)
        # Top-1 概率，用于判断置信度是否足够高
        fused_top1_prob = float(fused_probs[0]) if fused_probs.size > 0 else 1.0
        # Top-1 与 Top-2 概率差距 → 衡量分类确定性
        fused_margin = float(fused_probs[0] - fused_probs[1]) if fused_probs.size > 1 else fused_top1_prob

        # 各模态的top-k类别集合与softmax置信度
        img_topk = [c for c, _ in img_results]
        text_topk = [c for c, _ in text_results]
        topk_overlap = any(c in text_topk for c in img_topk)
        print(f'topk_overlap: {topk_overlap}')
        # 名称软一致 语义一致性高意味着视觉和语言识别结果趋同，可降低动态阈值
        name_soft_agree = False
        for ci in img_topk:
            for ct in text_topk:
                if is_similar(ci, ct, threshold=self.similarity_threshold):
                    name_soft_agree = True
                    break
            if name_soft_agree:
                break
        # 模态的置信度计算
        img_probs = self._to_probs(img_results)
        text_probs = self._to_probs(text_results)
        img_confidence = float(max(img_probs.values())) if img_probs else 0.0
        text_confidence = float(max(text_probs.values())) if text_probs else 0.0
        
        # 4. 触发器机制（基于 fused_topk 的 LCB 动态阈值）
        need_slow_thinking, predicted_from_trigger, predicted_conf_from_trigger, lcb_map = self.trigger_mechanism2(
            fused_results=fused_results,
            fused_probs=fused_probs,
            topk_overlap=topk_overlap,
            fused_top1_prob=fused_top1_prob,
            fused_margin=fused_margin,
            name_soft_agree=name_soft_agree
        )

        
        predicted_fast = fused_top1
        
        
        result = {
            "need_slow_thinking": need_slow_thinking,
            "fused_top1": fused_top1,
            "predicted_fast": predicted_fast,
            "img_category": img_category,
            "text_category": text_category,
            "img_confidence": img_confidence,
            "text_confidence": text_confidence,
            "fused_results": fused_results,
            "fused_top1_prob": fused_top1_prob,
            "fused_margin": fused_margin,
            "topk_overlap": topk_overlap,
            "name_soft_agree": name_soft_agree,
            "img_results": img_results,
            "text_results": text_results,
            "top_k_category":top_k_category,
            "lcb_map": lcb_map,
            "lcb_tau": self.lcb_tau,
            "total_predictions": self.total_predictions,
            # 树状知识库相关信息
            "use_tree": use_tree,
            "tree_available": hasattr(self.kb_builder, 'tree_knowledge_base') and bool(self.kb_builder.tree_knowledge_base)
        }
        
        print(f"快思考结果: {predicted_fast} (置信度: {fused_top1_prob:.4f})")
        print(f"是否需要慢思考: {need_slow_thinking}")
        
        return result
    
    def trigger_mechanism3(self,
                       fused_results: List[Tuple[str, float]],
                       fused_probs: np.ndarray,
                       topk_overlap: bool,
                       fused_top1_prob: float,
                       fused_margin: float,
                       name_soft_agree: bool = False) -> Tuple[bool, str, float, Dict[str, float]]:
        """
        【优化版触发器】统一置信决策模型 (UCD)
        利用概率、margin、LCB、模态一致性融合为单一指标
        """
        if not fused_results:
            return True, "conflict", 0.0, {}

        cats = [c for c, _ in fused_results[:max(1, self.topk_for_overlap)]]
        probs = fused_probs[:len(cats)] if fused_probs is not None and fused_probs.size >= len(cats) else np.ones((len(cats),), dtype=np.float32)/len(cats)
        
        lcb_per_cat = {c: self.calculate_lcb(c, [float(p)]) for c, p in zip(cats, probs)}
        best_cat = max(lcb_per_cat, key=lcb_per_cat.get)
        best_lcb = lcb_per_cat[best_cat]
        best_prob = float(probs[cats.index(best_cat)])

        # 跨模态一致性评分
        agreement_score = 1.0 if topk_overlap else 0.5 if name_soft_agree else 0.0

        # 冷启动修正
        if self.category_stats[best_cat]["n"] < 3:
            best_lcb += 0.05

        # 统一置信融合
        confidence_score = (
            self.alpha * fused_top1_prob +
            self.beta * fused_margin +
            self.gamma * best_lcb +
            self.delta * agreement_score
        )

        # 简洁触发判定
        need_slow = confidence_score < self.trigger_threshold

        print(f"[UCD Trigger] cat={best_cat}, score={confidence_score:.4f}, lcb={best_lcb:.4f}, "
            f"p={fused_top1_prob:.4f}, m={fused_margin:.4f}, agree={agreement_score:.2f}, "
            f"trigger={'✅' if need_slow else '❌'}")

        return need_slow, best_cat, best_prob, lcb_per_cat
    
    def batch_fast_thinking(self, query_image_paths: List[str], top_k: int = 5) -> List[Dict]:
        """
        批量快思考处理
        
        Args:
            query_image_paths: 查询图像路径列表
            top_k: 检索top-k结果
            
        Returns:
            List[Dict]: 每个图像的快思考结果
        """
        results = []
        for img_path in query_image_paths:
            try:
                result = self.fast_thinking_pipeline(img_path, top_k)
                results.append(result)
            except Exception as e:
                print(f"处理图像失败 {img_path}: {e}")
                results.append({
                    "predicted_category": "error",
                    "confidence": 0.0,
                    "need_slow_thinking": True,
                    "error": str(e)
                })
        return results
    
    def provide_feedback(self, predicted_category: str, ground_truth: str, 
                        is_slow_thinking_result: bool = False):
        """
        提供预测结果的反馈，用于更新统计量
        
        Args:
            predicted_category: 预测的类别
            ground_truth: 真实标签
            is_slow_thinking_result: 是否为慢思考的结果
        """
        # 判断预测是否正确
        is_correct = predicted_category == ground_truth
        
        # 更新统计量
        self.update_stats(predicted_category, is_correct)
        
        print(f"反馈更新: {predicted_category} -> {ground_truth} ({'正确' if is_correct else '错误'})")
        print(f"类别 {predicted_category} 准确率: {self.get_category_accuracy(predicted_category):.4f}")
        
        # 保存统计量
        self.save_stats()
    
    def get_stats_summary(self) -> Dict:
        """获取统计量摘要"""
        summary = {
            "total_predictions": self.total_predictions,
            "category_stats": {},
            "overall_accuracy": 0.0
        }
        
        total_correct = 0
        total_predictions = 0
        
        for category, stats in self.category_stats.items():
            accuracy = self.get_category_accuracy(category)
            summary["category_stats"][category] = {
                "n": stats["n"],
                "m": stats["m"],
                "accuracy": accuracy
            }
            total_correct += stats["m"]
            total_predictions += stats["n"]
        
        if total_predictions > 0:
            summary["overall_accuracy"] = total_correct / total_predictions
        
        return summary
    
    def reset_stats(self):
        """重置所有统计量"""
        self.category_stats = defaultdict(lambda: {"n": 0, "m": 0})
        self.total_predictions = 0
        self.save_stats()
        print("统计量已重置")


# 示例使用
if __name__ == "__main__":
    # 初始化知识库构建器
    kb_builder = KnowledgeBaseBuilder()
    
    # 加载知识库
    kb_builder.load_knowledge_base("./knowledge_base")
    
    # 初始化快思考模块（使用LCB动态阈值）
    fast_thinking = FastThinking(
        kb_builder,
        lcb_eta=1.0,      # LCB公式中的η参数
        lcb_alpha=0.1,     # LCB公式中的α参数
        lcb_tau=0.5,       # LCB阈值τ
        stats_file="lcb_stats.json"
    )
    
    # 测试单张图像
    query_image = "path/to/test_image.jpg"
    result = fast_thinking.fast_thinking_pipeline(query_image)
    
    print("快思考结果:")
    print(json.dumps(result, indent=2, ensure_ascii=False))
    
    # 提供反馈（假设真实标签为"cat"）
    ground_truth = "cat"
    fast_thinking.provide_feedback(result["predicted_category"], ground_truth)
    
    # 获取统计量摘要
    stats_summary = fast_thinking.get_stats_summary()
    print("\n统计量摘要:")
    print(json.dumps(stats_summary, indent=2, ensure_ascii=False))
