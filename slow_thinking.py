"""
慢思考模块
实现基于MLLM+CLIP的VQA+retrieval任务

功能：
1. 让MLLM承认能力不足，识别需要关注的细节区域
2. 提取关键区域特征
3. 生成结构化描述
4. 重新检索和最终推理
"""

import numpy as np
import torch
from PIL import Image
from typing import List, Tuple, Dict, Optional
import json
import re
from collections import Counter

from agents.mllm_bot import MLLMBot
from knowledge_base_builder import KnowledgeBaseBuilder
from fast_thinking import FastThinking
from utils.util import is_similar


class SlowThinking:
    """慢思考模块"""
    
    def __init__(self, mllm_bot: MLLMBot, knowledge_base_builder: KnowledgeBaseBuilder,
                 fast_thinking: FastThinking):
        """
        初始化慢思考模块
        
        Args:
            mllm_bot: MLLM模型
            knowledge_base_builder: 知识库构建器
            fast_thinking: 快思考模块
        """
        self.mllm_bot = mllm_bot
        self.kb_builder = knowledge_base_builder
        self.fast_thinking = fast_thinking
        # 尝试从配置中解析知识库保存目录（用于持续学习持久化）
        self._kb_save_dir = None
        if hasattr(self.kb_builder, 'cfg') and isinstance(self.kb_builder.cfg, dict):
            self._kb_save_dir = self.kb_builder.cfg.get('knowledge_base_dir')
        
    def analyze_difficulty(self, query_image_path: str, fast_result: Dict) -> Dict:
        """
        让MLLM分析图像分类的困难点
        
        Args:
            query_image_path: 查询图像路径
            fast_result: 快思考结果
            
        Returns:
            Dict: 包含困难点分析和需要关注的区域
        """
        image = Image.open(query_image_path).convert("RGB")
        
        # 构建分析提示
        """
        Current fast analysis results:
        - Image-based prediction: {fast_result.get('img_category', 'unknown')} (confidence: {fast_result.get('img_confidence', 0):.3f})
        - Text-based prediction: {fast_result.get('text_category', 'unknown')} (confidence: {fast_result.get('text_confidence', 0):.3f})
        """
        prompt = f"""You are an expert in fine-grained visual recognition. I need you to analyze why this image might be difficult to classify accurately.
        Please analyze:
        1. What specific visual characteristics make this image challenging to classify?
        2. What discriminative regions should I focus on to improve classification accuracy?
        3. What additional information would help distinguish this from similar categories?

        Respond in JSON format:
        {{
            "difficulty_reasons": ["reason1", "reason2", "reason3"],
            "key_regions": ["region1", "region2", "region3"],
            "additional_info_needed": "description of what additional information would help"
        }}"""
        
        reply, response = self.mllm_bot.describe_attribute(image, prompt)
        if isinstance(response, list):
            response = " ".join(response)
        
        # 提取JSON部分
        json_match = re.search(r'\{.*\}', response, re.DOTALL)
        if json_match:
            json_str = json_match.group()
            analysis = json.loads(json_str)
        else:
            # 如果无法解析JSON，使用默认值
            analysis = {
                "difficulty_reasons": ["Unable to parse response"],
                "key_regions": ["overall appearance", "distinctive features"],
                "additional_info_needed": "More detailed visual analysis needed"
            }
        
        return analysis
    
    def extract_key_regions(self, query_image_path: str, key_regions: List[str]) -> List[str]:
        """
        基于MLLM识别的关键区域提取特征描述
        
        Args:
            query_image_path: 查询图像路径
            key_regions: 关键区域列表
            
        Returns:
            List[str]: 区域特征描述列表
        """
        image = Image.open(query_image_path).convert("RGB")
        region_descriptions = []
        
        # for region in key_regions:
        #     prompt = f"""Focus on the {region} in this image and provide a detailed description of its visual characteristics that would help distinguish this object from similar categories.
        #     Be specific about:
        #     - Color, texture, and patterns
        #     - Shape and size    
        #     - Unique or distinctive features
        #     - Any variations or special characteristics

        #     Provide a concise but informative description."""
            
        #     reply, description = self.mllm_bot.describe_attribute(image, prompt)
        #     if isinstance(description, list):
        #         description = " ".join(description)
        #     region_descriptions.append(description)
        prompt = f"""Focus on the {key_regions} of dog in the image and provide a detailed description of its visual characteristics that would help distinguish this object from similar categories.
            Be specific about:
            - Color, texture, and patterns
            - Shape and size    
            - Unique or distinctive features
            - Any variations or special characteristics

            Provide a concise but informative description."""
            
        reply, description = self.mllm_bot.describe_attribute(image, prompt)
        if isinstance(description, list):
            description = " ".join(description)
        region_descriptions.append(description)
        
        return region_descriptions
    
    def generate_structured_description(self, query_image_path: str, 
                                      region_descriptions: List[str],
                                      key_regions: List[str],
                                      difficulty_analysis: Dict) -> str:
        """
        生成结构化的图像描述
        
        Args:
            query_image_path: 查询图像路径
            region_descriptions: 区域描述列表
            key_regions: 关键区域列表
            difficulty_analysis: 困难点分析
            
        Returns:
            str: 结构化描述
        """
        image = Image.open(query_image_path).convert("RGB")
        
        # 构建区域信息
        region_info = "\n".join([f"**{region}**: {desc}" for region, desc in zip(key_regions, region_descriptions)])
        
        prompt = f"""Based on the detailed analysis of this image, generate a comprehensive and discriminative description that captures the key visual characteristics for fine-grained classification.
        Region-specific descriptions:
        {region_info}

        Please provide a structured description that:
        1. Summarizes the overall appearance
        2. Highlights distinctive features from each key region
        3. Emphasizes characteristics that differentiate this from similar categories
        4. Is concise but informative for classification

        Format the output as a clear, structured description suitable for visual recognition."""
        
        reply, description = self.mllm_bot.describe_attribute(image, prompt)
        if isinstance(description, list):
            description = " ".join(description)
        return description
    
    def enhanced_retrieval(self, query_image_path: str, structured_description: str, 
                          top_k: int = 5) -> List[Tuple[str, float]]:
        """
        使用增强的图像描述进行检索
        
        Args:
            query_image_path: 查询图像路径
            structured_description: 结构化描述
            top_k: 返回top-k结果
            
        Returns:
            List[Tuple[str, float]]: 检索结果
        """
        try:
            # 提取图像特征
            img_feat = self.kb_builder.retrieval.extract_image_feat(query_image_path)
            
            # 提取文本特征
            text_feat = self.kb_builder.retrieval.extract_text_feat(structured_description)
            
            # 融合特征
            if self.kb_builder.retrieval.fusion_method == "concat":
                query_feat = np.concatenate([img_feat, text_feat])
            elif self.kb_builder.retrieval.fusion_method == "average":
                query_feat = (img_feat + text_feat) / 2
            elif self.kb_builder.retrieval.fusion_method == "weighted":
                alpha = 0.7
                query_feat = alpha * text_feat + (1 - alpha) * img_feat
            else:
                query_feat = img_feat  # 默认使用图像特征
            
            # 归一化
            norm = np.linalg.norm(query_feat) + 1e-12
            query_feat = query_feat / norm
            
            # 与知识库比较
            similarities = []
            for category, feat in self.kb_builder.image_knowledge_base.items():
                sim = np.dot(query_feat, feat)
                similarities.append((category, sim))
            
            # 排序并返回top-k
            similarities.sort(key=lambda x: x[1], reverse=True)
            return similarities[:top_k]
        except Exception as e:
            print(f"增强检索失败: {e}")
            return []
    
    def multi_modal_retrieval(self, query_image_path: str, structured_description: str,
                             top_k: int = 5) -> List[Tuple[str, float]]:
        """
        多模态检索：结合图像-图像和图像-文本检索
        
        Args:
            query_image_path: 查询图像路径
            structured_description: 结构化描述
            top_k: 返回top-k结果
            
        Returns:
            List[Tuple[str, float]]: 检索结果
        """
        # 1. 图像-图像检索
        img_img_results = self.kb_builder.image_retrieval(query_image_path, top_k)
        
        # 2. 文本-图像检索（使用结构化描述）
        text_feat = self.kb_builder.retrieval.extract_text_feat(structured_description)
        # img_feat = self.kb_builder.retrieval.extract_image_feat(query_image_path)
        # # 得到patch token
        # patch_feat = self.kb_builder.retrieval.extract_patch_features(query_image_path)
        # img_feat = self.kb_builder.caculate_image_feature_with_codebook(patch_feat)
        # visual_proj_matrix = self.kb_builder.retrieval.clip_model.visual_projection.weight.T.detach().cpu().numpy()
        # img_feat = img_feat @ visual_proj_matrix
        text_img_similarities = []
        for category, text_feat in self.kb_builder.image_knowledge_base.items():
            sim = np.dot(text_feat, text_feat)
            text_img_similarities.append((category, sim))
        text_img_similarities.sort(key=lambda x: x[1], reverse=True)
        img_text_results = text_img_similarities[:top_k]
        
        # 3. 文本-文本检索（使用结构化描述）
        # text_feat = self.kb_builder.retrieval.extract_text_feat(structured_description)
        text_text_similarities = []
        for category, text_kb_feat in self.kb_builder.text_knowledge_base.items():
            sim = np.dot(text_feat, text_kb_feat)
            text_text_similarities.append((category, sim))
        text_text_similarities.sort(key=lambda x: x[1], reverse=True)
        text_text_results = text_text_similarities[:top_k]
        
        # 4. 融合三种检索结果
        all_candidates = {}
        
        # 收集所有候选类别
        for category, score in img_img_results:
            all_candidates[category] = all_candidates.get(category, []) + [score * 0.4]  # 图像-图像权重
        
        for category, score in img_text_results:
            all_candidates[category] = all_candidates.get(category, []) + [score * 0.3]  # 图像-文本权重
        
        for category, score in text_text_results:
            all_candidates[category] = all_candidates.get(category, []) + [score * 0.3]  # 文本-文本权重
        
        # 计算融合分数（取最大值）
        fused_results = []
        for category, scores in all_candidates.items():
            fused_score = max(scores)  # 使用最大值策略
            fused_results.append((category, fused_score))
        
        # 排序并返回top-k
        fused_results.sort(key=lambda x: x[1], reverse=True)
        return fused_results[:top_k]
    
    def final_reasoning(self, query_image_path: str, enhanced_results: List[Tuple[str, float]],
                       structured_description: str) -> Tuple[str, float]:
        """
        最终推理：让MLLM基于检索结果进行最终分类
        
        Args:
            query_image_path: 查询图像路径
            enhanced_results: 增强检索结果
            structured_description: 结构化描述
            top_k: 候选数量
            
        Returns:
            Tuple[str, float]: (最终预测类别, 置信度)
        """
        image = Image.open(query_image_path).convert("RGB")
        
        # 构建候选类别列表
        candidates_text = ""
        for i, (category, score) in enumerate(enhanced_results):
            candidates_text += f"{i+1}. {category} (similarity: {score:.4f})\n"
        
        prompt = f"""You are an expert in fine-grained visual recognition. Based on the detailed visual analysis and similarity search results, determine the most accurate category for this image.

        Structured description of the image:
        {structured_description}

        Top candidate categories from similarity search:
        {candidates_text}

        Please analyze the image carefully and consider:
        1. The detailed visual characteristics described above
        2. The similarity scores to each candidate category
        3. The distinctive features that differentiate between similar categories
        4. The consistency between visual evidence and similarity rankings
        5. Any unique or unusual characteristics that might affect classification

        Pay special attention to:
        - Breed-specific features (size, shape, color patterns, facial structure)
        - Distinguishing characteristics that separate similar breeds
        - Overall confidence in the visual evidence

        Provide your final prediction in JSON format:
        {{
            "predicted_category": "exact category name",
            "confidence": 0.0-1.0,
            "reasoning": "detailed explanation of your decision process and key evidence",
            "key_features": "main visual features supporting your decision",
            "uncertainty_factors": "any factors that make this classification uncertain"
        }}"""
        
        try:
            reply, response = self.mllm_bot.describe_attribute(image, prompt)
            if isinstance(response, list):
                response = " ".join(response)
            
            # 解析JSON响应
            try:
                json_match = re.search(r'\{.*\}', response, re.DOTALL)
                if json_match:
                    json_str = json_match.group()
                    result = json.loads(json_str)
                    predicted_category = result.get("predicted_category", "unknown")
                    confidence = float(result.get("confidence", 0.5))
                    reasoning = result.get("reasoning", "No reasoning provided")
                    key_features = result.get("key_features", "No key features identified")
                    uncertainty_factors = result.get("uncertainty_factors", "No uncertainty factors")
                    
                    # 增强推理信息
                    enhanced_reasoning = f"{reasoning} | Key Features: {key_features} | Uncertainty: {uncertainty_factors}"
                else:
                    # 如果无法解析JSON，使用最高相似度的候选
                    predicted_category = enhanced_results[0][0] if enhanced_results else "unknown"
                    confidence = enhanced_results[0][1] if enhanced_results else 0.0
                    reasoning = "JSON parsing failed, using top similarity result"
                    enhanced_reasoning = reasoning
            except (json.JSONDecodeError, ValueError):
                predicted_category = enhanced_results[0][0] if enhanced_results else "unknown"
                confidence = enhanced_results[0][1] if enhanced_results else 0.0
                reasoning = "JSON parsing failed, using top similarity result"
                enhanced_reasoning = reasoning
            
            return predicted_category, confidence, enhanced_reasoning
        except Exception as e:
            print(f"最终推理失败: {e}")
            # 返回最高相似度的候选
            if enhanced_results:
                return enhanced_results[0][0], enhanced_results[0][1], f"Reasoning failed: {str(e)}"
            else:
                return "unknown", 0.0, f"Reasoning failed: {str(e)}"

    def final_reasoning_simple(self, query_image_path: str, fast_result: Dict,
                               enhanced_results: List[Tuple[str, float]], top_k: int = 5) -> Tuple[str, float, str]:
        """
        - 将 fast_result 的预测（融合Top-1）与 enhanced_results（Top-K）一起提供给 MLLM
        - 让 MLLM 结合图片与候选分数，选择“最可能子类”；
        - 若都不合适，允许给出新的类别。

        Args:
            query_image_path: 查询图像路径
            fast_result: 快思考结果字典（需包含 fused_top1 与 fused_results 可选）
            enhanced_results: 慢思考检索得到的候选 [(cat, score), ...]
            top_k: 传入给 MLLM 的增强候选个数

        Returns:
            Tuple[str, float, str]: (最终预测类别, 置信度, 推理/信息)
        """
        image = Image.open(query_image_path).convert("RGB")

        # 收集候选：fast 融合Top-1 + 慢思考Top-K
        candidates = []
        fast_top1 = fast_result.get("fused_top1") or fast_result.get("predicted_category")
        if isinstance(fast_top1, str) and len(fast_top1) > 0:
            candidates.append((fast_top1, float(fast_result.get("fused_top1_prob", 1.0))))

        for cat, score in (enhanced_results or [])[:max(0, top_k)]:
            candidates.append((str(cat), float(score)))

        # 去重并按分数降序
        dedup = {}
        for cat, sc in candidates:
            if cat not in dedup or sc > dedup[cat]:
                dedup[cat] = sc
        merged = sorted([(c, s) for c, s in dedup.items()], key=lambda x: x[1], reverse=True)

        # 组织候选展示文本
        candidate_text = ""
        for i, (cat, sc) in enumerate(merged, start=1):
            candidate_text += f"{i}. {cat} (score: {sc:.4f})\n"

        prompt = f"""You are an expert in fine-grained visual recognition. Look at the image and pick the most likely subclass in{candidate_text},
        Return ONLY a JSON object with the following fields:
        {{
        "predicted_category": "exact category name",
        "confidence": 0.0-1.0,
        "reasoning": "very brief rationale"
        }}"""

        try:
            reply, response = self.mllm_bot.describe_attribute(image, prompt)
            if isinstance(response, list):
                response = " ".join(response)

            try:
                json_match = re.search(r'\{.*\}', response, re.DOTALL)
                if json_match:
                    json_str = json_match.group()
                    result = json.loads(json_str)
                    predicted_category = result.get("predicted_category", "unknown")
                    confidence = float(result.get("confidence", 0.5))
                    reasoning = result.get("reasoning", "no rationale")
                    info = f"{reasoning}"
                else:
                    # 解析失败：回退到分数最高的候选
                    fallback = merged[0][0] if merged else (fast_top1 or "unknown")
                    predicted_category = fallback
                    confidence = float(merged[0][1]) if merged else 0.5
                    info = "JSON parsing failed; fallback to top candidate"
            except (json.JSONDecodeError, ValueError):
                fallback = merged[0][0] if merged else (fast_top1 or "unknown")
                predicted_category = fallback
                confidence = float(merged[0][1]) if merged else 0.5
                info = "JSON parsing failed; fallback to top candidate"

            return predicted_category, confidence, info

        except Exception as e:
            print(f"final_reasoning_simple failed: {e}")
            fallback = merged[0][0] if merged else (fast_top1 or "unknown")
            conf = float(merged[0][1]) if merged else 0.0
            return fallback, conf, f"final_reasoning_simple exception: {str(e)}"
    
    def slow_thinking_pipeline(self, query_image_path: str, fast_result: Dict, 
                             top_k: int = 5) -> Dict:
        """
        慢思考完整流程
        
        Args:
            query_image_path: 查询图像路径
            fast_result: 快思考结果
            top_k: 检索top-k结果
            
        Returns:
            Dict: 包含最终预测结果和详细分析
        """
        print(f"开始慢思考流程，查询图像: {query_image_path}")
        
        # 1. 分析困难点
        difficulty_analysis = self.analyze_difficulty(query_image_path, fast_result)
        print(f"步骤1:困难点分析: {difficulty_analysis}")
        
        # 2. 提取关键区域特征
        key_regions = difficulty_analysis.get("key_regions", ["overall appearance"])
        print(f'key_regions:{key_regions}')
        region_descriptions = self.extract_key_regions(query_image_path, key_regions)
        print(f"步骤2:区域描述: {region_descriptions}")
        
        # 3. 生成结构化描述
        structured_description = self.generate_structured_description(
            query_image_path, region_descriptions, key_regions, {}
        )
        print(f"步骤3: 结构化描述: {structured_description}...")
        
        # 4. 多模态检索
        enhanced_results = self.multi_modal_retrieval(query_image_path, structured_description, top_k)
        print(f"步骤4:多模态检索结果: {enhanced_results}")
        
        # 如果多模态检索失败，使用增强检索作为fallback
        if not enhanced_results:
            enhanced_results = self.enhanced_retrieval(query_image_path, structured_description, top_k)
            print(f"增强检索结果: {enhanced_results}")
        
        # 5. 最终推理
        print("步骤5: 最终推理...")
        predicted_category, confidence, reasoning = self.final_reasoning(
            query_image_path, enhanced_results, structured_description
        )

        print(f"最终预测: {predicted_category} (置信度: {confidence:.4f})")
        print(f"推理过程: {reasoning}")

        # 6. 统计更新 + 持续学习：基于最终预测进行自适应更新
        # 置信标准：慢思考置信度>=0.75 或 增强检索Top1>=0.70，或与快思考高度一致
        enhanced_top1_score = float((enhanced_results or [("", 0.0)])[0][1]) if enhanced_results else 0.0
        fused_top1_prob = float(fast_result.get("fused_top1_prob", 0.0))
        fused_margin = float(fast_result.get("fused_margin", 0.0))
        fused_top1 = str(fast_result.get("fused_top1", "unknown"))
        fast_slow_consistent = is_similar(fused_top1, predicted_category, threshold=0.5)
        is_confident_for_stats = (
            float(confidence) >= 0.75 or
            enhanced_top1_score >= 0.70 or
            (fused_top1_prob >= 0.80 and fused_margin >= 0.12) or
            fast_slow_consistent
        )
        try:
            # 若可确信正确：m,n 均+1；否则仅 n+1
            self.fast_thinking.update_stats(predicted_category, is_confident_for_stats)
        except Exception as e_stats:
            print(f"更新category_stats失败: {e_stats}")

        # 仅当预测到具体类别名时进行更新
        if isinstance(predicted_category, str) and len(predicted_category) > 0 and predicted_category.lower() != 'unknown':
            # 组装持续学习的辅助信号（用于自适应权重）
            fast = fast_result or {}
            fused_prob = float(fast.get('fused_top1_prob', 0.5))
            fused_margin = float(fast.get('fused_margin', 0.1))
            fast_slow_consistent = is_similar(predicted_category, fast.get('fused_top1', 'unknown'), threshold=0.5)

            # 估计 LCB：如 fast 模块提供了 lcb_map 可直接取；否则不给该信号
            lcb_map = fast.get('lcb_map', {}) or {}
            lcb_value = float(lcb_map.get(predicted_category, 0.5)) if isinstance(lcb_map, dict) else 0.5

            # 估计候选排名（越靠前越可信）
            rank_fast = None
            rank_enh = None
            if isinstance(fast.get('fused_results'), list):
                for idx, (cat, _) in enumerate(fast['fused_results'][:5]):
                    if is_similar(cat, predicted_category, threshold=0.5):
                        rank_fast = idx
                        break
            if isinstance(enhanced_results, list):
                for idx, (cat, _) in enumerate(enhanced_results[:5]):
                    if is_similar(cat, predicted_category, threshold=0.5):
                        rank_enh = idx
                        break

            signals = {
                'lcb': lcb_value,
                'fast_slow_consistent': fast_slow_consistent,
                'fused_top1_prob': fused_prob,
                'fused_margin': fused_margin,
                'rank_in_fast_topk': rank_fast,
                'rank_in_enhanced_topk': rank_enh
            }

            self.kb_builder.incremental_update(
                category=predicted_category,
                image_path=query_image_path,
                structured_description=structured_description,
                key_regions=key_regions,
                confidence=float(confidence),
                mllm_bot=self.mllm_bot,
                save_dir=self._kb_save_dir,
                signals=signals
            )
            print(f"已对知识库进行增量更新: 类别={predicted_category}, 置信度={confidence:.4f}, signals={signals}")
        else:
            print("跳过增量更新：预测类别未知或为空")
        # except Exception as e:
        #     print(f"增量更新失败: {e}")
        
        result = {
            "predicted_category": predicted_category,
            "confidence": confidence,
            "reasoning": reasoning,
            "difficulty_analysis": difficulty_analysis,
            "key_regions": key_regions,
            "region_descriptions": region_descriptions,
            "structured_description": structured_description,
            "enhanced_results": enhanced_results,
            "fast_result": fast_result
        }
        
        return result
    
    def slow_thinking_pipeline2(self, query_image_path: str, fast_result: Dict, 
                               top_k: int = 5) -> Dict:
        """
        慢思考流程2：基于快思考top-k候选进行选择
        
        核心思路：
        1. 从快思考的fused_results中提取top-k候选类别
        2. 让MLLM根据图像从这些候选中选择最可能的类别
        3. 对选择的类别进行COT推理和描述
        4. 更新知识库
        
        Args:
            query_image_path: 查询图像路径
            fast_result: 快思考结果
            top_k: 候选类别数量
            
        Returns:
            Dict: 包含最终预测结果和详细分析
        """
        # 1. 提取快思考的top-k候选类别
        top_k_category = fast_result.get('top_k_category', [])
        # 获取top-k候选类别和对应的概率
        top_k_candidates = top_k_category
        candidate_names = [name for name in top_k_candidates]
        
        print(f"步骤1: 快思考候选类别: {candidate_names}")
        
        # 2. 让MLLM从候选中选择最可能的类别
        print("步骤2: 让MLLM从候选中选择最佳类别")
        selected_category = self._select_from_candidates(
            query_image_path, candidate_names
        )
        print(f'selected_category:{selected_category}')
        # 3. 对选择的类别进行详细的COT描述
        print("步骤3: 对选择类别进行详细COT描述")
        detailed_description = self._generate_detailed_cot_description(
            query_image_path, selected_category
        )
        print(f"详细描述: {detailed_description}")
        
        # 4. 基于选择的类别进行知识库更新
        # self._update_knowledge_based_on_selection(
        #     selected_category, query_image_path, detailed_description, 
        #     fast_result, confidence=0.1
        # )
        
        # # 5. 统计更新
        # print("步骤5: 更新统计信息")
        # self._update_stats_for_selection(
        #     selected_category, fast_result
        # )
        
        result = {
            "predicted_category": selected_category,
            "detailed_description": detailed_description,
            "candidate_categories": candidate_names,
            "selection_method": "mllm_from_candidates",
            "fast_result": fast_result
        }
        
        print(f"慢思考流程2完成: {selected_category}")
        return result
    

    def slow_thinking_pipeline3(self, query_image_path, fast_result,
                                top_k = 5,update_codebook = True) -> Dict:

        import torch
        import numpy as np
        from PIL import Image
        import json
        import re
        from collections import Counter
        
        
        # 1. 分析困难点
        # difficulty_analysis = self.analyze_difficulty(query_image_path, fast_result)
        # print(f"步骤1:困难点分析: {difficulty_analysis}")
        
        # # 2. 提取关键区域特征
        # key_regions = difficulty_analysis.get("key_regions", ["overall appearance"])
        key_regions = ["overall appearance", "Head shape", "Color patterns", "Ear shape/positions", "Tail curl/position", "Fur texture", "Body proportion", "Muzzle length/shape"]
        region_descriptions = self.extract_key_regions(query_image_path, key_regions)
        print(f"步骤2:区域描述: {region_descriptions}")
        
        # 3. 生成结构化描述
        structured_description = self.generate_structured_description(
            query_image_path, region_descriptions, key_regions, {}
        )
        print(f"步骤3: 结构化描述: {structured_description}")
        
        # 4. 多模态检索
        enhanced_results = self.multi_modal_retrieval(query_image_path, structured_description, top_k)
        print(f"步骤4:多模态检索结果: {enhanced_results}")
        predicted_category = enhanced_results[0][0]
        confidence = enhanced_results[0][1]  # 使用检索得分作为置信度
        print("步骤5: 最终推理...")
        predicted_category, confidence, reasoning = self.final_reasoning(
            query_image_path, enhanced_results, structured_description
        )
        
        # 提取查询图像的patch特征
        query_patch_features = self.kb_builder.retrieval.extract_patch_features(query_image_path)
        
        # 获取codebook中心
        codebook_centers = np.array([center for center in self.kb_builder.codebook.values()])
        
        # 计算每个patch与codebook中心的相似度
        # 归一化
        query_patch_norm = query_patch_features / (np.linalg.norm(query_patch_features, axis=1, keepdims=True) + 1e-12)
        codebook_norm = codebook_centers / (np.linalg.norm(codebook_centers, axis=1, keepdims=True) + 1e-12)
        
        # 计算相似度矩阵: (N, K)
        similarity_matrix = query_patch_norm @ codebook_norm.T
        
        # 为每个patch找到最匹配的cluster
        best_matches = np.argmax(similarity_matrix, axis=1)  # (N,)
        best_scores = np.max(similarity_matrix, axis=1)  # (N,)
        
        # 统计每个cluster被匹配的次数和平均分数
        cluster_counts = Counter(best_matches)
        codebook_matches = []
        for cluster_id, count in cluster_counts.most_common():
            mask = (best_matches == cluster_id)
            avg_score = np.mean(best_scores[mask])
            codebook_matches.append({
                "cluster_id": int(cluster_id),
                "count": count,
                "weight": avg_score
            })
        
        print(f"   匹配到 {len(codebook_matches)} 个clusters")
        
        # 更新策略：基于置信度动态调整更新率
        update_rate = 0.03  # 更新率
        
        for match in codebook_matches[:5]:  # 只更新top-5匹配的clusters
            cluster_id = match["cluster_id"]
            weight = match["weight"]
            
            if cluster_id in self.kb_builder.codebook:
                old_center = self.kb_builder.codebook[cluster_id]
                
                # 计算属于该cluster的patch的平均特征
                mask = (best_matches == cluster_id)
                cluster_patches = query_patch_features[mask]
                
                if len(cluster_patches) > 0:
                    new_feature = np.mean(cluster_patches, axis=0)
                    
                    # 平滑更新: new = (1-α) * old + α * new
                    updated_center = (1 - update_rate * weight) * old_center + \
                                        (update_rate * weight) * new_feature
                    
                    # L2归一化
                    updated_center = updated_center / (np.linalg.norm(updated_center) + 1e-12)
                    
                    self.kb_builder.codebook[cluster_id] = updated_center

        # 再根据置信度赋予权重更新图像知识库(更新幅度要小)
        print("\n📍 Step 7: 更新图像知识库...")
        if predicted_category in self.kb_builder.image_knowledge_base:
            # 提取查询图像特征
            query_img_feat = self.kb_builder.retrieval.extract_image_feat(query_image_path)
            query_img_feat = query_img_feat / (np.linalg.norm(query_img_feat) + 1e-12)
            
            # 获取当前知识库中该类别的特征
            old_img_feat = self.kb_builder.image_knowledge_base[predicted_category]
            
            # 基于置信度的动态更新率（比codebook更小）
            if confidence >= 0.70:
                img_update_rate = 0.01 * confidence  # 更小的更新率
                
                # 平滑更新图像知识库: new = (1-β) * old + β * new
                updated_img_feat = (1 - img_update_rate) * old_img_feat + img_update_rate * query_img_feat
                
                # L2归一化
                updated_img_feat = updated_img_feat / (np.linalg.norm(updated_img_feat) + 1e-12)
                
                # 更新知识库
                self.kb_builder.image_knowledge_base[predicted_category] = updated_img_feat
                
                print(f"   ✅ 图像知识库已更新: {predicted_category} (rate={img_update_rate:.4f})")
            else:
                print(f"   ⏭️ 跳过图像知识库更新 (confidence={confidence:.3f}, threshold=0.70)")
        
        print(f"\n✅ 慢思考流程3完成: {predicted_category}")

        return {
            "predicted_category": predicted_category,
            "confidence": confidence,
        }

    def slow_thinking_pipeline4(self, query_image_path, fast_result,
                                top_k = 5,update_codebook = True) -> Dict:

        import torch
        import numpy as np
        from PIL import Image
        import json
        import re
        from collections import Counter
        
        fast_topk = fast_result.get('top_k_category', [])
        key_regions = ["overall appearance", "Head shape", "Color patterns", "Ear shape/positions", "Tail curl/position", "Fur texture", "Body proportion", "Muzzle length/shape"]
        region_descriptions = self.extract_key_regions(query_image_path, key_regions)
        print(f"步骤1:区域描述: {region_descriptions}")
        
        # 3. 生成结构化描述
        structured_description = self.generate_structured_description(
            query_image_path, region_descriptions, key_regions, {}
        )
        print(f"步骤: 结构化描述: {structured_description}")
        
        # 4. 多模态检索
        enhanced_results = self.multi_modal_retrieval(query_image_path, structured_description, top_k)
        print(f"步骤4:多模态检索predicted_category: {enhanced_results}")
        predicted_category = enhanced_results[0][0]
        confidence = enhanced_results[0][1]  # 使用检索得分作为置信度
        
        predicted_category, confidence, reasoning = self.final_reasoning(
            query_image_path, enhanced_results, structured_description
        )
        print(f"最终推理predicted_category:{predicted_category}")
        
        # 6. 统计更新 + 持续学习：基于最终预测进行自适应更新 置信标准：慢思考置信度>=0.75 或 增强检索Top1>=0.70，或与快思考高度一致
        enhanced_top1_score = float((enhanced_results or [("", 0.0)])[0][1]) if enhanced_results else 0.0
        fused_top1_prob = float(fast_result.get("fused_top1_prob", 0.0))
        fused_margin = float(fast_result.get("fused_margin", 0.0))
        fused_top1 = str(fast_result.get("fused_top1", "unknown"))
        fast_slow_consistent = is_similar(fused_top1, predicted_category, threshold=0.5)
        is_confident_for_stats = (
            float(confidence) >= 0.75 or
            enhanced_top1_score >= 0.70 or
            (fused_top1_prob >= 0.80 and fused_margin >= 0.12) or
            fast_slow_consistent
        )
        # 若可确信正确：m,n 均+1；否则仅 n+1
        self.fast_thinking.update_stats(predicted_category, is_confident_for_stats)

        return {
            "predicted_category": predicted_category,
            "confidence": confidence,
        }

    def _select_from_candidates(self, image_path: str, candidates: List[str]) -> Tuple[str, float, str]:
        """
        让MLLM从候选类别中选择最可能的类别
        
        Args:
            image_path: 图像路径
            candidates: 候选类别列表
            probabilities: 对应的概率列表
            
        Returns:
            Tuple[str, float, str]: (选择的类别, 置信度, 推理过程)
        """
        # # 构建候选列表字符串
        # candidate_list = "\n".join([f"{i+1}. {cat} (快思考概率: {prob:.4f})" 
        #                            for i, (cat, prob) in enumerate(zip(candidates, probabilities))])
        
        prompt = f"""You are an expert in fine-grained visual recognition. I will show you an image and a list of candidate categories, which is most likely to contain the correct label.
        The candidate categories are:{candidates}, The answer only requires the specific category name.
        """

        # 调用MLLM进行选择
        image = Image.open(image_path).convert('RGB')
        _, reply = self.mllm_bot.describe_attribute(image, prompt)
        response_text = reply[0] if isinstance(reply, list) else reply
        print(f'response_text:{response_text}')
        selected_category = response_text
        # 解析MLLM的回复
        # selected_category, confidence, reasoning = self._parse_selection_response(
        #     response_text, candidates
        # )
        
        return selected_category
    
    def _parse_selection_response(self, response: str, candidates: List[str]) -> Tuple[str, float, str]:
        """
        解析MLLM的选择回复
        
        Args:
            response: MLLM回复文本
            candidates: 候选类别列表
            
        Returns:
            Tuple[str, float, str]: (选择的类别, 置信度, 推理过程)
        """
        try:
            lines = response.split('\n')
            selected_category = None
            confidence = 0.5
            reasoning = ""
            
            for line in lines:
                line = line.strip()
                if line.startswith('SELECTED_CATEGORY:'):
                    selected_category = line.split(':', 1)[1].strip()
                elif line.startswith('CONFIDENCE:'):
                    try:
                        confidence = float(line.split(':', 1)[1].strip())
                        confidence = max(0.0, min(1.0, confidence))  # 限制在[0,1]范围
                    except:
                        confidence = 0.5
                elif line.startswith('REASONING:'):
                    reasoning = line.split(':', 1)[1].strip()
            
            # 如果解析失败，尝试模糊匹配
            if not selected_category:
                for candidate in candidates:
                    if candidate.lower() in response.lower():
                        selected_category = candidate
                        break
            
            # 如果仍然没有找到，使用第一个候选
            if not selected_category:
                selected_category = candidates[0]
                confidence = 0.3
                reasoning = "无法解析MLLM回复，使用默认选择"
            
            return selected_category, confidence, reasoning
            
        except Exception as e:
            print(f"解析选择回复失败: {e}")
            return candidates[0], 0.3, f"解析失败: {str(e)}"
    
    def _generate_detailed_cot_description(self, image_path: str, selected_category: str) -> str:
        """
        为选择的类别生成详细的COT描述
        
        Args:
            image_path: 图像路径
            selected_category: 选择的类别
            initial_reasoning: 初始推理过程
            
        Returns:
            str: 详细的结构化描述
        """
        prompt = f"""
        You are an expert in fine-grained visual recognition.
        You have determined that this image most likely belongs to the category: "{selected_category}".
        Now, describe this image in a structured and machine-readable way, focusing on *visual evidence* that supports this classification.

        Your goal is to produce a knowledge entry that will be stored in a fine-grained visual knowledge base.

        Please output the analysis using the following structure (strictly follow the format, do not add extra commentary):

        <Overall_Characteristics>
        - Appearance: [brief but precise summary of overall look and posture]
        - Body_Proportion: [relative size, shape, or build]
        - Color_Pattern: [dominant colors, distribution, and texture patterns]

        <Key_Discriminative_Features>
        - Morphology: [distinct anatomical traits specific to {selected_category}]
        - Differentiating_Cues: [features that help distinguish it from visually similar categories]

        <Fine_Grained_Details>
        - Local_Regions: [notable parts such as head, tail, fur texture, eyes, ears, etc.]
        - Micro_Patterns: [fine textures, subtle markings, or feature arrangements]

        Each bullet should be concise (≤ 25 words) but precise and factual, focusing only on visible traits.
        Avoid general or redundant statements.
        """


        image = Image.open(image_path).convert('RGB')
        _, reply= self.mllm_bot.describe_attribute(image, prompt)
        return reply[0] if isinstance(reply, list) else reply
    
    def _update_knowledge_based_on_selection(self, selected_category: str, image_path: str, detailed_description: str, fast_result: Dict, confidence: float) -> None:
        """
        基于选择结果更新知识库
        
        Args:
            selected_category: 选择的类别
            image_path: 图像路径
            detailed_description: 详细描述
            fast_result: 快思考结果
            confidence: 选择置信度
        """
        # 组装更新信号
        signals = {
            'selection_confidence': confidence,
            'fast_top1_prob': float(fast_result.get('fused_top1_prob', 0.0)),
            'fast_margin': float(fast_result.get('fused_margin', 0.0)),
            'is_from_candidates': True
        }
        
        # 执行知识库更新
        self.kb_builder.incremental_update_static(
            category=selected_category,
            image_path=image_path,
            structured_description=detailed_description,
            confidence=confidence,
            save_dir=self._kb_save_dir,
        )
        print(f"已基于选择结果更新知识库: {selected_category}")
        
    def _update_stats_for_selection(self, selected_category: str, fast_result: Dict) -> None:
        """
        为选择结果更新统计信息
        
        Args:
            selected_category: 选择的类别
            fast_result: 快思考结果
        """
        # 判断是否可信：选择置信度高 或 与快思考top1一致
        fast_top1 = fast_result.get('fused_top1', '')
        is_consistent = is_similar(selected_category, fast_top1, threshold=0.5)
        
        # 更新统计
        self.fast_thinking.update_stats(selected_category, is_consistent)
        print(f"统计更新: {selected_category}")
    
    def _fallback_slow_thinking(self, query_image_path: str, fast_result: Dict, 
                               top_k: int) -> Dict:
        """
        当快思考未提供候选时的回退处理
        
        Args:
            query_image_path: 查询图像路径
            fast_result: 快思考结果
            top_k: 检索top-k结果
            
        Returns:
            Dict: 回退处理结果
        """
        print("快思考未提供候选，使用原始慢思考流程...")
        return self.slow_thinking_pipeline(query_image_path, fast_result, top_k)
    
    def batch_slow_thinking(self, query_image_paths: List[str], fast_results: List[Dict], 
                           top_k: int = 5) -> List[Dict]:
        """
        批量慢思考处理
        
        Args:
            query_image_paths: 查询图像路径列表
            fast_results: 对应的快思考结果列表
            top_k: 检索top-k结果
            
        Returns:
            List[Dict]: 每个图像的慢思考结果
        """
        results = []
        for img_path, fast_result in zip(query_image_paths, fast_results):
            try:
                result = self.slow_thinking_pipeline(img_path, fast_result, top_k)
                results.append(result)
            except Exception as e:
                print(f"慢思考处理失败 {img_path}: {e}")
                results.append({
                    "predicted_category": "error",
                    "confidence": 0.0,
                    "reasoning": f"Processing failed: {str(e)}",
                    "error": str(e)
                })
        return results


# 示例使用
if __name__ == "__main__":
    # 初始化组件
    mllm_bot = MLLMBot(model_tag="Qwen2.5-VL-7B", model_name="Qwen2.5-VL-7B", device="cuda")
    kb_builder = KnowledgeBaseBuilder()
    kb_builder.load_knowledge_base("./knowledge_base")
    
    fast_thinking = FastThinking(kb_builder)
    slow_thinking = SlowThinking(mllm_bot, kb_builder, fast_thinking)
    
    # 测试慢思考
    query_image = "path/to/test_image.jpg"
    fast_result = fast_thinking.fast_thinking_pipeline(query_image)
    
    if fast_result["need_slow_thinking"]:
        slow_result = slow_thinking.slow_thinking_pipeline(query_image, fast_result)
        print("慢思考结果:")
        print(json.dumps(slow_result, indent=2, ensure_ascii=False))
    else:
        print("快思考结果足够，无需慢思考")
