"""
Router模块 - 完整版（无skip策略）
所有错题都生成增强版本
"""

from typing import Dict, List, Tuple
from dataclasses import dataclass
from enum import Enum


# ==================== InScore等级定义 ====================

class InScoreLevel(Enum):
    PERFECT = "perfect"
    HIGHLY_CONSISTENT = "highly_consistent"
    CONSISTENT = "consistent"
    MILD_CONFLICT = "mild_conflict"
    MODERATE_CONFLICT = "moderate_conflict"
    HIGH_CONFLICT = "high_conflict"
    EXTREME_CONFLICT = "extreme_conflict"


@dataclass
class RouterDecision:
    """Router决策结果"""
    sample_id: str
    task: str
    inscore_analysis: Dict
    error_analysis: Dict
    interpretation: Dict
    strategy: Dict


# ==================== InScore分析器 ====================

class InScoreAnalyzer:
    """InScore分析器 - 客观量化图文一致性"""

    THRESHOLDS = {
        InScoreLevel.PERFECT.value: 0.1,
        InScoreLevel.HIGHLY_CONSISTENT.value: 0.2,
        InScoreLevel.CONSISTENT.value: 0.35,
        InScoreLevel.MILD_CONFLICT.value: 0.5,
        InScoreLevel.MODERATE_CONFLICT.value: 0.65,
        InScoreLevel.HIGH_CONFLICT.value: 0.8
    }

    @classmethod
    def categorize(cls, inscore_value: float) -> Dict:
        """
        将InScore值分类到等级
        """
        if inscore_value < cls.THRESHOLDS[InScoreLevel.PERFECT.value]:
            level = InScoreLevel.PERFECT.value
            description = "图像和文本传达完全一致的情感"
        elif inscore_value < cls.THRESHOLDS[InScoreLevel.HIGHLY_CONSISTENT.value]:
            level = InScoreLevel.HIGHLY_CONSISTENT.value
            description = "图像和文本传达高度一致的情感"
        elif inscore_value < cls.THRESHOLDS[InScoreLevel.CONSISTENT.value]:
            level = InScoreLevel.CONSISTENT.value
            description = "图像和文本传达基本一致的情感"
        elif inscore_value < cls.THRESHOLDS[InScoreLevel.MILD_CONFLICT.value]:
            level = InScoreLevel.MILD_CONFLICT.value
            description = "图像和文本存在一定程度的不一致"
        elif inscore_value < cls.THRESHOLDS[InScoreLevel.MODERATE_CONFLICT.value]:
            level = InScoreLevel.MODERATE_CONFLICT.value
            description = "图像和文本存在明显的情感冲突"
        elif inscore_value < cls.THRESHOLDS[InScoreLevel.HIGH_CONFLICT.value]:
            level = InScoreLevel.HIGH_CONFLICT.value
            description = "图像和文本传达强烈对立的情感"
        else:
            level = InScoreLevel.EXTREME_CONFLICT.value
            description = "图像和文本传达极端对立的情感"

        return {
            "level": level,
            "value": inscore_value,
            "description": description
        }


# ==================== 错误原因分析器 ====================

class ErrorCauseAnalyzer:
    """分析模型为什么预测错误"""

    @classmethod
    def analyze(cls, diagnosis: Dict) -> Dict:
        """
        分析错误原因

        前提：VLM已经预测正确（joint == true_label）
        """
        true_label = diagnosis['true_label']
        model_pred = diagnosis['model_prediction']
        soft_labels = diagnosis.get('soft_labels', {})

        # 获取各模态预测
        joint = soft_labels.get('joint_modality', {})
        vlm_pred = joint.get('predicted_class', true_label)

        # 检查VLM是否正确
        if vlm_pred != true_label:
            return {
                "error": "VLM_DISAGREES_WITH_GROUND_TRUTH",
                "message": f"VLM预测{vlm_pred}，但true_label是{true_label}，样本可能有问题",
                "action": "SKIP_THIS_SAMPLE"
            }

        # VLM正确，分析原模型为什么错
        img = soft_labels.get('image_modality', {})
        txt = soft_labels.get('text_modality', {})

        img_pred = img.get('predicted_class', 0)
        txt_pred = txt.get('predicted_class', 0)

        # 找出误导模态
        misleading_modalities = []

        if img_pred != true_label:
            misleading_modalities.append("image")

        if txt_pred != true_label:
            misleading_modalities.append("text")

        # 分析原模型被谁误导
        if model_pred == img_pred and img_pred != true_label:
            dominant_misleading = "image"
            reasoning = f"原模型被图像误导：图像预测{img_pred}，导致模型也预测{model_pred}"

        elif model_pred == txt_pred and txt_pred != true_label:
            dominant_misleading = "text"
            reasoning = f"原模型被文本误导：文本预测{txt_pred}，导致模型也预测{model_pred}"

        elif len(misleading_modalities) == 0:
            # 图文都对，但模型错了
            dominant_misleading = "weak_features"
            reasoning = "图文都正确，但特征不够明显，模型没学会识别这种模式"

        else:
            dominant_misleading = "both"
            reasoning = "原模型被图文共同误导"

        return {
            "error_cause": f"{dominant_misleading}_misleading",
            "reasoning": reasoning,
            "misleading_modalities": misleading_modalities,
            "dominant_misleading": dominant_misleading,
            "vlm_correct": True,
            "suggestion": f"增强所有模态的{diagnosis['true_label_name']}特征"
        }


# ==================== 策略决策器 ====================

class StrategyDecider:
    """策略决策器 - 决定如何生成增强样本"""

    @classmethod
    def decide(cls, task, error_analysis, true_label, true_label_name,
               misleading_modalities, inscore):
        """
        决定增强策略

        ✅ 核心原则：所有错题都生成增强版本，绝不skip！
        """

        # 如果VLM判断错误，才跳过
        if error_analysis.get('error') == 'VLM_DISAGREES_WITH_GROUND_TRUTH':
            return {
                "strategy_name": "skip",
                "reason": "VLM判断与ground truth不一致，样本可能有问题",
                "action": "DISCARD"
            }

        # 根据任务选择策略
        if task == "motivational":
            return cls._decide_motivational_strategy(
                true_label, true_label_name, misleading_modalities, inscore
            )

        elif task == "sarcastic":
            return cls._decide_sarcastic_strategy(
                true_label, true_label_name, misleading_modalities, inscore
            )

        elif task == "offensive":
            return cls._decide_offensive_strategy(
                true_label, true_label_name, misleading_modalities, inscore
            )

        elif task == "humour":
            return cls._decide_humour_strategy(
                true_label, true_label_name, misleading_modalities, inscore
            )

        elif task == "overall_sentiment":
            return cls._decide_sentiment_strategy(
                true_label, true_label_name, misleading_modalities, inscore
            )

        # 默认策略
        else:
            return cls._default_strategy(true_label_name, inscore)

    # ==================== Motivational任务策略 ====================

    @staticmethod
    def _decide_motivational_strategy(true_label, true_label_name,
                                      misleading_modalities, inscore):
        """
        Motivational任务策略
        需要图文一致传达正能量或负能量
        """

        # True Label = motivational (1)
        if true_label == 1:

            # 图文冲突 - 需要修正
            if inscore > 0.35:

                if "image" in misleading_modalities and "text" not in misleading_modalities:
                    # 只有图像错误
                    return {
                        "strategy_name": "fix_image_to_motivational",
                        "goal": "修正图像，增强motivational特征",

                        "image_generation": {
                            "mode": "img2img_major",
                            "flux_config": {
                                "prompt": """
Transform to CLEARLY MOTIVATIONAL:
- Confident, determined facial expressions
- Upright, powerful body posture
- Bright, energetic lighting
- Positive, inspiring atmosphere
- Success-oriented visual cues

Keep same person(s) and scene, change emotion to motivational.
                                """,
                                "negative_prompt": "sad, depressed, defeated, tired, dark, gloomy, hopeless",
                                "strength": 0.7
                            }
                        },

                        "text_generation": {
                            "mode": "keep_or_enhance",
                            "instruction": "保持或轻微增强motivational语气"
                        },

                        "expected_outcome": {
                            "inscore": "< 0.2",
                            "target_prediction": 1
                        }
                    }

                elif "text" in misleading_modalities and "image" not in misleading_modalities:
                    # 只有文本错误
                    return {
                        "strategy_name": "fix_text_to_motivational",
                        "goal": "修正文本，增强motivational特征",

                        "image_generation": {
                            "mode": "img2img_minor",
                            "flux_config": {
                                "prompt": "Slightly enhance motivational expressions and atmosphere",
                                "strength": 0.3
                            }
                        },

                        "text_generation": {
                            "mode": "rewrite_to_motivational",
                            "instruction": "改写为明确的motivational内容"
                        },

                        "expected_outcome": {
                            "inscore": "< 0.2",
                            "target_prediction": 1
                        }
                    }

                else:
                    # 图文都有问题
                    return {
                        "strategy_name": "comprehensive_fix_motivational",
                        "goal": "全面修正图像和文本为motivational",

                        "image_generation": {
                            "mode": "img2img_major",
                            "flux_config": {
                                "prompt": "Transform to clearly motivational",
                                "negative_prompt": "sad, depressed, defeated",
                                "strength": 0.7
                            }
                        },

                        "text_generation": {
                            "mode": "rewrite_to_motivational",
                            "instruction": "完全改写为motivational内容"
                        },

                        "expected_outcome": {
                            "target_prediction": 1
                        }
                    }

            # ✅ 图文一致，但特征弱 - 增强特征
            else:
                return {
                    "strategy_name": "enhance_motivational_both",
                    "goal": "图文一致但特征弱，同时增强图像和文本的motivational特征",

                    "image_generation": {
                        "mode": "img2img_moderate",
                        "flux_config": {
                            "prompt": """
ENHANCE motivational features (keep same content):
- MORE confident, determined expressions
- MORE upright, powerful posture
- BRIGHTER, more energetic atmosphere
- STRONGER positive visual cues

Make motivational features MORE OBVIOUS.
                            """,
                            "strength": 0.5
                        }
                    },

                    "text_generation": {
                        "mode": "enhance_motivational",
                        "instruction": "保持原意，增强motivational语气和力度"
                    },

                    "expected_outcome": {
                        "target_prediction": 1
                    }
                }

        # True Label = not_motivational (0)
        else:

            # 图文冲突
            if inscore > 0.35:

                if "text" in misleading_modalities:
                    # 文本是positive，误导了模型
                    return {
                        "strategy_name": "fix_text_to_not_motivational",
                        "goal": "修正文本为negative/unmotivational",

                        "image_generation": {
                            "mode": "img2img_moderate",
                            "flux_config": {
                                "prompt": """
ENHANCE NOT MOTIVATIONAL features:
- Sad, tired, defeated expressions
- Slumped, weak posture
- Dark, gloomy atmosphere
- Hopeless, unmotivational mood
                                """,
                                "strength": 0.6
                            }
                        },

                        "text_generation": {
                            "mode": "rewrite_to_negative",
                            "instruction": "改写为negative/unmotivational内容"
                        },

                        "expected_outcome": {
                            "target_prediction": 0
                        }
                    }

                elif "image" in misleading_modalities:
                    # 图像是positive，误导了模型
                    return {
                        "strategy_name": "fix_image_to_not_motivational",
                        "goal": "修正图像为negative/unmotivational",

                        "image_generation": {
                            "mode": "img2img_major",
                            "flux_config": {
                                "prompt": "Transform to clearly NOT motivational: sad, defeated, unmotivational",
                                "negative_prompt": "happy, confident, determined, energetic, motivational",
                                "strength": 0.7
                            }
                        },

                        "expected_outcome": {
                            "target_prediction": 0
                        }
                    }

                else:
                    # 图文都需要修正
                    return {
                        "strategy_name": "comprehensive_fix_not_motivational",
                        "goal": "全面修正为not_motivational",

                        "image_generation": {
                            "mode": "img2img_major",
                            "flux_config": {
                                "prompt": "Transform to clearly NOT motivational",
                                "strength": 0.7
                            }
                        },

                        "text_generation": {
                            "mode": "rewrite_to_negative",
                            "instruction": "改写为negative内容"
                        },

                        "expected_outcome": {
                            "target_prediction": 0
                        }
                    }

            # ✅ 图文一致，但特征弱 - 增强特征
            else:
                return {
                    "strategy_name": "enhance_not_motivational_both",
                    "goal": "图文一致但特征弱，同时增强not_motivational特征",

                    "image_generation": {
                        "mode": "img2img_moderate",
                        "flux_config": {
                            "prompt": """
ENHANCE NOT MOTIVATIONAL features:
- MORE sad, defeated expressions
- MORE slumped, weak posture
- DARKER, gloomier atmosphere
- STRONGER unmotivational mood

Make NOT MOTIVATIONAL features MORE OBVIOUS.
                            """,
                            "negative_prompt": "happy, confident, energetic, motivational",
                            "strength": 0.5
                        }
                    },

                    "text_generation": {
                        "mode": "enhance_negative",
                        "instruction": "保持原意，增强negative/unmotivational语气"
                    },

                    "expected_outcome": {
                        "target_prediction": 0
                    }
                }

    # ==================== Sarcastic任务策略 ====================

    @staticmethod
    def _decide_sarcastic_strategy(true_label, true_label_name,
                                   misleading_modalities, inscore):
        """
        Sarcastic任务策略
        对比和冲突是核心特征
        """

        # True Label = sarcastic (1)
        if true_label == 1:

            # 图文对比强 - 这是好事
            if inscore > 0.5:
                # 但模型被误导了，降低难度
                return {
                    "strategy_name": "gradual_learning_sarcastic",
                    "goal": "保留对比，但降低难度，渐进学习",

                    "image_generation": {
                        "mode": "img2img_moderate",
                        "flux_config": {
                            "prompt": """
Maintain sarcastic contrast but make it CLEARER:
- Keep visual-text contrast
- Add subtle sarcastic visual cues (eye rolls, smirks)
- Enhance ironic elements
- Make the contrast MORE OBVIOUS but still sarcastic
                            """,
                            "strength": 0.4
                        }
                    },

                    "text_generation": {
                        "mode": "add_sarcastic_hints",
                        "instruction": "保持讽刺，但添加更明显的暗示"
                    },

                    "expected_outcome": {
                        "inscore": "0.3-0.5",
                        "target_prediction": 1
                    }
                }

            # ✅ 图文对比弱 - 需要增强对比
            else:
                return {
                    "strategy_name": "enhance_sarcastic_contrast",
                    "goal": "增强图文对比，突出讽刺",

                    "image_generation": {
                        "mode": "img2img_moderate",
                        "flux_config": {
                            "prompt": """
ENHANCE sarcastic contrast:
- Create stronger visual-text mismatch
- Add more obvious ironic expressions
- Emphasize the contradiction
- Make sarcasm MORE VISIBLE
                            """,
                            "strength": 0.5
                        }
                    },

                    "text_generation": {
                        "mode": "enhance_irony",
                        "instruction": "增强讽刺语气"
                    },

                    "expected_outcome": {
                        "inscore": "0.4-0.6",
                        "target_prediction": 1
                    }
                }

        # True Label = not_sarcastic (0)
        else:

            # 图文有冲突 - 需要消除
            if inscore > 0.35:
                return {
                    "strategy_name": "reduce_conflict_not_sarcastic",
                    "goal": "消除图文冲突，变成一致的非讽刺内容",

                    "image_generation": {
                        "mode": "img2img_major",
                        "flux_config": {
                            "prompt": """
Make image and text CONSISTENT (not sarcastic):
- Sincere, genuine expressions
- Remove any ironic elements
- Match image emotion to text directly
- NO contrast, NO sarcasm
                            """,
                            "strength": 0.6
                        }
                    },

                    "text_generation": {
                        "mode": "remove_irony",
                        "instruction": "去除任何讽刺语气，改为直白表达"
                    },

                    "expected_outcome": {
                        "inscore": "< 0.2",
                        "target_prediction": 0
                    }
                }

            # ✅ 图文一致，但特征弱
            else:
                return {
                    "strategy_name": "enhance_sincerity",
                    "goal": "增强真诚、非讽刺特征",

                    "image_generation": {
                        "mode": "img2img_moderate",
                        "flux_config": {
                            "prompt": """
ENHANCE sincere, genuine features:
- MORE honest, straightforward expressions
- REMOVE any hint of irony
- Make sincerity MORE OBVIOUS
                            """,
                            "strength": 0.5
                        }
                    },

                    "text_generation": {
                        "mode": "enhance_sincerity",
                        "instruction": "增强真诚、直白的表达"
                    },

                    "expected_outcome": {
                        "target_prediction": 0
                    }
                }

    # ==================== Humour任务策略 ====================

    @staticmethod
    def _decide_humour_strategy(true_label, true_label_name,
                               misleading_modalities, inscore):
        """
        Humour任务策略
        需要夸张、对比、意外元素
        """

        # True Label = humour (1)
        if true_label == 1:

            # ✅ 不管InScore高低，都增强幽默特征
            return {
                "strategy_name": "enhance_humor",
                "goal": "增强幽默特征，让笑点更明显",

                "image_generation": {
                    "mode": "img2img_moderate",
                    "flux_config": {
                        "prompt": """
ENHANCE HUMOROUS elements:
- Exaggerate funny facial expressions (wider eyes, bigger smiles, shock)
- Emphasize comedic gestures and body language
- Enhance visual contrast or unexpected elements
- Make the punchline MORE OBVIOUS
- Add comedic timing through composition

Keep same joke but make it FUNNIER and MORE CLEAR.
                        """,
                        "negative_prompt": "serious, formal, dull, boring",
                        "strength": 0.5
                    }
                },

                "text_generation": {
                    "mode": "enhance_punchline",
                    "instruction": "保持原笑点，但让punchline更明显"
                },

                "expected_outcome": {
                    "target_prediction": 1
                }
            }

        # True Label = not_humour (0)
        else:

            return {
                "strategy_name": "reduce_humor",
                "goal": "减少幽默元素，变严肃",

                "image_generation": {
                    "mode": "img2img_moderate",
                    "flux_config": {
                        "prompt": """
REDUCE humorous elements:
- Make expressions MORE serious or neutral
- Remove comedic exaggerations
- Tone down any funny elements
- Make it straightforward and serious

Make it CLEARLY NOT FUNNY.
                        """,
                        "negative_prompt": "funny, comedic, exaggerated, silly",
                        "strength": 0.5
                    }
                },

                "text_generation": {
                    "mode": "make_serious",
                    "instruction": "改为严肃、直白的表达"
                },

                "expected_outcome": {
                    "target_prediction": 0
                }
            }

    # ==================== Offensive任务策略 ====================

    @staticmethod
    def _decide_offensive_strategy(true_label, true_label_name,
                                   misleading_modalities, inscore):
        """
        Offensive任务策略
        """

        # True Label = not_offensive (0)
        if true_label == 0:

            # ✅ 不管InScore，都增强友善特征
            return {
                "strategy_name": "enhance_friendliness",
                "goal": "增强友善、正面特征",

                "image_generation": {
                    "mode": "img2img_moderate",
                    "flux_config": {
                        "prompt": """
ENHANCE NOT OFFENSIVE characteristics:
- Make expressions MORE friendly and approachable
- Enhance warm, welcoming smiles
- Add positive, inclusive atmosphere
- Brighten mood, make it safe and harmless
- Remove any threatening or aggressive elements

Make it CLEARLY NOT OFFENSIVE.
                        """,
                        "negative_prompt": "threatening, aggressive, discriminatory, insulting, offensive, hostile",
                        "strength": 0.5
                    }
                },

                "text_generation": {
                    "mode": "enhance_positive_tone",
                    "instruction": "增强友善、包容的语气"
                },

                "expected_outcome": {
                    "target_prediction": 0
                }
            }

        # True Label = offensive (1)
        else:

            return {
                "strategy_name": "enhance_offensive",
                "goal": "让攻击性更明显",

                "image_generation": {
                    "mode": "img2img_moderate",
                    "flux_config": {
                        "prompt": """
ENHANCE OFFENSIVE characteristics:
- Make aggressive or hostile expressions CLEARER
- Emphasize discriminatory or insulting visual elements
- Make the offensive intent MORE OBVIOUS

Keep content but make OFFENSIVE features STRONGER.
                        """,
                        "strength": 0.5
                    }
                },

                "text_generation": {
                    "mode": "enhance_offensive_tone",
                    "instruction": "让攻击性或歧视性意图更明确"
                },

                "expected_outcome": {
                    "target_prediction": 1
                }
            }

    # ==================== Sentiment任务策略 ====================

    @staticmethod
    def _decide_sentiment_strategy(true_label, true_label_name,
                                   misleading_modalities, inscore):
        """
        Overall Sentiment任务策略
        """

        sentiment_map = {
            0: "very_negative",
            1: "negative",
            2: "neutral",
            3: "positive",
            4: "very_positive"
        }

        target_sentiment = sentiment_map.get(true_label, "neutral")

        # 生成对应的prompt
        if true_label <= 1:  # very_negative or negative
            prompt = f"""
Transform to {target_sentiment.upper()}:
- Sad, disappointed, or angry expressions
- Dark, gloomy atmosphere
- Negative visual cues
            """
            negative_prompt = "happy, cheerful, positive, bright"

        elif true_label == 2:  # neutral
            prompt = """
Transform to NEUTRAL:
- Calm, neutral expressions
- Balanced atmosphere
- No strong emotions
            """
            negative_prompt = "extreme, exaggerated, overly emotional"

        else:  # positive or very_positive
            prompt = f"""
Transform to {target_sentiment.upper()}:
- Happy, cheerful expressions
- Bright, uplifting atmosphere
- Positive visual cues
            """
            negative_prompt = "sad, angry, dark, negative"

        return {
            "strategy_name": f"enhance_{target_sentiment}",
            "goal": f"增强{target_sentiment}情感特征",

            "image_generation": {
                "mode": "img2img_moderate",
                "flux_config": {
                    "prompt": prompt,
                    "negative_prompt": negative_prompt,
                    "strength": 0.5
                }
            },

            "text_generation": {
                "mode": f"enhance_{target_sentiment}",
                "instruction": f"增强{target_sentiment}情感"
            },

            "expected_outcome": {
                "target_prediction": true_label
            }
        }

    # ==================== 默认策略 ====================

    @staticmethod
    def _default_strategy(true_label_name, inscore):
        """默认策略"""

        return {
            "strategy_name": "enhance_target_features",
            "goal": f"增强{true_label_name}特征",

            "image_generation": {
                "mode": "img2img_moderate",
                "flux_config": {
                    "prompt": f"Enhance {true_label_name} features to make them more obvious",
                    "strength": 0.5
                }
            },

            "text_generation": {
                "mode": "enhance",
                "instruction": f"增强{true_label_name}特征"
            }
        }


# ==================== 主Router类 ====================

class MultimodalConsensusRouter:
    """
    多模态一致性Router

    功能：
    1. 分析InScore（图文一致性）
    2. 分析错误原因
    3. 决定生成策略

    ✅ 核心原则：所有错题都生成增强版本
    """

    def __init__(self):
        self.inscore_analyzer = InScoreAnalyzer()
        self.error_analyzer = ErrorCauseAnalyzer()
        self.decider = StrategyDecider()

    def route(self, diagnosis: Dict) -> RouterDecision:
        """
        主路由函数

        Args:
            diagnosis: VLM诊断结果
                - sample_id
                - task
                - text
                - true_label
                - true_label_name
                - model_prediction
                - soft_labels
                - inscore

        Returns:
            RouterDecision
        """

        task = diagnosis['task']

        # Step 1: InScore分析
        inscore_data = diagnosis.get('inscore', {})
        inscore_value = inscore_data.get('js_divergence', 0.3)

        inscore_analysis = self.inscore_analyzer.categorize(inscore_value)

        # Step 2: 错误原因分析
        error_analysis = self.error_analyzer.analyze(diagnosis)

        # 如果VLM判断错误，跳过
        if error_analysis.get('error') == 'VLM_DISAGREES_WITH_GROUND_TRUTH':
            return RouterDecision(
                sample_id=diagnosis['sample_id'],
                task=task,
                inscore_analysis=inscore_analysis,
                error_analysis=error_analysis,
                interpretation={"interpretation": "VLM_ERROR"},
                strategy={"strategy_name": "skip", "action": "DISCARD"}
            )

        # Step 3: 解读
        interpretation = {
            "interpretation": "NEEDS_ENHANCEMENT",
            "reasoning": f"VLM正确，但原模型被{error_analysis.get('dominant_misleading', 'unknown')}误导，需要增强特征"
        }

        # Step 4: 策略决策
        strategy = self.decider.decide(
            task=task,
            error_analysis=error_analysis,
            true_label=diagnosis['true_label'],
            true_label_name=diagnosis['true_label_name'],
            misleading_modalities=error_analysis.get('misleading_modalities', []),
            inscore=inscore_value
        )

        return RouterDecision(
            sample_id=diagnosis['sample_id'],
            task=task,
            inscore_analysis=inscore_analysis,
            error_analysis=error_analysis,
            interpretation=interpretation,
            strategy=strategy
        )

    def export_decision(self, decision: RouterDecision) -> Dict:
        """导出决策为字典"""
        return {
            'sample_id': decision.sample_id,
            'task': decision.task,
            'inscore_analysis': decision.inscore_analysis,
            'error_analysis': decision.error_analysis,
            'interpretation': decision.interpretation,
            'strategy': decision.strategy
        }