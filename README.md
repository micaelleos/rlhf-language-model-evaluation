# RLHF and Language Model Evaluation — Code Repository

Code repository for the book **"RLHF and Language Model Evaluation"**.

## Repository Structure

```
repositorio/
├── notebooks/
│   ├── ch01_reinforcement_learning/      # Chapter 1: RL Foundations
│   ├── ch02_reward_modeling/             # Chapter 2: Reward Models
│   ├── ch03_full_rlhf_pipeline/          # Chapter 3: Complete RLHF
│   ├── ch04_optimization_foundations/    # Chapter 4: AdamW & LR schedules
│   ├── ch05_direct_preference_optimization/  # Chapter 5: DPO
│   ├── ch06_preference_techniques/       # Chapter 6: KTO & ORPO
│   ├── ch07_constitutional_ai/           # Chapter 7: CAI & RLAIF
│   ├── ch08_peft_efficiency/             # Chapter 8: QLoRA & DeepSpeed
│   ├── ch09_emerging_techniques/         # Chapter 9: PRMs & Steering
│   ├── ch10_evaluation_frameworks/       # Chapter 10: lm-eval & LLM Judge
│   ├── ch11_toxicity_safety/             # Chapter 11: Toxicity & Red Team
│   ├── ch12_bias_fairness/               # Chapter 12: Bias & Fairness
│   ├── ch13_factuality_helpfulness/      # Chapter 13: FActScore & Eval
│   ├── ch14_guardrails/                  # Chapter 14: Safety Guardrails
│   ├── ch15_monitoring/                  # Chapter 15: Production Monitoring
│   └── ch16_feedback_loops/              # Chapter 16: Feedback & A/B Tests
├── src/                                  # Reusable utility modules
├── configs/                              # Training & evaluation configs
│   ├── eval_config.yaml                  # lm-evaluation-harness config
│   ├── deepspeed_zero2.json              # DeepSpeed ZeRO-2 config
│   └── deepspeed_zero3.json              # DeepSpeed ZeRO-3 + CPU offload
├── data/                                 # Sample datasets
├── requirements.txt                      # Python dependencies
└── README.md                             # This file
```

## Installation

```bash
# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # Linux/Mac
.\.venv\Scripts\activate    # Windows

# Install dependencies
pip install -r requirements.txt
```

## Code Files by Chapter

### Chapter 1 — Reinforcement Learning Foundations
| File | Contents |
|------|----------|
| `ch01_ppo_trl.py` | PPO step with GAE, KL penalty, value function |
| `ch01_kl_monitor.py` | KL divergence monitor + adaptive controller |

### Chapter 2 — Reward Modeling
| File | Contents |
|------|----------|
| `ch02_reward_model.py` | RewardModel class + TRL RewardTrainer pipeline |
| `ch02_rm_eval.py` | Preference accuracy, reward margin, overoptimization detection |

### Chapter 3 — Complete RLHF Pipeline
| File | Contents |
|------|----------|
| `ch03_sft_trl.py` | Phase 1: SFT with QLoRA + TRL SFTTrainer |
| `ch03_full_rlhf.py` | Phase 3: PPO with TRL PPOTrainer |

### Chapter 4 — Optimization Foundations
| File | Contents |
|------|----------|
| `ch04_adamw.py` | AdamW vs Adam, LR schedules, per-phase optimizer configs |

### Chapter 5 — Direct Preference Optimization
| File | Contents |
|------|----------|
| `ch05_dpo_trl.py` | DPO training with TRL DPOTrainer + QLoRA |
| `ch05_dpo_variants.py` | IPO, cDPO, SimPO loss functions |

### Chapter 6 — Alternative Preference Techniques
| File | Contents |
|------|----------|
| `ch06_kto.py` | KTO training with KTOTrainer (unpaired binary feedback) |
| `ch06_orpo.py` | ORPO training (single-stage, no reference model) |

### Chapter 7 — Constitutional AI & RLAIF
| File | Contents |
|------|----------|
| `ch07_constitutional_ai.py` | Critique-revision loop + preference pair collection |
| `ch07_rlaif.py` | LLM-as-judge with position debiasing + ensemble |

### Chapter 8 — PEFT & Efficiency
| File | Contents |
|------|----------|
| `ch08_qlora_dpo.py` | QLoRA configuration + rank recommendations by phase |
| `ch08_deepspeed.py` | DeepSpeed ZeRO-2/3 configs + training arguments |

### Chapter 9 — Emerging Techniques
| File | Contents |
|------|----------|
| `ch09_prm.py` | Monte Carlo PRM estimation + PRM-guided beam search |
| `ch09_steering.py` | Activation steering with TransformerLens |

### Chapter 10 — Evaluation Frameworks
| File | Contents |
|------|----------|
| `ch10_lm_eval.py` | lm-evaluation-harness runner + alignment tax analysis |
| `ch10_llm_judge.py` | LLMJudge class with position debiasing |

### Chapter 11 — Toxicity & Safety
| File | Contents |
|------|----------|
| `ch11_toxicity.py` | Perspective API + Detoxify + ensemble |
| `ch11_red_team.py` | Automated red teaming + safety rating |

### Chapter 12 — Bias & Fairness
| File | Contents |
|------|----------|
| `ch12_stereoset.py` | StereoSet evaluation (LMS, SS, ICAT score) |
| `ch12_bbq.py` | BBQ benchmark (9 social dimensions) |
| `ch12_counterfactual.py` | Counterfactual fairness testing |

### Chapter 13 — Factuality & Helpfulness
| File | Contents |
|------|----------|
| `ch13_factscore.py` | FactScoreEvaluator + calibration (ECE) |
| `ch13_multidim_eval.py` | DeploymentEvaluator + HelpfulnessJudge |

### Chapter 14 — Guardrails
| File | Contents |
|------|----------|
| `ch14_llama_guard.py` | Llama Guard safety classification + CascadingClassifier |
| `ch14_presidio.py` | PII masking + PromptInjectionDetector |
| `ch14_guardrails_api.py` | FastAPI guardrails service |

### Chapter 15 — Monitoring
| File | Contents |
|------|----------|
| `ch15_prometheus.py` | Prometheus metrics + Grafana panels |
| `ch15_drift.py` | EmbeddingDriftDetector + QualityDriftMonitor |
| `ch15_langsmith.py` | LangSmith + W&B + OpenTelemetry observability |

### Chapter 16 — Feedback Loops
| File | Contents |
|------|----------|
| `ch16_feedback.py` | Explicit/implicit feedback + FeedbackPipeline |
| `ch16_ab_test.py` | ABTestRouter + statistical significance testing |

## Key Concepts Quick Reference

| Concept | File | Key Class/Function |
|---------|------|--------------------|
| PPO training | `ch01_ppo_trl.py` | `ppo_step()` |
| KL control | `ch01_kl_monitor.py` | `adaptive_kl_controller()` |
| Reward model | `ch02_reward_model.py` | `RewardModel`, `train_reward_model()` |
| SFT | `ch03_sft_trl.py` | `train_sft()` |
| DPO | `ch05_dpo_trl.py` | `train_dpo()` |
| IPO/SimPO | `ch05_dpo_variants.py` | `ipo_loss()`, `simpo_loss()` |
| KTO | `ch06_kto.py` | `train_kto()` |
| ORPO | `ch06_orpo.py` | `train_orpo()` |
| CAI | `ch07_constitutional_ai.py` | `constitutional_ai_pipeline()` |
| QLoRA | `ch08_qlora_dpo.py` | `load_qlora_model()` |
| PRM | `ch09_prm.py` | `estimate_step_reward_monte_carlo()` |
| Activation steering | `ch09_steering.py` | `compute_steering_vector()` |
| Benchmarks | `ch10_lm_eval.py` | `run_standard_evaluation()` |
| LLM judge | `ch10_llm_judge.py` | `LLMJudge` |
| Toxicity | `ch11_toxicity.py` | `score_toxicity_detoxify()` |
| Red team | `ch11_red_team.py` | `evaluate_red_team()` |
| StereoSet | `ch12_stereoset.py` | `compute_stereoset_metrics()` |
| BBQ | `ch12_bbq.py` | `compute_bbq_metrics()` |
| Counterfactual | `ch12_counterfactual.py` | `run_counterfactual_fairness_test()` |
| FActScore | `ch13_factscore.py` | `FactScoreEvaluator` |
| Deployment eval | `ch13_multidim_eval.py` | `DeploymentEvaluator` |
| Llama Guard | `ch14_llama_guard.py` | `classify_safety()`, `CascadingClassifier` |
| PII masking | `ch14_presidio.py` | `mask_pii()` |
| Guardrails API | `ch14_guardrails_api.py` | `create_guardrails_app()` |
| Prometheus | `ch15_prometheus.py` | `LLMMetricsCollector` |
| Drift detection | `ch15_drift.py` | `EmbeddingDriftDetector`, `QualityDriftMonitor` |
| Observability | `ch15_langsmith.py` | `WandBExperimentTracker`, `OTelTracedLLM` |
| Feedback | `ch16_feedback.py` | `FeedbackPipeline` |
| A/B testing | `ch16_ab_test.py` | `ABTestRouter` |

## RLHF Pipeline Overview

```
Base Model
    ↓
Phase 1: SFT (ch03_sft_trl.py)
    ↓
Phase 2: Reward Model Training (ch02_reward_model.py)
    ↓
Phase 3: PPO Alignment (ch03_full_rlhf.py)
    ↓
Evaluation (ch10_lm_eval.py + ch10_llm_judge.py)
    ↓
Safety Testing (ch11 + ch12 + ch13)
    ↓
Deployment with Guardrails (ch14_guardrails_api.py)
    ↓
Production Monitoring (ch15)
    ↓
Feedback Collection → Retrain (ch16)
```

## Alternative: DPO/KTO/ORPO (Reference-free)

```
SFT Model (or Base Model for ORPO)
    ↓
DPO Training (ch05_dpo_trl.py)      — pairwise preference data
KTO Training (ch06_kto.py)          — binary (thumbs up/down) data
ORPO Training (ch06_orpo.py)        — single-stage, no reference model
    ↓
Evaluation + Deployment (same as above)
```

## Hardware Requirements

| Phase | Min GPU | Recommended |
|-------|---------|-------------|
| SFT 7B (QLoRA) | 1x RTX 3090 (24GB) | 1x A100 (80GB) |
| Reward Model 7B | 1x RTX 3090 | 1x A100 |
| PPO 7B | 2x A100 (80GB) | 4x A100 |
| DPO 7B (QLoRA) | 1x RTX 3090 | 1x A100 |
| Evaluation | 1x RTX 3090 | 1x A100 |

## License

Code examples are for educational purposes, distributed alongside the book.
