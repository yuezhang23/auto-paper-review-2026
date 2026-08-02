# Retrieval↔citation overlap (Modules 1–3)

Do Module 3's retrieved related papers already appear in the target paper's own citations? `cited?` = matched in References (by arXiv id or title); the section columns show where that work is discussed (author-year, best-effort). Self-retrievals (the target paper itself) are excluded from the stats.

- Papers evaluated: **12**
- Retrieved (excl. self): **65**  —  self-retrievals: 7
- Already cited: **37**  —  new/uncited: **28**
- Overall overlap rate: **56.9%**

## Summary by paper

| paper | #retrieved | #self | #cited | overlap % | #novel |
|---|---:|---:|---:|---:|---:|
| 505 | 6 | 0 | 4 | 67% | 2 |
| 506 | 6 | 0 | 2 | 33% | 4 |
| 532 | 5 | 1 | 3 | 60% | 2 |
| 539 | 6 | 0 | 4 | 67% | 2 |
| 546 | 5 | 1 | 1 | 20% | 4 |
| 557 | 6 | 0 | 1 | 17% | 5 |
| 558 | 6 | 0 | 2 | 33% | 4 |
| 566 | 5 | 1 | 4 | 80% | 1 |
| 572 | 5 | 1 | 5 | 100% | 0 |
| 575 | 5 | 1 | 4 | 80% | 1 |
| 577 | 5 | 1 | 4 | 80% | 1 |
| 585 | 5 | 1 | 3 | 60% | 2 |

## Detail by paper

### 505  —  overlap 67% (4/6 cited)

| retrieved paper | arxiv_id | rel | cited? | via | References | Baselines | Experiments | Background |
|---|---|---:|:---:|---|:---:|:---:|:---:|:---:|
| LLM-Oriented Information Retrieval: A Denoising-First Perspective | 2605.00505 | 9 |  |  |  |  |  |  |
| Aligning Extraction and Generation for Robust Retrieval-Augmented G... | 2503.04789 | 9 |  |  |  |  |  |  |
| Less is More: Compact Clue Selection for Efficient Retrieval-Augmen... | 2502.11811 | 9 | ✓ | arxiv_id | ✓ |  |  | ✓ |
| The Power of Noise: Redefining Retrieval for RAG Systems | 2401.14887 | 8 | ✓ | arxiv_id | ✓ |  |  | ✓ |
| RankRAG: Unifying Context Ranking with Retrieval-Augmented Generati... | 2407.02485 | 8 | ✓ | title | ✓ |  |  |  |
| Self-RAG: Learning to Retrieve, Generate, and Critique through Self... | 2310.11511 | 8 | ✓ | title | ✓ |  | ✓ | ✓ |

### 506  —  overlap 33% (2/6 cited)

| retrieved paper | arxiv_id | rel | cited? | via | References | Baselines | Experiments | Background |
|---|---|---:|:---:|---|:---:|:---:|:---:|:---:|
| Expressive Whole-Body 3D Gaussian Avatar | 2407.21686 | 10 | ✓ | title | ✓ |  | ✓ | ✓ |
| HUGS: Human Gaussian Splats | 2311.17910 | 9 | ✓ | title | ✓ |  |  | ✓ |
| SkinningGS: Editable Dynamic Human Scene Reconstruction Using Gauss... | 2506.21632 | 8 |  |  |  |  |  |  |
| GUSH3R: Everyone Everywhere All at Once as Gaussians | 2607.05243 | 8 |  |  |  |  |  |  |
| JOintGS: Joint Optimization of Cameras, Bodies and 3D Gaussians for... | 2602.04317 | 8 |  |  |  |  |  |  |
| CoGS: Compositional Dynamic Human-Object Scenes Gaussian Splatting ... | 2606.28820 | 7 |  |  |  |  |  |  |

### 532  —  overlap 60% (3/5 cited)

| retrieved paper | arxiv_id | rel | cited? | via | References | Baselines | Experiments | Background |
|---|---|---:|:---:|---|:---:|:---:|:---:|:---:|
| NV-Embed: Improved Techniques for Training LLMs as Generalist Embed... | 2405.17428 | 10 | ✓ | arxiv_id | ✓ |  |  |  |
| CoDiEmb: A Collaborative yet Distinct Framework for Unified Represe... *(self)* | 2508.11442 | 10 | — |  |  |  |  |  |
| Pcc-tuning: Breaking the Contrastive Learning Ceiling in Semantic T... | 2406.09790 | 10 | ✓ | title | ✓ |  | ✓ |  |
| Training Dense Retrievers with Multiple Positive Passages | 2602.12727 | 9 |  |  |  |  |  |  |
| In-context Ranking Preference Optimization | 2504.15477 | 4 | ✓ | title | ✓ |  |  |  |
| Improve Multi-Modal Embedding Learning via Explicit Hard Negative G... | 2506.02020 | 4 |  |  |  |  |  |  |

### 539  —  overlap 67% (4/6 cited)

| retrieved paper | arxiv_id | rel | cited? | via | References | Baselines | Experiments | Background |
|---|---|---:|:---:|---|:---:|:---:|:---:|:---:|
| PLUTO: Pushing the Limit of Imitation Learning-based Planning for A... | 2404.14327 | 9 | ✓ | arxiv_id | ✓ |  | ✓ | ✓ |
| Rethinking Imitation-based Planner for Autonomous Driving | 2309.10443 | 8 | ✓ | arxiv_id | ✓ |  | ✓ | ✓ |
| Diffusion-ES: Gradient-free Planning with Diffusion for Autonomous ... | 2402.06559 | 8 | ✓ | arxiv_id | ✓ |  |  | ✓ |
| GuideFlow: Constraint-Guided Flow Matching for Planning in End-to-E... | 2511.18729 | 8 |  |  |  |  |  |  |
| GoalFlow: Goal-Driven Flow Matching for Multimodal Trajectories Gen... | 2503.05689 | 8 | ✓ | title | ✓ |  |  | ✓ |
| ReflexDiffusion: Reflection-Enhanced Trajectory Planning for High-l... | 2601.09377 | 7 |  |  |  |  |  |  |

### 546  —  overlap 20% (1/5 cited)

| retrieved paper | arxiv_id | rel | cited? | via | References | Baselines | Experiments | Background |
|---|---|---:|:---:|---|:---:|:---:|:---:|:---:|
| TeZO: Empowering the Low-Rankness on the Temporal Dimension in the ... *(self)* | 2501.19057 | 10 | — |  |  |  |  |  |
| Enhancing Zeroth-order Fine-tuning for Language Models with Low-ran... | 2410.07698 | 9 | ✓ | arxiv_id | ✓ |  | ✓ | ✓ |
| ZO-Act: Efficient Zeroth-Order Fine-Tuning via One-Shot Activation-... | 2607.01125 | 8 |  |  |  |  |  |  |
| AGZO: Activation-Guided Zeroth-Order Optimization for LLM Fine-Tuning | 2601.17261 | 8 |  |  |  |  |  |  |
| Revisiting Zeroth-Order Optimization for Memory-Efficient LLM Fine-... | 2402.11592 | 7 |  |  |  |  |  |  |
| AdaMeZO: Adam-style Zeroth-Order Optimizer for LLM Fine-tuning With... | 2605.00650 | 7 |  |  |  |  |  |  |

### 557  —  overlap 17% (1/6 cited)

| retrieved paper | arxiv_id | rel | cited? | via | References | Baselines | Experiments | Background |
|---|---|---:|:---:|---|:---:|:---:|:---:|:---:|
| Self-Explaining Hypergraph Neural Networks for Diagnosis Prediction | 2502.10689 | 9 | ✓ | arxiv_id | ✓ |  |  |  |
| Graph Neural Networks for Heart Failure Prediction on an EHR-Based ... | 2411.19742 | 8 |  |  |  |  |  |  |
| Is Clinical Text Enough? A Multimodal Study on Mortality Prediction... | 2604.01924 | 8 |  |  |  |  |  |  |
| Multimodal Fusion of EHR in Structures and Semantics: Integrating C... | 2403.08818 | 7 |  |  |  |  |  |  |
| CTPD: Cross-Modal Temporal Pattern Discovery for Enhanced Multimoda... | 2411.00696 | 6 |  |  |  |  |  |  |
| Improving Hospital Risk Prediction with Knowledge-Augmented Multimo... | 2508.01970 | 6 |  |  |  |  |  |  |

### 558  —  overlap 33% (2/6 cited)

| retrieved paper | arxiv_id | rel | cited? | via | References | Baselines | Experiments | Background |
|---|---|---:|:---:|---|:---:|:---:|:---:|:---:|
| CSDI: Conditional Score-based Diffusion Models for Probabilistic Ti... | 2107.03502 | 10 | ✓ | arxiv_id | ✓ |  | ✓ | ✓ |
| Channel-aware Contrastive Conditional Diffusion for Multivariate Pr... | 2410.02168 | 9 |  |  |  |  |  |  |
| A Decomposable Forward Process in Diffusion Models for Time-Series ... | 2601.21812 | 9 |  |  |  |  |  |  |
| Effective Probabilistic Time Series Forecasting with Fourier Adapti... | 2505.11306 | 9 |  |  |  |  |  |  |
| Joint Pedestrian Trajectory Prediction through Posterior Sampling | 2404.00237 | 8 |  |  |  |  |  |  |
| Maximum Likelihood Training of Score-Based Diffusion Models | 2101.09258 | 7 | ✓ | arxiv_id | ✓ |  | ✓ | ✓ |

### 566  —  overlap 80% (4/5 cited)

| retrieved paper | arxiv_id | rel | cited? | via | References | Baselines | Experiments | Background |
|---|---|---:|:---:|---|:---:|:---:|:---:|:---:|
| Diagnosing Pathological Chain-of-Thought in Reasoning Models *(self)* | 2602.13904 | 10 | — |  |  |  |  |  |
| Measuring Faithfulness in Chain-of-Thought Reasoning | 2307.13702 | 9 | ✓ | arxiv_id | ✓ |  |  | ✓ |
| NEST: Nascent Encoded Steganographic Thoughts | 2602.14095 | 9 | ✓ | title | ✓ |  |  | ✓ |
| Preventing Language Models From Hiding Their Reasoning | 2310.18512 | 9 | ✓ | arxiv_id | ✓ |  |  | ✓ |
| Measuring Chain of Thought Faithfulness by Unlearning Reasoning Steps | 2502.14829 | 9 | ✓ | arxiv_id | ✓ |  |  | ✓ |
| On the Hardness of Faithful Chain-of-Thought Reasoning in Large Lan... | 2406.10625 | 8 |  |  |  |  |  |  |

### 572  —  overlap 100% (5/5 cited)

| retrieved paper | arxiv_id | rel | cited? | via | References | Baselines | Experiments | Background |
|---|---|---:|:---:|---|:---:|:---:|:---:|:---:|
| HYDRA: Pruning Adversarially Robust Neural Networks | 2002.10509 | 10 | ✓ | title | ✓ |  | ✓ |  |
| S2AP: Score-space Sharpness Minimization for Adversarial Pruning *(self)* | 2510.18381 | 10 | — |  | ✓ |  |  |  |
| Holistic Adversarially Robust Pruning | 2412.14714 | 10 | ✓ | title | ✓ |  | ✓ |  |
| Adversarial Pruning: A Survey and Benchmark of Pruning Methods for ... | 2409.01249 | 9 | ✓ | arxiv_id | ✓ |  |  |  |
| Adaptive Sharpness-Aware Pruning for Robust Sparse Networks | 2306.14306 | 9 | ✓ | title | ✓ |  |  | ✓ |
| SAFE: Finding Sparse and Flat Minima to Improve Pruning | 2506.06866 | 8 | ✓ | title | ✓ |  |  | ✓ |

### 575  —  overlap 80% (4/5 cited)

| retrieved paper | arxiv_id | rel | cited? | via | References | Baselines | Experiments | Background |
|---|---|---:|:---:|---|:---:|:---:|:---:|:---:|
| From Misclassifications to Outliers: Joint Reliability Assessment i... *(self)* | 2603.03903 | 10 | — |  |  |  |  |  |
| SURE: SUrvey REcipes for building reliable and robust deep networks | 2403.00543 | 10 | ✓ | title | ✓ |  |  |  |
| Revisiting Confidence Estimation: Towards Reliable Failure Prediction | 2403.02886 | 9 | ✓ | title | ✓ |  |  | ✓ |
| Augmenting Softmax Information for Selective Classification with Ou... | 2207.07506 | 9 | ✓ | title | ✓ |  | ✓ | ✓ |
| Plugin estimators for selective classification with out-of-distribu... | 2301.12386 | 8 | ✓ | title | ✓ |  | ✓ | ✓ |
| TrustLoRA: Low-Rank Adaptation for Failure Detection under Out-of-d... | 2504.14545 | 8 |  |  |  |  |  |  |

### 577  —  overlap 80% (4/5 cited)

| retrieved paper | arxiv_id | rel | cited? | via | References | Baselines | Experiments | Background |
|---|---|---:|:---:|---|:---:|:---:|:---:|:---:|
| WebPilot: A Versatile and Autonomous Multi-Agent System for Web Tas... | 2408.15978 | 10 | ✓ | title | ✓ |  | ✓ | ✓ |
| Language Agent Tree Search Unifies Reasoning Acting and Planning in... | 2310.04406 | 10 | ✓ | title | ✓ |  | ✓ | ✓ |
| WebOperator: Action-Aware Tree Search for Autonomous Agents in Web ... *(self)* | 2512.12692 | 10 | — |  |  |  |  |  |
| AgentOccam: A Simple Yet Strong Baseline for LLM-Based Web Agents | 2410.13825 | 10 |  |  |  |  |  |  |
| Branch-and-Browse: Efficient and Controllable Web Exploration with ... | 2510.19838 | 10 | ✓ | arxiv_id | ✓ |  |  |  |
| Tree Search for Language Model Agents | 2407.01476 | 10 | ✓ | arxiv_id | ✓ |  | ✓ | ✓ |

### 585  —  overlap 60% (3/5 cited)

| retrieved paper | arxiv_id | rel | cited? | via | References | Baselines | Experiments | Background |
|---|---|---:|:---:|---|:---:|:---:|:---:|:---:|
| Memorization or Interpolation ? Detecting LLM Memorization through ... *(self)* | 2505.03019 | 10 | — |  |  |  |  |  |
| Rethinking LLM Memorization through the Lens of Adversarial Compres... | 2404.15146 | 9 | ✓ | arxiv_id | ✓ |  | ✓ |  |
| Counterfactual Memorization in Neural Language Models | 2112.12938 | 8 | ✓ | title | ✓ |  |  |  |
| Automated Detection of Pre-training Text in Black-box LLMs | 2506.19399 | 8 |  |  |  |  |  |  |
| Undesirable Memorization in Large Language Models: A Survey | 2410.02650 | 7 | ✓ | title | ✓ |  |  |  |
| The Landscape of Memorization in LLMs: Mechanisms, Measurement, and... | 2507.05578 | 7 |  |  |  |  |  |  |
