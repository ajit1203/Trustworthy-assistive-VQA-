# 3. Methodology

## 3.1 Model Architecture

The primary architecture employed in this study is **LLaVA (Large Language-and-Vision Assistant) v1.5-7B**, a state-of-the-art multimodal model that bridges vision encoders with large language models (LLMs). The architecture consists of three components:

1. **Vision Encoder:** A pre-trained CLIP ViT-L/14 that extracts high-level visual features from input images.
2. **Language Model Backbone:** Vicuna-v1.5-7B, which processes textual instructions alongside visual representations to generate natural language output.
3. **Multimodal Projection Layer:** A two-layer MLP that aligns the visual feature space with the language model's word embedding space — treating visual tokens equivalently to text tokens and enabling sophisticated instruction-following over visual content.

---

## 3.2 Dataset Selection and Preprocessing

We use the **Microsoft Common Objects in Context (COCO) 2017** validation set, a standard benchmark in computer vision containing **5,000 images** with complex, multi-object scenes and five human-annotated captions per image.

Raw COCO annotations are converted into a LLaVA-compliant instruction-tuning format. Each training instance is structured as a single-turn conversation:

- **User turn:** Fixed instruction `"Describe this image in detail."` prefixed by the `<image>` token.
- **Assistant turn:** One of the human-annotated captions from the COCO dataset.

This conversion ensures the model learns to associate the descriptive instruction with a diverse distribution of real-world visual scenes.

---

## 3.3 Fine-tuning Procedure

Fine-tuning employs **LoRA (Low-Rank Adaptation)**, a parameter-efficient fine-tuning (PEFT) technique that injects trainable low-rank matrices into the transformer attention layers while keeping base model weights frozen.

**Hardware:** Apple M4 Pro with 24 GB of Unified Memory.

**Framework:** `mlx-vlm` — Apple's MLX-accelerated VLM training library, which leverages the chip's unified memory architecture for zero-copy GPU/CPU tensor sharing.

**Key hyperparameters:**

| Parameter | Value |
|---|---|
| Base model | `llava-hf/llava-1.5-7b-hf` |
| LoRA rank | 16 |
| LoRA alpha | 16 |
| Batch size | 1 |
| Gradient accum. steps | 1 |
| Training iterations | 500 |
| Optimizer | Adam |
| Learning rate | 2e-5 |
| Max sequence length | 2048 |

---

## 3.4 Evaluation Framework

Performance is assessed through both **quantitative metrics** and **qualitative analysis**.

### Quantitative Metrics (via pycocoevalcap)

| Metric | Description |
|---|---|
| **BLEU-4** | Geometric mean of 1–4 gram precision vs. references |
| **METEOR** | F-score with synonym & stemming matching |
| **ROUGE-L** | Longest-common-subsequence overlap |
| **CIDEr** | Consensus-based TF-IDF weighted n-gram similarity |
| **SPICE** | Scene-graph alignment of objects, attributes and relations |

### Qualitative Analysis

Side-by-side comparison of the base model and fine-tuned model outputs on 10 held-out images, evaluating:
- Object coverage and scene completeness
- Reduction of hallucinated objects
- Descriptive richness and sentence fluency
