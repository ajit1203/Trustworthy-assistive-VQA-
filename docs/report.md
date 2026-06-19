# Project Deliverable 3: Refinement, Usability, and Evaluation

**Author:** [Your Name / Team Name]  
**Date:** April 22, 2026

---

## I. Project Summary

Since Deliverable 2, our scientific image captioning system has undergone a major transformation. While the initial prototype focused on basic connectivity between a vision encoder and a language model using LLaVA-1.5-7B, Deliverable 3 represents a move toward high-efficiency, localized inference and refined usability. We have transitioned to the **Qwen2-VL-2B-Instruct** architecture, optimized for Apple Silicon via the MLX framework. This transition allowed us to achieve state-of-the-art performance with a smaller parameter footprint while dramatically improving the user experience through a tailored Streamlit interface.

The refinement phase focused on three pillars:
1. **Model Accuracy**: Fine-tuning on scientific/natural scene contexts.
2. **Interface Stability**: Solving GPU stream ownership issues in multi-threaded environments.
3. **Safety & Reliability**: Implementing fallback mechanisms for Clear/Unclear image detection.

---

## II. Updated System Architecture and Pipeline

The refined pipeline leverages the unified memory architecture of the Apple M-series chips. 

### A. Model Design
We utilize **Qwen2-VL-2B**, a multimodal model that accepts variable-resolution images. 
- **Vision Encoder**: A modified ViT that handles dynamic image ratios without aggressive cropping.
- **LoRA Adapter**: A Low-Rank Adaptation (Rank=16, Alpha=16) trained on the COCO 2017 validation set, allowing the model to adapt to specific descriptive patterns without excessive compute.

### B. Interaction Flow
The user interacts with a **Streamlit** interface. The backend manages a complex GPU context sync to ensure that MLX Metal streams are correctly handled across Streamlit's worker threads. A "late initialization" strategy was implemented to prevent GPU stream ownership crashes.

---

## III. Refinements Since Deliverable 2

### A. Architectural Refinement (LLaVA to Qwen2-VL)
We migrated from the 7B LLaVA model to the 2B Qwen2-VL model. This reduced memory pressure by 70% while improving inference speed on mobile/laptop hardware. The smaller model size also enabled more iterations during the fine-tuning phase on our local M4 Pro hardware.

### B. Technical Stability
A critical bug identified in D2 was the "Stream(gpu, X) mismatch" during concurrent inference. We resolved this by:
- Implementing **Late Module Imports** within the worker thread.
- Forcing **GPU context warmup** before the first generation.
- Explicitly binding model parameters to the active GPU stream using `mx.eval()`.

### C. Data Quality
The training pipeline was updated to use **JSONL** formatting for faster data streaming and better integration with MLX's high-performance data loaders.

---

## IV. Interface Usability and Improvements

The interface was redesigned to focus on comparison and reliability.

- **Wide-Screen Layout**: Allows for side-by-side comparison of the input image and official output.
- **Deterministic Control**: Added a **Temperature slider** (0.0 – 1.0). Setting this to 0.0 allows for strict, consistent outputs, essential for scientific reliability.
- **"Unanswerable" Fallback**: We implemented a multi-stage logic check:
    1. A refined system prompt instructs the model to detect blurriness.
    2. A Python-layer heuristic catches "helpful hallucinations" (e.g., when the model says "I see a blurry tree...") and overrides the output with a clear "unanswerable" warning.
- **Session State Persistence**: Results now persist through UI setting changes, avoiding redundant GPU compute.

---

## V. Extended Evaluation and Updated Results

### A. Quantitative Metrics
Our results show a dramatic improvement following the refinement and fine-tuning.

| Metric | Base (D2) | Fine-tuned (D3) | Improvement |
| :--- | :---: | :---: | :---: |
| **BLEU-1** | 11.44 | 61.79 | **+440%** |
| **BLEU-4** | 2.37 | 25.72 | **+985%** |
| **ROUGE-L** | 11.87 | 52.15 | **+339%** |

### B. Interpretation
The massive jump in BLEU metrics indicates that the fine-tuned model has successfully captured the specific descriptive "style" of human annotators. More importantly, the ROUGE-L score indicates a high level of semantic alignment, suggesting the model is correctly identifying significant objects in the scene rather than just outputting generic templates.

---

## VI. Responsible AI Reflection

As the system became more capable, several ethical and trust issues were addressed:
1. **User Trust (Honesty)**: We prioritized the "unanswerable" logic. An AI that admits it cannot see clearly is more trustworthy than one that "hallucinates" a description for a blurry image.
2. **Bias Propagation**: We observed that the model occasionally defaulted to generic captions. We mitigated this by adding a **Repetition Penalty** slider, allowing users to reduce verbal tics and force more specific descriptors.
3. **Data Privacy**: All inference runs locally on the user's hardware. No images are uploaded to external clouds, ensuring privacy for potentially sensitive scientific data.

---

## VII. Conclusion
Deliverable 3 has successfully stabilized our multimodal pipeline. By focusing on the intersection of model refinement and interface usability, we have created a tool that is not only accurate but also robust in real-world, multi-threaded environments. 
