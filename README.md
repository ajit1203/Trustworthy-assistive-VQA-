# Scientific Image Captioning & Analysis Pipeline

**Semester Project: Deliverable 3 (Refinement, Usability, and Evaluation)**

This repository contains a refined end-to-end pipeline for scientific image description using a fine-tuned **Qwen2-VL-2B** vision-language model. The system is optimized for Apple Silicon hardware using the MLX framework and features a robust Streamlit interface for interactive analysis.

## 🚀 Quick Start

### 1. Environment Setup
Ensure you are using a Python 3.10+ environment on Apple Silicon.
```bash
# Activate existing venv
source venv/bin/activate
# Install requirements
pip install -r requirements.txt
```

### 2. Launching the Interface
Run the refined Streamlit app:
```bash
streamlit run app.py
```

## 🛠 Project Refinements (Deliverable 3 Updates)

Since Deliverable 2, we have implemented several key improvements:
*   **Model Upgrade**: Transitioned from LLaVA-7B to **Qwen2-VL-2B**. This smaller, more efficient model allows for rapid local inference and improved scientific description accuracy through fine-tuning.
*   **Interface Overhaul**: 
    - **Wide-mode layout** with side-by-side comparison.
    - **Confidence Fallback**: Instructed model to respond with "unanswerable" if an image is blurry or corrupted.
    - **Tuning Controls**: Real-time sliders for *Temperature* and *Repetition Penalty*.
*   **Technical Stability**: Resolved multi-threaded GPU stream conflicts in MLX to ensure consistent performance.

## 📊 Evaluation Results

| Metric | Base Qwen2-VL | Fine-tuned (LoRA) | Improvement |
| :--- | :---: | :---: | :---: |
| **BLEU-4** | 2.37 | **25.72** | +985% |
| **ROUGE-L** | 11.87 | **52.15** | +339% |

*Results based on a 100-image evaluation subset of COCO 2017.*

## 📂 Repository Structure

*   `app.py`: Main Streamlit interface with refined layout and fallback logic.
*   `scripts/`: Contains training (`train_lora.py`) and evaluation (`evaluate_metrics.py`) scripts.
*   `checkpoints/`: Local storage for the fine-tuned LoRA adapters.
*   `results/`: Metrics, prediction JSONs, and visualizations.
*   `data/`: Cleaned and processed dataset annotations.
*   `configs/`: Hyperparameters for training and model loading.

## ⚠️ Known Issues & Warnings
*   **Initialization**: The first generation after starting the app may take slightly longer (10-15s) as the model cache is initialized in the worker thread.
*   **Metal Context**: If you see a `Stream(gpu, 1)` error, simply restart the Streamlit server; this is a known edge case with MLX's Metal backend synchronization during rapid refreshing.

## 👥 Contact
Developed by [Your Name / Team Name].
