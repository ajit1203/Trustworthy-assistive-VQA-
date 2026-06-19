# Trustworthy Assistive Vision Captioning on Apple Silicon

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![MLX](https://img.shields.io/badge/Apple-MLX-000000?logo=apple&logoColor=white)](https://github.com/ml-explore/mlx)
[![Model](https://img.shields.io/badge/Model-Qwen2--VL--2B-7B61FF)](https://huggingface.co/mlx-community/Qwen2-VL-2B-Instruct-bf16)
[![Research status](https://img.shields.io/badge/status-research%20prototype-orange)](#limitations-and-responsible-use)

A local-first research prototype for assistive image description using
**Qwen2-VL-2B**, parameter-efficient **LoRA** fine-tuning, and Apple's
**MLX** framework. The project explores a practical question: can a compact
vision-language model produce useful descriptions on consumer hardware while
declining to answer when the visual evidence is unreliable?

The repository includes the complete experimental path from COCO preparation
to MLX fine-tuning, inference, evaluation, and an interactive Streamlit demo.
Images stay on the user's machine during inference.

> [!IMPORTANT]
> This is an experimental captioning system, not a safety-certified assistive
> device. The current results use a small COCO 2017 subset and should not be
> interpreted as evidence of clinical, accessibility, or real-world safety.

## Research contribution

This project brings together four reproducible components:

- **Efficient local adaptation:** LoRA fine-tuning of Qwen2-VL-2B on Apple
  Silicon without training the full model.
- **Trust-aware generation:** the interface asks the model to return
  `unanswerable` for blurry, corrupted, or otherwise unclear inputs, followed
  by a lightweight output heuristic.
- **Private local inference:** uploaded images are processed locally with MLX
  rather than sent to a hosted inference API.
- **Open evaluation artifacts:** predictions, aggregate metrics, plots, and
  qualitative comparisons are included for inspection and extension.

The intended contribution is a transparent baseline that researchers and
developers can reproduce, critique, and improve—not a claim that uncertainty
or hallucination is solved.

## System overview

```mermaid
flowchart LR
    A["COCO 2017 images and captions"] --> B["JSONL conversation data"]
    B --> C["Qwen2-VL-2B + MLX LoRA"]
    C --> D["LoRA adapter"]
    D --> E["Local caption generation"]
    E --> F["BLEU and ROUGE-L evaluation"]
    E --> G["Streamlit trust-aware demo"]
    G --> H["Description or 'unanswerable'"]
```

The primary implementation is the Qwen2-VL/MLX path in
`scripts/train_mlx.sh`, `scripts/inference.py`, and `app.py`. The repository
also retains earlier LLaVA/Transformers experiments for provenance; those are
not the source of the Qwen2-VL results reported below.

## Results

The checked-in evaluation compares the base model with the LoRA-adapted model
on 100 COCO 2017 validation images using multiple reference captions.

| Metric | Base Qwen2-VL | LoRA-adapted | Absolute change |
|:--|--:|--:|--:|
| BLEU-1 | 11.44 | **61.79** | +50.35 |
| BLEU-2 | 4.59 | **33.53** | +28.95 |
| BLEU-3 | 1.34 | **18.98** | +17.64 |
| BLEU-4 | 2.37 | **25.72** | +23.35 |
| ROUGE-L | 11.87 | **52.15** | +40.28 |

![Base and fine-tuned metric comparison](manuscript_draft/metrics_comparison.png)

These scores are stored in [`results/metrics.json`](results/metrics.json) and
can be regenerated with the evaluation workflow below. Because the current
prototype fine-tunes on captions derived from the COCO validation split and
evaluates a subset from the same prepared data, the numbers measure pipeline
fit rather than held-out generalization. A strict train/validation/test split
is a priority for future work.

## Requirements

- macOS on Apple Silicon (M1 or newer recommended)
- Python 3.10 or newer
- Sufficient free disk space for Qwen2-VL weights and COCO 2017 data
- Enough unified memory for the selected model and training configuration (the
  documented experiment used an Apple M4 Pro with 24 GB)

The primary MLX workflow is Apple-Silicon-specific. Dataset conversion and
metric evaluation can run on other platforms, but the included demo and MLX
training path assume macOS.

## Quick start

Clone the repository and create an isolated environment:

```bash
git clone https://github.com/ajit1203/Trustworthy-assistive-VQA-.git
cd Trustworthy-assistive-VQA-

python3 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt streamlit
```

Run the demo with the base model:

```bash
streamlit run app.py
```

Open <http://localhost:8501>, disable **Use Fine-tuned Model** if no local
adapter is present, upload a JPG or PNG image, and generate a description. The
model weights are downloaded on first use.

## Reproducing the experiment

Run all commands from the repository root.

### 1. Download COCO 2017

```bash
python scripts/download_coco.py
```

This downloads the validation images and captions into `data/`. Large raw
images and annotation archives are excluded from Git.

### 2. Prepare MLX conversation data

```bash
python scripts/convert_coco_to_llava.py
```

The converter creates `data/train.jsonl`, with one captioning conversation per
image. The checked-in file contains 5,000 records. To materialize the optional
Hugging Face Arrow representation, run:

```bash
python scripts/build_hf_dataset.py
```

### 3. Fine-tune the LoRA adapter

```bash
python scripts/train_mlx.sh
```

Despite its historical `.sh` suffix, this launcher is a Python program. Its
current defaults use Qwen2-VL-2B, rank 4, alpha 16, batch size 2, and 200
iterations. The resulting adapter is written under
`checkpoints/qwen2vl_coco_lora/`, which is intentionally ignored by Git.

### 4. Generate base and adapted predictions

```bash
python scripts/inference.py
```

Inference evaluates the first 100 prepared samples. It writes base predictions
to `results/predictions_base.json` and, when an adapter is available,
fine-tuned predictions to `results/predictions_finetuned.json`.

### 5. Evaluate and visualize

```bash
python scripts/evaluate_metrics.py
python scripts/generate_plots.py
```

Evaluation reports corpus BLEU-1 through BLEU-4 with SacreBLEU and mean
best-reference ROUGE-L with stemming. The plotting script generates the metric
comparison and an HTML qualitative report.

## Repository layout

```text
.
├── app.py                      # Streamlit inference and trust-aware fallback
├── configs/                    # Earlier LLaVA experiment configuration
├── data/                       # Prepared metadata; raw COCO assets are ignored
├── docs/                       # Architecture, walkthrough, and project report
├── manuscript_draft/           # Results table, plot, and qualitative analysis
├── results/                    # Predictions and computed metrics
├── scripts/
│   ├── download_coco.py        # COCO 2017 downloader
│   ├── convert_coco_to_llava.py # COCO-to-MLX JSONL conversion
│   ├── train_mlx.sh            # Primary Qwen2-VL MLX LoRA trainer (Python)
│   ├── inference.py            # Base/adapted model generation
│   ├── evaluate_metrics.py     # BLEU and ROUGE-L evaluation
│   └── generate_plots.py       # Quantitative and qualitative artifacts
└── requirements.txt
```

## Trust mechanism

The demo uses two complementary safeguards:

1. The prompt explicitly asks the model to assess image quality and output
   `unanswerable` when the input is blurry, corrupted, or unclear.
2. A deterministic keyword heuristic maps captions that acknowledge poor
   visibility back to `unanswerable`.

This is a useful interface experiment, not calibrated uncertainty estimation.
The heuristic can produce both false acceptances and false rejections and has
not yet been benchmarked on a dedicated corruption dataset.

## Limitations and responsible use

- **No held-out benchmark:** the reported subset overlaps the prepared
  fine-tuning data distribution.
- **Captioning, not general VQA:** the implemented task is open-ended image
  description with a fixed prompt.
- **Domain mismatch:** COCO contains everyday scenes, not a dedicated corpus of
  scientific or accessibility-focused images.
- **Uncalibrated abstention:** `unanswerable` behavior is prompt- and
  keyword-based, not tied to a statistical confidence estimate.
- **Language and cultural bias:** outputs inherit biases from the base model and
  COCO annotations.
- **Hallucination remains possible:** descriptions must not be treated as a
  substitute for human judgment in safety-critical settings.

Recommended next experiments include held-out evaluation, controlled image
corruptions, abstention precision/recall, human usefulness studies with blind
and low-vision participants, and comparison with calibrated confidence or
selective-generation methods.

## Contributing

Research contributions are welcome. High-impact areas include:

- creating leakage-free data splits and reproducible experiment manifests;
- evaluating abstention on blur, occlusion, low-light, and corruption suites;
- adding accessibility-centered human evaluation protocols;
- improving model-agnostic confidence estimation;
- testing newer compact VLMs and adapter configurations; and
- aligning legacy scripts and documentation with the primary MLX workflow.

Please open an issue before a substantial change so the experimental question,
evaluation plan, and expected artifacts can be agreed upon. Pull requests
should include a concise methodology description, exact commands, hardware and
software versions, random seeds where applicable, and before/after results.

## Citation

If this repository supports your work, cite it as software:

```bibtex
@software{trustworthy_assistive_vision_captioning_2026,
  title  = {Trustworthy Assistive Vision Captioning on Apple Silicon},
  author = {Project Contributors},
  year   = {2026},
  url    = {https://github.com/ajit1203/Trustworthy-assistive-VQA-}
}
```

## Acknowledgements

This work builds on [Qwen2-VL](https://github.com/QwenLM/Qwen2-VL),
[MLX](https://github.com/ml-explore/mlx),
[MLX-VLM](https://github.com/Blaizzy/mlx-vlm), and the
[COCO dataset](https://cocodataset.org/). We thank the maintainers and dataset
contributors whose open work makes small-scale local VLM research possible.

## License

No project license has been added yet. Until one is provided, copyright remains
with the repository contributors and reuse is not automatically granted. Model
weights and datasets are also subject to their respective upstream licenses.
