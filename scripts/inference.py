import json
import os
from tqdm import tqdm
from mlx_vlm.utils import load
from mlx_vlm.generate import generate
from mlx_vlm.prompt_utils import apply_chat_template


def run_inference(model_path, adapter_path=None, data_file="data/train.jsonl",
                  subset_size=100, output_file="results/predictions.json"):
    os.makedirs("results", exist_ok=True)

    # Load model (with optional LoRA adapter)
    print(f"Loading model: {model_path}")
    if adapter_path:
        model, processor = load(model_path, adapter_path=adapter_path)
    else:
        model, processor = load(model_path)

    config = model.config.__dict__
    # Read test samples
    samples = []
    with open(data_file) as f:
        for i, line in enumerate(f):
            if i >= subset_size:
                break
            samples.append(json.loads(line))

    results = []
    print(f"Running inference on {len(samples)} images...")
    for item in tqdm(samples):
        img_path = os.path.join("data", item["images"][0])
        if not os.path.exists(img_path):
            continue

        # Extract the ground-truth (assistant) caption
        ground_truth = item["messages"][1]["content"]

        # Format prompt with model-specific chat template
        prompt = apply_chat_template(
            processor, config,
            "Describe this image in detail.",
            num_images=1
        )

        # Generate: signature is generate(model, processor, prompt, image, ...)
        output = generate(
            model,
            processor,
            prompt,
            img_path,
            max_tokens=150,
            verbose=False,
        )

        # Extract numeric image ID from filename
        img_id = int(os.path.splitext(os.path.basename(item["images"][0]))[0])

        results.append({
            "image_id": img_id,
            "caption": output.text.strip(),
            "ground_truth": ground_truth,
        })

    with open(output_file, "w") as f:
        json.dump(results, f, indent=2)

    print(f"Saved {len(results)} results → {output_file}")


if __name__ == "__main__":
    MODEL = "mlx-community/Qwen2-VL-2B-Instruct-bf16"
    ADAPTER = "./checkpoints/qwen2vl_coco_lora"

    # 1. Base model
    base_file = "results/predictions_base.json"
    if os.path.exists(base_file):
        print(f"=== Base Model ===\nSkipping, {base_file} already exists.")
    else:
        print("=== Base Model ===")
        run_inference(MODEL, output_file=base_file)

    # 2. Fine-tuned model
    if os.path.exists(ADAPTER):
        print("\n=== Fine-tuned Model ===")
        run_inference(MODEL, adapter_path=ADAPTER, output_file="results/predictions_finetuned.json")
    else:
        print(f"\nAdapter not found at {ADAPTER}. Run training first.")
