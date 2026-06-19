"""
Convert data/train.jsonl into a HuggingFace-compatible Arrow dataset
that mlx_vlm.lora can load via load_dataset().

The JSONL entries have this shape:
  {
    "images": ["val2017/000000000139.jpg"],
    "messages": [
      {"role": "user",      "content": "<image>\\nDescribe this image in detail."},
      {"role": "assistant", "content": "A dog runs ..."}
    ]
  }

We expand each entry into flat columns so mlx_vlm can find a
'messages' column (it accepts that directly).
"""
import json, os
from datasets import Dataset

JSONL   = "data/train.jsonl"
OUT_DIR = "data/hf_dataset"
IMG_ROOT = "data"          # images live at data/val2017/<file>

rows = []
with open(JSONL) as f:
    for line in f:
        item = json.loads(line)
        # Resolve image path relative to project root
        img_path = os.path.abspath(os.path.join(IMG_ROOT, item["images"][0]))
        rows.append({
            "images": [img_path],
            "messages": item["messages"],
        })

ds = Dataset.from_list(rows)
ds.save_to_disk(OUT_DIR)
print(f"Saved {len(ds)} records to {OUT_DIR}")
print("Columns:", ds.column_names)
