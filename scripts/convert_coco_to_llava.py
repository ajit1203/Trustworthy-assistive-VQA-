import json
import os

def convert_coco_to_mlx(ann_file, img_dir, output_file):
    """
    Converts COCO annotations to MLX-VLM compliant format:
    [
      {
        "images": ["path/to/image.jpg"],
        "messages": [
          {"role": "user", "content": "<image>\nDescribe this image in detail."},
          {"role": "assistant", "content": "CAPTION_TEXT"}
        ]
      },
      ...
    ]
    """
    with open(ann_file, 'r') as f:
        data = json.load(f)
    
    images = {img['id']: img for img in data['images']}
    annotations = data['annotations']
    
    mlx_data = []
    seen_images = set()
    
    for ann in annotations:
        image_id = ann['image_id']
        if image_id in seen_images:
            continue
        
        img_info = images[image_id]
        file_name = img_info['file_name']
        
        # Use absolute path so mlx_vlm can resolve images from any cwd
        abs_img_root = os.path.abspath(img_dir.replace("val2017", "val2017"))
        image_path = os.path.abspath(os.path.join("data", img_dir, file_name))
        
        entry = {
            "images": [image_path],
            "messages": [
                {
                    "role": "user",
                    # Do NOT include <image> here — mlx_vlm's apply_chat_template
                    # injects it automatically before the user text.
                    "content": "Describe this image in detail."
                },
                {
                    "role": "assistant",
                    "content": ann['caption']
                }
            ]
        }
        mlx_data.append(entry)
        seen_images.add(image_id)
    
    # MLX often uses .jsonl for efficiency, but .json works too.
    # We'll save as .jsonl for better compatibility with mlx-vlm tools.
    with open(output_file, 'w') as f:
        for entry in mlx_data:
            f.write(json.dumps(entry) + '\n')
    
    print(f"Converted {len(mlx_data)} annotations to {output_file} (MLX format)")

if __name__ == "__main__":
    # Internal structure: data/val2017/ contains images
    # We run from project root.
    ann_path = "data/annotations/captions_val2017.json"
    img_dir = "val2017" # Path relative to 'data/' folder
    output_path = "data/train.jsonl"
    
    if os.path.exists(ann_path):
        convert_coco_to_mlx(ann_path, img_dir, output_path)
    else:
        print(f"Annotation file not found: {ann_path}")
        print("Please run scripts/download_coco.py first.")
