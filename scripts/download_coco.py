import os
import zipfile
import requests
from tqdm import tqdm

def download_file(url, filename):
    response = requests.get(url, stream=True)
    total_size = int(response.headers.get('content-length', 0))
    block_size = 1024
    t = tqdm(total=total_size, unit='iB', unit_scale=True)
    with open(filename, 'wb') as f:
        for data in response.iter_content(block_size):
            t.update(len(data))
            f.write(data)
    t.close()

def setup_coco_val():
    data_dir = "data"
    os.makedirs(data_dir, exist_ok=True)

    urls = {
        "val2017_images": "http://images.cocodataset.org/zips/val2017.zip",
        "annotations": "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
    }

    for name, url in urls.items():
        zip_path = os.path.join(data_dir, f"{name}.zip")
        if not os.path.exists(zip_path):
            print(f"Downloading {name}...")
            download_file(url, zip_path)
        
        print(f"Extracting {name}...")
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(data_dir)
        
        # Optional: remove zip after extraction
        # os.remove(zip_path)

if __name__ == "__main__":
    setup_coco_val()
    print("COCO Validation set is ready in 'data/' directory.")
