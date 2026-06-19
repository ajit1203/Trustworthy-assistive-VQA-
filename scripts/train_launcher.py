import multiprocessing
import os
import sys

# Set spawn method before any other imports that might initialize a GPU context
if __name__ == "__main__":
    if sys.platform == "darwin":
        multiprocessing.set_start_method("spawn", force=True)
    
    # Now we can import and run
    from mlx_vlm import train
    
    # We'll mimic the command line arguments
    # mlx_vlm.train.main() handles argparse
    # We can pass our own args
    
    args = [
        "--model", "llava-hf/llava-1.5-7b-hf",
        "--data", "./data",
        "--train_file", "train.jsonl",
        "--batch_size", "1",
        "--lora_layers", "16",
        "--iters", "200", # Reduced slightly for the test
        "--output_dir", "./checkpoints/mlx_lora_llava"
    ]
    
    # Setup sys.argv
    sys.argv = ["mlx_vlm.train"] + args
    
    print("Launching MLX training with 'spawn' start method...")
    train.main()
