import torch
from transformers import LlavaForConditionalGeneration, LlavaProcessor, Trainer, TrainingArguments, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from datasets import load_dataset
import json
import os
from PIL import Image

def train_lora():
    # Load Config
    with open("configs/lora_config.json", "r") as f:
        config = json.load(f)

    model_id = config["model_name_or_path"]
    
    # 1. Load Processor
    processor = LlavaProcessor.from_pretrained(model_id)

    # 2. BitsAndBytes Config for QLoRA
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16
    )

    # 3. Load Model
    model = LlavaForConditionalGeneration.from_pretrained(
        model_id,
        quantization_config=bnb_config,
        device_map="auto"
    )

    # 4. Prepare for LoRA
    model = prepare_model_for_kbit_training(model)
    lora_config = LoraConfig(
        r=config["lora_r"],
        lora_alpha=config["lora_alpha"],
        target_modules=config["target_modules"],
        lora_dropout=config["lora_dropout"],
        bias="none",
        task_type="CAUSAL_LM"
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # 5. Load Dataset
    # For simplicity, we use the JSON we created
    with open("data/coco_llava_format.json", "r") as f:
        raw_data = json.load(f)

    def collate_fn(batch):
        # batch is a list of entries from raw_data
        images = []
        texts = []
        for item in batch:
            # item['image'] is path like "val2017/000000000139.jpg"
            # we need to join with "data/"
            full_img_path = os.path.join("data", item["image"])
            image = Image.open(full_img_path).convert("RGB")
            
            # format conversation
            # <image>\nDescribe this image in detail.
            messages = [
                {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "Describe this image in detail."}]},
                {"role": "assistant", "content": [{"type": "text", "text": item["conversations"][1]["value"]}]}
            ]
            # Convert to text prompt
            text = processor.apply_chat_template(messages, add_generation_prompt=False)
            
            images.append(image)
            texts.append(text)
        
        inputs = processor(text=texts, images=images, return_tensors="pt", padding=True)
        return inputs

    # 6. Training Arguments
    training_args = TrainingArguments(
        output_dir=config["output_dir"],
        learning_rate=config["learning_rate"],
        per_device_train_batch_size=config["batch_size"],
        gradient_accumulation_steps=config["gradient_accumulation_steps"],
        num_train_epochs=config["num_epochs"],
        logging_steps=config["logging_steps"],
        save_strategy="epoch",
        evaluation_strategy="no",
        fp16=True,
        report_to="tensorboard",
        remove_unused_columns=False
    )

    # 7. Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=raw_data,
        data_collator=collate_fn
    )

    # 8. Start Training
    trainer.train()

    # 9. Save Adapter
    trainer.model.save_pretrained(config["output_dir"])

if __name__ == "__main__":
    train_lora()
