#
# Fine-tuning script for a code generation model
#
# This script uses the Hugging Face transformers library to fine-tune a
# pre-trained language model on a custom dataset for code generation.
#
# Usage:
#   1. Install the required libraries:
#      pip install transformers datasets torch accelerate
#   2. Make sure you have a GPU available for fine-tuning.
#   3. Run the script:
#      python finetune.py
#

import torch
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
)

# --- Configuration ---
MODEL_NAME = "Salesforce/codegen-350M-mono"  # You can choose another model like "codellama/CodeLlama-7b-hf"
DATASET_PATH = r"C:\Users\DELL\Desktop\PROJECTS\Rego_Agent\TEST_REPOS\TEST_12August\FineTuning\finetune1.1\synthetic_data.jsonl" # Path to your JSONL dataset
OUTPUT_DIR = "./finetuned_model"  # Directory to save the fine-tuned model
TRAINING_ARGS = {
    "output_dir": OUTPUT_DIR,
    "num_train_epochs": 3,
    "per_device_train_batch_size": 4,
    "per_device_eval_batch_size": 4,
    "warmup_steps": 500,
    "weight_decay": 0.01,
    "logging_dir": "./logs",
    "logging_steps": 10,
}

def main():
    # --- Load and prepare the dataset ---
    print("Loading and preparing the dataset...")
    dataset = load_dataset("json", data_files=DATASET_PATH, split="train")

    # --- Load the tokenizer and model ---
    print(f"Loading the tokenizer and model for {MODEL_NAME}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, force_download=True)
    tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, force_download=True)

    # --- Tokenize the dataset ---
    def tokenize_function(examples):
        tokenized_inputs = tokenizer(examples["text"], truncation=True, padding="max_length", max_length=512)
        tokenized_inputs["labels"] = tokenized_inputs["input_ids"].copy()
        return tokenized_inputs

    tokenized_dataset = dataset.map(tokenize_function, batched=True)

    # --- Define the training arguments ---
    training_args = TrainingArguments(**TRAINING_ARGS)

    # --- Create the Trainer ---
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_dataset,
    )

    # --- Start the fine-tuning ---
    print("Starting the fine-tuning process...")
    trainer.train()
    print("Fine-tuning finished.")

    # --- Save the fine-tuned model ---
    print(f"Saving the fine-tuned model to {OUTPUT_DIR}...")
    trainer.save_model(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print("Model saved successfully.")

if __name__ == "__main__":
    main()
