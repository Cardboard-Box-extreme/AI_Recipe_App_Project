import argparse
import json
import math
import time
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    set_seed,
)

#File location
PROJECT_FOLDER = Path(__file__).resolve().parent.parent
BASE_MODEL_NAME = "google/flan-t5-base"
TRAIN_FILE = PROJECT_FOLDER / "data" / "processed" / "train.jsonl"
VALIDATION_FILE = PROJECT_FOLDER / "data" / "processed" / "validation.jsonl"
MODEL_OUTPUT_FOLDER = PROJECT_FOLDER / "models" / "recipe_steps_t5"
CHECKPOINT_FOLDER = PROJECT_FOLDER / "models" / "checkpoints"
RESULTS_FOLDER = PROJECT_FOLDER / "results"

#settings
MAX_INPUT_TOKENS = 256
MAX_TARGET_TOKENS = 384
BATCH_SIZE = 8
LEARNING_RATE = 0.0003
NUM_EPOCHS = 3
TEST_RUN_EXAMPLES = 200
RANDOM_SEED = 42


def load_split_file(file_path):
    #reads one json file (one recipe per line) into a Hugging Face dataset
    return load_dataset("json", data_files=str(file_path), split="train")


def tokenize_examples(batch, tokenizer):
    #turns input and answer into tokens the model reads
    model_inputs = tokenizer(
        batch["input_text"], max_length=MAX_INPUT_TOKENS, truncation=True
    )
    labels = tokenizer(
        text_target=batch["target_text"], max_length=MAX_TARGET_TOKENS, truncation=True
    )
    model_inputs["labels"] = labels["input_ids"]
    return model_inputs



if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--test-run",
        action="store_true",
        help="Test to see if any errors occur before full training",
    )
    args = parser.parse_args()

    set_seed(RANDOM_SEED)

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_NAME)
    model = AutoModelForSeq2SeqLM.from_pretrained(BASE_MODEL_NAME)

    train_dataset = load_split_file(TRAIN_FILE)
    validation_dataset = load_split_file(VALIDATION_FILE)
    full_train_size = len(train_dataset)
    sample_input_text = validation_dataset[0]["input_text"]

    if args.test_run:
        train_dataset = train_dataset.select(range(TEST_RUN_EXAMPLES))
        validation_dataset = validation_dataset.select(range(50))
        num_epochs = 1
        checkpoint_folder = PROJECT_FOLDER / "models" / "test_run"
    else:
        num_epochs = NUM_EPOCHS
        checkpoint_folder = CHECKPOINT_FOLDER

    train_dataset = train_dataset.map(
        tokenize_examples,
        batched=True,
        remove_columns=train_dataset.column_names,
        fn_kwargs={"tokenizer": tokenizer},
    )
    validation_dataset = validation_dataset.map(
        tokenize_examples,
        batched=True,
        remove_columns=validation_dataset.column_names,
        fn_kwargs={"tokenizer": tokenizer},
    )

    total_steps = math.ceil(len(train_dataset) / BATCH_SIZE) * num_epochs
    warmup_steps = max(1, int(0.05 * total_steps))
    print(f"Training examples: {len(train_dataset)}, epochs: {num_epochs}, steps: {total_steps}")

    training_args = Seq2SeqTrainingArguments(
        output_dir=str(checkpoint_folder),
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        learning_rate=LEARNING_RATE,
        num_train_epochs=num_epochs,
        weight_decay=0.01,
        warmup_steps=warmup_steps,
        bf16=True,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        logging_steps=50,
        seed=RANDOM_SEED,
        report_to="none",
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=validation_dataset,
        data_collator=DataCollatorForSeq2Seq(tokenizer, model=model),
        processing_class=tokenizer,
    )

    start_time = time.time()
    trainer.train()
    elapsed_seconds = time.time() - start_time
    print(f"\nTraining took {elapsed_seconds / 60:.1f} minutes")

    if args.test_run:
        estimated_minutes = elapsed_seconds / TEST_RUN_EXAMPLES * full_train_size * NUM_EPOCHS / 60
        print(f"Estimated time for the full run: {estimated_minutes:.0f} minutes")
    else:
        MODEL_OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)
        trainer.save_model(str(MODEL_OUTPUT_FOLDER))
        tokenizer.save_pretrained(str(MODEL_OUTPUT_FOLDER))
        print("Model saved to:", MODEL_OUTPUT_FOLDER)

    #saves loss history
    RESULTS_FOLDER.mkdir(exist_ok=True)
    log_name = "training_log_test.json" if args.test_run else "training_log.json"
    with open(RESULTS_FOLDER / log_name, "w") as log_file:
        json.dump(trainer.state.log_history, log_file, indent=2)

    #quick test demo of the model
    model.eval()
    sample_inputs = tokenizer(sample_input_text, return_tensors="pt").to(model.device)
    with torch.no_grad():
        output_ids = model.generate(
            **sample_inputs, max_new_tokens=MAX_TARGET_TOKENS, num_beams=4
        )
    print("\nSample input:\n", sample_input_text)
    print("\nSample output:\n", tokenizer.decode(output_ids[0], skip_special_tokens=True))