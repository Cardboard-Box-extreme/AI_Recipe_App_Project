import argparse
import time
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

#file locations
PROJECT_FOLDER = Path(__file__).resolve().parent.parent
BASE_MODEL_NAME = "google/flan-t5-base"
TUNED_MODEL_FOLDER = PROJECT_FOLDER / "models" / "recipe_steps_t5"
TEST_FILE = PROJECT_FOLDER / "data" / "processed" / "test.jsonl"
RESULTS_FOLDER = PROJECT_FOLDER / "results"
GENERATED_OUTPUT_FILE = RESULTS_FOLDER / "generated_outputs.csv"

#settings
NUM_BEAMS = 4
NO_REPEAT_NGRAM_SIZE = 3
GENERATION_BATCH_SIZE = 16
MAX_NEW_TOKENS = 384
MAX_INPUT_TOKENS = 256
QUICK_RUN_EXAMPLES = 10



def load_model(model_location, device):
    tokenizer = AutoTokenizer.from_pretrained(str(model_location))
    model = AutoModelForSeq2SeqLM.from_pretrained(str(model_location)).to(device)
    model.eval()
    return tokenizer, model


def generate_steps_for_batch(model, tokenizer, input_texts, device, no_repeat_ngram_size=0):
    inputs = tokenizer(
        input_texts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=MAX_INPUT_TOKENS,
    ).to(device)

    with torch.no_grad(), torch.autocast(device_type=device, dtype=torch.bfloat16):
        output_ids = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            num_beams=NUM_BEAMS,
            no_repeat_ngram_size=no_repeat_ngram_size,  # 0 means "allow repeats"
        )
    return tokenizer.batch_decode(output_ids, skip_special_tokens=True)


def generate_all(model, tokenizer, input_texts, device, no_repeat_ngram_size=0):
    all_outputs = []
    for start in range(0, len(input_texts), GENERATION_BATCH_SIZE):
        batch_texts = input_texts[start:start + GENERATION_BATCH_SIZE]
        all_outputs.extend(
            generate_steps_for_batch(model, tokenizer, batch_texts, device, no_repeat_ngram_size)
        )
        print(f"  {len(all_outputs)}/{len(input_texts)} done")
    return all_outputs



if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="Test to see if any errors occur before full generation")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Using device:", device)

    test_df = pd.read_json(TEST_FILE, lines=True)
    output_file = GENERATED_OUTPUT_FILE
    if args.quick:
        test_df = test_df.head(QUICK_RUN_EXAMPLES)
        output_file = RESULTS_FOLDER / "generated_outputs_quick.csv"

    generated_df = test_df[["id", "name", "input_text", "target_text"]].copy()
    input_texts = generated_df["input_text"].tolist()
    RESULTS_FOLDER.mkdir(exist_ok=True)

    #The original untuned base model
    print("\nGenerating with the UNTUNED model...")
    start_time = time.time()
    tokenizer, base_model = load_model(BASE_MODEL_NAME, device)
    generated_df["untuned_output"] = generate_all(base_model, tokenizer, input_texts, device)
    generated_df.to_csv(output_file, index=False)
    print(f"Untuned took {(time.time() - start_time) / 60:.1f} minutes")
    del base_model
    if device == "cuda":
        torch.cuda.empty_cache()

    #the tuned model 
    print("\nGenerating with the TUNED model...")
    start_time = time.time()
    tokenizer, tuned_model = load_model(TUNED_MODEL_FOLDER, device)
    generated_df["tuned_output"] = generate_all(tuned_model, tokenizer, input_texts, device)
    generated_df.to_csv(output_file, index=False)
    print(f"Tuned took {(time.time() - start_time) / 60:.1f} minutes")

    #same tuned model but now blocking repeated 3-word phrases as it seemed to have issues with repeating itself before
    print("\nGenerating with the TUNED model + repetition control...")
    start_time = time.time()
    generated_df["tuned_output_noRepeat"] = generate_all(
        tuned_model, tokenizer, input_texts, device, no_repeat_ngram_size=NO_REPEAT_NGRAM_SIZE
    )
    generated_df.to_csv(output_file, index=False)
    print(f"Tuned + repetition control took {(time.time() - start_time) / 60:.1f} minutes")

    print("\nSaved:", output_file)
    first_row = generated_df.iloc[0]
    for column_name in ["input_text", "target_text", "untuned_output", "tuned_output", "tuned_output_noRepeat"]:
        print(f"\n--- {column_name} ---\n{first_row[column_name]}")