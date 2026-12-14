import re
from pathlib import Path

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

#file locations
PROJECT_FOLDER = Path(__file__).resolve().parent.parent
MODEL_LOCATION = PROJECT_FOLDER / "models" / "recipe_steps_t5"

#settings
MAX_INPUT_TOKENS = 256
MAX_NEW_TOKENS = 384
NUM_BEAMS = 4
NO_REPEAT_NGRAM_SIZE = 3   # set to 0 to allow repeated phrases

#will be filled later byload_step_model()
device = None
loaded_tokenizer = None
loaded_model = None


def load_step_model(model_location=MODEL_LOCATION):
    global device, loaded_tokenizer, loaded_model
    if loaded_model is not None:
        return  #check to see if the model is already loaded
    if not Path(model_location).exists():
        raise FileNotFoundError(f"Model folder not found: {model_location}")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    loaded_tokenizer = AutoTokenizer.from_pretrained(str(model_location))
    loaded_model = AutoModelForSeq2SeqLM.from_pretrained(str(model_location)).to(device)
    loaded_model.eval()


def build_input_text(recipe_name, ingredient_list):
    #the prompt must match format_input_text() in scripts/training_pairs.py,
    #otherwise it likely won't be able to handle a different prompt
    return (
        "Write simple numbered cooking steps for a beginner. "
        f"Recipe: {recipe_name}. "
        f"Ingredients: {', '.join(ingredient_list)}."
    )


def split_numbered_steps(generated_text):
    #splits numbered steps into a list of strings, while ignoring any numbers that aren't "step markers"   
    #this allows it to split "step 1, step 2, step 3" but "cook for 30. Then remove from heat" is not split by accident
    marker_positions = []
    expected_number = 1
    for match in re.finditer(r"(?:^|\s)(\d{1,2})\.\s+", generated_text):
        if int(match.group(1)) == expected_number:
            marker_positions.append((match.start(), match.end()))
            expected_number += 1

    if not marker_positions:
        cleaned_text = generated_text.strip()
        return [cleaned_text] if cleaned_text else []

    step_list = []
    for index, (_, step_start) in enumerate(marker_positions):
        if index + 1 < len(marker_positions):
            step_end = marker_positions[index + 1][0]
        else:
            step_end = len(generated_text)
        step_text = generated_text[step_start:step_end].strip()
        if step_text:
            step_list.append(step_text)
    return step_list


def generate_beginner_steps(recipe_name, ingredient_list):
    load_step_model()
    input_text = build_input_text(recipe_name, ingredient_list)
    inputs = loaded_tokenizer(
        input_text, return_tensors="pt", truncation=True, max_length=MAX_INPUT_TOKENS
    ).to(device)

    with torch.no_grad(), torch.autocast(
        device_type=device, dtype=torch.bfloat16, enabled=(device == "cuda")
    ):
        output_ids = loaded_model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            num_beams=NUM_BEAMS,
            no_repeat_ngram_size=NO_REPEAT_NGRAM_SIZE,
        )
    generated_text = loaded_tokenizer.decode(output_ids[0], skip_special_tokens=True)
    return generated_text, split_numbered_steps(generated_text), input_text


#quick test using command below 
# python -m src.model_wrapper
if __name__ == "__main__":
    import time

    test_ingredients = [
        "ground beef", "bacon", "onion", "velveeta cheese",
        "pizza crusts", "garlic powder", "pepper", "seasoning salt",
    ]
    for attempt in [1, 2]:
        start_time = time.time()
        generated_text, step_list, _ = generate_beginner_steps(
            "bacon cheeseburger roll up", test_ingredients
        )
        print(f"Attempt {attempt}: {time.time() - start_time:.1f} seconds")
    print("\nRaw output:\n", generated_text)
    print("\nSplit into steps:")
    for number, step in enumerate(step_list, start=1):
        print(f"  {number}. {step}")