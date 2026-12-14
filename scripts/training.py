import re
from pathlib import Path
import pandas as pd


PROJECT_FOLDER = Path(__file__).resolve().parent.parent
Cleaned_Data = PROJECT_FOLDER / "data" / "processed"
Cleaned_Recipes = "recipes_clean.parquet"
REFERENCE_FOLDER = PROJECT_FOLDER / "data" / "reference"

#General settings
MAX_INGREDIENTS = 12
MIN_STEPS = 3
MAX_STEPS = 12
MIN_RATING_COUNT = 5
MIN_RATING_MEAN = 4.0
MAX_TARGET_CHARACTERS = 1200
TRAIN_SIZE = 10000 #may increase later if time is available
VALIDATION_SIZE = 300
TEST_SIZE = 500
RANDOM_SEED = 42

NOISY_STEP_PHRASES = ["make a choice and proceed with recipe"] #a general phrase which appears but only "distracts" the model


def tidy_step_text(step_text):
    step_text = re.sub(r"\s+", " ", step_text).strip()
    step_text = re.sub(r"\s+([,.;:!?)])", r"\1", step_text)   #removes any unusal gaps that some writers may include such as "then ," to "then,"
    step_text = re.sub(r"\(\s+", "(", step_text)               #similar to before but for brackets
    step_text = re.sub(r"(\d)\s*/\s*(\d)", r"\1/\2", step_text)  #agin but for fractions
    if step_text:
        step_text = step_text[0].upper() + step_text[1:]
        if step_text[-1] not in ".!?":
            step_text += "."
    return step_text


def clean_step_list(step_list):
    kept_steps = []
    for step_text in step_list:
        if any(phrase in step_text for phrase in NOISY_STEP_PHRASES):
            continue
        tidy_text = tidy_step_text(step_text)
        if len(tidy_text) > 1:
            kept_steps.append(tidy_text)
    return kept_steps


def format_input_text(recipe_name, ingredient_list):
    return (
        "Write simple numbered cooking steps for a beginner. "
        f"Recipe: {recipe_name}. "
        f"Ingredients: {', '.join(ingredient_list)}."
    )


def format_target_text(step_list):
    return " ".join(f"{number}. {step}" for number, step in enumerate(step_list, start=1)) 



if __name__ == "__main__":
    cleaned_recipes_df = pd.read_parquet(Cleaned_Data / Cleaned_Recipes)
    #parquet returns lists back as arrays, so we convert them to plain lists for easier processing later
    cleaned_recipes_df["steps"] = cleaned_recipes_df["steps"].apply(list)
    cleaned_recipes_df["ingredients"] = cleaned_recipes_df["ingredients"].apply(list)
    print("Cleaned recipes:", len(cleaned_recipes_df))

    beginner_recipes_df = cleaned_recipes_df[
        (cleaned_recipes_df["n_ingredients"] <= MAX_INGREDIENTS)
        & (cleaned_recipes_df["n_steps"].between(MIN_STEPS, MAX_STEPS))
        & (cleaned_recipes_df["rating_count"] >= MIN_RATING_COUNT)
        & (cleaned_recipes_df["rating_mean"] >= MIN_RATING_MEAN)
    ].copy()
    print("After beginner filters:", len(beginner_recipes_df))

    #recipe names could easily appear in both trainning and test sets so we prevent any duplicates
    beginner_recipes_df = beginner_recipes_df.drop_duplicates(subset="name")
    print("After removing duplicate names:", len(beginner_recipes_df))

    beginner_recipes_df["clean_steps"] = beginner_recipes_df["steps"].apply(clean_step_list)
    beginner_recipes_df = beginner_recipes_df[
        beginner_recipes_df["clean_steps"].apply(len) >= MIN_STEPS
    ].copy()
    print("After cleaning steps:", len(beginner_recipes_df))

    beginner_recipes_df["target_text"] = beginner_recipes_df["clean_steps"].apply(format_target_text)
    beginner_recipes_df = beginner_recipes_df[
        beginner_recipes_df["target_text"].str.len() <= MAX_TARGET_CHARACTERS
    ].copy()
    print(f"After limiting answers to {MAX_TARGET_CHARACTERS} characters:", len(beginner_recipes_df))

    beginner_recipes_df["input_text"] = [
        format_input_text(name, ingredients)
        for name, ingredients in zip(beginner_recipes_df["name"], beginner_recipes_df["ingredients"])
    ]

    total_needed = TRAIN_SIZE + VALIDATION_SIZE + TEST_SIZE
    if len(beginner_recipes_df) < total_needed:
        raise SystemExit(f"Only {len(beginner_recipes_df)} recipes available, need {total_needed}. Lower TRAIN_SIZE.")

    shuffled_df = beginner_recipes_df.sample(n=total_needed, random_state=RANDOM_SEED)
    test_df = shuffled_df.iloc[:TEST_SIZE]
    validation_df = shuffled_df.iloc[TEST_SIZE:TEST_SIZE + VALIDATION_SIZE]
    train_df = shuffled_df.iloc[TEST_SIZE + VALIDATION_SIZE:]

    output_columns = ["id", "name", "input_text", "target_text", "ingredients"]
    Cleaned_Data.mkdir(parents=True, exist_ok=True)
    REFERENCE_FOLDER.mkdir(parents=True, exist_ok=True)

    for split_name, split_df in [("train", train_df), ("validation", validation_df), ("test", test_df)]:
        output_path = Cleaned_Data / f"{split_name}.jsonl"
        split_df[output_columns].to_json(output_path, orient="records", lines=True, force_ascii=False)
        print(f"Saved {split_name}: {len(split_df)} examples")

    test_df[["id", "name"]].to_csv(REFERENCE_FOLDER / "test_recipe_ids.csv", index=False)

    example_row = train_df.iloc[0]
    print("\nExample input:\n", example_row["input_text"])
    print("\nExample target:\n", example_row["target_text"])
    print("\nAverage input characters:", int(train_df["input_text"].str.len().mean()))
    print("Average target characters:", int(train_df["target_text"].str.len().mean()))