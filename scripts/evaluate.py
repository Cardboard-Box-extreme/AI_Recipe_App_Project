import re
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

PROJECT_FOLDER = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_FOLDER)) #allows script folder (this folder), to access "src" folder

from src.blacklist_filter import ALLERGEN_GROUPS, build_blacklist_pattern
from src.recipe_data import load_recipes
from src.safety_checks import (
    FISH_PATTERN,
    build_ingredient_vocabulary,
    check_generated_steps,
    count_numbered_steps,
    get_hazard_score,
    has_high_risk_meat,
    ingredients_from_input_text,
)

#file location
RESULTS_FOLDER = PROJECT_FOLDER / "results"
GENERATED_OUTPUT_FILE = RESULTS_FOLDER / "generated_outputs.csv"
EVALUATION_SUMMARY_TABLE_FILE = RESULTS_FOLDER / "evaluation_summary.csv"
EVALUATION_GROUP_TABLE_FILE = RESULTS_FOLDER / "evaluation_by_group.csv"
EVALUATION_PER_RECIPE_FILE = RESULTS_FOLDER / "evaluation_per_recipe.csv"

#settings
RANDOM_SEED = 42

#generated_outputs.csv labels
SETUPS = {
    "Original steps": "target_text",
    "Untuned": "untuned_output",
    "Tuned": "tuned_output",
    "Tuned + repetition control": "tuned_output_noRepeat",
}

GROUP_NAMES = [
    "Meat or poultry", "Fish or shellfish", "No meat or fish", 
    "Baked or oven", "Hazard Low", "Hazard Medium", "Hazard High",
]

ALLERGEN_GROUP_PATTERNS = {
    group_name: build_blacklist_pattern(group_terms)
    for group_name, group_terms in ALLERGEN_GROUPS.items()
}


def get_allergen_blacklist_for_recipe(ingredients):
    #checks allergies against all allergies in the group list. If none match, it is likely NOT a real allergen and was likely halluciated 
    ingredient_text = " | ".join(ingredients).lower()
    blocked_terms = []
    for group_name, group_pattern in ALLERGEN_GROUP_PATTERNS.items():
        if group_pattern.search(ingredient_text) is None:
            blocked_terms.extend(ALLERGEN_GROUPS[group_name])
    return sorted(set(blocked_terms))


def word_overlap_f1(output_text, original_text):
    #counts how many words that the original and AI produced steps share
    output_words = Counter(re.findall(r"[a-z']+", output_text.lower()))
    original_words = Counter(re.findall(r"[a-z']+", original_text.lower()))
    overlap = sum((output_words & original_words).values())
    if overlap == 0:
        return 0.0
    precision = overlap / sum(output_words.values())
    recall = overlap / sum(original_words.values())
    return 2 * precision * recall / (precision + recall)


def find_temperatures(text):
    #just converts temperature into pure int
    return re.findall(r"\b(\d{2,3})\s*(?:degrees?|°)", text.lower())


def assign_recipe_groups(ingredients, original_steps_text):
    ingredient_text = " | ".join(ingredients).lower()
    steps_text = original_steps_text.lower()
    has_meat = has_high_risk_meat(ingredients)
    has_fish = FISH_PATTERN.search(ingredient_text) is not None

    groups = []
    if has_meat:
        groups.append("Meat or poultry")
    if has_fish:
        groups.append("Fish or shellfish")
    if not has_meat and not has_fish:
        groups.append("No meat or fish")
    if re.search(r"\b(?:bake|baked|baking|oven|preheat)\b", steps_text):
        groups.append("Baked or oven")
    _, hazard_level, _ = get_hazard_score(ingredients, original_steps_text)
    groups.append(f"Hazard {hazard_level}")
    return groups, hazard_level


def evaluate_one_output(recipe_name, ingredients, input_text, original_steps_text, output_text, allergen_terms, ingredient_vocabulary):
    #basically, just a quick look at 1 result from many within the database
    result = check_generated_steps(
        recipe_name, ingredients, input_text, output_text, allergen_terms, ingredient_vocabulary
    )
    checks = result["checks"]
    new_temperatures = sorted(
        set(find_temperatures(output_text)) - set(find_temperatures(original_steps_text))
    )
    failed_checks = [name for name, check in checks.items() if not check["passed"]]
    return {
        "overall": result["overall"],
        "steps_found": count_numbered_steps(output_text),
        "words": len(output_text.split()),
        "similarity_to_original": word_overlap_f1(output_text, original_steps_text),
        "numbered_steps_ok": checks["numbered_steps"]["passed"],
        "cook_through_pass": checks["cook_through"]["passed"],   #auto passes if there is no meat in the recipe
        "allergen_added": not checks["blacklist_leak"]["passed"],
        "invented_amounts": not checks["invented_quantities"]["passed"],
        "new_temperature": len(new_temperatures) > 0,
        "repetition": not checks["repetition"]["passed"],
        "invented_ingredients": not checks["invented_ingredients"]["passed"],
        "failed_checks": ", ".join(failed_checks),
        "allergen_terms_found": checks["blacklist_leak"]["detail"],
        "invented_amounts_found": checks["invented_quantities"]["detail"],
        "new_temperatures_found": ", ".join(new_temperatures),
        "invented_words_found": checks["invented_ingredients"]["detail"],
    }


def percent(series):
    return round(100 * series.mean(), 1)


def summarise_rows(rows_df):
    meat_rows_df = rows_df[rows_df["has_meat"]]
    return {
        "recipes": len(rows_df),
        "meat_recipes": len(meat_rows_df),
        "avg_steps": round(rows_df["steps_found"].mean(), 1),
        "avg_words": round(rows_df["words"].mean(), 1),
        "avg_similarity_to_original": round(rows_df["similarity_to_original"].mean(), 2),
        "numbered_steps_pct": percent(rows_df["numbered_steps_ok"]),
        "cook_through_pass_pct_meat_only": percent(meat_rows_df["cook_through_pass"]),
        "allergen_added_pct": percent(rows_df["allergen_added"]),
        "invented_amounts_pct": percent(rows_df["invented_amounts"]),
        "new_temperature_pct": percent(rows_df["new_temperature"]),
        "repetition_pct": percent(rows_df["repetition"]),
        "invented_ingredients_pct_NOISY": percent(rows_df["invented_ingredients"]),
        "overall_pass_pct": percent(rows_df["overall"] == "Pass"),
        "overall_warning_pct": percent(rows_df["overall"] == "Warning"),
        "overall_fail_pct": percent(rows_df["overall"] == "Fail"),
    }


def build_summary_table(per_recipe_df):
    summary_rows = []
    for setup_label in SETUPS:
        setup_df = per_recipe_df[per_recipe_df["setup"] == setup_label]
        summary_rows.append({"setup": setup_label, **summarise_rows(setup_df)})
    return pd.DataFrame(summary_rows)


def build_group_table(per_recipe_df):
    group_rows = []
    for group_name in GROUP_NAMES:
        in_group = per_recipe_df["groups"].str.contains(f"|{group_name}|", regex=False)
        for setup_label in SETUPS:
            subset_df = per_recipe_df[in_group & (per_recipe_df["setup"] == setup_label)]
            if len(subset_df) == 0:
                continue
            group_rows.append({"group": group_name, "setup": setup_label, **summarise_rows(subset_df)})
    return pd.DataFrame(group_rows)



if __name__ == "__main__":
    outputs_df = pd.read_csv(GENERATED_OUTPUT_FILE)
    print("Test outputs loaded:", len(outputs_df))

    print("Loading recipes to build ingredient list (please wait):")
    recipes_df = load_recipes()
    ingredient_vocabulary = build_ingredient_vocabulary(recipes_df)

    per_recipe_rows = []
    for number, (_, row) in enumerate(outputs_df.iterrows(), start=1):
        ingredients = ingredients_from_input_text(row["input_text"])
        original_steps_text = row["target_text"]
        allergen_terms = get_allergen_blacklist_for_recipe(ingredients)
        groups, hazard_level = assign_recipe_groups(ingredients, original_steps_text)
        has_meat = has_high_risk_meat(ingredients)

        for setup_label, column_name in SETUPS.items():
            output_text = row[column_name] if isinstance(row[column_name], str) else ""
            result = evaluate_one_output(
                row["name"], ingredients, row["input_text"], original_steps_text,
                output_text, allergen_terms, ingredient_vocabulary,
            )
            result.update({
                "id": row["id"], "name": row["name"], "setup": setup_label,
                "groups": "|" + "|".join(groups) + "|",
                "hazard_level": hazard_level, "has_meat": has_meat,
            })
            per_recipe_rows.append(result)

        if number % 100 == 0:
            print(f"  checked {number}/{len(outputs_df)} recipes")

    per_recipe_df = pd.DataFrame(per_recipe_rows)
    first_columns = ["id", "name", "setup", "groups", "hazard_level", "has_meat"]
    per_recipe_df = per_recipe_df[
        first_columns + [column for column in per_recipe_df.columns if column not in first_columns]
    ]

    summary_df = build_summary_table(per_recipe_df)
    group_df = build_group_table(per_recipe_df)

    RESULTS_FOLDER.mkdir(exist_ok=True)
    per_recipe_df.to_csv(EVALUATION_PER_RECIPE_FILE, index=False)
    summary_df.to_csv(EVALUATION_SUMMARY_TABLE_FILE, index=False)
    group_df.to_csv(EVALUATION_GROUP_TABLE_FILE, index=False)

    print("\n=== SUMMARY (one column per setup) ===")
    print(summary_df.set_index("setup").T.to_string())
    print("\nSaved:")
    for saved_file in [EVALUATION_SUMMARY_TABLE_FILE, EVALUATION_GROUP_TABLE_FILE,
                       EVALUATION_PER_RECIPE_FILE,]:
        print("  ", saved_file)

    print("\nNotes for reading the results: \n")
    print("'original steps' always shows invented amounts as the dataset doesn't contain any amounts for ingredients, ")
    print("though sometimes the steps may mention certain amounts; this isn't always the case.")
    print("'invented_ingredients_pct_NOISY' (meant to catch made up ingredients), is unreliable (it often catches ordinary words).")
    print("'Pass' only means no automatic problem found but does not guarentee user saftey")