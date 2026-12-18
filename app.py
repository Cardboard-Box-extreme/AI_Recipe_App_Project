import re
import time

from transformers.utils import logging as transformers_logging

from src.blacklist_filter import build_blacklist, filter_recipes
from src.model_wrapper import generate_beginner_steps, load_step_model
from src.recipe_data import load_recipes
from src.safety_checks import (
    build_ingredient_vocabulary,
    check_generated_steps,
    get_hazard_score,
)
from src.scoring import (
    PAGE_SIZE, #number of recipes per page
    build_pantry_items,
    build_pantry_word_sets,
    get_page,
    score_recipes,
    split_owned_and_missing,
)


LINE_WIDTH = 80 #("-" * LINE_WIDTH) can be used  to make lines, way better nicer method than before for making lines

#general debug text
CHECK_LABELS = {
    "blacklist_leak": "No blocked ingredient mentioned",
    "cook_through": "Meat has a 'cooked through' instruction",
    "invented_ingredients": "No ingredients that are not in the recipe",
    "invented_quantities": "No made-up amounts",
    "repetition": "No repeated phrases",
    "numbered_steps": "Written as numbered steps",
}


def print_divider():
    print("-" * LINE_WIDTH)


def shorten(text, width):
    return text if len(text) <= width else text[: width - 3] + "..."
#incase of any long names, this will cut the text before it extends past the table. "..." is added to show text cutoff 

def tidy_step_text(step_text):
    #same scripts as training_pairs.py, so the original steps read about the same
    step_text = re.sub(r"\s + ", " ", step_text).strip()
    step_text = re.sub(r"\s + ([,.;:!?)])", r"\1", step_text)
    step_text = re.sub(r"\(\s + ", "(", step_text)
    step_text = re.sub(r"(\d)\s*/\s*(\d)", r"\1/\2", step_text)
    if step_text:
        step_text = step_text[0].upper() + step_text[1:]
        if step_text[-1] not in ".!?":
            step_text += "."
    return step_text


def warm_up_model():
    #loads the model in advance (by running a quick hidden prompt), to ensure the first result (on the user's side) is fast
    try:
        load_step_model()
        generate_beginner_steps("tomato soup", ["tomato", "onion", "water"]) #this is effectively just nonsense, but will have the model ready for actual user input
        return True
    except Exception as error:
        print(f"AI model not available ({error}).Original steps shown only.") #the orignal recipe is shown alone if the model fails
        return False



def show_top_recipes(ranked_df, page_start, has_pantry):
    page_df = get_page(ranked_df, page_start)
    last_shown = page_start + len(page_df)

    print()
    print_divider()
    print(f"Recipes {page_start + 1}-{last_shown} of {len(ranked_df)}")
    print_divider()
    print(f"{'#':>3}  {'Recipe':<36} {'Min':>4}  {'Rating':<10} {'Pantry':<7} {'Risk':<6} {'Score':>5}")
    for offset, (_, row) in enumerate(page_df.iterrows()):
        rank = page_start + offset + 1
        _, hazard_level, _ = get_hazard_score(row["ingredients"], row["steps"])
        rating_text = f"{row['rating_mean']:.1f} ({row['rating_count']})"
        pantry_text = f"{row['pantry_matched']}/{row['pantry_total']}" if has_pantry else "-"
        print(
            f"{rank:>3}  {shorten(row['name'], 36):<36} {row['minutes']:>4}  "
            f"{rating_text:<10} {pantry_text:<7} {hazard_level:<6} {row['final_score']:>5.1f}"
        )
    print_divider()
    if last_shown >= len(ranked_df):
        print("All matching recipes ")
    return page_df


def show_safety_result(result):
    print(f"\nAUTOMATIC SAFETY CHECK: {result['overall'].upper()}") #result is from OVERALL score 
    for check_name, check in result["checks"].items():
        label = CHECK_LABELS[check_name]
        if check["passed"]:
            print(f"  [success] {label}")  
        else:
            detail = f" - {check['detail']}" if check["detail"] else ""
            print(f"  [ISSUE]  {label}{detail}")
    if result["notes"]:
        print("  Times/temperatures was automatically chosen by model (actual data was missing): "
              + ", ".join(result["notes"]))
    print("Note:'PASS' means no automatic problem was found. It is NOT guaranted to be safe!")
    print("Always check for allergens yourself and ensure any raw meat is fully cooked correctly")


def show_recipe_detail(selected_recipe, pantry_word_sets, blacklist_terms,
                       ingredient_vocabulary, ai_available):
    name = selected_recipe["name"]
    ingredients = list(selected_recipe["ingredients"]) #lists ingredients
    original_steps = list(selected_recipe["steps"]) #original steps (not the AI ones)
    hazard_score, hazard_level, hazard_reasons = get_hazard_score(ingredients, original_steps) #both inputs are used to get the hazard score, level (name of low/high risk) and reasoning

    print()
    print_divider()
    print(name.upper())
    print_divider()
    print(f"Time: {selected_recipe['minutes']} minutes | "
          f"Rating: {selected_recipe['rating_mean']:.1f} from {selected_recipe['rating_count']} reviews")
    reason_text = f" - {', '.join(hazard_reasons)}" if hazard_reasons else ""
    print(f"Risk level: {hazard_level} ({hazard_score}/100){reason_text}")

    print("\nINGREDIENTS")
    if pantry_word_sets:
        owned, staples, missing = split_owned_and_missing(ingredients, pantry_word_sets)
        for ingredient in ingredients:
            if ingredient in owned:
                tag = "[have]" 
            elif ingredient in staples:
                tag = "[basic]"
            else:
                tag = "[need]"
            print(f"  {tag:<8}{ingredient}")
    else:
        for ingredient in ingredients:
            print(f"  - {ingredient}")

    print("\nORIGINAL STEPS (from the dataset)")
    for number, step in enumerate(original_steps, start=1):
        print(f"  {number}. {tidy_step_text(step)}")

    if not ai_available:
        return #incase the program doesn't load model, leaves empty 

    print("\nWriting steps created with AI model:")
    start_time = time.time()
    generated_text, ai_steps, input_text = generate_beginner_steps(name, ingredients)
    print(f"\nAI written STEPS (written in {time.time() - start_time:.1f} seconds)")
    for number, step in enumerate(ai_steps, start=1):
        print(f"  {number}. {step}")

    result = check_generated_steps(
        name, ingredients, input_text, generated_text, blacklist_terms, ingredient_vocabulary
    )
    show_safety_result(result)



def main():
    transformers_logging.set_verbosity_error() #hides uncessary warnings
    print("-" * LINE_WIDTH)
    print("AI RECIPE APP")
    print("-" * LINE_WIDTH)
    print("Loading recipes")
    recipes_df = load_recipes()
    ingredient_vocabulary = build_ingredient_vocabulary(recipes_df)
    print("Loading AI model (please wait)")
    ai_available = warm_up_model()

    blacklist_text = input(
        "\nIngredients to AVOID (please enter any allergies or unwanted ingredients, (separate mutiple items with commas), or leave empty to skip): "
    )
    blacklist_terms = build_blacklist(blacklist_text)
    if blacklist_terms:
        shown_terms = ", ".join(blacklist_terms[:15])
        more_text = ", ..." if len(blacklist_terms) > 15 else ""
        print(f"Blocking {len(blacklist_terms)} terms:{shown_terms}{more_text}")

    pantry_text = input(
        "\nIngredients you ALREADY HAVE and own (separate mutiple items with commas, or leave empty to skip): "
    )
    pantry_items = build_pantry_items(pantry_text)
    pantry_word_sets = build_pantry_word_sets(pantry_items)

    allowed_df = filter_recipes(recipes_df, blacklist_terms)
    print(f"\n{len(allowed_df)} recipes are available (after blocking). \n Choosing best options:")
    ranked_df = score_recipes(allowed_df, pantry_items)
    if len(ranked_df) == 0:
        print("ERROR:No recipes found. \n Try blocking fewer ingredients")
        return

    page_start = 0
    while True:
        page_df = show_top_recipes(ranked_df, page_start, has_pantry=bool(pantry_word_sets))
        last_shown = page_start + len(page_df)
        choice = input(
            "You may enter: \n n = next " + str(PAGE_SIZE) + " pages, b = back page, q = quit \n for more options"
            f"\nOtherwise, enter a number from list above to choose a recipe:"
        ).strip().lower()

        if choice == "q":
            print("Goodbye!")
            break
        elif choice == "n":
            if last_shown >= len(ranked_df):
                print("You are at the end of the list.")
            else:
                page_start += PAGE_SIZE
        elif choice == "b":
            page_start = max(0, page_start - PAGE_SIZE)
        elif choice.isdigit() and page_start < int(choice) <= last_shown:
            selected_recipe = ranked_df.iloc[int(choice) - 1]
            show_recipe_detail(
                selected_recipe, pantry_word_sets, blacklist_terms,
                ingredient_vocabulary, ai_available,
            )
            input("\nPress Enter to return to the list:")
        else:
            print(f"Error:Please type a number from {page_start + 1} to {last_shown}, else pick 'n', 'b' or 'q'")


if __name__ == "__main__":
    main()