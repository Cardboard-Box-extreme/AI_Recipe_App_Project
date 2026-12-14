import re
import time
from functools import lru_cache

import pandas as pd


#starting weights (up to 1 total)
#ease is rated higher because target users would likely be beginners.
SCORE_WEIGHTS = {"time": 0.25, "ease": 0.30, "rating": 0.25, "pantry": 0.20}
PAGE_SIZE = 10

#settings
MIN_RATING_COUNT_SHOWN = 3     #hides recipes with ratings lower than this
MIN_BEST_MINUTES = 15         #if a recipe is this time or faster = full time score
MAX_WORST_MINUTES = 120       #if a recipe is this time or slower = zero time score
#Else if between, they are rated more for being faster
EASY_STEPS, HARD_STEPS = 3, 15 #3 is considered easy, 15 is considered hard. 
EASY_INGREDIENTS, HARD_INGREDIENTS = 3, 15 #same as before, both will rate a lower number higher if between
EQUIPMENT_PENALTY = 0.3 #recipes loses points if special equipment is required
EASY_TAG_BONUS = 0.1 #bonus points for recipes tagged as easy (is inherently biased by the creator but should generally be reliable for target users)

EQUIPMENT_KEYWORDS = [
    "blender", "food processor", "stand mixer", "electric mixer", "hand mixer",
    "sous vide", "pressure cooker", "slow cooker", "crock pot", "crockpot",
    "air fryer", "deep fryer", "deep-fat fryer", "thermometer", "smoker", 
    "blowtorch", "kitchen torch", "wok", "bread machine", "ice cream maker", 
    "food mill", "pastry bag", "piping bag", "grill", "barbecue",
]

#assumes to be a kitchen staple (should be available for most people)
ASSUMED_STAPLES = {
    "salt", "pepper", "black pepper", "water", "oil", "cooking oil",
    "vegetable oil", "olive oil", "cold water", "warm water", "hot water",
    "boiling water", "ice",
}

EQUIPMENT_PATTERN = re.compile(
    r"\b(?:" + "|".join(re.escape(word) for word in EQUIPMENT_KEYWORDS) + r")\b"
)


def normalise_word(word):
    #pluaral handling 
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    if word.endswith("oes") and len(word) > 4:
        return word[:-2]
    if word.endswith("s") and not word.endswith("ss") and len(word) > 3:
        return word[:-1]
    return word


@lru_cache(maxsize=None)
def ingredient_words(ingredient_text):
    words = re.findall(r"[a-z]+", ingredient_text.lower())
    return frozenset(normalise_word(word) for word in words)


def build_pantry_items(user_text):
    return [item.strip().lower() for item in user_text.split(",") if item.strip()]


def build_pantry_word_sets(pantry_items):
    word_sets = [ingredient_words(item) for item in pantry_items]
    return [words for words in word_sets if words]


def is_staple(ingredient):
    return ingredient.lower().strip() in ASSUMED_STAPLES


def is_in_pantry(ingredient, pantry_word_sets):
    #a check to see if the ingredient is the "right" item
    #"onion" can match into "yellow onions", but "chicken breast" does not match "chicken" as it techically different 
    #(here the chicken means whole chicken while a breast only means there is breast meat)
    #Might not be the most ideal system but should work for now
    words = ingredient_words(ingredient)
    return any(pantry_words <= words for pantry_words in pantry_word_sets)


def count_pantry_matches(ingredients, pantry_word_sets):
    matched = 0
    non_staple_total = 0
    for ingredient in ingredients:
        if is_staple(ingredient):
            continue
        non_staple_total += 1
        if is_in_pantry(ingredient, pantry_word_sets):
            matched += 1
    return matched, non_staple_total


def split_owned_and_missing(ingredients, pantry_word_sets):
    #recipe screen, shows the user what they have, general staples items they may need and what to buy if needed
    owned, staples, missing = [], [], []
    for ingredient in ingredients:
        if is_staple(ingredient):
            staples.append(ingredient)
        elif is_in_pantry(ingredient, pantry_word_sets):
            owned.append(ingredient)
        else:
            missing.append(ingredient)
    return owned, staples, missing



def score_recipes(recipes_df, pantry_items):
    scored_df = recipes_df[recipes_df["rating_count"] >= MIN_RATING_COUNT_SHOWN].copy()
    pantry_word_sets = build_pantry_word_sets(pantry_items)

    #time rating starts at 1.0 at 15 minutes or less, falling to 0.0 at 120 minutes or more
    time_range = MAX_WORST_MINUTES - MIN_BEST_MINUTES
    scored_df["time_score"] = (
        1 - (scored_df["minutes"] - MIN_BEST_MINUTES) / time_range
    ).clip(0, 1)

    #ease rating is considered as fewer steps and ingredients as easier, while need of special equipment is a penalty
    step_score = (
        1 - (scored_df["n_steps"] - EASY_STEPS) / (HARD_STEPS - EASY_STEPS)
    ).clip(0, 1)
    ingredient_score = (
        1 - (scored_df["n_ingredients"] - EASY_INGREDIENTS) / (HARD_INGREDIENTS - EASY_INGREDIENTS)
    ).clip(0, 1)
    steps_text = scored_df["steps"].apply(lambda steps: " ".join(steps).lower())
    scored_df["needs_equipment"] = steps_text.apply(
        lambda text: EQUIPMENT_PATTERN.search(text) is not None
    )
    has_easy_tag = scored_df["tags"].apply(lambda tags: "easy" in tags)
    scored_df["ease_score"] = (
        0.5 * step_score
        + 0.5 * ingredient_score
        - EQUIPMENT_PENALTY * scored_df["needs_equipment"]
        + EASY_TAG_BONUS * has_easy_tag
    ).clip(0, 1)

    scored_df["rating_pct"] = scored_df["rating_score"].rank(pct=True)

    #pantry is a record of any ingredients the user already has (which aren't staples)
    match_pairs = scored_df["ingredients"].apply(
        lambda items: count_pantry_matches(items, pantry_word_sets)
    )
    scored_df["pantry_matched"] = match_pairs.apply(lambda pair: pair[0])
    scored_df["pantry_total"] = match_pairs.apply(lambda pair: pair[1])
    scored_df["pantry_share"] = scored_df["pantry_matched"] / scored_df["pantry_total"].clip(lower=1)

    #if the user has no pantry,it can be ignored and other weights are rescaled
    weights = dict(SCORE_WEIGHTS)
    if not pantry_word_sets:
        weights["pantry"] = 0
    total_weight = sum(weights.values())

    scored_df["final_score"] = 100 * (
        weights["time"] * scored_df["time_score"]
        + weights["ease"] * scored_df["ease_score"]
        + weights["rating"] * scored_df["rating_pct"]
        + weights["pantry"] * scored_df["pantry_share"]
    ) / total_weight

    #ratings are ranked by final score (rating count is used for tie-breakers)
    ranked_df = scored_df.sort_values(
        ["final_score", "rating_count"], ascending=[False, False]
    ).reset_index(drop=True)
    return ranked_df


def get_page(ranked_df, page_start):
    return ranked_df.iloc[page_start:page_start + PAGE_SIZE]


#quick test using command below
# python -m src.scoring
if __name__ == "__main__":
    from src.blacklist_filter import build_blacklist, filter_recipes
    from src.recipe_data import load_recipes

    recipes_df = load_recipes()
    allowed_df = filter_recipes(recipes_df, build_blacklist("nuts, dairy"))
    pantry_items = build_pantry_items("eggs, rice, onion")

    start_time = time.time()
    ranked_df = score_recipes(allowed_df, pantry_items)
    print(f"Scored {len(ranked_df)} recipes in {time.time() - start_time:.1f} seconds")

    columns_to_show = [
        "name", "minutes", "n_steps", "n_ingredients",
        "pantry_matched", "pantry_total", "needs_equipment", "final_score",
    ]
    print(get_page(ranked_df, 0)[columns_to_show].to_string())
    print("\nNext page:")
    print(get_page(ranked_df, PAGE_SIZE)[columns_to_show].to_string())