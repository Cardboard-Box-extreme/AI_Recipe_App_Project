import re

#list of allergies and very common ingredients that people may be alergic to
#For time being, this was written by hand, but this may be better done with a dataset in the future (limited time)
ALLERGEN_GROUPS = {
    "nuts": [
        "nut","peanut", "almond", "cashew", "walnut", "pecan", "pistachio",
        "hazelnut", "brazil nut", "chestnut", 
    ],
    "dairy": [
        "milk", "cheese", "butter", "cream", "yogurt", "yoghurt", "buttermilk",
         "ghee", "parmesan", "mozzarella", "cheddar", "feta", "ricotta", 
        "cream cheese", "ice cream", "evaporated milk", "condensed milk",
    ],
    "eggs": [
        "egg", "egg white", "egg yolk", "mayonnaise",
        ],
    "gluten": [
        "wheat", "flour", "bread", "pasta", "spaghetti", "noodle",
        "macaroni", "biscuit", "cracker", "dough", "bun", "beer", 
        "bagel"
    ],
    "shellfish": [
        "shellfish", "shrimp", "prawn", "crab", "lobster", "crayfish",
        "scallop", "clam", "mussel", "oyster", "squid", "calamari",
    ],
    "fish": [
        "fish", "salmon", "tuna", "cod", "haddock", "trout", "anchovies", 
        "sardine", "mackerel", "fish sauce", "worcestershire sauce",  
    ],
    "soy": [
        "soy", "soya", "tofu", "miso", 
        ],
    "sesame": [
        "sesame", "tahini", "hummus",
        ],
}


def find_group_name(item):
    #lets "egg", "eggs" or "nut" all find their group
    for candidate in [item, item + "s", item.rstrip("s")]:
        if candidate in ALLERGEN_GROUPS:
            return candidate
    return None


def build_blacklist(user_text):
    #sorted list of every term to block
    blacklist_terms = set()
    for raw_item in user_text.lower().split(","):
        item = raw_item.strip()
        if not item:
            continue
        group_name = find_group_name(item)
        if group_name:
            blacklist_terms.update(ALLERGEN_GROUPS[group_name])
        blacklist_terms.add(item)
    return sorted(blacklist_terms)


def build_blacklist_pattern(blacklist_terms):
    if not blacklist_terms:
        return None
    # Longest terms first, whole words only, simple plurals allowed
    sorted_terms = sorted(blacklist_terms, key=len, reverse=True)
    joined_terms = "|".join(re.escape(term) for term in sorted_terms)
    return re.compile(r"\b(?:" + joined_terms + r")(?:s|es)?\b", re.IGNORECASE)


def filter_recipes(recipes_df, blacklist_terms):
    pattern = build_blacklist_pattern(blacklist_terms)
    if pattern is None:
        return recipes_df
    ingredient_text = recipes_df["ingredients"].apply(lambda items: " | ".join(items))
    is_blocked = ingredient_text.apply(lambda text: pattern.search(text) is not None)
    return recipes_df[~is_blocked]


#quick test using command below
# python -m src.blacklist_filter 
if __name__ == "__main__":
    from src.recipe_data import load_recipes

    recipes_df = load_recipes()
    blacklist_terms = build_blacklist("nuts, dairy")
    pattern = build_blacklist_pattern(blacklist_terms)
    print("Number of blocked terms:", len(blacklist_terms))

    allowed_df = filter_recipes(recipes_df, blacklist_terms)
    print("Recipes before:", len(recipes_df), "| after:", len(allowed_df))

    removed_df = recipes_df.drop(allowed_df.index).sample(5, random_state=1)
    for _, row in removed_df.iterrows():
        matched = [item for item in row["ingredients"] if pattern.search(item)]
        print("-", row["name"], "-> blocked because of:", matched)

    still_matching = allowed_df["ingredients"].apply(
        lambda items: any(pattern.search(item) for item in items)
    ).sum()
    print("Allowed recipes that still match the blacklist (Ideally 0):", still_matching)