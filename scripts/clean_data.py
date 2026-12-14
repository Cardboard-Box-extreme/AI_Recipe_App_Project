import ast
from pathlib import Path
import pandas as pd


PROJECT_FOLDER = Path(__file__).resolve().parent.parent
RAW_DATA_FOLDER = PROJECT_FOLDER / "data" / "raw"
RECIPES_FILE = "RAW_recipes.csv"
INTERACTIONS_FILE = "RAW_interactions.csv"

Cleaned_Data = PROJECT_FOLDER / "data" / "processed"
Cleaned_Recipes = "recipes_clean.parquet"

#settings 
MIN_MINUTES = 1
MAX_MINUTES = 240
RATING_PRIOR_WEIGHT = 5 #used to try and average the ratings, outliers are less likely to screw results



def parse_list_columns(table):
    #columns are saved as "['a', 'b']", though this is text and not an actual list which the model can use
    #"literal_eval" converts the text into a list for use
    for column_name in ["steps", "tags", "ingredients", "nutrition"]:
        table[column_name] = table[column_name].apply(ast.literal_eval)
    return table


def adjust_rating_table(valid_ratings_df):
    #Displays the average rating, number of ratings, and an adjusted score
    overall_rating_mean = valid_ratings_df["rating"].mean()

    rating_table = (
        valid_ratings_df.groupby("recipe_id")["rating"]
        .agg(rating_mean="mean", rating_count="count")
        .reset_index()
    )

    #ratings are calculated, prior weight are used to try and average the ratings, preventing outliers from heavily affecting results
    rating_table["rating_score"] = (
        rating_table["rating_count"] * rating_table["rating_mean"] + RATING_PRIOR_WEIGHT * overall_rating_mean) / (rating_table["rating_count"] + RATING_PRIOR_WEIGHT
        )

    return rating_table


def clean_recipes(raw_recipes_df, rating_table, overall_rating_mean):
    print("\nRecipes at the start:", len(raw_recipes_df))

    cleaned_recipes_df = raw_recipes_df.dropna(subset=["name"]).copy()
    print("After removing missing names:", len(cleaned_recipes_df))

    #cleaned up names by removing repeated spaces and trims any ends
    cleaned_recipes_df["name"] = (
        cleaned_recipes_df["name"].str.replace(r"\s+", " ", regex=True).str.strip()
    )

    cleaned_recipes_df = cleaned_recipes_df[
        cleaned_recipes_df["minutes"].between(MIN_MINUTES, MAX_MINUTES)
    ]
    print(f"After keeping {MIN_MINUTES}-{MAX_MINUTES} minutes:", len(cleaned_recipes_df))

    cleaned_recipes_df = cleaned_recipes_df[
        (cleaned_recipes_df["n_steps"] >= 1) & (cleaned_recipes_df["n_ingredients"] >= 1)
    ]
    print("After requiring steps and ingredients:", len(cleaned_recipes_df))

    cleaned_recipes_df = parse_list_columns(cleaned_recipes_df)

    #recipes with no ratings get a neutral (overall average) score
    cleaned_recipes_df = cleaned_recipes_df.merge(
        rating_table, left_on="id", right_on="recipe_id", how="left"
    )
    cleaned_recipes_df["rating_count"] = (
        cleaned_recipes_df["rating_count"].fillna(0).astype(int)
    )
    cleaned_recipes_df["rating_score"] = cleaned_recipes_df["rating_score"].fillna(
        overall_rating_mean
    )

    #removes any other coulmn which isn't needed for training or the program
    cleaned_recipes_df = cleaned_recipes_df[
        [
            "id", "name", "minutes", "tags", "nutrition", "n_steps", "steps",
            "ingredients", "n_ingredients", "rating_mean", "rating_count", "rating_score",
        ]
    ]
    return cleaned_recipes_df


if __name__ == "__main__":
    print("Loading raw files (this can take a minute)...")
    raw_recipes_df = pd.read_csv(RAW_DATA_FOLDER / RECIPES_FILE)
    raw_interactions_df = pd.read_csv(RAW_DATA_FOLDER / INTERACTIONS_FILE)

    #removes any rows with 0 as this means no ratings were found
    valid_ratings_df = raw_interactions_df[raw_interactions_df["rating"] > 0]
    print("Ratings kept:", len(valid_ratings_df), "of", len(raw_interactions_df))

    overall_rating_mean = valid_ratings_df["rating"].mean()
    rating_table = adjust_rating_table(valid_ratings_df)

    cleaned_recipes_df = clean_recipes(raw_recipes_df, rating_table, overall_rating_mean)

    Cleaned_Data.mkdir(parents=True, exist_ok=True)
    output_path = Cleaned_Data / Cleaned_Recipes
    cleaned_recipes_df.to_parquet(output_path, index=False)

    print("\nSaved:", output_path)
    print("Final recipe count:", len(cleaned_recipes_df))
    print("Recipes with no ratings:", (cleaned_recipes_df["rating_count"] == 0).sum())
    print("\nMinutes summary:")
    print(cleaned_recipes_df["minutes"].describe())
    print("\nRating score summary:")
    print(cleaned_recipes_df["rating_score"].describe())
    print("\nExample cleaned recipe:")
    print(cleaned_recipes_df.iloc[0])