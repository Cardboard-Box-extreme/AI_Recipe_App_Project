from pathlib import Path
import pandas as pd

#file location for raw data
RAW_DATA_FOLDER = Path(__file__).resolve().parent.parent / "data" / "raw"
RECIPES_FILE = "RAW_recipes.csv"
INTERACTIONS_FILE = "RAW_interactions.csv"


def load_raw_data():
    recipes_df = pd.read_csv(RAW_DATA_FOLDER / RECIPES_FILE)
    interactions_df = pd.read_csv(RAW_DATA_FOLDER / INTERACTIONS_FILE)
    return recipes_df, interactions_df


def print_overview(table, table_name):
    print(f"\n=== {table_name} ===")
    print("Rows:", len(table))
    print("Columns:", list(table.columns))
    print("Missing values per column:")
    print(table.isna().sum())


if __name__ == "__main__":
    recipes_df, interactions_df = load_raw_data()

    print_overview(recipes_df, "Recipes")
    print_overview(interactions_df, "Interactions")

    print("\n=== Minutes (look for extreme values) ===")
    print(recipes_df["minutes"].describe())

    example_recipe = recipes_df.iloc[0]
    print("\n=== Example recipe ===")
    print(example_recipe)

    print("\n=== Rating counts ===")
    print(interactions_df["rating"].value_counts().sort_index())