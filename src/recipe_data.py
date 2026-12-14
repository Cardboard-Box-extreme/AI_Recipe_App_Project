from pathlib import Path
import pandas as pd

PROJECT_FOLDER = Path(__file__).resolve().parent.parent
CLEANED_RECIPES_PATH = PROJECT_FOLDER / "data" / "processed" / "recipes_clean.parquet"


def load_recipes(file_path=CLEANED_RECIPES_PATH):
    recipes_df = pd.read_parquet(file_path)
    #parquet converts lists back as arrays, so it is converted again into plain lists
    for column_name in ["steps", "tags", "ingredients"]:
        recipes_df[column_name] = recipes_df[column_name].apply(list)
    return recipes_df