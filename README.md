# AI Recipe Tool

A application for young adults and teens who are unable to cook: it ranks recipes by how easy, quick, well-rated they are, and writes simple numbered steps with a locally fine-tuned language model, followed by automatic safety checks. Users may enter any ingredients to block (such as allergies) and any items to priotise (such as meats like chicken)

click on APP DEMO IMAGE.png for image

**Demo video:** 
(click on APP DEMO VIDEO.mp4)

**Model card:** [MODEL_CARD.md](MODEL_CARD.md)

## About

- **Creative inspiration:** what question or idea the project explores, and you chose it.
- **What it does:** what's the input from the user, what's the output to the user, and what the user can control.

## How it works

The app starts by asking for two typed lists: the ingredients the user must avoid, and the ingredients they already have.

The avoid list is handled by plain code, never by the AI, because it is a safety decision. Groups such as "nuts" or "dairy" are expanded into related ingredients (almond, cashew, butter, cheese and so on), and every recipe containing a match is removed.

The remaining recipes are also ranked by plain code. Each gets a score from 0 to 100 built from four parts: time, ease (the number of steps and ingredients, and whether special equipment is needed), rating (a percentile of an adjusted average, so a recipe with a few reviews cannot beat one with many), and how many of its ingredients the user already has. The weights are 0.25 for time, 0.30 for ease, 0.25 for rating and 0.20 for the pantry match. They are my own judgement, and the pantry part is dropped if the user enters no pantry.

The user sees the top 10 recipes in a table and types a number to open one, n for the next 10, b to go back or q to quit. The recipe screen shows the ingredients (marked as have, basic or need), the original steps, the AI-written steps, a risk level and an automatic safety check.

The AI part is Flan-T5-base, fine-tuned on 10,000 recipe pairs from Food.com, with a recipe title and ingredients going in and numbered steps coming out. I chose it because it is small, quick to train and runs on a laptop CPU. I did not compare it with other models.

For safety, each recipe gets a hazard score (Low, Medium or High) from keywords for raw meat, fish, eggs, alcohol, high heat and canning. The AI steps then go through six automatic checks: blocked terms, cook-through for meat, invented ingredients, invented amounts, repetition and numbered format. A "Pass" means no automatic problem was found. It does not mean the recipe is safe.

## Getting started

This project runs as Python scripts, no Colab notebook avaible.

Requirements: Python 3.12 and Anaconda (or any virtual environment). 
GPU is optional: used for training
Else the app can run on CPU (though slower).

**Or locally:**
git clone https://github.com/Cardboard-Box-extreme/AI_Recipe_App_Project
cd YOUR-REPO
conda create -n recipe-app python=3.12 -y
conda activate recipe-app

# Install PyTorch first. Pick ONE:
pip install torch --index-url https://download.pytorch.org/whl/cu128   # NVIDIA RTX 50-series GPU
pip install torch                                                       # CPU or other setups


Training settings are in [`config.yaml`](config.yaml); every training run is logged in [`experiment_log.csv`](outputs/experiment_log.csv).

## Usage

1.Run python app.py.
2.When asked for ingredients to avoid, type a comma-separated list, for example fish. Groups are expanded (for example fish also blocks tuna, salmon and Worcestershire sauce).
3.When asked what you already have, type for example chicken. Recipes using those items rank higher.
4.Read the top 10, then type a number to open a recipe, n for the next 10, b to go back or q to quit.


## Credits

- Data: Li, S. (2019) Food.com Recipes and Interactions. Kaggle. doi:10.34740/KAGGLE/DSV/783630. Recipes were written by users of Food.com (formerly GeniusKitchen). Used in: Majumder, B.P., Li, S., Ni, J. and McAuley, J. (2019) "Generating Personalized Recipes from Historical User Preferences", EMNLP. https://www.aclweb.org/anthology/D19-1613/

- Base model: Flan-T5-base by Google (Apache 2.0). Chung, H.W. et al. (2022) "Scaling Instruction-Finetuned Language Models". https://arxiv.org/abs/2210.11416. Built on T5: Raffel, C. et al. (2020) https://arxiv.org/abs/1910.10683. This project's model is a fine-tuned, modified copy.

- Libraries: Hugging Face Transformers (Wolf et al., 2020, https://arxiv.org/abs/1910.03771), PyTorch (Paszke et al., 2019, https://arxiv.org/abs/1912.01703), pandas, pyarrow, sentencepiece.

-AI: Claude AI and Gemini were used to help fix bugs, more detail in AI form
