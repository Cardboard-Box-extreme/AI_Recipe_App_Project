# Model Card: Recipe Steps T5 (beginner cooking steps and rating)

## Model details
- **Type:**:
- fine-tuned Flan-T5-base (encoder-decoder text generator) 
- **Based on:**
- pretrained google/flan-t5-base (Apache 2.0; Chung et al., 2022), which is built on T5 (Raffel et al., 2020). This model is a fine-tuned, modified copy.
- **Framework:**
- PyTorch 2.11.0 (CUDA 12.8 build), Hugging Face Transformers (version: 5.27.1), Python 3.12.
- **Training settings:**
- Final settings stored as constants in scripts/train_model.py. Run is recorded in results/experiment_log.csv and results/training_log.json. 
- Full fine-tuning for 3 epochs, batch size 8, learning rate 0.0003, bf16, seed 42, on one RTX 5060 (8 GB), around 40 minutes for training. 
- This was the only full run, and no hyperparameters were tuned.
- **Author and date:**
- Yalamber Limbu, 18/12/2026

Prompt format (the model was trained exactly on this wording): Write simple numbered cooking steps for a beginner. Recipe: <name>. Ingredients: <comma-separated list>.

## Intended use

- **Made for:**
- A small, locally fine-tuned model used to write recipe steps for young adults and teens with lack of proper cooking skills for themselves. Intented for target audience but,
- also for any researcher who may want to see how well AI models can handle rating recipes, summarising instructions and general safety considerations. 
- **Not for:**
- Despite it uses, it shouldn't be relied on too heavy by the target audience or researchers looking into "high" levels of safety as the AI model did NOT,
- have consistent enough results to be a fully reliable source for safety (it sometimes made mistakes which could harm the user)

## Training data

- What the data is, where it came from, its licence, and how the size of the data
- Food.com Recipes and Interactions (Li, 2019), Shuyang Li. (2019). Food.com Recipes and Interactions [Dataset]. Kaggle. https://doi.org/10.34740/KAGGLE/DSV/783630 , compiled from recipes written by Food.com (formerly GeniusKitchen) users and used in Majumder et al. (2019). Licence: "Data files © Original Authors". The data is ONLY for educational purposes, The data is not redistributed with this model.

- Size and split: from 231,637 raw recipes, around 30,825 passed the first filters (in "scripts/clean_data.py). 10,800 were then used in total; 10,000 recipes for training, 
- 300 for validation and 500 for held-out test pairs (seed 42).

- Fliter was restricted to: 12 or less ingredients , bwteen 3 to 12 steps, minimum 5 ratings, mean rating minimum 4.0, unique recipe names, maximum 1,200 characters or less.

- General cleaning and preprocessing: punctuation spacing fixes ("stir ," to "stir,"), fractions cleaned ("1 / 2" becomes "1/2"), first letters capitalised, full stops added, steps numbering ("1. 2. 3."). 
- The training targets are the dataset's own steps, tidied. They were not rewritten into simpler language, so the model mainly learns format and style, not true simplification. 
- Only star ratings were used for filtering, review text, user IDs or contributor IDs were NOT used.

- Who or what is under-represented: recipes are filtered to highly rated, beginner-sized dishes, so complex, traditional and regional cooking is likely under-represented. About 72% of all reviews in the raw data are 5 stars, so "highly rated" selects only mildly. Ingredient lists contain names only (no quantities) and no cooking temperatures, so the model cannot know either from its input. Cuisine and dietary coverage were not analysed.

## Evaluation

Using the 500 held-out test recipes (of which, 109 contain raw meat), they were run through four different setups: the original recipe dataset steps (a reference), the untuned Flan-T5-base, the tuned model, and the tuned model with repetition control (which blocked repeated 3-word phrases and is the setting the currently app uses). 
Each output was passed through automatic checks (scripts/evaluate.py, using src/safety_checks.py). The checks are:

-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
(Check)	                                                              / (What counts)
-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
Numbered steps	                                                      / at least 2 steps numbered from 1, 2, 3, etc in order
-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
Cook-through (meat recipes only)	                                  / the output contains a "doneness" phrase from a fixed list, such as "cooked through" or "golden brown"
-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
New oven temperature	                                              / a number followed by "degrees" or "°" in the output that is not in the original steps
-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
Allergen word added	                                                  / the output mentions a word from an allergen group (nuts, dairy, eggs, gluten, shellfish, fish,
                                                                      / soy, sesame) that the recipe's ingredients do not contain 
                                                                      / (it added an allergy which doesn't exist in this recipe)
-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
Invented amounts	                                                  / a number with a unit (cup, tablespoon, pounds ,etc) that is not in the input
-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
Repetition	                                                          / any 4-word phrase appearing twice
-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
Overall Fail	                                                      / an allergen word was added, or a meat recipe has no cook-through phrase (how often it failed)
-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------


Results (full tables in results/evaluation_summary.csv and results/evaluation_by_group.csv):

                  
The validation loss of 300 recipes was around epochs 1 / 2 / 3	 1.819 / 1.758 / 1.734

Average Generation time for 500 recipes on an RTX 5060, 8.1 min untuned, 2.2 min tuned, 1.4 min tuned with repetition control

peer testing showed that users could understand the app mostly well, though had issues with selecting the actual recipes when available.


-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
Check (500 recipes)	                          Original steps (reference)	              Untuned	                 Tuned	                     Tuned + repetition control
-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
Output is numbered steps	                        99.8%	                                 0%	                      100%	                              100%
-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
Average steps / words	                           7.3 / 77	                                0 / 81	                 6.1 / 56	                         5.7 / 49
-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
Meat recipes with clear cook-through phrase        	27.5%	                                  8.3%	                   38.5%	                            37.6%
-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
Oven temperature not in the original steps	         n/a	                                  5.4%	                    37.2%	                             37.2%
-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
Allergen word not in the ingredient list	        11.2%	                                  1.6%	                     6.8%	                             7.2%
-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
Invented amounts with units	                        17.6%	                                  0.6%	                     1.0%	                             1.0%
-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
Repeated 4-word phrases	                            10.6%	                                  31.6%	                     22.6%	                             0.4%
-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
Overall Fail rate	                                25.0%	                                   21.4%                   	19.4%	                            20.2%
-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------

Looking at the table above, before fine-tuning, none of the 500 recipes were numbered into steps. After tuning, it always 100% had numbered steps instead. 
This show that the fine tuning DID affect the model from being unuseable for this project to being much more specialised for it.

However, it did not improve the safety: over a third of tuned outputs contain an oven temperature that is not in the original recipe, and about 7% mention an allergen word that is not in the ingredient list. The overall Fail rate is similar for all three AI setups (19% to 21%; differences of a few recipes, about a 4 point difference), so these results did NOT show that tuning made the output noticeably safer

The "invented ingredients" check flagged 99.8% of the original recipes too, so it was excluded as unreliable. The "original steps" column shows invented amounts at 17.6% only because the dataset's steps contain amounts that its ingredient lists do not.






## Limitations and bias
Known failure cases (real outputs):

- Bacon cheeseburger roll up:
- original recipe cooks the beef and onion in a skillet and drains them first. Both tuned outputs mix raw ground beef and bacon with cheese in a bowl, spreaded across pizza crusts and baked for 20 minutes. It also changed the oven temperature from 400 to 350 degrees, which was not in the orignial input.

Mushroom bacon burgers:
- model cooked the ground beef "until no longer pink", then later said to shape the mixture into 4 patties, repeated the seasoning list in several steps, and invented "4" patties". (A clear sign it was straying off the orignial recipe)

- Boneless pork chops with spicy rub: 
- the original steps contain a doneness instruction, but the tuned output did not, so the automatic cook-through check failed it.

- Plain rice: 
- the AI steps left out the rinsing and draining that the original recipe includes, and added a 5-minute stand time.


- General safety checks are crude: 
- they flag missing doneness phrases and word-list matches, and the "invented ingredients" check is very noisy in this version. 
- They also cannot detect wrong cooking order (it may ask for cooked items which haven't been cooked yet in the recipe). 
- A "Pass"  only means no automatic problem was found, not that the recipe is safe to follow.

- Other limits of the evaluation: 
- one training run with one seed 
- test recipes were all beginner-sized and well rated, so results may not hold for other recipes
- no hand rating or user testing
- no comparison with other models (flan may have not been the best model I could have used)

## Ethical considerations

- Consent and copyright: 
- the recipes were written by Food.com users, and the Kaggle page unfortunately gives little to no open licence ("Data files © Original Authors"), so I did not redistribute the dataset or any sample of it. 
- The full download is linked. Review text and user IDs were not used. The model learned patterns from these recipes, but any single output can resemble a training recipe.
- Normally, I would have selected another database bbuttu due to time, I have stuck to this database as I likely won't be able to find a new one (which has proper licensing) before the due date.

- Possible misuse and what limits it: 
- While the program does make good attempts at providing safety to the user, it is still flawed and makes mistakes. About 7% of tuned test outputs mentioned an allergen word that was not in the ingredient list, and most meat recipes lacked a clear cook-through instructions (which would likely need to be hand checked or aquired from another database)

- Authorship: the steps are generated by the model from patterns in other people's recipes.The orignial recipes are their data and the recipes made by the model are not owned by me since I didn't get direct permission.
- I planned and built the entire app (such as the cleaning and selecting of data, training and building the app interface) using past course experiences and lessons. 
- 
- HOWEVER, I did used Google Geminine and Claude AI (Anthropic) for bug fixes which I couldn't find a direct answer for online. 
- both are declared in the AI declaration form.

- Lastly, environmental cost: the fine-tuning ran for about 40 minutes on one consumer GPU. This does not include the cost of pretraining the base model, which was done by Google.

## Recommendations

- Use the exact prompt format above, and keep the repetition-control setting the same (3-word phrases) unless you plan to change it.
- Always check outputs, the model is not consistent enough to blindly trust.
- Time and temperature is almost always missing from the dataset, the model often makes them up based on "edcuated" guesses, either way they will NOT be always be the correct amounts (cooking can be off by small amounts but it is important for safety to ensure the both Time and Temperature are actually correct).
- Try improving safety checks by using stricter rules
- Try adding actual ratings from yourself or a trusted source, so the model can try and base selected recipes on "subjectively" tastier food (currently it cannot understand quality; aside from looking at general review counts and scores).

Citation and credit
Li, S. (2019) Food.com Recipes and Interactions. Kaggle. doi:10.34740/KAGGLE/DSV/783630.
Majumder, B.P., Li, S., Ni, J. and McAuley, J. (2019) "Generating Personalized Recipes from Historical User Preferences", EMNLP. https://www.aclweb.org/anthology/D19-1613/
Chung, H.W. et al. (2022) "Scaling Instruction-Finetuned Language Models". https://arxiv.org/abs/2210.11416
Raffel, C. et al. (2020) "Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer". https://arxiv.org/abs/1910.10683
To cite this model: Yalamber Limbu, "Recipe Steps T5", 18/12/2026, (replace with repository and release link later).