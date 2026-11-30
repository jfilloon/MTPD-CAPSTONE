# Psychological Persuasion Features for Multi-Turn Phishing Scam Detection 
## Project Overview 
This project looks at whether conversation history and interpretable Cialdini persuasion indicators improve multi-turn phishing detection. Three model conditions were compared which included a single turn baseline, a history aware baseline, and a history aware model augmented with Cialdini features. 

## Dataset 
The project uses the SE-VSim dataset containing 1350 labeled conversation and 14850 conversation turns, with data divided by conversation into training, validation, and testing partitions to prevent data leakage. 

## Final Model
The history aware model baseline was selected as the final model, with it achieving an accuracy of 0.8460, precision of 0.8543, recall of 0.9271, F1 score of 0.8892, False Positive rate of 0.3164, and false negative rate of 0.0729 on the held out test partition. 

## Project Structure
- `notebooks/` – data preparation, feature development, modeling, error analysis, and final results
- `src/` – reusable modeling and evaluation functions
- `tests/` – automated tests
- `data/processed/` – prepared turn-level data and partitions
- `results/` – model results, predictions, tables, and figures

## Notebook Order
1. `01_data_inspection.ipynb`
2. `02_data_preparation.ipynb`
3. `03_feature_development.ipynb`
4. `04_baseline_models.ipynb`
5. `05_Cialdini_augmented_model.ipynb`
6. `06_error_analysis.ipynb`
7. `07_revised_cialdini_model.ipynb`
8. `08_final_results.ipynb`

## Testing 
Run the automated tests with: 

```bash
./.venv/bin/python -m pytest tests -v