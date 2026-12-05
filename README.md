# Airline Passenger Satisfaction Prediction

Binary classification of airline passenger satisfaction, built for the Kaggle competition [Predicting Airline Satisfaction (Playground Series S6E10)](https://www.kaggle.com/competitions/playground-series-s6e10/overview).

The notebook compares five classifiers on roughly 700,000 passenger survey records. Gradient-boosted trees (LightGBM and XGBoost) performed best, reaching a ROC AUC of **0.958** on Kaggle's private leaderboard data.

## Results

### Kaggle scores (ROC AUC)

| Model | Private score | Public score |
|---|---|---|
| **LightGBM** | **0.95794** | **0.95708** |
| XGBoost | 0.95791 | 0.95674 |
| Random Forest | 0.95401 | 0.95309 |
| Logistic Regression | 0.89334 | 0.89380 |
| Decision Tree | 0.75921 | 0.75737 |

These were late submissions (made after the competition deadline), so they do not appear on the official leaderboard.

### Local validation (80/20 hold-out split)

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Random Forest | 0.9250 | 0.9261 | 0.9023 | 0.9141 |
| XGBoost | 0.9249 | 0.9260 | 0.9023 | 0.9140 |
| LightGBM | 0.9245 | 0.9252 | 0.9021 | 0.9135 |
| Logistic Regression | 0.8743 | 0.8721 | 0.8388 | 0.8551 |
| Decision Tree | 0.8665 | 0.8475 | 0.8513 | 0.8494 |

On accuracy the three ensemble models are almost tied. The gap shows up in ROC AUC, which rewards well-calibrated probabilities. The single decision tree outputs near 0/1 probabilities, which is why its AUC drops to 0.76 even though its accuracy is 0.87.

## Dataset

| File | Rows | Columns | Notes |
|---|---|---|---|
| `Datasets/train.csv` | 699,635 | 23 | Includes the `satisfaction` target (True/False) |
| `Datasets/test.csv` | 299,844 | 22 | No target; used for Kaggle submissions |

Features cover:

- **Passenger profile:** Age, Gender, Customer Type (loyal / disloyal)
- **Trip details:** Type of Travel (business / personal), Class (Eco / Eco Plus / Business), Flight Distance
- **Service ratings (0 to 5):** Inflight wifi, Departure/Arrival time convenience, Online booking, Gate location, Food and drink, Online boarding, Seat comfort, Inflight entertainment, On-board service, Leg room, Baggage handling, Check-in service, Cleanliness
- **Delays:** Departure and arrival delay in minutes

## Approach

1. **Exploration.** Checked shapes, data types and missing values. Plotted the distribution of the categorical features and a correlation heatmap.
2. **Missing values.** Only `Arrival Delay in Minutes` has gaps. In training, the 292 affected rows (0.04%) were dropped. In the test set, the 130 missing values were filled with the median, since delay data is heavily right-skewed and every test row needs a prediction.
3. **Encoding.** Mapped the categorical columns to integers:
   - Gender: Male 0, Female 1
   - Customer Type: disloyal 0, loyal 1
   - Type of Travel: personal 0, business 1
   - Class: Eco 0, Eco Plus 1, Business 2 (ordinal)
   - satisfaction: False 0, True 1
4. **Train/validation split.** 80/20 split with `random_state=42`.
5. **Models.** Decision Tree, Random Forest (200 trees), XGBoost (200 trees, depth 6, learning rate 0.1), LightGBM (200 trees, learning rate 0.1) and Logistic Regression.
6. **Evaluation.** Accuracy, precision, recall and F1 on the hold-out set, then predicted probabilities on the test set for Kaggle submission.

Trained models are saved with `pickle` so they can be reloaded without retraining.

## Project structure

```
airline-satisfaction/
├── Datasets/
│   ├── train.csv
│   └── test.csv
├── airline-satisfaction.ipynb
└── README.md
```

## How to run

```bash
git clone https://github.com/TanviKulkarni2002/airline-satisfaction.git
cd airline-satisfaction
pip install pandas numpy matplotlib seaborn scikit-learn xgboost lightgbm jupyter
jupyter notebook airline-satisfaction.ipynb
```

Running the training cell writes five `.pkl` model files to the project folder. These are not tracked in the repo because of their size.

## Limitations and next steps

- Hyperparameters are mostly defaults. Tuning with cross-validation (for example with Optuna) would likely add a little to the AUC.
- Logistic Regression did not converge in 10,000 iterations because the features are unscaled. Adding `StandardScaler` in a pipeline should fix this.
- The `id` column is currently passed to the models as a feature. It carries no real signal and should be dropped.
- Local validation reports accuracy-based metrics, while Kaggle scores on ROC AUC. Adding `roc_auc_score` to the validation step would make local and Kaggle results directly comparable.
- Feature importance analysis (built-in importances or SHAP) would show which services drive satisfaction most.

## Author

**Tanvi Kulkarni** · [GitHub](https://github.com/TanviKulkarni2002)
