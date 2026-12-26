# Viva guide: Laptop Price Predictor

All numbers below come from the last full run of `python train.py` (72 settings × 5 folds).
If you retrain, the numbers move a little; `model/metrics.json` always has the current ones.

**What to open during the viva:** `train.py` (everything the rubric asks about, in order),
`laptop_price/features.py` (the feature step) and a terminal for `python predict.py`.

---

## 1. Problem and data split (1 mark)

**Say this:**
- **Target:** `Final Price`, the laptop's retail price in euros. Features: 10 columns (Status, Brand, Model, CPU, RAM, Storage, Storage type, GPU, Screen, Touch).
- **Task type:** **regression**, because the target is a number, not a category. So there is **no class balance**. The regression equivalent is checking the price distribution: it is right-skewed (most laptops are €400–1,500, a few go past €5,000).
- **Data:** 2,160 rows → 2,098 after dropping exact duplicates.
- **Split first** (`train.py` line ~74), before anything is learned from the data, so no information from the test rows can reach training. 80% train (1,678 rows), 20% test (420 rows).
- **`random_state=42`** makes the split identical every run, so results are reproducible.
- **`stratify`:** you can't stratify on a continuous price directly, so we cut price into 5 equal-sized bands (quintiles) and stratify on those. Train and test then get the same mix of cheap and expensive laptops.
- **Baseline scores (on the test set):**
  - *Dummy* (always predicts the median training price): RMSE €986, R² −0.10. This is the "know-nothing" floor.
  - *Original group model* (Random Forest, raw columns): RMSE €356, R² 0.857.
  - *Our model:* **RMSE €308, R² 0.893.**

---

## 2. Preprocessing in the Pipeline (1 mark)

**The Pipeline (`make_pipeline`, line ~103) has 3 steps:**

1. **`features` → `LaptopFeatures`** (`laptop_price/features.py`): fills a missing GPU with "Integrated" and adds 7 hardware features: CPU tier, GPU score, dedicated-GPU flag, log₂ RAM, log₂ storage, premium-brand flag and a performance index. These come from hardware knowledge, never from prices, so they can't leak the target.
2. **`preprocessor` → `ColumnTransformer`** (line ~90), which sends each column type down its own path:
   - **numbers** → `SimpleImputer(median)` (fills the 4 missing screen sizes) → `StandardScaler` (mean 0, std 1)
   - **text columns** → `SimpleImputer(most_frequent)` → `OneHotEncoder` (one 0/1 column per category; categories seen fewer than 3 times are grouped; unseen categories don't crash)
3. **`model` → `TransformedTargetRegressor`**: trains on log(price) and converts predictions back to euros.

**Why inside the Pipeline (data leakage):** the imputer's median, the scaler's mean/std and the encoder's categories are *learned* from data. Inside the Pipeline, during cross-validation they are re-learned on the 4 training folds only, and the 5th fold is transformed with those values, exactly like truly new data. If we scaled the whole dataset first, the mean and std would include the validation and test rows, so the model would have "seen" them: that is leakage, and it makes scores look better than they really are.

---

## 3. Cross-validated search (1 mark)

- **Tool:** `RandomizedSearchCV` (line ~138) with `KFold(n_splits=5, shuffle=True, random_state=42)`.
- **Search space** (line ~114): the model type itself is a hyperparameter, with 6 families each with its own ranges:
  Ridge (`alpha`), Random Forest and Extra Trees (`n_estimators`, `max_depth`, `min_samples_leaf`, `max_features`), Gradient Boosting and HistGradientBoosting (learning rate, depth/leaves, number of trees…), and a Voting ensemble of Ridge + Gradient Boosting.
- **`step__param` names:** the double underscore walks into the Pipeline. `model__regressor__alpha` means: step `model` → its `regressor` → that model's `alpha`. For the ensemble: `model__regressor__ridge__alpha`.
- **Folds and fits:** 72 settings × 5 folds = **360 fits**, plus 1 refit of the winner on the whole training split.
- **Scoring:** `neg_root_mean_squared_error` (sklearn maximises scores, so errors are negated). MAE and R² are recorded too.
- **Best:** VotingRegressor (Ridge `alpha≈0.40` + Gradient Boosting with 594 trees, `learning_rate≈0.096`, `max_depth=4`, `subsample≈0.80`).
- **CV score:** RMSE **€330 ± 31**, R² 0.866.
- **Leaderboard (CV RMSE):** Voting €330 · Gradient Boosting €340 · Ridge €349 · HistGB €365 · Random Forest €375 · Extra Trees €376.

---

## 4. Held-out test evaluation (1 mark)

- **Used once:** the test set is only scored after the model is completely chosen and fitted. Nothing on it changes any decision. If we tuned on it, the test score would stop being an honest estimate.
- **Results (420 unseen laptops):** R² **0.893** · MAE **€203** · RMSE **€308** · MAPE **16.9%**.
  - R² 0.893: the model explains about 89% of the price variation between laptops.
  - MAE €203: on average, a prediction is about €203 off.
  - RMSE > MAE because RMSE punishes the few big misses more.
- **Residuals** (actual − predicted; regression has no confusion matrix):
  - mean +€12, so there is no systematic over- or under-pricing
  - 68% of predictions are within 20% of the real price, 39% within 10%
  - errors grow with price: MAE €104 under €600, €127 at €600–1,200, €261 at €1,200–2,500, €498 above €2,500. Expensive laptops vary more and there are fewer of them to learn from. The dashboard's *Predicted vs actual* chart shows this.
- **CV vs test gap:** CV RMSE €330 vs test €308, a gap of −€22. That is well inside the CV spread (±€31), so the model generalises as expected, with **no sign of overfitting**. Test being slightly better is just which laptops happened to land in it. A test score much *worse* than CV would mean overfitting to the CV folds or a mismatched split.
- **90% price range:** from out-of-fold residuals on the training split; it contained the real price for 90.7% of test laptops.

---

## 5. Saved model (1 mark)

- `train.py` saves the **whole fitted Pipeline** with `joblib.dump` to `model/laptop_pipeline.joblib`. That is exactly the Pipeline scored on the test set, plus `model/metrics.json`.
- **Live demo:**
  ```
  python predict.py
  python predict.py --brand Apple --model "MacBook Air" --cpu "Apple M2" --gpu Integrated --ram 8 --storage 256 --screen 13.6
  python predict.py --check
  python predict.py --ask        # type in any laptop the professor names, field by field
  ```
  On Windows, double-clicking `predict.bat` does `--ask` and then `--check`.
  The first two print a prediction for a new laptop. `--check` rebuilds the same split and re-scores the saved model, giving the same RMSE €307.95 as `metrics.json`, which proves the saved file is the evaluated model.
- Because the whole Pipeline is saved, a raw row goes straight in, with no manual scaling or encoding.
- **Seeds:** `SEED = 42` (line ~47) is used for the split, the CV folds, the random search and every model's `random_state`, so re-running gives the same results.
- **`requirements.txt`:** pins exact versions (e.g. `scikit-learn==1.10.0`). A pickled model must be loaded with the same scikit-learn version it was saved with, and pinning also makes the results reproducible on another PC or on Vercel.

---

## Sample questions: short answers

1. **Target, classification or regression, class balance?**
   Target is `Final Price` (euros). It's regression, so there are no classes. Instead the price is right-skewed, which is why we stratify on price bands and train on log(price).
2. **Why must the scaler sit inside the Pipeline? What leaks if not?**
   The scaler learns a mean and std. Outside the Pipeline they would be computed with the validation/test rows included, so information about "unseen" data leaks into training and scores become too optimistic. Inside, it is re-fitted on training folds only.
3. **Why `model__C` and not `C`?**
   The search sees the whole Pipeline, so it needs the path to the parameter: `step name` + `__` + parameter. Ours is `model__regressor__alpha`. A bare `alpha` would be ambiguous or unknown.
4. **How many models did the search train?**
   72 settings × 5 folds = 360, plus 1 final refit = 361.
5. **Why this scoring metric over accuracy?**
   Accuracy only exists for classification (right or wrong); a price is never exactly right. RMSE is in euros and punishes big misses; we also report MAE and R².
6. **CV and test scores differ. What does the gap say?**
   CV €330 ± 31 vs test €308: the difference is within normal fold-to-fold variation, so the model generalises and isn't overfitted.
7. **When did you first touch the test set, and how many times?**
   It was split off at the very start and not used during preprocessing, feature design or the search. It was used once, at the end, to report the final scores (plus baselines and residuals for comparison). No choice was made from it.
8. **Load the saved Pipeline and predict one new row.**
   Run `python predict.py` (or with your own `--brand --cpu --ram …`).
