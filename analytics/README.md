# Analytics Pipeline — Titanic (EDA + Modeling)

This module is one cohesive pipeline: `01_eda.py` loads the Titanic dataset
**once** (via `sns.load_dataset('titanic')`), profiles it, cleans it, and
produces the full EDA story. `02_modeling.py` never reloads the raw data —
it reads `titanic.csv`, the CSV `01_eda.py` saved right after that one load,
and continues straight into the classification and regression pipeline.

## Files

| File | What it does |
|---|---|
| `01_eda.py` | Part A: load, profile, clean, univariate/bivariate analysis, 4-chart data story, standardization sanity check. |
| `02_modeling.py` | Part B: stratified split, leak-safe preprocessing pipeline, 3 classifiers, imbalance comparison, tuning, fare regression, final comparison + recommendation, saved joblib pipeline. |
| `titanic.csv` | Raw data, saved immediately after the one `sns.load_dataset` call — the offline fallback, loadable via `pd.read_csv("titanic.csv")`. |
| `titanic_clean.csv` | The EDA-stage cleaned data (from `01_eda.py`'s own pandas-level cleaning) — used for the EDA charts/stats only. |
| `charts/` | All saved chart images. |
| `full_pipeline.joblib` | The complete fitted pipeline (preprocessing + tuned Random Forest) — usable end to end on raw new data. |
| `eda_output.txt`, `modeling_output.txt` | Full captured console output of each script. |

## How to run

```bash
pip install seaborn scikit-learn matplotlib pandas numpy joblib imbalanced-learn
python3 01_eda.py
python3 02_modeling.py
```

## Part A — Profiling, cleaning, and the data story

### Missing values (percent of each column, at the point of loading)

| Column | % missing | Strategy | Why |
|---|---|---|---|
| `deck` | 77.22% | **Dropped the column** | Far above any imputable range — guessing a deck letter for 3 out of 4 passengers would be fabricating data. |
| `age` | 19.87% | **Imputed with median** | Falls in the 5–30% band; median is robust to age's right skew (a few much older passengers). |
| `embarked` | 0.22% | **Dropped those rows** | Under 5% — only 2 rows, safe to drop without meaningfully shrinking the dataset. |
| `embark_town` | 0.22% | **Dropped those rows** | Same 2 rows as `embarked` (they're the same information in a different form). |

Shape after cleaning: **889 rows × 14 columns** (started at 891 × 15).

### Univariate analysis (age, fare)

- **IQR outliers** — `age`: **65** points outside [2.50, 54.50]. `fare`: **114** points outside [-26.76, 65.66].
- **`fare` — mean 32.10, median 14.45, mode 8.05.** Since mean > median > mode,
  `fare` is **right-skewed**: a small number of very expensive first-class
  tickets pull the mean well above the median, while most passengers paid
  low, similar fares (clustering the mode near the bottom of the range).

See `charts/univariate_age_fare.png` for the histograms/box plots.

### Bivariate analysis

**Survival rate by sex:** female 0.740, male 0.189.

**Survival rate by pclass:** 1st 0.626, 2nd 0.473, 3rd 0.242.

**Survival rate by sex and pclass:**

| sex | pclass | survival rate |
|---|---|---|
| female | 1 | 0.967 |
| female | 2 | 0.921 |
| female | 3 | 0.500 |
| male | 1 | 0.369 |
| male | 2 | 0.157 |
| male | 3 | 0.135 |

**Correlation matrix** (restricted to `survived, pclass, age, sibsp, parch, fare`;
`adult_male` and `alone` excluded as derived/redundant flags) — see
`charts/correlation_heatmap.png`.

**Two strongest correlations:**
1. `pclass` vs `fare`: r = **-0.548** — lower class number (better class) goes with higher fare, as expected since class is essentially fare tier.
2. `sibsp` vs `parch`: r = **0.415** — passengers travelling with more siblings/spouses also tend to travel with more parents/children, i.e. they're travelling as larger family groups rather than these being independent variables.

### Multivariate data story (4 charts, each interpreted)

1. **`charts/story_1_class_sex.png`** — Women survived at a far higher rate
   than men in every class, and 1st-class women survived at nearly 100%.
   Class mattered too, but sex was the stronger factor — even 3rd-class
   women out-survived 1st-class men.
2. **`charts/story_2_age_survival.png`** — Survivors skew slightly younger,
   and the "women and children first" pattern shows up as a wider lower
   whisker on the survived side, but the medians are close, so age alone
   is a weak predictor.
3. **`charts/story_3_age_fare_scatter.png`** — High-fare passengers (mostly
   1st class) survived more often regardless of age, visible as more
   survived points clustered at higher fare values — fare is acting as a
   proxy for class and cabin location.
4. **`charts/story_4_embarked.png`** — Passengers who boarded at Cherbourg
   ('C') survived at a noticeably higher rate than those from Southampton
   ('S') or Queenstown ('Q'), likely because Cherbourg boarding correlates
   with a wealthier, more 1st-class mix.

**Overall story:** survival on the Titanic was driven mainly by sex and
class (and fare, which tracks class), consistent with a "women and
first-class passengers first" evacuation pattern, with age and
embarkation port playing smaller, secondary roles.

### Standardization sanity check (EDA-stage only — not used by modeling)

| Column | mean before | std before | mean after (z) | std after (z) |
|---|---|---|---|---|
| age | 29.32 | 12.98 | 0.00 | 1.00 |
| fare | 32.10 | 49.70 | 0.00 | 1.00 |

Confirms the z-score transform correctly centers both columns at mean 0,
std 1. See `charts/standardization_check.png`.

## Part B — Predictive modeling

### Stratified split

We split 80/20 **stratified on `survived`** because the classes are
imbalanced (~62% did not survive vs ~38% did). A plain random split can,
by chance, shift that ratio further in either fold, which would make test
metrics — especially recall on the minority "survived" class — noisy and
unrepresentative of the true class balance. Train and test both came out
at ~61.5/38.5, confirming the stratification worked.

### Preprocessing (leak-safe)

Built with a `ColumnTransformer` (median-impute + scale for numeric
columns, most-frequent-impute + one-hot encode for `sex`/`embarked`)
wrapped in a `Pipeline`. Every `.fit()` happens on `X_train` only; `X_test`
only ever goes through `.transform()`. Features used: `pclass, sex, age,
sibsp, parch, fare, embarked`. We excluded `alive` (it's the same label as
`survived` in string form — target leakage), `who`/`class` (derived
duplicates of `sex`/`age` and `pclass`), `adult_male`/`alone` (derived
flags), and `deck`/`embark_town` (too sparse / duplicate of `embarked`).

### Classifier comparison

| model | accuracy | precision | recall | f1 | auc |
|---|---|---|---|---|---|
| Logistic Regression | 0.804 | 0.793 | 0.667 | 0.724 | 0.844 |
| Decision Tree | 0.816 | 0.790 | 0.710 | 0.748 | 0.790 |
| Random Forest | 0.816 | 0.800 | 0.696 | 0.744 | 0.829 |

Confusion matrices, the ROC curves (`charts/roc_curves.png`), and the
labeled decision tree (`charts/decision_tree.png`, first 3 levels shown for
readability) are all produced by `02_modeling.py` / logged in
`modeling_output.txt`.

### Imbalance handling comparison (Random Forest)

| strategy | precision | recall | f1 |
|---|---|---|---|
| baseline (no handling) | 0.800 | 0.696 | 0.744 |
| class_weight='balanced' | 0.800 | 0.696 | 0.744 |
| SMOTE (train fold only) | 0.746 | 0.725 | 0.735 |

**Conclusion:** on this split the imbalance is mild (~62/38), so none of
the three strategies move the numbers dramatically. SMOTE trades a bit of
precision for a recall gain (catches a few more true survivors at the cost
of a few more false positives); `class_weight='balanced'` didn't move
Random Forest's predictions at all here. Given the imbalance is mild, the
plain baseline is a reasonable default; SMOTE would be worth revisiting if
recall on survivors specifically became the priority.

### Hyperparameter tuning (GridSearchCV, Random Forest)

- **Best params:** `max_depth=8, max_features='sqrt', n_estimators=100`
- **Best CV F1:** 0.745
- **OOB score of best estimator:** 0.817

### Regression side-task — predicting `fare`

| MAE | RMSE | R² | Adjusted R² |
|---|---|---|---|
| 20.81 | 30.47 | 0.400 | 0.368 |

The residual plot (`charts/regression_residuals.png`) shows a funnel/fan
shape: residual spread is small and tight for low predicted fares and
grows much wider for high predicted fares. This is **heteroscedasticity**
(non-constant variance) — the linear model is far less reliable for
expensive tickets than for cheap ones.

### Final model comparison

**Classifiers** (own metric group):

| model | accuracy | precision | recall | f1 | auc |
|---|---|---|---|---|---|
| Logistic Regression | 0.804 | 0.793 | 0.667 | 0.724 | 0.844 |
| Decision Tree | 0.816 | 0.790 | 0.710 | 0.748 | 0.790 |
| Random Forest | 0.816 | 0.800 | 0.696 | 0.744 | 0.829 |

**Regression** (separate metric group — different scale, not directly comparable to the classifier metrics above):

| model | MAE | RMSE | R² | Adjusted R² |
|---|---|---|---|---|
| Linear Regression (predicting fare) | 20.809 | 30.473 | 0.400 | 0.368 |

### Final recommendation

On this test split, F1 scores for all three classifiers are within 0.024
of each other (Logistic Regression 0.724, Decision Tree 0.748, Random
Forest 0.744), so F1 alone doesn't clearly pick a winner — Decision Tree
edges it out on F1, but Logistic Regression has the best AUC (0.844),
meaning it ranks positive cases better across all thresholds, not just the
default 0.5 cutoff. **We recommend deploying the Random Forest:** it is
within 0.004 F1 of the best score, has strong AUC (0.829), and unlike a
single Decision Tree it averages many trees so it is less prone to
overfitting to this particular 712-row training split. Its main cost
versus Logistic Regression is reduced interpretability, an acceptable
trade-off here since the task prioritizes predictive accuracy over
explaining individual predictions. This is also the model we tuned with
GridSearchCV and saved as the deployable pipeline.

### Saved pipeline

`full_pipeline.joblib` contains the complete fitted `ColumnTransformer`
(imputer + scaler + one-hot encoder) together with the tuned
`RandomForestClassifier`, saved via `joblib.dump(full_pipeline, ...)`.
`02_modeling.py` reloads it with `joblib.load` and confirms its
predictions on 5 raw (unpreprocessed) test rows exactly match the
original pipeline's predictions — logged as `True` in `modeling_output.txt`.
