"""
01_eda.py -- Part A: profiling, cleaning, and the data story.

This is the ONE and ONLY place we call sns.load_dataset('titanic').
Every later step (this script's own cleaning, and 02_modeling.py) works
from the CSV this script saves, never from a second network load.
"""

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

CHART_DIR = "charts"

# ---------------------------------------------------------------------
# 1. Load once, profile, save the raw offline fallback
# ---------------------------------------------------------------------
df = sns.load_dataset("titanic")

print("=== df.info() ===")
df.info()
print("\n=== df.describe() ===")
print(df.describe())
print("\n=== df.shape ===")
print(df.shape)

missing_pct = (df.isna().mean() * 100).round(2)
missing_pct = missing_pct[missing_pct > 0].sort_values(ascending=False)
print("\n=== Missing value % per column (only columns with missing data) ===")
print(missing_pct)

# Save the RAW loaded data (before any cleaning) as the committed offline
# fallback, exactly as the task asks: "immediately after loading".
df.to_csv("titanic.csv", index=False)
print("\nSaved raw loaded data to titanic.csv (this is the offline fallback).")

# ---------------------------------------------------------------------
# 2. Missing value handling, per the percentage threshold rule
# ---------------------------------------------------------------------
# Measured percentages (from missing_pct above, at time of writing):
#   deck          ~77%   -> extremely high. Imputing a deck letter would be
#                           a pure guess. We DROP this column rather than
#                           inventing a deck for 3 out of 4 passengers.
#   age           ~20%   -> in the 5-30% band -> IMPUTE (median, since age
#                           is right-skewed by a few older passengers, and
#                           median is robust to that skew).
#   embarked      ~0.2%  -> under 5% -> DROP those rows (only 2 rows).
#   embark_town   ~0.2%  -> same 2 rows as embarked -> DROP those rows too.
# (adult_male, alone, alive, who, class, sex, pclass, sibsp, parch, fare,
#  survived have 0% missing and need no handling.)

clean = df.copy()

# high-missing column -> drop
clean = clean.drop(columns=["deck"])

# under-5%-missing rows -> drop those rows
clean = clean.dropna(subset=["embarked", "embark_town"])

# 5-30%-missing column -> impute with median (robust to skew)
age_median = clean["age"].median()
clean["age"] = clean["age"].fillna(age_median)

print(f"\nDropped 'deck' column (~{missing_pct.get('deck', 0)}% missing -- too high to impute reliably).")
print(f"Dropped rows missing 'embarked'/'embark_town' (~{missing_pct.get('embarked', 0)}% missing -- under 5% threshold).")
print(f"Imputed 'age' with the median ({age_median}) -- {missing_pct.get('age', 0)}% missing falls in the 5-30% impute band.")
print(f"\nShape after cleaning: {clean.shape}")

clean.to_csv("titanic_clean.csv", index=False)

# ---------------------------------------------------------------------
# 3. Univariate analysis: age and fare
# ---------------------------------------------------------------------
def iqr_outlier_count(series):
    q1, q3 = series.quantile(0.25), series.quantile(0.75)
    iqr = q3 - q1
    lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    return int(((series < lower) | (series > upper)).sum()), lower, upper


age_outliers, age_low, age_high = iqr_outlier_count(clean["age"])
fare_outliers, fare_low, fare_high = iqr_outlier_count(clean["fare"])
print(f"\nage IQR outliers: {age_outliers} (outside [{age_low:.2f}, {age_high:.2f}])")
print(f"fare IQR outliers: {fare_outliers} (outside [{fare_low:.2f}, {fare_high:.2f}])")

fig, axes = plt.subplots(2, 2, figsize=(10, 8))
axes[0, 0].hist(clean["age"], bins=30, color="#4C72B0")
axes[0, 0].set_title("Age -- histogram")
axes[0, 1].boxplot(clean["age"], vert=True)
axes[0, 1].set_title("Age -- box plot")
axes[1, 0].hist(clean["fare"], bins=30, color="#DD8452")
axes[1, 0].set_title("Fare -- histogram")
axes[1, 1].boxplot(clean["fare"], vert=True)
axes[1, 1].set_title("Fare -- box plot")
plt.tight_layout()
plt.savefig(f"{CHART_DIR}/univariate_age_fare.png", dpi=120)
plt.close()

fare_mean = clean["fare"].mean()
fare_median = clean["fare"].median()
fare_mode = clean["fare"].mode().iloc[0]
print(f"\nfare mean={fare_mean:.2f}, median={fare_median:.2f}, mode={fare_mode:.2f}")
skew_note = (
    "fare is right-skewed: mean > median > mode, which happens because a small "
    "number of very expensive first-class tickets pull the mean up while most "
    "passengers paid low, similar fares (so the mode sits near the bottom)."
)
print(skew_note)

# ---------------------------------------------------------------------
# 4. Bivariate analysis
# ---------------------------------------------------------------------
survival_by_sex = clean.groupby("sex")["survived"].mean().round(3)
survival_by_pclass = clean.groupby("pclass")["survived"].mean().round(3)

# explicit boolean masking with & / |, as the task asks for
rows = []
for sex_val in clean["sex"].unique():
    for pclass_val in sorted(clean["pclass"].unique()):
        mask = (clean["sex"] == sex_val) & (clean["pclass"] == pclass_val)
        rate = clean.loc[mask, "survived"].mean()
        rows.append({"sex": sex_val, "pclass": pclass_val, "survival_rate": round(rate, 3)})
survival_by_sex_pclass = pd.DataFrame(rows)

print("\nSurvival rate by sex:\n", survival_by_sex)
print("\nSurvival rate by pclass:\n", survival_by_pclass)
print("\nSurvival rate by sex and pclass:\n", survival_by_sex_pclass)

corr_cols = ["survived", "pclass", "age", "sibsp", "parch", "fare"]
corr_matrix = clean[corr_cols].corr()
print("\nCorrelation matrix (6 numeric columns):\n", corr_matrix.round(3))

# find the two strongest off-diagonal correlations
pairs = []
for i, c1 in enumerate(corr_cols):
    for j, c2 in enumerate(corr_cols):
        if i < j:
            pairs.append((c1, c2, abs(corr_matrix.loc[c1, c2]), corr_matrix.loc[c1, c2]))
pairs.sort(key=lambda x: x[2], reverse=True)
top2 = pairs[:2]
print("\nTwo strongest correlations (by absolute value):")
for c1, c2, absval, signedval in top2:
    print(f"  {c1} vs {c2}: r = {signedval:.3f}")

plt.figure(figsize=(6, 5))
sns.heatmap(corr_matrix, annot=True, cmap="coolwarm", fmt=".2f", vmin=-1, vmax=1)
plt.title("Correlation heatmap (6 numeric columns)")
plt.tight_layout()
plt.savefig(f"{CHART_DIR}/correlation_heatmap.png", dpi=120)
plt.close()

# ---------------------------------------------------------------------
# 5. Multivariate "data story": 4+ charts with written interpretation
# ---------------------------------------------------------------------
story_notes = []

plt.figure(figsize=(6, 4))
sns.barplot(data=clean, x="pclass", y="survived", hue="sex")
plt.title("Chart 1: Survival rate by class and sex")
plt.ylabel("Survival rate")
plt.tight_layout()
plt.savefig(f"{CHART_DIR}/story_1_class_sex.png", dpi=120)
plt.close()
story_notes.append(
    "Chart 1 (bar, class x sex): Women survived at a far higher rate than men in "
    "every class, and 1st-class women survived at nearly 100%. Class mattered too, "
    "but sex was the stronger factor -- even 3rd-class women out-survived 1st-class men."
)

plt.figure(figsize=(6, 4))
sns.boxplot(data=clean, x="survived", y="age")
plt.title("Chart 2: Age distribution by survival")
plt.tight_layout()
plt.savefig(f"{CHART_DIR}/story_2_age_survival.png", dpi=120)
plt.close()
story_notes.append(
    "Chart 2 (box, age by survival): Survivors skew slightly younger, and the "
    "'women and children first' pattern shows up as a wider lower whisker on the "
    "survived side, but the medians are close, so age alone is a weak predictor."
)

plt.figure(figsize=(6, 4))
sns.scatterplot(data=clean, x="age", y="fare", hue="survived", alpha=0.6)
plt.title("Chart 3: Age vs fare, coloured by survival")
plt.tight_layout()
plt.savefig(f"{CHART_DIR}/story_3_age_fare_scatter.png", dpi=120)
plt.close()
story_notes.append(
    "Chart 3 (scatter, age vs fare): High-fare passengers (mostly 1st class) survived "
    "more often regardless of age, visible as more orange/survived points clustered at "
    "higher fare values -- fare is acting as a proxy for class and cabin location."
)

plt.figure(figsize=(6, 4))
sns.barplot(data=clean, x="embarked", y="survived")
plt.title("Chart 4: Survival rate by embarkation port")
plt.tight_layout()
plt.savefig(f"{CHART_DIR}/story_4_embarked.png", dpi=120)
plt.close()
story_notes.append(
    "Chart 4 (bar, embarkation port): Passengers who boarded at Cherbourg ('C') survived "
    "at a noticeably higher rate than those from Southampton ('S') or Queenstown ('Q'), "
    "likely because Cherbourg boarding correlates with a wealthier, more 1st-class mix."
)

print("\n=== Data story interpretations ===")
for note in story_notes:
    print("-", note)

# ---------------------------------------------------------------------
# 6. Exploratory standardization check (age, fare) -- EDA-stage only
# ---------------------------------------------------------------------
age_z = (clean["age"] - clean["age"].mean()) / clean["age"].std()
fare_z = (clean["fare"] - clean["fare"].mean()) / clean["fare"].std()

print("\n=== Standardization sanity check (EDA-stage only, not used by modeling) ===")
print(f"age  -- before: mean={clean['age'].mean():.2f}, std={clean['age'].std():.2f}")
print(f"age  -- after:  mean={age_z.mean():.2f}, std={age_z.std():.2f}")
print(f"fare -- before: mean={clean['fare'].mean():.2f}, std={clean['fare'].std():.2f}")
print(f"fare -- after:  mean={fare_z.mean():.2f}, std={fare_z.std():.2f}")

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
axes[0].hist(clean["age"], bins=30, alpha=0.5, label="before")
axes[0].hist(age_z, bins=30, alpha=0.5, label="after (z-score)")
axes[0].set_title("Age: before vs after standardization")
axes[0].legend()
axes[1].hist(clean["fare"], bins=30, alpha=0.5, label="before")
axes[1].hist(fare_z, bins=30, alpha=0.5, label="after (z-score)")
axes[1].set_title("Fare: before vs after standardization")
axes[1].legend()
plt.tight_layout()
plt.savefig(f"{CHART_DIR}/standardization_check.png", dpi=120)
plt.close()

print("\nPart A complete. Cleaned data saved to titanic_clean.csv, charts saved to charts/.")
