"""
Diabetes dataset - cleaning, EDA and modelling
===============================================

Run top to bottom (about 1-2 minutes). Steps:
   1-7   load, clean and save the data
   8     EDA plots
   9     baseline Random Forest / XGBoost on 80/20 and 70/30 splits
   10    tuning with stratified 5-fold CV (F2), OOB and early-stopping plots
   11    default vs tuned: metrics, confusion matrices, ROC, feature importance
   12    false-negative analysis
   13    conclusion
All plots are saved to the plots/ folder; tables are saved as CSV files.

Cleaning policy
---------------
* Keep as many rows as possible: badly formatted values are repaired, never dropped.
* Placeholders ("?", "missing", blanks) and impossible values become NaN.
  NaNs are left in place on purpose - impute later using TRAINING data only
  to avoid data leakage.
* Duplicates are removed only after the labels have been standardised, and only
  if the duplicate rows agree on the label. Conflicting duplicates are reported.
"""

import os
import re

import matplotlib
matplotlib.use("Agg")            # save plots to files without opening windows
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (accuracy_score, average_precision_score,
                             confusion_matrix, f1_score, fbeta_score,
                             make_scorer, precision_score, recall_score,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import (RandomizedSearchCV, StratifiedKFold,
                                     cross_validate, train_test_split)
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

# ---------------------------------------------------------------------------
# 0. Settings
# ---------------------------------------------------------------------------
DATA_PATH = "MLNN_assignment_data_2026A.xlsx"   # change if the file lives elsewhere
OUTPUT_PATH = "diabetes_cleaned.csv"
PLOTS_DIR = "plots"
RESULTS_PATH = "model_results.csv"
RANDOM_STATE = 42          # one seed for splits and models -> reproducible, same data for both models
TEST_SIZES = [0.20, 0.30]  # 80/20 and 70/30 stratified splits
RUN_SPLIT_STABILITY_CHECK = True   # step 9b (10 repeated splits, ~20 s); set False to skip

# Raw header -> clean snake_case name. Raw headers have stray spaces, units and
# mixed case, so we strip them before matching.
COLUMN_NAME_MAP = {
    "Pregnancies": "pregnancies",
    "glucose_level (mg/dL)": "glucose",
    "Blood Pressure": "blood_pressure",
    "SKIN_THICKNESS": "skin_thickness",
    "Insulin (mu U/ml)": "insulin",
    "BMI": "bmi",
    "Diabetes_Pedigree_Func": "diabetes_pedigree",
    "Age": "age",
    "Outcome / Target": "outcome",
}
TARGET_COLUMN = "outcome"

# Text that means "no value recorded" (compared after lower-casing and stripping).
MISSING_TOKENS = {"", "?", "missing", "na", "n/a", "nan", "none", "null"}

# Numbers written as words.
WORD_NUMBERS = {"zero": 0, "one": 1, "two": 2, "three": 3}

# Different labels used for the same class in the target column.
POSITIVE_LABELS = {"1", "true", "yes", "pos", "positive"}
NEGATIVE_LABELS = {"0", "false", "no", "neg", "negative"}

# Physiologically valid ranges (inclusive). Anything outside -> NaN.
# A value of 0 is impossible for glucose, blood pressure, skin thickness,
# insulin and BMI (in this dataset 0 was used as a "not measured" code),
# so these ranges start above zero. -999 in blood pressure is also a sentinel.
VALID_RANGES = {
    "pregnancies":       (0, 20),
    "glucose":           (1, 600),
    "blood_pressure":    (1, 250),
    "skin_thickness":    (1, 100),
    "insulin":           (1, 1000),
    "bmi":               (10, 80),
    "diabetes_pedigree": (0.001, 3),
    "age":               (1, 120),
}

# ---------------------------------------------------------------------------
# 1. Load the raw data
# ---------------------------------------------------------------------------
# The real header is on the second row of the sheet (the first row is blank),
# so header=1. Read everything as text so nothing is silently converted.
raw_df = pd.read_excel(DATA_PATH, header=1, dtype=str)
raw_df.columns = [col.strip() for col in raw_df.columns]
raw_df = raw_df.rename(columns=COLUMN_NAME_MAP)

feature_columns = [col for col in raw_df.columns if col != TARGET_COLUMN]
rows_before = len(raw_df)

print("=" * 70)
print("STEP 1 - RAW DATA")
print("=" * 70)
print(f"Rows: {rows_before}, columns: {raw_df.shape[1]}")
print(raw_df.head(10).to_string())

# ---------------------------------------------------------------------------
# 2. Parse numeric columns (fix formats instead of dropping them)
# ---------------------------------------------------------------------------
NUMBER_PATTERN = re.compile(r"-?\d+(?:\.\d+)?")


def parse_number(raw_value):
    """
    Turn a messy cell into a float.

    Returns (value, status) where status is one of:
        "ok"          - already a clean number
        "reformatted" - number repaired (quotes, comma decimal, units, word)
        "missing"     - empty cell or placeholder text -> NaN
        "unparseable" - could not find a number -> NaN
    """
    if pd.isna(raw_value):
        return np.nan, "missing"

    text = str(raw_value).strip()
    if text.lower() in MISSING_TOKENS:
        return np.nan, "missing"

    # Already a plain number?
    if NUMBER_PATTERN.fullmatch(text):
        return float(text), "ok"

    # Number written as a word, e.g. "zero"
    if text.lower() in WORD_NUMBERS:
        return float(WORD_NUMBERS[text.lower()]), "reformatted"

    cleaned = text.strip('"').strip("'")     # "0.627"   -> 0.627
    cleaned = cleaned.replace(",", ".")      # 0,351     -> 0.351
    match = NUMBER_PATTERN.search(cleaned)   # 116 mg/dL -> 116
    if match:
        return float(match.group()), "reformatted"

    return np.nan, "unparseable"


print("\n" + "=" * 70)
print("STEP 2 - REPAIRED NUMBER FORMATS (examples)")
print("=" * 70)

clean_df = pd.DataFrame(index=raw_df.index)
parse_report = {}   # column -> counts of each parse status

for column in feature_columns:
    parsed = raw_df[column].apply(parse_number)
    clean_df[column] = parsed.str[0].astype(float)
    parse_report[column] = parsed.str[1].value_counts()

    # Show a few examples of what was repaired, so the changes can be checked.
    was_reformatted = parsed.str[1] == "reformatted"
    if was_reformatted.any():
        examples = (
            pd.DataFrame({"raw": raw_df.loc[was_reformatted, column],
                          "parsed": clean_df.loc[was_reformatted, column]})
            .drop_duplicates(subset="raw")
            .head(4)
        )
        example_text = ", ".join(f"{r!r} -> {p:g}" for r, p in examples.itertuples(index=False))
        print(f"  {column:<18} e.g. {example_text}")

parse_report = pd.DataFrame(parse_report).T.fillna(0).astype(int)

# ---------------------------------------------------------------------------
# 3. Standardise the target labels
# ---------------------------------------------------------------------------
def parse_label(raw_label):
    """Map the many spellings of the outcome to 1 (positive) / 0 (negative)."""
    if pd.isna(raw_label):
        return np.nan
    text = str(raw_label).strip().strip('"').lower()
    if text in POSITIVE_LABELS:
        return 1
    if text in NEGATIVE_LABELS:
        return 0
    return np.nan   # unknown label - reported below, not guessed


clean_df[TARGET_COLUMN] = raw_df[TARGET_COLUMN].apply(parse_label).astype("Int64")

unknown_labels = raw_df.loc[clean_df[TARGET_COLUMN].isna(), TARGET_COLUMN]
label_mapping_table = (
    pd.DataFrame({"raw_label": raw_df[TARGET_COLUMN].str.strip(),
                  "clean_label": clean_df[TARGET_COLUMN]})
    .value_counts(dropna=False)
    .rename("count")
    .reset_index()
)

# ---------------------------------------------------------------------------
# 4. Replace impossible values with NaN
# ---------------------------------------------------------------------------
impossible_counts = {}
impossible_examples = {}

for column, (lower, upper) in VALID_RANGES.items():
    out_of_range = clean_df[column].notna() & ~clean_df[column].between(lower, upper)
    impossible_counts[column] = int(out_of_range.sum())
    if out_of_range.any():
        impossible_examples[column] = sorted(float(v) for v in clean_df.loc[out_of_range, column].unique())
    clean_df.loc[out_of_range, column] = np.nan

# Whole-number columns: store as nullable integers so NaN is still allowed.
for column in ["pregnancies", "age"]:
    clean_df[column] = clean_df[column].round().astype("Int64")

# ---------------------------------------------------------------------------
# 5. Remove duplicates (only after labels are standardised)
# ---------------------------------------------------------------------------
# Rows with identical features: check their labels agree before dropping.
feature_duplicate_mask = clean_df.duplicated(subset=feature_columns, keep=False)
duplicate_groups = clean_df[feature_duplicate_mask].groupby(feature_columns, dropna=False)
labels_per_group = duplicate_groups[TARGET_COLUMN].nunique(dropna=False)
conflicting_groups = labels_per_group[labels_per_group > 1]

if len(conflicting_groups) > 0:
    print("\nWARNING: duplicate feature rows with DIFFERENT labels (kept for review):")
    conflict_keys = conflicting_groups.index.to_frame(index=False)
    print(clean_df.merge(conflict_keys, on=feature_columns).to_string())

# Drop rows that are identical on features AND label. Conflicting rows are
# not identical on the label, so they are kept automatically.
exact_duplicate_mask = clean_df.duplicated(keep="first")
removed_duplicates = clean_df[exact_duplicate_mask]
clean_df = clean_df[~exact_duplicate_mask].reset_index(drop=True)

# ---------------------------------------------------------------------------
# 6. Before / after summary
# ---------------------------------------------------------------------------
missing_before = (
    raw_df[feature_columns]
    .apply(lambda col: col.isna() | col.str.strip().str.lower().isin(MISSING_TOKENS))
    .sum()
)

summary = pd.DataFrame({
    "raw_missing_or_placeholder": missing_before,
    "format_fixed": parse_report.get("reformatted", 0),
    "unparseable_to_NaN": parse_report.get("unparseable", 0),
    "impossible_to_NaN": pd.Series(impossible_counts),
    "NaN_after_cleaning": clean_df[feature_columns].isna().sum(),
}).fillna(0).astype(int)

print("\n" + "=" * 70)
print("STEP 6 - CLEANING SUMMARY")
print("=" * 70)
print(f"Rows before: {rows_before}")
print(f"Exact duplicates removed (same features and label): {len(removed_duplicates)}")
print(f"Duplicate groups with conflicting labels (kept):    {len(conflicting_groups)}")
print(f"Rows with unknown target label (kept, label = NaN): {len(unknown_labels)}")
print(f"Rows after:  {len(clean_df)}")

print("\nPer-column changes:")
print(summary.to_string())

print("\nImpossible values replaced with NaN:")
for column, values in impossible_examples.items():
    print(f"  {column:<18} {values}")

print("\nTarget label mapping (raw -> clean):")
print(label_mapping_table.to_string(index=False))

print("\nClass balance after cleaning:")
print(clean_df[TARGET_COLUMN].value_counts(dropna=False).rename({0: "0 (negative)", 1: "1 (positive)"}).to_string())

print("\nDtypes before -> after:")
print(pd.DataFrame({"before": raw_df.dtypes.astype(str),
                    "after": clean_df.dtypes.astype(str)}).to_string())

print("\nDescriptive statistics after cleaning (NaN ignored):")
print(clean_df.describe().T.astype(float).round(2).to_string())

print(f"\nRows with at least one NaN: {clean_df.isna().any(axis=1).sum()} "
      f"of {len(clean_df)} (left for imputation on the training set)")

# ---------------------------------------------------------------------------
# 7. Save the cleaned data
# ---------------------------------------------------------------------------
clean_df.to_csv(OUTPUT_PATH, index=False)
print(f"\nCleaned data saved to {OUTPUT_PATH}")


# ---------------------------------------------------------------------------
# 8. Exploratory data analysis (EDA)
# ---------------------------------------------------------------------------
# All plots use the cleaned data. NaNs are ignored per feature (not imputed),
# so each plot shows only the values that were actually measured.
os.makedirs(PLOTS_DIR, exist_ok=True)

# One fixed colour per class, used in every plot so the classes read the same way.
CLASS_COLOURS = {0: "#257de0", 1: "#f47230"}            # blue = negative, orange = positive
CLASS_NAMES = {0: "Negative (0)", 1: "Positive (1)"}
NEUTRAL_COLOUR = "#666666"

# Readable axis labels with units.
FEATURE_LABELS = {
    "pregnancies":       "Pregnancies (count)",
    "glucose":           "Glucose (mg/dL)",
    "blood_pressure":    "Blood pressure (mmHg)",
    "skin_thickness":    "Skin thickness (mm)",
    "insulin":           "Insulin (mu U/ml)",
    "bmi":               "BMI (kg/m²)",
    "diabetes_pedigree": "Diabetes pedigree function",
    "age":               "Age (years)",
}

# Quiet, consistent styling for every figure.
plt.rcParams.update({
    "figure.dpi": 110,
    "savefig.dpi": 150,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#bbbbbb",
    "axes.grid": True,
    "grid.color": "#e6e6e6",
    "grid.linewidth": 0.8,
    "axes.axisbelow": True,
    "axes.titleweight": "bold",
    "font.size": 10,
})


def save_figure(figure, file_name):
    """Save a figure into the plots folder and close it to free memory."""
    path = os.path.join(PLOTS_DIR, file_name)
    figure.savefig(path, bbox_inches="tight")
    plt.close(figure)
    print(f"  saved {path}")


print("\n" + "=" * 70)
print("STEP 8 - EDA PLOTS")
print("=" * 70)

# Split the features by class once; reused by several plots below.
negative_rows = clean_df[clean_df[TARGET_COLUMN] == 0]
positive_rows = clean_df[clean_df[TARGET_COLUMN] == 1]

# --- 8.1 Class balance -------------------------------------------------------
class_counts = clean_df[TARGET_COLUMN].value_counts().sort_index()
class_share = class_counts / class_counts.sum() * 100

fig, ax = plt.subplots(figsize=(6, 4.5))
bars = ax.bar(
    [CLASS_NAMES[c] for c in class_counts.index],
    class_counts.values,
    color=[CLASS_COLOURS[c] for c in class_counts.index],
    width=0.55,
    label=[CLASS_NAMES[c] for c in class_counts.index],
)
for bar, count, share in zip(bars, class_counts.values, class_share.values):
    ax.annotate(f"{count} ({share:.1f}%)", (bar.get_x() + bar.get_width() / 2, count),
                xytext=(0, 4), textcoords="offset points", ha="center")
ax.set_title("Class balance of the diabetes outcome")
ax.set_xlabel("Outcome")
ax.set_ylabel("Number of patients")
ax.set_ylim(0, class_counts.max() * 1.15)
ax.legend(title="Outcome", frameon=False)
save_figure(fig, "01_class_balance.png")
# What it shows: 500 negative vs 268 positive patients (about 65% / 35%).
# The classes are imbalanced, so accuracy alone is misleading: use a
# stratified train/test split and report recall, precision, F1 or ROC-AUC.

# --- 8.2 Distribution of each feature by outcome ----------------------------
fig, axes = plt.subplots(2, 4, figsize=(16, 7.5))
for ax, column in zip(axes.flat, feature_columns):
    measured = clean_df[column].dropna().astype(float)
    shared_bins = np.histogram_bin_edges(measured, bins=25)   # same bins for both classes
    for class_value, class_rows in [(0, negative_rows), (1, positive_rows)]:
        ax.hist(class_rows[column].dropna().astype(float), bins=shared_bins,
                density=True, alpha=0.55, color=CLASS_COLOURS[class_value],
                edgecolor="white", linewidth=0.5, label=CLASS_NAMES[class_value])
    ax.set_title(FEATURE_LABELS[column].split(" (")[0])
    ax.set_xlabel(FEATURE_LABELS[column])
    ax.set_ylabel("Density")
handles, labels = axes.flat[0].get_legend_handles_labels()
fig.legend(handles, labels, title="Outcome", loc="upper right", frameon=False)
fig.suptitle("Distribution of each feature by outcome (density, missing values excluded)",
             fontsize=13, fontweight="bold")
fig.tight_layout(rect=(0, 0, 0.92, 0.96))
save_figure(fig, "02_feature_distributions_by_outcome.png")
# What it shows: glucose separates the classes most clearly - positive patients
# sit noticeably higher. BMI, age, pregnancies and insulin are also shifted
# upwards for positives, but with large overlap. Blood pressure and skin
# thickness overlap almost completely. Insulin, pedigree function and age are
# right-skewed, so scaling (or a log transform) may help distance-based models.
# Density is used instead of counts so the smaller positive class is comparable.

# --- 8.3 Missing values per column ------------------------------------------
missing_counts = clean_df[feature_columns + [TARGET_COLUMN]].isna().sum().sort_values()
missing_share = missing_counts / len(clean_df) * 100

fig, ax = plt.subplots(figsize=(8, 5))
ax.barh([FEATURE_LABELS.get(c, "Outcome") for c in missing_counts.index],
        missing_share.values, color=CLASS_COLOURS[0], height=0.6,
        label="Missing after cleaning (incl. impossible values set to NaN)")
for y, (share, count) in enumerate(zip(missing_share.values, missing_counts.values)):
    ax.annotate(f"{count} ({share:.1f}%)", (share, y), xytext=(4, 0),
                textcoords="offset points", va="center")
ax.set_title(f"Missing values per column (n = {len(clean_df)} patients)")
ax.set_xlabel("Missing values (% of patients)")
ax.set_ylabel("Column")
ax.set_xlim(0, max(missing_share.max() * 1.2, 5))
ax.legend(loc="lower right", frameon=False)
save_figure(fig, "03_missing_values.png")
# What it shows: insulin is missing for more than half of the patients and skin
# thickness for about 30% - mostly zeros that were impossible values. Blood
# pressure, glucose, BMI and pregnancies have only a few percent missing; the
# pedigree function and the outcome are complete. Insulin may need careful
# imputation (or a "was missing" indicator column), or could be dropped.

# --- 8.4 Correlation heatmap -------------------------------------------------
# Pearson correlation on pairwise-complete rows (NaNs are skipped pair by pair).
correlation_matrix = clean_df[feature_columns + [TARGET_COLUMN]].astype(float).corr()
axis_names = [FEATURE_LABELS.get(c, "Outcome").split(" (")[0] for c in correlation_matrix.columns]

# Diverging colour map: blue = negative, light grey = zero, red = positive.
diverging_cmap = matplotlib.colors.LinearSegmentedColormap.from_list(
    "blue_grey_red", ["#1757ac", "#84b9f3", "#efefef", "#f4a3a3", "#c42e2f"])

fig, ax = plt.subplots(figsize=(9, 7.5))
image = ax.imshow(correlation_matrix.values, cmap=diverging_cmap, vmin=-1, vmax=1)
ax.set_xticks(range(len(axis_names)), axis_names, rotation=45, ha="right")
ax.set_yticks(range(len(axis_names)), axis_names)
ax.grid(False)
for i in range(len(axis_names)):
    for j in range(len(axis_names)):
        value = correlation_matrix.values[i, j]
        ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=9,
                color="white" if abs(value) > 0.6 else "#191919")
colour_bar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
colour_bar.set_label("Pearson correlation coefficient (r)")
ax.set_title("Correlation between features and outcome")
ax.set_xlabel("Variable")
ax.set_ylabel("Variable")
save_figure(fig, "04_correlation_heatmap.png")
# What it shows: glucose has the strongest link with the outcome (r ~ 0.50),
# followed by BMI and insulin (~0.31), skin thickness, age and pregnancies.
# Strongest feature pairs: BMI-skin thickness (0.65), glucose-insulin (0.56)
# and age-pregnancies (0.53) - related
# but not so high that a feature must be removed. Correlation only captures
# linear relationships; the colour bar is the legend for this plot.

# --- 8.5 Boxplots to show outliers -------------------------------------------
# One panel per feature (they have very different scales), split by outcome.
# Points beyond 1.5 x IQR from the box are drawn as outliers.
fig, axes = plt.subplots(2, 4, figsize=(16, 8))
outlier_summary = {}
for ax, column in zip(axes.flat, feature_columns):
    values_by_class = [negative_rows[column].dropna().astype(float),
                       positive_rows[column].dropna().astype(float)]
    box = ax.boxplot(values_by_class, patch_artist=True, widths=0.5,
                     medianprops={"color": "#191919", "linewidth": 1.5},
                     flierprops={"marker": "o", "markersize": 4, "alpha": 0.6,
                                 "markeredgecolor": NEUTRAL_COLOUR})
    for patch, class_value in zip(box["boxes"], [0, 1]):
        patch.set_facecolor(CLASS_COLOURS[class_value])
        patch.set_alpha(0.75)
    ax.set_xticks([1, 2], ["Negative", "Positive"])
    ax.set_title(FEATURE_LABELS[column].split(" (")[0])
    ax.set_xlabel("Outcome")
    ax.set_ylabel(FEATURE_LABELS[column])

    # Count outliers (1.5 x IQR rule on the whole column) for the console summary.
    all_values = clean_df[column].dropna().astype(float)
    q1, q3 = all_values.quantile([0.25, 0.75])
    iqr = q3 - q1
    outlier_summary[column] = int(((all_values < q1 - 1.5 * iqr) | (all_values > q3 + 1.5 * iqr)).sum())

legend_handles = [matplotlib.patches.Patch(facecolor=CLASS_COLOURS[c], alpha=0.75, label=CLASS_NAMES[c])
                  for c in (0, 1)]
legend_handles.append(matplotlib.lines.Line2D([], [], marker="o", linestyle="", alpha=0.6,
                                              markeredgecolor=NEUTRAL_COLOUR, markerfacecolor="none",
                                              label="Outlier (> 1.5 × IQR)"))
fig.legend(handles=legend_handles, title="Legend", loc="upper right", frameon=False)
fig.suptitle("Boxplots of each feature by outcome (outliers shown as points)",
             fontsize=13, fontweight="bold")
fig.tight_layout(rect=(0, 0, 0.9, 0.96))
save_figure(fig, "05_boxplots_outliers.png")

print("\nOutliers per feature (1.5 x IQR rule, whole column):")
print(pd.Series(outlier_summary).to_string())
# What it shows: the pedigree function (29) and insulin (22) have the most
# high-end outliers (long right tails); blood pressure (13) has outliers at
# both ends and age (13) at the older end. Glucose has none on the whole column;
# the points above the negative box are only high relative to that class.
# These values are plausible (unlike the impossible ones already removed), so
# they are kept. Consider a robust scaler or log transform rather than deleting
# them, and use the median for imputation since it is less sensitive to them.

# ---------------------------------------------------------------------------
# 9. Modelling: Random Forest vs XGBoost on 80/20 and 70/30 splits
# ---------------------------------------------------------------------------
# Each model is wrapped in a Pipeline: SimpleImputer(median) -> classifier.
# pipeline.fit() fits the imputer on the TRAINING rows only, and the same
# training medians are then used to fill NaNs in the test rows - no leakage.
# Tree models do not need feature scaling, so there is no scaler step.

# Features and target. Rows with an unknown label (none in this data) can't be used.
model_df = clean_df.dropna(subset=[TARGET_COLUMN])
X = model_df[feature_columns].astype(float)
y = model_df[TARGET_COLUMN].astype(int)

# Ratio of negatives to positives, used by XGBoost to weight the minority class
# in the same way class_weight="balanced" does for the Random Forest. It is
# computed per split from the training labels only (see below).


def build_models(negatives_to_positives):
    """Return fresh, unfitted pipelines so no model is reused between splits."""
    random_forest = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )),
    ])
    xgboost = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", XGBClassifier(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=4,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=negatives_to_positives,
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )),
    ])
    return {"Random Forest": random_forest, "XGBoost": xgboost}


print("\n" + "=" * 70)
print("STEP 9 - MODEL RESULTS")
print("=" * 70)

results = []
for test_size in TEST_SIZES:
    split_name = f"{round((1 - test_size) * 100)}/{round(test_size * 100)}"

    # Stratify on y so train and test keep the 65/35 class ratio. The fixed
    # random_state means both models below see exactly the same rows.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=RANDOM_STATE)
    print(f"\nSplit {split_name}: train = {len(X_train)} rows, test = {len(X_test)} rows, "
          f"positive share train/test = {y_train.mean():.1%} / {y_test.mean():.1%}")

    negatives_to_positives = (y_train == 0).sum() / (y_train == 1).sum()
    for model_name, pipeline in build_models(negatives_to_positives).items():
        pipeline.fit(X_train, y_train)
        predicted_labels = pipeline.predict(X_test)
        predicted_probabilities = pipeline.predict_proba(X_test)[:, 1]   # needed for ROC-AUC

        results.append({
            "split": split_name,
            "model": model_name,
            "train_rows": len(X_train),
            "test_rows": len(X_test),
            "accuracy": accuracy_score(y_test, predicted_labels),
            "precision": precision_score(y_test, predicted_labels),
            "recall": recall_score(y_test, predicted_labels),
            "f1": f1_score(y_test, predicted_labels),
            "roc_auc": roc_auc_score(y_test, predicted_probabilities),
        })

results_table = pd.DataFrame(results)
metric_columns = ["accuracy", "precision", "recall", "f1", "roc_auc"]

print("\nTest-set metrics (positive class = diabetes):")
print(results_table.round(3).to_string(index=False))

# Change from 80/20 to 70/30 for each model (negative = lower with less training data).
split_names = results_table["split"].unique()
change_table = (
    results_table.set_index(["model", "split"])[metric_columns]
    .unstack("split")
    .swaplevel(axis=1)
)
change_table = (change_table[split_names[1]] - change_table[split_names[0]]).round(3)
print(f"\nChange in each metric going from {split_names[0]} to {split_names[1]}:")
print(change_table.to_string())

results_table.to_csv(RESULTS_PATH, index=False)
print(f"\nResults saved to {RESULTS_PATH}")

# --- 9b. How much of the difference is just which patients land in the test set?
# Repeat both splits with 10 different seeds and look at the spread. If the
# spread across seeds is larger than the 80/20 vs 70/30 difference, the split
# size is not what is driving the results.
REPEAT_SEEDS = range(10) if RUN_SPLIT_STABILITY_CHECK else []
repeat_results = []
for test_size in (TEST_SIZES if RUN_SPLIT_STABILITY_CHECK else []):
    split_name = f"{round((1 - test_size) * 100)}/{round(test_size * 100)}"
    for seed in REPEAT_SEEDS:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, stratify=y, random_state=seed)
        negatives_to_positives = (y_train == 0).sum() / (y_train == 1).sum()
        for model_name, pipeline in build_models(negatives_to_positives).items():
            pipeline.fit(X_train, y_train)
            repeat_results.append({
                "split": split_name,
                "model": model_name,
                "f1": f1_score(y_test, pipeline.predict(X_test)),
                "roc_auc": roc_auc_score(y_test, pipeline.predict_proba(X_test)[:, 1]),
            })

if repeat_results:
    repeat_summary = (pd.DataFrame(repeat_results)
                      .groupby(["split", "model"])[["f1", "roc_auc"]]
                      .agg(["mean", "std"])
                      .round(3))
    print(f"\nF1 and ROC-AUC over {len(REPEAT_SEEDS)} different stratified splits (mean and std):")
    print(repeat_summary.to_string())

# Comment on how the split size affects the results
# -------------------------------------------------
# * With seed 42 both models land close together: accuracy 0.72-0.74,
#   F1 0.61-0.64, ROC-AUC 0.80-0.82. ROC-AUC around 0.8 means the models rank
#   a diabetic patient above a non-diabetic one about 80% of the time.
# * Going from 80/20 to 70/30 changes most metrics by only 0.01-0.04, and not
#   in the same direction for both models (Random Forest gets slightly better,
#   XGBoost slightly worse). The one consistent change is lower recall for both
#   (-0.03 and -0.07): with ~80 fewer training rows the models find slightly
#   fewer of the positive patients.
# * The 10-seed check shows the seed-to-seed spread (std ~0.02-0.045) is larger
#   than the 80/20 vs 70/30 difference, and the mean scores for the two split
#   sizes are almost identical. So the differences in the single-split table
#   come mostly from which patients ended up in the test set, not from the
#   split size. The 80/20 test set has only 54 positive patients, so one
#   patient moves recall by almost 2 points.
# * Trade-off: 80/20 gives the model more training data; 70/30 gives a larger
#   test set and a more stable score (smaller std above). With 768 rows,
#   stratified k-fold cross-validation on the training set is the more reliable
#   way to compare models and tune them, keeping the test set for a final check.
# * Random Forest vs XGBoost: on average Random Forest is ~0.01 ahead on both
#   F1 and ROC-AUC, which is well inside the noise - neither model is clearly
#   better with these default-ish settings.

# ---------------------------------------------------------------------------
# 10. Hyperparameter tuning with stratified 5-fold cross-validation
# ---------------------------------------------------------------------------
# Main metric: F2 score
# ---------------------
# Missing a diabetic patient (false negative) is worse than a false alarm
# (false positive): a false alarm leads to a cheap follow-up test, a missed
# case can go untreated. So recall matters most - but recall alone would be
# maximised by calling everyone diabetic. F2 is the F-score with beta = 2:
# it still uses precision, but weights recall twice as heavily. That matches
# the clinical priority while punishing a useless "everyone is positive" model.
# Accuracy is not used for tuning: with 65% negatives it rewards predicting
# the majority class. ROC-AUC and PR-AUC are reported alongside F2 as
# threshold-free checks of how well the models rank patients.
#
# Class imbalance (65/35) is handled in BOTH models by re-weighting classes:
#   Random Forest: class_weight="balanced" / "balanced_subsample"
#   XGBoost:       scale_pos_weight = negatives / positives in the training data
# Re-weighting keeps every row (no synthetic rows like SMOTE) and makes each
# missed positive cost more during training, which pushes recall up.
#
# All tuning uses the 80/20 training set only. The test set is used once, at
# the end, to compare default vs tuned models.

MAIN_METRIC_NAME = "F2"
f2_scorer = make_scorer(fbeta_score, beta=2)
CV_SCORING = {"f2": f2_scorer, "recall": "recall", "precision": "precision", "roc_auc": "roc_auc"}
SEARCH_ITERATIONS = 30          # random hyperparameter combinations per model
EARLY_STOPPING_ROUNDS = 50      # XGBoost stops if validation logloss hasn't improved for 50 rounds
MAX_BOOSTING_ROUNDS = 2000

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE)
cv_folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
train_negatives_to_positives = (y_train == 0).sum() / (y_train == 1).sum()

print("\n" + "=" * 70)
print("STEP 10 - HYPERPARAMETER TUNING (stratified 5-fold CV on the 80% training set)")
print("=" * 70)
print(f"Main metric: {MAIN_METRIC_NAME} (recall weighted 2x precision)")
print(f"Training rows: {len(X_train)}, test rows: {len(X_test)}, "
      f"scale_pos_weight = {train_negatives_to_positives:.2f}")


def make_pipeline(model):
    """Median imputation (fitted on the training folds only) followed by the model."""
    return Pipeline([("imputer", SimpleImputer(strategy="median")), ("model", model)])


# Default models: library default hyperparameters + the same imbalance handling,
# so the default-vs-tuned comparison shows the effect of tuning only.
default_models = {
    "Random Forest": make_pipeline(RandomForestClassifier(
        class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1)),
    "XGBoost": make_pipeline(XGBClassifier(
        scale_pos_weight=train_negatives_to_positives, eval_metric="logloss",
        random_state=RANDOM_STATE, n_jobs=-1)),
}

# --- 10.1 Random Forest: randomized search ----------------------------------
random_forest_search_space = {
    "model__n_estimators": [200, 300, 500],
    "model__max_depth": [None, 4, 6, 8, 12],
    "model__min_samples_leaf": [1, 2, 4, 8, 12],
    "model__max_features": ["sqrt", 0.5, 0.8],
    "model__class_weight": ["balanced", "balanced_subsample"],
}
random_forest_search = RandomizedSearchCV(
    make_pipeline(RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=1)),
    param_distributions=random_forest_search_space,
    n_iter=SEARCH_ITERATIONS,
    scoring=CV_SCORING,
    refit="f2",                   # choose the best combination by F2
    cv=cv_folds,
    return_train_score=True,
    random_state=RANDOM_STATE,
    n_jobs=-1,
)
random_forest_search.fit(X_train, y_train)
best_random_forest_params = {k.replace("model__", ""): v
                             for k, v in random_forest_search.best_params_.items()}
print("\nRandom Forest - best parameters:", best_random_forest_params)
print(f"Random Forest - best CV F2: {random_forest_search.best_score_:.3f}")

# --- 10.2 Random Forest: OOB error vs number of trees ------------------------
# Each tree is trained on a bootstrap sample, so ~1/3 of the rows are "out of
# bag" for it. Scoring every row only with the trees that never saw it gives a
# free validation error. If it flattens as trees are added, the forest has
# converged - adding trees does not make a random forest overfit.
oob_imputer = SimpleImputer(strategy="median").fit(X_train)
X_train_imputed = oob_imputer.transform(X_train)

# warm_start can't use the "balanced" preset (it would recompute weights for each
# batch of trees), so pass the same balanced weights explicitly, computed once
# from the full training labels.
balanced_weights = compute_class_weight("balanced", classes=np.array([0, 1]), y=y_train)
oob_forest = RandomForestClassifier(
    **{**best_random_forest_params, "n_estimators": 20,
       "class_weight": {0: balanced_weights[0], 1: balanced_weights[1]}},
    oob_score=True, warm_start=True, random_state=RANDOM_STATE, n_jobs=-1)
tree_counts = [20] + list(range(25, 1001, 25))   # start small to show the error settling
oob_errors = []
for tree_count in tree_counts:
    oob_forest.set_params(n_estimators=tree_count)   # warm_start: only adds the new trees
    oob_forest.fit(X_train_imputed, y_train)
    oob_errors.append(1 - oob_forest.oob_score_)

fig, ax = plt.subplots(figsize=(8, 4.5))
ax.plot(tree_counts, oob_errors, color=CLASS_COLOURS[0], linewidth=2, marker="o",
        markersize=4, label="Out-of-bag error (tuned settings)")
ax.axvline(best_random_forest_params["n_estimators"], color=NEUTRAL_COLOUR, linestyle="--",
           linewidth=1.2, label=f"Trees used in tuned model ({best_random_forest_params['n_estimators']})")
ax.set_title("Random Forest: out-of-bag error vs number of trees")
ax.set_xlabel("Number of trees")
ax.set_ylabel("OOB error (1 - OOB accuracy)")
ax.set_ylim(0, 0.5)    # full scale, so small wiggles are not exaggerated
ax.legend(frameon=False)
save_figure(fig, "06_random_forest_oob_error.png")
print(f"OOB error at 100 / {best_random_forest_params['n_estimators']} / 1000 trees: "
      f"{oob_errors[tree_counts.index(100)]:.3f} / "
      f"{oob_errors[tree_counts.index(best_random_forest_params['n_estimators'])]:.3f} / "
      f"{oob_errors[-1]:.3f}")
# What it shows: the OOB error settles at about 0.24-0.25 within the first
# ~50 trees and then stays flat up to 1000 trees (it only wobbles by ~0.01,
# a handful of patients). So 300 trees is well past convergence, and adding
# trees does not make the forest overfit. The tuned forest is also shallow
# (max_depth = 4, min_samples_leaf = 8), which limits overfitting further.

# --- 10.3 XGBoost: randomized search -----------------------------------------
xgboost_search_space = {
    "model__n_estimators": [100, 200, 300, 500],
    "model__learning_rate": [0.01, 0.03, 0.05, 0.1],
    "model__max_depth": [2, 3, 4, 5, 6],
    "model__min_child_weight": [1, 3, 5, 10],
    "model__subsample": [0.6, 0.8, 1.0],
    "model__colsample_bytree": [0.6, 0.8, 1.0],
    "model__gamma": [0, 0.5, 1, 2],
    "model__reg_lambda": [1, 5, 10],
}
xgboost_search = RandomizedSearchCV(
    make_pipeline(XGBClassifier(scale_pos_weight=train_negatives_to_positives,
                                eval_metric="logloss", random_state=RANDOM_STATE, n_jobs=1)),
    param_distributions=xgboost_search_space,
    n_iter=SEARCH_ITERATIONS,
    scoring=CV_SCORING,
    refit="f2",
    cv=cv_folds,
    return_train_score=True,
    random_state=RANDOM_STATE,
    n_jobs=-1,
)
xgboost_search.fit(X_train, y_train)
best_xgboost_params = {k.replace("model__", ""): v for k, v in xgboost_search.best_params_.items()}
print("\nXGBoost - best parameters (before early stopping):", best_xgboost_params)
print(f"XGBoost - best CV F2: {xgboost_search.best_score_:.3f}")

# --- 10.4 XGBoost: early stopping inside the same 5 folds --------------------
# The search fixed n_estimators to a few values. Here the number of boosting
# rounds is set properly: in each fold, train up to MAX_BOOSTING_ROUNDS and stop
# when the validation logloss hasn't improved for EARLY_STOPPING_ROUNDS rounds.
# The imputer is fitted on the fold's training part only. Validation rows get
# the same class weights as training so the logloss matches the training objective.
fold_train_curves, fold_validation_curves, fold_best_rounds = [], [], []
for fold_train_index, fold_validation_index in cv_folds.split(X_train, y_train):
    X_fold_train, X_fold_validation = X_train.iloc[fold_train_index], X_train.iloc[fold_validation_index]
    y_fold_train, y_fold_validation = y_train.iloc[fold_train_index], y_train.iloc[fold_validation_index]

    fold_imputer = SimpleImputer(strategy="median").fit(X_fold_train)
    X_fold_train = fold_imputer.transform(X_fold_train)
    X_fold_validation = fold_imputer.transform(X_fold_validation)

    fold_weight = (y_fold_train == 0).sum() / (y_fold_train == 1).sum()
    train_weights = np.where(y_fold_train == 1, fold_weight, 1.0)
    validation_weights = np.where(y_fold_validation == 1, fold_weight, 1.0)

    fold_model = XGBClassifier(
        **{**best_xgboost_params, "n_estimators": MAX_BOOSTING_ROUNDS},
        scale_pos_weight=fold_weight, eval_metric="logloss",
        early_stopping_rounds=EARLY_STOPPING_ROUNDS,
        random_state=RANDOM_STATE, n_jobs=-1)
    fold_model.fit(X_fold_train, y_fold_train,
                   eval_set=[(X_fold_train, y_fold_train), (X_fold_validation, y_fold_validation)],
                   sample_weight_eval_set=[train_weights, validation_weights],
                   verbose=False)
    history = fold_model.evals_result()
    fold_train_curves.append(history["validation_0"]["logloss"])
    fold_validation_curves.append(history["validation_1"]["logloss"])
    fold_best_rounds.append(fold_model.best_iteration + 1)

# Final number of rounds = average best round over the 5 folds.
best_boosting_rounds = int(round(np.mean(fold_best_rounds)))
best_xgboost_params["n_estimators"] = best_boosting_rounds
print(f"Early stopping - best round per fold: {fold_best_rounds} -> using {best_boosting_rounds} rounds")

# Plot mean train/validation logloss over the rounds that every fold reached.
shortest_curve = min(len(curve) for curve in fold_validation_curves)
mean_train_curve = np.mean([curve[:shortest_curve] for curve in fold_train_curves], axis=0)
mean_validation_curve = np.mean([curve[:shortest_curve] for curve in fold_validation_curves], axis=0)
rounds_axis = np.arange(1, shortest_curve + 1)

fig, ax = plt.subplots(figsize=(8, 4.5))
for curve in fold_validation_curves:   # thin lines: each fold's validation curve
    ax.plot(np.arange(1, len(curve) + 1), curve, color=CLASS_COLOURS[1], alpha=0.25, linewidth=1)
ax.plot(rounds_axis, mean_train_curve, color=CLASS_COLOURS[0], linewidth=2,
        label="Training logloss (mean of 5 folds)")
ax.plot(rounds_axis, mean_validation_curve, color=CLASS_COLOURS[1], linewidth=2,
        label="Validation logloss (mean of 5 folds)")
ax.plot([], [], color=CLASS_COLOURS[1], alpha=0.25, linewidth=1, label="Validation logloss (single fold)")
ax.axvline(best_boosting_rounds, color=NEUTRAL_COLOUR, linestyle="--", linewidth=1.2,
           label=f"Early-stopping choice ({best_boosting_rounds} rounds)")
ax.set_title("XGBoost: training vs validation logloss over boosting rounds")
ax.set_xlabel("Boosting round (number of trees)")
ax.set_ylabel("Log loss (class-weighted)")
ax.legend(frameon=False)
save_figure(fig, "07_xgboost_logloss_early_stopping.png")
# What it shows: training logloss keeps falling as trees are added, while
# validation logloss falls until ~60-80 rounds and then flattens / starts to
# creep up. The growing gap after that point is the start of overfitting, and
# early stopping cuts training there (best round per fold 54-106, mean 78).
# The final model therefore uses 78 rounds instead of the 100 from the search.

# --- 10.5 Final tuned models --------------------------------------------------
tuned_models = {
    "Random Forest": make_pipeline(RandomForestClassifier(
        **best_random_forest_params, random_state=RANDOM_STATE, n_jobs=-1)),
    "XGBoost": make_pipeline(XGBClassifier(
        **best_xgboost_params, scale_pos_weight=train_negatives_to_positives,
        eval_metric="logloss", random_state=RANDOM_STATE, n_jobs=-1)),
}

# ---------------------------------------------------------------------------
# 11. Default vs tuned: cross-validation and test-set comparison
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("STEP 11 - DEFAULT VS TUNED")
print("=" * 70)

all_models = {}
comparison_rows = []
for version, model_group in [("default", default_models), ("tuned", tuned_models)]:
    for model_name, pipeline in model_group.items():
        label = f"{model_name} ({version})"

        # Same 5 folds for every model -> fair comparison. Train scores are kept
        # to check overfitting (a big train/validation gap = overfitting).
        cv_scores = cross_validate(clone(pipeline), X_train, y_train, cv=cv_folds,
                                   scoring=CV_SCORING, return_train_score=True, n_jobs=-1)

        fitted = clone(pipeline).fit(X_train, y_train)
        all_models[label] = fitted
        test_labels = fitted.predict(X_test)
        test_probabilities = fitted.predict_proba(X_test)[:, 1]

        comparison_rows.append({
            "model": label,
            "cv_f2_mean": cv_scores["test_f2"].mean(),
            "cv_f2_std": cv_scores["test_f2"].std(),
            "cv_train_f2": cv_scores["train_f2"].mean(),
            "cv_roc_auc": cv_scores["test_roc_auc"].mean(),
            "test_accuracy": accuracy_score(y_test, test_labels),
            "test_precision": precision_score(y_test, test_labels),
            "test_recall": recall_score(y_test, test_labels),
            "test_f1": f1_score(y_test, test_labels),
            "test_f2": fbeta_score(y_test, test_labels, beta=2),
            "test_roc_auc": roc_auc_score(y_test, test_probabilities),
            "test_pr_auc": average_precision_score(y_test, test_probabilities),
            "false_negatives": int(((y_test == 1) & (test_labels == 0)).sum()),
            "false_positives": int(((y_test == 0) & (test_labels == 1)).sum()),
        })

comparison_table = pd.DataFrame(comparison_rows).set_index("model")
pd.set_option("display.width", 200)
print("\nCross-validation (5 folds, training set) and test-set results:")
print(comparison_table.round(3).to_string())
comparison_table.to_csv("model_comparison_default_vs_tuned.csv")
print("Saved model_comparison_default_vs_tuned.csv")
# What it shows (default -> tuned):
# * Tuning raised the cross-validated F2 from 0.689 to 0.732 (Random Forest)
#   and from 0.619 to 0.734 (XGBoost). On the test set F2 went from 0.683 /
#   0.639 to 0.714 for both, and missed diabetics fell from 16 / 19 to 13.
# * The price is more false alarms (24 / 23 -> 30) and lower precision and
#   accuracy - this is the trade the F2 metric asks for.
# * Overfitting: both default models score F2 = 1.00 on their own training
#   folds but ~0.62-0.69 on validation - they memorise the training data.
#   The tuned models score ~0.80 on training vs ~0.73 on validation, a much
#   smaller gap, because tuning chose shallow trees (max_depth 3-4) and larger
#   leaves / min_child_weight.
# * Test scores are a little lower than CV scores, which is normal for a
#   single 154-row test set (see the split-stability check in step 9b).

# Colours/line styles for the 4 models: colour = algorithm, dashes = default.
MODEL_COLOURS = {"Random Forest": CLASS_COLOURS[0], "XGBoost": CLASS_COLOURS[1]}

# --- 11.1 Confusion matrices ---------------------------------------------------
fig, axes = plt.subplots(2, 2, figsize=(10, 9.5), layout="constrained")
for ax, (label, fitted) in zip(axes.flat, all_models.items()):
    matrix = confusion_matrix(y_test, fitted.predict(X_test))
    row_share = matrix / matrix.sum(axis=1, keepdims=True)
    image = ax.imshow(row_share, cmap="Blues", vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{matrix[i, j]}\n({row_share[i, j]:.0%})", ha="center", va="center",
                    fontsize=12, color="white" if row_share[i, j] > 0.55 else "#191919")
    ax.set_xticks([0, 1], ["Negative", "Positive"])
    ax.set_yticks([0, 1], ["Negative", "Positive"])
    ax.set_xlabel("Predicted outcome")
    ax.set_ylabel("Actual outcome")
    ax.set_title(label)
    ax.grid(False)
colour_bar = fig.colorbar(image, ax=axes, shrink=0.6)
colour_bar.set_label("Share of the actual class (row %)")
fig.suptitle(f"Confusion matrices on the test set (n = {len(y_test)})",
             fontsize=13, fontweight="bold")
save_figure(fig, "08_confusion_matrices.png")
# What it shows: rows are the true class, so the bottom-left cell is the
# missed diabetics. Tuning moved 3 (RF) and 6 (XGBoost) diabetics from
# "missed" to "caught" (recall 70% / 65% -> 76%), at the cost of 6-7 more
# false alarms among the 100 non-diabetics. The two tuned models end up with
# identical matrices: 13 missed, 41 caught, 30 false alarms, 70 correct negatives.

# --- 11.2 ROC curves -------------------------------------------------------------
fig, ax = plt.subplots(figsize=(7, 6.5))
for label, fitted in all_models.items():
    model_name = label.split(" (")[0]
    probabilities = fitted.predict_proba(X_test)[:, 1]
    false_positive_rate, true_positive_rate, _ = roc_curve(y_test, probabilities)
    ax.plot(false_positive_rate, true_positive_rate, color=MODEL_COLOURS[model_name],
            linestyle="--" if "default" in label else "-", linewidth=2,
            label=f"{label}  AUC = {roc_auc_score(y_test, probabilities):.3f}")
ax.plot([0, 1], [0, 1], color=NEUTRAL_COLOUR, linestyle=":", linewidth=1, label="Random guess (AUC = 0.5)")
ax.set_title("ROC curves on the test set")
ax.set_xlabel("False positive rate (1 - specificity)")
ax.set_ylabel("True positive rate (recall / sensitivity)")
ax.set_xlim(0, 1)
ax.set_ylim(0, 1.01)
ax.legend(loc="lower right", frameon=False)
save_figure(fig, "09_roc_curves.png")
# What it shows: all four curves sit well above the diagonal and close to
# each other (AUC 0.80-0.81). Tuned XGBoost is slightly ahead (0.813), but
# the curves cross repeatedly, so the models rank patients about equally
# well. Tuning mainly changed WHERE on the curve the 0.5 threshold lands
# (more recall, more false alarms) rather than the curve itself. Moving the
# threshold along the curve is a further way to trade precision for recall.

# --- 11.3 Feature importance (tuned models) ---------------------------------------
# Left: each model's built-in importance (RF = mean impurity decrease,
# XGBoost = gain), normalised to sum to 1. Built-in importances can favour
# features with many distinct values, so the right panel adds permutation
# importance: how much the test ROC-AUC drops when one feature is shuffled.
builtin_importance = pd.DataFrame({
    model_name: pd.Series(tuned_pipeline.named_steps["model"].feature_importances_, index=feature_columns)
    for model_name, tuned_pipeline in [(n, all_models[f"{n} (tuned)"]) for n in MODEL_COLOURS]
})
builtin_importance = builtin_importance / builtin_importance.sum()

permutation_scores = {}
for model_name in MODEL_COLOURS:
    result = permutation_importance(all_models[f"{model_name} (tuned)"], X_test, y_test,
                                    scoring="roc_auc", n_repeats=30, random_state=RANDOM_STATE, n_jobs=-1)
    permutation_scores[model_name] = pd.Series(result.importances_mean, index=feature_columns)
permutation_table = pd.DataFrame(permutation_scores)

feature_order = permutation_table.mean(axis=1).sort_values().index   # most important at the top
y_positions = np.arange(len(feature_order))
bar_height = 0.38
fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharey=True)
for ax, table, x_label, title in [
        (axes[0], builtin_importance, "Built-in importance (share of total)", "Built-in importance"),
        (axes[1], permutation_table, "Drop in test ROC-AUC when shuffled", "Permutation importance")]:
    for offset, model_name in zip([bar_height / 2, -bar_height / 2], MODEL_COLOURS):
        ax.barh(y_positions + offset, table.loc[feature_order, model_name], height=bar_height,
                color=MODEL_COLOURS[model_name], label=f"{model_name} (tuned)")
    ax.set_title(title)
    ax.set_xlabel(x_label)
    ax.axvline(0, color=NEUTRAL_COLOUR, linewidth=0.8)
axes[0].set_yticks(y_positions, [FEATURE_LABELS[c].split(" (")[0] for c in feature_order])
axes[0].set_ylabel("Feature")
axes[1].legend(loc="lower right", frameon=False)
fig.suptitle("Feature importance of the tuned models", fontsize=13, fontweight="bold")
fig.tight_layout(rect=(0, 0, 1, 0.95))
save_figure(fig, "10_feature_importance.png")
print("\nPermutation importance (drop in test ROC-AUC):")
print(permutation_table.loc[feature_order[::-1]].round(3).to_string())
# What it shows: both methods and both models agree on the top three -
# glucose is by far the most important feature (shuffling it drops the test
# ROC-AUC by ~0.09-0.11), followed by BMI and age. Pedigree function,
# pregnancies, insulin and skin thickness add little, and shuffling blood
# pressure doesn't hurt at all (slightly negative = noise). XGBoost's built-in
# gain gives insulin more weight than permutation importance does. Insulin is
# missing for >50% of patients, so many of its splits probably just separate
# imputed from measured values - useful in training, but not on the test set.

# ---------------------------------------------------------------------------
# 12. False negatives: diabetic patients the tuned models missed
# ---------------------------------------------------------------------------
# Compare the missed diabetics (FN) with the diabetics that were caught (TP)
# and with true negatives (TN). Raw (non-imputed) values are used, so the
# medians describe what was actually measured. Values are also shown as
# z-scores (distance from the training mean in standard deviations) so all
# features fit on one axis.
print("\n" + "=" * 70)
print("STEP 12 - FALSE NEGATIVE ANALYSIS (test set)")
print("=" * 70)

train_means = X_train.mean()
train_stds = X_train.std()
GROUP_STYLES = {
    "True negative":        {"colour": CLASS_COLOURS[0], "marker": "o"},
    "True positive":        {"colour": CLASS_COLOURS[1], "marker": "s"},
    "False negative (missed)": {"colour": "#00a888", "marker": "D"},
}

false_negative_sets = {}
fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharey=True)
for ax, model_name in zip(axes, MODEL_COLOURS):
    predictions = pd.Series(all_models[f"{model_name} (tuned)"].predict(X_test), index=X_test.index)
    groups = {
        "True negative": X_test[(y_test == 0) & (predictions == 0)],
        "True positive": X_test[(y_test == 1) & (predictions == 1)],
        "False negative (missed)": X_test[(y_test == 1) & (predictions == 0)],
    }
    false_negative_sets[model_name] = set(groups["False negative (missed)"].index)

    medians = pd.DataFrame({name: rows.median() for name, rows in groups.items()})
    print(f"\n{model_name} (tuned) - median feature values "
          f"(TN = {len(groups['True negative'])}, TP = {len(groups['True positive'])}, "
          f"FN = {len(groups['False negative (missed)'])}):")
    print(medians.round(2).to_string())
    missing_share = pd.DataFrame({name: rows.isna().mean() for name, rows in groups.items()})
    print(f"\n{model_name} (tuned) - share of missing values per group:")
    print((missing_share * 100).round(0).astype(int).astype(str).add("%").to_string())

    z_scores = medians.sub(train_means, axis=0).div(train_stds, axis=0)
    for name, style in GROUP_STYLES.items():
        ax.scatter(z_scores.loc[feature_order, name], y_positions, color=style["colour"],
                   marker=style["marker"], s=70, edgecolor="white", linewidth=1.5, zorder=3,
                   label=f"{name} (n = {len(groups[name])})")
    ax.axvline(0, color=NEUTRAL_COLOUR, linewidth=0.8)
    ax.set_title(f"{model_name} (tuned)")
    ax.set_xlabel("Median value as z-score vs training data (SD from mean)")
axes[0].set_yticks(y_positions, [FEATURE_LABELS[c].split(" (")[0] for c in feature_order])
axes[0].set_ylabel("Feature")
fig.suptitle("Missed diabetics look like healthy patients: median feature values by prediction group",
             fontsize=13, fontweight="bold")
legend_handles, legend_labels = axes[0].get_legend_handles_labels()
fig.legend(legend_handles, legend_labels, title="Prediction group (test set)", loc="lower center",
           ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.04))
fig.tight_layout(rect=(0, 0.05, 1, 0.95))
save_figure(fig, "11_false_negative_profile.png")

shared_false_negatives = set.intersection(*false_negative_sets.values())
prediction_agreement = (all_models["Random Forest (tuned)"].predict(X_test)
                        == all_models["XGBoost (tuned)"].predict(X_test)).mean()
print(f"\nTuned models give the same prediction for {prediction_agreement:.0%} of test patients")
print(f"\nMissed by both tuned models: {len(shared_false_negatives)} patients")
print(clean_df.loc[sorted(shared_false_negatives), feature_columns].to_string())
# What it shows: both tuned models miss exactly the same 13 diabetics (they
# agree on 97% of all test predictions). What these patients have in common:
# * Normal-looking glucose: median 111 mg/dL vs 146 for caught diabetics and
#   100 for true negatives. Glucose is the model's main signal, so a diabetic
#   with ordinary glucose is very hard to flag.
# * Missing glucose: 3 of the 13 (23%) have no glucose value, vs 0% of the
#   caught diabetics. The median imputer fills in ~117 mg/dL - a "normal"
#   value - which hides exactly the feature that matters most.
# * Younger (median age 28 vs 38), lower BMI (31 vs 35), lower blood pressure
#   (64 vs 78) and a low pedigree function (0.30, same as true negatives).
# So the missed cases genuinely look like healthy patients on every feature
# the model relies on. Ideas: add "glucose was missing" indicator columns,
# lower the decision threshold, or treat missing glucose as a reason to test
# rather than to predict negative.

# ---------------------------------------------------------------------------
# 13. Conclusion
# ---------------------------------------------------------------------------
tuned_rows = comparison_table.loc[[f"{name} (tuned)" for name in MODEL_COLOURS]]
best_by_cv = tuned_rows["cv_f2_mean"].idxmax()
print("\n" + "=" * 70)
print("STEP 13 - CONCLUSION")
print("=" * 70)
print(tuned_rows[["cv_f2_mean", "cv_f2_std", "test_f2", "test_recall",
                  "test_precision", "test_roc_auc", "false_negatives"]].round(3).to_string())
print(f"\nHighest cross-validated F2: {best_by_cv}")
# Which model is better, and why
# -----------------------------
# * On the main metric they are tied: both tuned models reach test F2 0.714,
#   recall 0.759 and miss the same 13 diabetics, and their CV F2 (0.732 vs
#   0.734) differs by far less than one standard deviation (~0.02).
# * Tuned XGBoost is the (narrow) choice: it has the best cross-validated F2,
#   and it ranks patients better on the test set (ROC-AUC 0.813 vs 0.803,
#   PR-AUC 0.716 vs 0.686). Better ranking matters here because the next step
#   for a screening tool is to lower the threshold to catch more diabetics,
#   and a better-ranking model loses less precision when you do that.
# * Tuning mattered more than the choice of algorithm: it turned XGBoost from
#   the worst model (CV F2 0.619, 19 missed) into the joint best (0.734, 13
#   missed), and both tuned models overfit far less than the defaults.
# * Random Forest remains a good alternative: slightly more stable across
#   folds (CV F2 std 0.018 vs 0.023), fewer settings to tune, and its OOB error
#   gives a free convergence check.
# * Caveat: with a 154-row test set, differences of ~0.01 are within noise;
#   the evidence for XGBoost is consistent but small.
