"""
Diabetes dataset cleaning script
--------------------------------
Run this script from top to bottom.

Input : MLNN_assignment_data_2026A.xlsx
Sheet  : Data
Output: MLNN_assignment_data_2026A_cleaned.xlsx

The script fixes formatting issues where possible, marks invalid/sentinel
measurements as NaN, and does not impute missing values.
"""

from pathlib import Path
import re
import numpy as np
import pandas as pd


# ---------------------------------------------------------------------
# STEP 1: File settings
# ---------------------------------------------------------------------
INPUT_FILE = Path("MLNN_assignment_data_2026A.xlsx")
OUTPUT_FILE = Path("MLNN_assignment_data_2026A_cleaned.xlsx")
SHEET_NAME = "Data"

# The workbook has a blank first row and column headers in the second row.
HEADER_ROW = 1


# ---------------------------------------------------------------------
# STEP 2: Read the original data
# ---------------------------------------------------------------------
if not INPUT_FILE.exists():
    raise FileNotFoundError(
        f"Could not find {INPUT_FILE.resolve()}. "
        "Place this script in the same folder as the Excel file."
    )

raw_data = pd.read_excel(
    INPUT_FILE,
    sheet_name=SHEET_NAME,
    header=HEADER_ROW
)

# Remove completely empty rows and columns, but keep rows with partial data.
raw_data = raw_data.dropna(how="all").dropna(axis=1, how="all")

# Standardise column names for easier coding.
def standardise_column_name(column_name):
    name = str(column_name).strip().lower()
    name = re.sub(r"[^a-z0-9]+", "_", name)
    return name.strip("_")

raw_data.columns = [standardise_column_name(col) for col in raw_data.columns]

# Map the workbook's original headings to short, consistent names.
column_name_map = {
    "glucose_level_mg_dl": "glucose",
    "blood_pressure": "blood_pressure",
    "skin_thickness": "skin_thickness",
    "insulin_mu_u_ml": "insulin",
    "diabetes_pedigree_func": "diabetes_pedigree_function",
    "outcome_target": "outcome",
}
raw_data = raw_data.rename(columns=column_name_map)

required_columns = {
    "pregnancies", "glucose", "blood_pressure", "skin_thickness",
    "insulin", "bmi", "diabetes_pedigree_function", "age", "outcome"
}
missing_columns = required_columns.difference(raw_data.columns)
if missing_columns:
    raise ValueError(
        "The expected columns were not found: "
        + ", ".join(sorted(missing_columns))
        + f". Columns found: {list(raw_data.columns)}"
    )

data = raw_data.copy()
original_row_count = len(data)
original_missing = data.isna().sum()


# ---------------------------------------------------------------------
# STEP 3: Clean text and numeric formatting
# ---------------------------------------------------------------------
MISSING_MARKERS = {
    "", "?", "na", "n/a", "nan", "none", "null",
    "missing", "not available", "unknown"
}

def clean_numeric_value(value):
    """
    Convert values such as '116 mg/dL', '"0.627"', and '43,1'
    into numbers. Unreadable or explicitly missing values become NaN.
    """
    if pd.isna(value):
        return np.nan

    text = str(value).strip().lower()
    text = text.replace('"', "").replace("'", "").strip()

    if text in MISSING_MARKERS:
        return np.nan

    # Remove spaces, then treat a comma as a decimal separator.
    text = text.replace(" ", "")
    if "," in text and "." not in text:
        text = text.replace(",", ".")
    elif "," in text and "." in text:
        # If both separators occur, assume commas are thousands separators.
        text = text.replace(",", "")

    # Extract the first signed integer/decimal number, ignoring unit text.
    match = re.search(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)", text)
    if not match:
        return np.nan

    try:
        return float(match.group())
    except ValueError:
        return np.nan


numeric_columns = [
    "pregnancies",
    "glucose",
    "blood_pressure",
    "skin_thickness",
    "insulin",
    "bmi",
    "diabetes_pedigree_function",
    "age",
]

format_change_counts = {}

for column in numeric_columns:
    original_values = data[column].copy()
    cleaned_values = original_values.apply(clean_numeric_value)
    # Count only source strings that needed cleanup (units, commas, quotes,
    # or text/missing markers). Ordinary numeric cells are not counted.
    format_change_counts[column] = int(
        original_values.apply(
            lambda value: isinstance(value, str) and (
                any(character in value for character in [",", '"', "'"])
                or bool(re.search(r"[A-Za-z]", value))
                or value.strip() in {"?", ""}
            )
        ).sum()
    )
    data[column] = cleaned_values


# ---------------------------------------------------------------------
# STEP 4: Standardise the diabetes target labels
# ---------------------------------------------------------------------
def clean_target(value):
    if pd.isna(value):
        return np.nan

    label = str(value).strip().lower()
    label = label.replace('"', "").replace("'", "")
    label = re.sub(r"\s+", " ", label)

    positive_labels = {"1", "1.0", "yes", "y", "true", "positive", "pos"}
    negative_labels = {"0", "0.0", "no", "n", "false", "negative", "neg"}

    if label in positive_labels:
        return 1
    if label in negative_labels:
        return 0

    # Unrecognised target labels are unknown, not guessed.
    return np.nan


original_target = data["outcome"].copy()
data["outcome"] = original_target.apply(clean_target)
target_labels_changed = int(
    (original_target.astype("string").fillna("<NA>") !=
     data["outcome"].astype("string").fillna("<NA>")).sum()
)


# ---------------------------------------------------------------------
# STEP 5: Handle impossible values and known sentinel values
# ---------------------------------------------------------------------
# These rules mark invalid measurements as NaN; they do not delete rows.
invalid_value_counts = {}

invalid_rules = {
    "pregnancies": lambda series: series < 0,
    "glucose": lambda series: series <= 0,
    "blood_pressure": lambda series: series <= 30,
    "skin_thickness": lambda series: series <= 0,
    "insulin": lambda series: series <= 0,
    "bmi": lambda series: series <= 0,
    "diabetes_pedigree_function": lambda series: series < 0,
    "age": lambda series: (series < 18) | (series > 100),
}

for column, invalid_rule in invalid_rules.items():
    invalid_mask = invalid_rule(data[column])
    invalid_value_counts[column] = int(invalid_mask.sum())
    data.loc[invalid_mask, column] = np.nan


# ---------------------------------------------------------------------
# STEP 6: Check duplicates without removing conflicting labels
# ---------------------------------------------------------------------
feature_columns = [column for column in data.columns if column != "outcome"]

# Find feature-identical groups that contain more than one known target label.
target_counts_per_feature_group = (
    data.groupby(feature_columns, dropna=False)["outcome"]
    .nunique(dropna=True)
)
conflicting_feature_groups = target_counts_per_feature_group[
    target_counts_per_feature_group > 1
]
conflicting_group_count = len(conflicting_feature_groups)

# Identify rows belonging to those conflicting groups.
if conflicting_group_count:
    conflict_index = (
        data.set_index(feature_columns).index.isin(conflicting_feature_groups.index)
    )
    conflicting_rows = int(conflict_index.sum())
else:
    conflicting_rows = 0

# Remove only duplicate feature rows with the same target label.
# Conflicting-label groups are retained in full.
before_duplicate_removal = len(data)
data = data.drop_duplicates(subset=feature_columns + ["outcome"], keep="first")
duplicates_removed = before_duplicate_removal - len(data)


# ---------------------------------------------------------------------
# STEP 7: Prepare a before/after cleaning summary
# ---------------------------------------------------------------------
final_missing = data.isna().sum()
final_row_count = len(data)

print("\n" + "=" * 72)
print("DIABETES DATASET CLEANING SUMMARY")
print("=" * 72)
print(f"Rows before cleaning       : {original_row_count}")
print(f"Rows after cleaning        : {final_row_count}")
print(f"Duplicate rows removed    : {duplicates_removed}")
print(f"Conflicting feature groups: {conflicting_group_count}")
print(f"Rows in conflicting groups: {conflicting_rows}")
print(f"Target labels standardised: {target_labels_changed}")

print("\nNumeric formatting changes (includes text/unit/comma/quote conversion):")
for column, count in format_change_counts.items():
    print(f"  {column:30s}: {count}")

print("\nImpossible/sentinel values changed to NaN:")
for column, count in invalid_value_counts.items():
    print(f"  {column:30s}: {count}")

print("\nMissing values before and after cleaning:")
missing_summary = pd.DataFrame({
    "missing_before": original_missing,
    "missing_after": final_missing.reindex(original_missing.index, fill_value=0),
})
print(missing_summary.to_string())

print("\nTarget distribution after cleaning:")
print(data["outcome"].value_counts(dropna=False).sort_index().to_string())

print("\nRows with missing target labels are retained; review them before modelling.")
print("No imputation has been performed.")
print("=" * 72)


# ---------------------------------------------------------------------
# STEP 8: Save the cleaned dataset
# ---------------------------------------------------------------------
data.to_excel(OUTPUT_FILE, index=False, sheet_name="Cleaned_Data")
print(f"\nCleaned dataset saved to: {OUTPUT_FILE.resolve()}")


# ---------------------------------------------------------------------
# STEP 9: Exploratory Data Analysis (EDA)
# ---------------------------------------------------------------------
# Matplotlib is used so the script only needs pandas, numpy, openpyxl,
# and matplotlib. Every chart is saved as a PNG in the plots folder.
import matplotlib.pyplot as plt

PLOTS_DIR = Path("plots")
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

# Class-split charts use records with a known target label only.
eda_data = data.dropna(subset=["outcome"]).copy()
eda_data["outcome"] = eda_data["outcome"].astype(int)

class_labels = {0: "No diabetes (0)", 1: "Diabetes (1)"}
class_colours = {0: "steelblue", 1: "indianred"}


# ---------------------------------------------------------------------
# PLOT 1: Class balance
# ---------------------------------------------------------------------
class_counts = eda_data["outcome"].value_counts().reindex([0, 1], fill_value=0)

fig, ax = plt.subplots(figsize=(7, 5))
bars = ax.bar(
    [class_labels[label] for label in class_counts.index],
    class_counts.values,
    color=[class_colours[label] for label in class_counts.index],
    label="Number of records"
)
ax.set_title("Diabetes Target Class Balance")
ax.set_xlabel("Diabetes outcome")
ax.set_ylabel("Number of records")
ax.legend(title="Measure")
ax.bar_label(bars, padding=3)
fig.tight_layout()
fig.savefig(PLOTS_DIR / "01_class_balance.png", dpi=300, bbox_inches="tight")
plt.close(fig)

# Comment: This chart compares the number of records in each target class.
# A large difference between bars indicates class imbalance.


# ---------------------------------------------------------------------
# PLOT 2: Distribution of each feature, split by outcome
# ---------------------------------------------------------------------
for feature in numeric_columns:
    fig, ax = plt.subplots(figsize=(8, 5))

    for outcome_value in [0, 1]:
        feature_values = eda_data.loc[
            eda_data["outcome"] == outcome_value, feature
        ].dropna()

        if not feature_values.empty:
            ax.hist(
                feature_values,
                bins=25,
                alpha=0.55,
                density=True,
                color=class_colours[outcome_value],
                label=class_labels[outcome_value],
                edgecolor="white"
            )

    ax.set_title(f"Distribution of {feature.replace('_', ' ').title()} by Diabetes Outcome")
    ax.set_xlabel(feature.replace("_", " ").title())
    ax.set_ylabel("Density")
    ax.legend(title="Target class")
    fig.tight_layout()
    fig.savefig(
        PLOTS_DIR / f"02_distribution_{feature}.png",
        dpi=300,
        bbox_inches="tight"
    )
    plt.close(fig)

    # Comment: The overlapping histograms compare each feature's distribution
    # for the two diabetes outcome groups. Separation may indicate a useful
    # feature; overlap indicates similar distributions.


# ---------------------------------------------------------------------
# PLOT 3: Missing values per column
# ---------------------------------------------------------------------
missing_counts = data.isna().sum().sort_values(ascending=False)

fig, ax = plt.subplots(figsize=(10, 5))
bars = ax.bar(
    missing_counts.index,
    missing_counts.values,
    color="slategray",
    label="Missing values"
)
ax.set_title("Missing Values per Column After Cleaning")
ax.set_xlabel("Dataset column")
ax.set_ylabel("Number of missing values")
ax.tick_params(axis="x", rotation=45)
ax.legend()
ax.bar_label(bars, padding=2)
fig.tight_layout()
fig.savefig(PLOTS_DIR / "03_missing_values_per_column.png", dpi=300, bbox_inches="tight")
plt.close(fig)

# Comment: This chart shows how many values are missing in each column.
# Missing values remain NaN so they can be imputed using training data later.


# ---------------------------------------------------------------------
# PLOT 4: Correlation heatmap
# ---------------------------------------------------------------------
correlation_matrix = data[numeric_columns + ["outcome"]].corr()

fig, ax = plt.subplots(figsize=(10, 8))
heatmap = ax.imshow(
    correlation_matrix,
    cmap="coolwarm",
    vmin=-1,
    vmax=1,
    aspect="auto"
)
ax.set_title("Correlation Heatmap of Diabetes Features and Outcome")
ax.set_xlabel("Dataset variables")
ax.set_ylabel("Dataset variables")
ax.set_xticks(range(len(correlation_matrix.columns)))
ax.set_yticks(range(len(correlation_matrix.index)))
ax.set_xticklabels(
    [name.replace("_", " ").title() for name in correlation_matrix.columns],
    rotation=45,
    ha="right"
)
ax.set_yticklabels(
    [name.replace("_", " ").title() for name in correlation_matrix.index]
)

# Add the correlation coefficient inside each heatmap cell.
for row_index in range(len(correlation_matrix.index)):
    for column_index in range(len(correlation_matrix.columns)):
        value = correlation_matrix.iloc[row_index, column_index]
        if pd.notna(value):
            ax.text(
                column_index, row_index, f"{value:.2f}",
                ha="center", va="center", fontsize=8
            )

colorbar = fig.colorbar(heatmap, ax=ax)
colorbar.set_label("Pearson correlation coefficient")
fig.tight_layout()
fig.savefig(PLOTS_DIR / "04_correlation_heatmap.png", dpi=300, bbox_inches="tight")
plt.close(fig)

# Comment: The heatmap shows pairwise linear correlations. Values near +1
# indicate positive association, values near -1 negative association, and
# values near 0 little linear association. Correlation does not imply causation.


# ---------------------------------------------------------------------
# PLOT 5: Boxplots for identifying possible outliers
# ---------------------------------------------------------------------
for feature in numeric_columns:
    fig, ax = plt.subplots(figsize=(8, 5))

    boxplot_data = [
        eda_data.loc[eda_data["outcome"] == outcome_value, feature].dropna()
        for outcome_value in [0, 1]
    ]

    # Keep only groups that contain at least one observed value.
    plotted_data = []
    plotted_labels = []
    plotted_colours = []
    for outcome_value, values in zip([0, 1], boxplot_data):
        if not values.empty:
            plotted_data.append(values)
            plotted_labels.append(class_labels[outcome_value])
            plotted_colours.append(class_colours[outcome_value])

    if plotted_data:
        boxplot = ax.boxplot(
            plotted_data,
            tick_labels=plotted_labels,
            patch_artist=True,
            showfliers=True
        )
        for patch, colour in zip(boxplot["boxes"], plotted_colours):
            patch.set_facecolor(colour)
            patch.set_alpha(0.65)

        # Legend explains the two target groups.
        from matplotlib.patches import Patch
        legend_handles = [
            Patch(facecolor=class_colours[value], alpha=0.65, label=class_labels[value])
            for value in [0, 1]
            if not eda_data.loc[eda_data["outcome"] == value, feature].dropna().empty
        ]
        ax.legend(handles=legend_handles, title="Target class")

    ax.set_title(f"Outlier Check: {feature.replace('_', ' ').title()} by Diabetes Outcome")
    ax.set_xlabel("Diabetes outcome")
    ax.set_ylabel(feature.replace("_", " ").title())
    fig.tight_layout()
    fig.savefig(
        PLOTS_DIR / f"05_boxplot_{feature}.png",
        dpi=300,
        bbox_inches="tight"
    )
    plt.close(fig)

    # Comment: Points beyond the whiskers are potential outliers under the
    # 1.5 x IQR rule. They should be investigated, not automatically deleted.


print(f"\nEDA plots saved in: {PLOTS_DIR.resolve()}")
print(f"Known target records used for class-split plots: {len(eda_data)}")
print("Unknown/missing target labels are excluded only from class-split plots.")
print(f"Total PNG files created: {len(list(PLOTS_DIR.glob('*.png')))}")


# ---------------------------------------------------------------------
# STEP 10: Train, tune and compare Random Forest and XGBoost
# ---------------------------------------------------------------------
# Main tuning metric: F2-score.
# F2 weights recall more heavily than precision. This is appropriate here
# because missing a person with diabetes (false negative) is more serious
# than a false alarm (false positive). Recall is also reported separately.
#
# All preprocessing is fitted inside each training fold or on the training
# partition only. The final 20% test set is not used for tuning.

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    RandomizedSearchCV,
    ParameterGrid,
)
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    fbeta_score,
    roc_auc_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    make_scorer,
)
from sklearn.base import clone
from xgboost import XGBClassifier
import matplotlib.pyplot as plt

RANDOM_STATE = 42
N_SPLITS = 5
MAIN_SCORING = "f2"

# Keep only records with a known target. Missing feature values remain NaN.
model_data = data.dropna(subset=["outcome"]).copy()
X = model_data[numeric_columns].astype(float)
y = model_data["outcome"].astype(int)

# One untouched, stratified test set for final default-vs-tuned comparison.
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=RANDOM_STATE,
    stratify=y,
)

cv = StratifiedKFold(
    n_splits=N_SPLITS,
    shuffle=True,
    random_state=RANDOM_STATE,
)

negative_count = int((y_train == 0).sum())
positive_count = int((y_train == 1).sum())
training_scale_pos_weight = negative_count / positive_count

print("\n" + "=" * 88)
print("MODEL TUNING: STRATIFIED 5-FOLD CROSS-VALIDATION")
print("=" * 88)
print(f"Training records: {len(X_train)}")
print(f"Untouched test records: {len(X_test)}")
print(f"Training class counts: {y_train.value_counts().sort_index().to_dict()}")
print(f"XGBoost scale_pos_weight: {training_scale_pos_weight:.4f}")
print(f"Main tuning metric: {MAIN_SCORING.upper()} (recall is weighted twice as much as precision)")


# ---------------------------------------------------------------------
# STEP 10A: Default models (imbalance-aware) for comparison
# ---------------------------------------------------------------------
default_models = {
    "Random Forest": Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("classifier", RandomForestClassifier(
            n_estimators=300,
            random_state=RANDOM_STATE,
            class_weight="balanced_subsample",
            n_jobs=-1,
        )),
    ]),
    "XGBoost": Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("classifier", XGBClassifier(
            n_estimators=300,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="binary:logistic",
            eval_metric="logloss",
            scale_pos_weight=training_scale_pos_weight,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )),
    ]),
}

default_fitted = {}
for name, estimator in default_models.items():
    estimator.fit(X_train, y_train)
    default_fitted[name] = estimator


# ---------------------------------------------------------------------
# STEP 10B: Tune Random Forest with stratified 5-fold CV
# ---------------------------------------------------------------------
rf_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("classifier", RandomForestClassifier(
        random_state=RANDOM_STATE,
        class_weight="balanced_subsample",
        bootstrap=True,
        oob_score=True,
        n_jobs=-1,
    )),
])

rf_parameter_space = {
    "classifier__n_estimators": [300, 500, 700],
    "classifier__max_depth": [None, 4, 6, 8, 12],
    "classifier__min_samples_split": [2, 5, 10],
    "classifier__min_samples_leaf": [1, 2, 4],
    "classifier__max_features": ["sqrt", 0.8],
}

f2_scorer = make_scorer(fbeta_score, beta=2, zero_division=0)

rf_search = RandomizedSearchCV(
    estimator=rf_pipeline,
    param_distributions=rf_parameter_space,
    n_iter=10,
    scoring=f2_scorer,
    cv=cv,
    refit=True,
    random_state=RANDOM_STATE,
    n_jobs=-1,
    verbose=1,
    return_train_score=True,
)
rf_search.fit(X_train, y_train)
tuned_rf = rf_search.best_estimator_

print("\nRandom Forest best 5-fold CV F2:", round(rf_search.best_score_, 4))
print("Random Forest best parameters:", rf_search.best_params_)


# ---------------------------------------------------------------------
# STEP 10C: Random Forest OOB error vs number of trees
# ---------------------------------------------------------------------
# OOB score is calculated from samples not used by each tree's bootstrap
# sample. The imputer is fitted on the training partition only.
rf_oob_imputer = SimpleImputer(strategy="median")
X_train_imputed = rf_oob_imputer.fit_transform(X_train)

oob_tree_counts = [25, 50, 75, 100, 150, 200, 300, 400, 500, 700]
oob_errors = []

oob_class_weights = {
    0: len(y_train) / (2 * int((y_train == 0).sum())),
    1: len(y_train) / (2 * int((y_train == 1).sum())),
}
oob_rf = RandomForestClassifier(
    n_estimators=25,
    warm_start=True,
    bootstrap=True,
    oob_score=True,
    class_weight=oob_class_weights,
    random_state=RANDOM_STATE,
    n_jobs=-1,
)

for tree_count in oob_tree_counts:
    oob_rf.set_params(n_estimators=tree_count)
    oob_rf.fit(X_train_imputed, y_train)
    oob_errors.append(1.0 - oob_rf.oob_score_)

fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(oob_tree_counts, oob_errors, marker="o", label="Random Forest OOB error")
ax.set_title("Random Forest: Out-of-Bag Error vs Number of Trees")
ax.set_xlabel("Number of trees")
ax.set_ylabel("Out-of-bag classification error (1 - OOB accuracy)")
ax.legend()
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(PLOTS_DIR / "06_random_forest_oob_error.png", dpi=300, bbox_inches="tight")
plt.close(fig)
print(
    "Random Forest OOB error: "
    f"minimum={min(oob_errors):.4f}, final={oob_errors[-1]:.4f}"
)

# Comment: A curve that levels off suggests adding more trees gives diminishing
# returns. OOB error is an accuracy-based convergence diagnostic, not F2.


# ---------------------------------------------------------------------
# STEP 10D: Tune XGBoost with 5-fold CV and early stopping
# ---------------------------------------------------------------------
# Each fold has its own imputer fitted on fold-training data only.
# Early stopping monitors logloss on that fold's validation data.
# The validation fold is the final eval_set entry, so early stopping watches it.

xgb_parameter_candidates = [
    {"max_depth": 2, "learning_rate": 0.03, "min_child_weight": 1,
     "subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": 1.0},
    {"max_depth": 3, "learning_rate": 0.03, "min_child_weight": 2,
     "subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": 2.0},
    {"max_depth": 3, "learning_rate": 0.05, "min_child_weight": 1,
     "subsample": 0.9, "colsample_bytree": 0.9, "reg_lambda": 1.0},
    {"max_depth": 4, "learning_rate": 0.03, "min_child_weight": 3,
     "subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": 3.0},
    {"max_depth": 2, "learning_rate": 0.05, "min_child_weight": 3,
     "subsample": 0.9, "colsample_bytree": 0.8, "reg_lambda": 2.0},
    {"max_depth": 4, "learning_rate": 0.05, "min_child_weight": 1,
     "subsample": 0.8, "colsample_bytree": 0.9, "reg_lambda": 1.0},
]

xgb_cv_results = []
best_xgb_curves = None
best_xgb_candidate = None
best_xgb_score = -np.inf
best_xgb_rounds = []

for candidate_number, candidate_params in enumerate(xgb_parameter_candidates, start=1):
    fold_f2_scores = []
    fold_best_rounds = []
    fold_train_logloss = []
    fold_valid_logloss = []

    for fold_number, (fold_train_indices, fold_valid_indices) in enumerate(
        cv.split(X_train, y_train), start=1
    ):
        X_fold_train = X_train.iloc[fold_train_indices]
        X_fold_valid = X_train.iloc[fold_valid_indices]
        y_fold_train = y_train.iloc[fold_train_indices]
        y_fold_valid = y_train.iloc[fold_valid_indices]

        fold_imputer = SimpleImputer(strategy="median")
        X_fold_train_imp = fold_imputer.fit_transform(X_fold_train)
        X_fold_valid_imp = fold_imputer.transform(X_fold_valid)

        fold_scale_pos_weight = (
            (y_fold_train == 0).sum() / (y_fold_train == 1).sum()
        )

        xgb_model = XGBClassifier(
            n_estimators=1200,
            objective="binary:logistic",
            eval_metric="logloss",
            early_stopping_rounds=40,
            scale_pos_weight=fold_scale_pos_weight,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            **candidate_params,
        )

        xgb_model.fit(
            X_fold_train_imp,
            y_fold_train,
            eval_set=[
                (X_fold_train_imp, y_fold_train),
                (X_fold_valid_imp, y_fold_valid),
            ],
            verbose=False,
        )

        fold_probabilities = xgb_model.predict_proba(X_fold_valid_imp)[:, 1]
        fold_predictions = (fold_probabilities >= 0.5).astype(int)
        fold_f2_scores.append(
            fbeta_score(y_fold_valid, fold_predictions, beta=2, zero_division=0)
        )
        fold_best_rounds.append(int(xgb_model.best_iteration) + 1)

        evaluation_history = xgb_model.evals_result()
        fold_train_logloss.append(evaluation_history["validation_0"]["logloss"])
        fold_valid_logloss.append(evaluation_history["validation_1"]["logloss"])

    mean_candidate_f2 = float(np.mean(fold_f2_scores))
    xgb_cv_results.append({
        "Candidate": candidate_number,
        "Mean_CV_F2": mean_candidate_f2,
        "Mean_Best_Rounds": float(np.mean(fold_best_rounds)),
        **candidate_params,
    })

    print(
        f"XGBoost candidate {candidate_number}/{len(xgb_parameter_candidates)} "
        f"- mean CV F2: {mean_candidate_f2:.4f}; "
        f"mean best rounds: {np.mean(fold_best_rounds):.1f}"
    )

    if mean_candidate_f2 > best_xgb_score:
        best_xgb_score = mean_candidate_f2
        best_xgb_candidate = candidate_params
        best_xgb_rounds = fold_best_rounds
        best_xgb_curves = (fold_train_logloss, fold_valid_logloss)

xgb_cv_table = pd.DataFrame(xgb_cv_results).sort_values(
    "Mean_CV_F2", ascending=False
)
xgb_cv_table.to_csv("xgboost_cv_tuning_results.csv", index=False)

best_xgb_n_estimators = max(1, int(np.median(best_xgb_rounds)))
print("\nXGBoost best mean 5-fold CV F2:", round(best_xgb_score, 4))
print("XGBoost best parameters:", best_xgb_candidate)
print("XGBoost selected boosting rounds (median fold best iteration):", best_xgb_n_estimators)


# ---------------------------------------------------------------------
# STEP 10E: Plot XGBoost train vs validation logloss
# ---------------------------------------------------------------------
# Curves are averaged across the five folds for the best parameter candidate.
train_curves, validation_curves = best_xgb_curves
common_round_count = min(
    min(len(curve) for curve in train_curves),
    min(len(curve) for curve in validation_curves),
)
train_curve_array = np.array([curve[:common_round_count] for curve in train_curves])
validation_curve_array = np.array(
    [curve[:common_round_count] for curve in validation_curves]
)

round_numbers = np.arange(1, common_round_count + 1)
mean_train_logloss = np.mean(train_curve_array, axis=0)
mean_validation_logloss = np.mean(validation_curve_array, axis=0)

fig, ax = plt.subplots(figsize=(9, 5))
ax.plot(round_numbers, mean_train_logloss, label="Training logloss")
ax.plot(round_numbers, mean_validation_logloss, label="Validation logloss")
ax.axvline(
    best_xgb_n_estimators,
    linestyle="--",
    label=f"Median selected rounds: {best_xgb_n_estimators}",
)
ax.set_title("XGBoost: Mean Training vs Validation Logloss Across 5 Folds")
ax.set_xlabel("Boosting round")
ax.set_ylabel("Logloss (lower is better)")
ax.legend()
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(PLOTS_DIR / "07_xgboost_train_validation_logloss.png", dpi=300, bbox_inches="tight")
plt.close(fig)

# Comment: Training logloss should decrease. If validation logloss stops
# improving or rises while training loss keeps falling, overfitting may begin.
# Early stopping selects a round near the best validation logloss.


# ---------------------------------------------------------------------
# STEP 10F: Fit tuned XGBoost on all training data using CV-selected rounds
# ---------------------------------------------------------------------
# The fold-wise early stopping determined the boosting-round count. The
# final imputer is now fitted on the complete training partition only.
final_xgb_imputer = SimpleImputer(strategy="median")
X_train_imputed_final = final_xgb_imputer.fit_transform(X_train)
X_test_imputed_final = final_xgb_imputer.transform(X_test)

tuned_xgb_classifier = XGBClassifier(
    n_estimators=best_xgb_n_estimators,
    objective="binary:logistic",
    eval_metric="logloss",
    scale_pos_weight=training_scale_pos_weight,
    random_state=RANDOM_STATE,
    n_jobs=-1,
    **best_xgb_candidate,
)
tuned_xgb_classifier.fit(X_train_imputed_final, y_train)

# Store both stages together for consistent prediction and interpretation.
class ImputedModel:
    def __init__(self, imputer, classifier):
        self.imputer = imputer
        self.classifier = classifier

    def predict(self, values):
        return self.classifier.predict(self.imputer.transform(values))

    def predict_proba(self, values):
        return self.classifier.predict_proba(self.imputer.transform(values))

    @property
    def feature_importances_(self):
        return self.classifier.feature_importances_


tuned_xgb = ImputedModel(final_xgb_imputer, tuned_xgb_classifier)


# ---------------------------------------------------------------------
# STEP 10G: Compare default vs tuned models on the same untouched test set
# ---------------------------------------------------------------------
evaluated_models = {
    "Random Forest - Default": default_fitted["Random Forest"],
    "Random Forest - Tuned": tuned_rf,
    "XGBoost - Default": default_fitted["XGBoost"],
    "XGBoost - Tuned": tuned_xgb,
}

test_predictions = {}
test_probabilities = {}
performance_rows = []

for model_name, fitted_model in evaluated_models.items():
    predicted_labels = fitted_model.predict(X_test)
    predicted_probabilities = fitted_model.predict_proba(X_test)[:, 1]

    test_predictions[model_name] = predicted_labels
    test_probabilities[model_name] = predicted_probabilities

    performance_rows.append({
        "Model": model_name,
        "Accuracy": accuracy_score(y_test, predicted_labels),
        "Precision": precision_score(y_test, predicted_labels, zero_division=0),
        "Recall": recall_score(y_test, predicted_labels, zero_division=0),
        "F1": f1_score(y_test, predicted_labels, zero_division=0),
        "F2": fbeta_score(y_test, predicted_labels, beta=2, zero_division=0),
        "ROC_AUC": roc_auc_score(y_test, predicted_probabilities),
    })

performance_table = pd.DataFrame(performance_rows)
print("\n" + "=" * 100)
print("DEFAULT VS TUNED MODEL PERFORMANCE ON UNTOUCHED 20% TEST SET")
print("=" * 100)
print(performance_table.to_string(
    index=False,
    formatters={
        column: "{:.4f}".format
        for column in ["Accuracy", "Precision", "Recall", "F1", "F2", "ROC_AUC"]
    }
))
performance_table.to_csv("diabetes_default_vs_tuned_metrics.csv", index=False)


# ---------------------------------------------------------------------
# STEP 10H: Confusion matrices for all four model configurations
# ---------------------------------------------------------------------
for model_name, predictions in test_predictions.items():
    matrix = confusion_matrix(y_test, predictions, labels=[0, 1])
    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=["No diabetes", "Diabetes"],
    )
    fig, ax = plt.subplots(figsize=(6, 5))
    display.plot(ax=ax, cmap="Blues", values_format="d", colorbar=False)
    ax.set_title(f"Confusion Matrix: {model_name}")
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("Actual class")
    fig.tight_layout()
    safe_name = model_name.lower().replace(" ", "_").replace("-", "")
    fig.savefig(
        PLOTS_DIR / f"08_confusion_matrix_{safe_name}.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)

# Comment: The bottom-left cell is false negatives (actual diabetes predicted
# as no diabetes). Because missed diabetic cases are costly, inspect this cell
# closely and consider clinical threshold validation before deployment.


# ---------------------------------------------------------------------
# STEP 10I: ROC curves - default vs tuned models
# ---------------------------------------------------------------------
for family, model_names in {
    "Random Forest": ["Random Forest - Default", "Random Forest - Tuned"],
    "XGBoost": ["XGBoost - Default", "XGBoost - Tuned"],
}.items():
    fig, ax = plt.subplots(figsize=(7, 6))
    for model_name in model_names:
        RocCurveDisplay.from_predictions(
            y_test,
            test_probabilities[model_name],
            name=model_name,
            ax=ax,
        )
    ax.plot([0, 1], [0, 1], linestyle="--", color="grey", label="Random classifier")
    ax.set_title(f"ROC Curves: {family} Default vs Tuned")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate (recall)")
    ax.legend(loc="lower right")
    fig.tight_layout()
    safe_family = family.lower().replace(" ", "_")
    fig.savefig(
        PLOTS_DIR / f"09_roc_curves_{safe_family}.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)

# Comment: Curves closer to the top-left indicate better separation. ROC-AUC
# summarises ranking performance, but does not choose the clinical threshold.


# ---------------------------------------------------------------------
# STEP 10J: Feature importance for tuned models
# ---------------------------------------------------------------------
for model_name, fitted_model in {
    "Random Forest": tuned_rf,
    "XGBoost": tuned_xgb,
}.items():
    if model_name == "Random Forest":
        importance_values = fitted_model.named_steps["classifier"].feature_importances_
    else:
        importance_values = fitted_model.feature_importances_
    importance_table = pd.DataFrame({
        "Feature": numeric_columns,
        "Importance": importance_values,
    }).sort_values("Importance", ascending=True)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(
        importance_table["Feature"].str.replace("_", " ").str.title(),
        importance_table["Importance"],
        label="Tuned model feature importance",
    )
    ax.set_title(f"Tuned {model_name}: Feature Importance")
    ax.set_xlabel("Relative feature importance")
    ax.set_ylabel("Feature")
    ax.legend()
    fig.tight_layout()
    safe_name = model_name.lower().replace(" ", "_")
    fig.savefig(
        PLOTS_DIR / f"10_feature_importance_{safe_name}.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)

    importance_table.sort_values("Importance", ascending=False).to_csv(
        f"{safe_name}_feature_importance.csv", index=False
    )

# Comment: Feature importance describes how much a feature contributes to
# fitted tree decisions. It does not prove causation or clinical importance.


# ---------------------------------------------------------------------
# STEP 10K: False-negative analysis for both tuned models
# ---------------------------------------------------------------------
false_negative_records = []

for model_name, predictions in {
    "Random Forest - Tuned": test_predictions["Random Forest - Tuned"],
    "XGBoost - Tuned": test_predictions["XGBoost - Tuned"],
}.items():
    false_negative_positions = np.where(
        (y_test.to_numpy() == 1) & (predictions == 0)
    )[0]

    for position in false_negative_positions:
        record = X_test.iloc[position].to_dict()
        record["Original row index"] = X_test.index[position]
        record["Model"] = model_name
        record["Actual outcome"] = 1
        record["Predicted outcome"] = 0
        false_negative_records.append(record)

false_negative_table = pd.DataFrame(false_negative_records)
false_negative_table.to_csv("diabetes_false_negatives.csv", index=False)

print("\n" + "=" * 88)
print("FALSE-NEGATIVE ANALYSIS: TUNED MODELS")
print("=" * 88)

for model_name in ["Random Forest - Tuned", "XGBoost - Tuned"]:
    if false_negative_table.empty:
        model_false_negatives = pd.DataFrame(columns=numeric_columns)
    else:
        model_false_negatives = false_negative_table[
            false_negative_table["Model"] == model_name
        ]

    print(f"\n{model_name}: {len(model_false_negatives)} false negatives")
    if len(model_false_negatives):
        print("Feature means among false negatives:")
        print(model_false_negatives[numeric_columns].mean().round(2).to_string())
        print("Missing-value counts among false negatives:")
        print(model_false_negatives[numeric_columns].isna().sum().to_string())
    else:
        print("No false negatives on this test set.")

# Features frequently missing in false-negative records across both models.
if not false_negative_table.empty:
    fn_missing_rates = (
        false_negative_table.groupby("Model")[numeric_columns]
        .apply(lambda frame: frame.isna().mean())
        .T
    )
    fn_missing_rates.columns = [
        str(column).replace(" - Tuned", "") for column in fn_missing_rates.columns
    ]
    fn_missing_rates.to_csv("diabetes_false_negative_missing_rates.csv")
    print("\nMissing-value proportions among false negatives:")
    print(fn_missing_rates.round(3).to_string())

# Comment: False-negative feature summaries are descriptive only. With a small
# number of errors, common patterns may be unstable and should not be treated
# as a causal explanation or diagnostic rule.


# ---------------------------------------------------------------------
# STEP 10L: Select the stronger tuned model using CV F2, not test results
# ---------------------------------------------------------------------
tuned_cv_scores = {
    "Random Forest": float(rf_search.best_score_),
    "XGBoost": float(best_xgb_score),
}
selected_model_name = max(tuned_cv_scores, key=tuned_cv_scores.get)

print("\n" + "=" * 88)
print("MODEL SELECTION")
print("=" * 88)
print("Random Forest best 5-fold CV F2:", round(tuned_cv_scores["Random Forest"], 4))
print("XGBoost best 5-fold CV F2      :", round(tuned_cv_scores["XGBoost"], 4))
print("Selected model based on cross-validation F2:", selected_model_name)
print(
    "Selection is based on training-only cross-validation, not the final test "
    "set. Review test recall, false negatives, ROC-AUC and clinical context "
    "before drawing a final conclusion."
)

print("\nTuning results saved:")
print("  diabetes_default_vs_tuned_metrics.csv")
print("  xgboost_cv_tuning_results.csv")
print("  diabetes_false_negatives.csv")
print("  diabetes_false_negative_missing_rates.csv")
print("  random_forest_feature_importance.csv")
print("  xgboost_feature_importance.csv")
print(f"\nAll model plots saved in: {PLOTS_DIR.resolve()}")


# ---------------------------------------------------------------------
# STEP 10M: Restore the 80/20 vs 70/30 split comparison
# ---------------------------------------------------------------------
# This is a separate split-sensitivity experiment using the same
# imbalance-aware baseline configurations on both split sizes.
# Each model receives identical train/test rows within a given split.
# The imputer is fitted separately on each split's training data only.
#
# The tuned-model comparison above remains the primary tuned evaluation
# on the untouched 80/20 test set. This section answers the earlier
# request to compare how changing the split ratio affects both models.

split_comparison_rows = []
split_comparison_probabilities = {}

split_configurations = {
    "80/20": 0.20,
    "70/30": 0.30,
}

for split_label, split_test_size in split_configurations.items():
    split_X_train, split_X_test, split_y_train, split_y_test = train_test_split(
        X,
        y,
        test_size=split_test_size,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    split_positive_count = int((split_y_train == 1).sum())
    split_negative_count = int((split_y_train == 0).sum())
    split_scale_pos_weight = split_negative_count / split_positive_count

    split_models = {
        "Random Forest": Pipeline(steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("classifier", RandomForestClassifier(
                n_estimators=300,
                random_state=RANDOM_STATE,
                class_weight="balanced_subsample",
                n_jobs=-1,
            )),
        ]),
        "XGBoost": Pipeline(steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("classifier", XGBClassifier(
                n_estimators=300,
                max_depth=3,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                objective="binary:logistic",
                eval_metric="logloss",
                scale_pos_weight=split_scale_pos_weight,
                random_state=RANDOM_STATE,
                n_jobs=-1,
            )),
        ]),
    }

    print(f"\n{split_label} split comparison:")
    print(f"  Training records: {len(split_X_train)}")
    print(f"  Testing records : {len(split_X_test)}")
    print(f"  Training classes: {split_y_train.value_counts().sort_index().to_dict()}")
    print(f"  Testing classes : {split_y_test.value_counts().sort_index().to_dict()}")

    for split_model_name, split_model in split_models.items():
        split_model.fit(split_X_train, split_y_train)
        split_predictions = split_model.predict(split_X_test)
        split_probabilities = split_model.predict_proba(split_X_test)[:, 1]

        split_comparison_rows.append({
            "Split": split_label,
            "Model": split_model_name,
            "Train records": len(split_X_train),
            "Test records": len(split_X_test),
            "Accuracy": accuracy_score(split_y_test, split_predictions),
            "Precision": precision_score(
                split_y_test, split_predictions, zero_division=0
            ),
            "Recall": recall_score(
                split_y_test, split_predictions, zero_division=0
            ),
            "F1": f1_score(
                split_y_test, split_predictions, zero_division=0
            ),
            "F2": fbeta_score(
                split_y_test, split_predictions, beta=2, zero_division=0
            ),
            "ROC-AUC": roc_auc_score(split_y_test, split_probabilities),
        })

        split_comparison_probabilities[(split_label, split_model_name)] = (
            split_y_test.copy(),
            split_probabilities.copy(),
        )

split_comparison_table = pd.DataFrame(split_comparison_rows)
split_comparison_table.to_csv(
    "diabetes_80_20_vs_70_30_comparison.csv", index=False
)

print("\n" + "=" * 110)
print("80/20 VS 70/30: RANDOM FOREST AND XGBOOST COMPARISON")
print("=" * 110)
print(split_comparison_table.to_string(
    index=False,
    formatters={
        metric: "{:.4f}".format
        for metric in [
            "Accuracy", "Precision", "Recall", "F1", "F2", "ROC-AUC"
        ]
    }
))

print("\nSPLIT-SIZE EFFECTS (differences are 80/20 minus 70/30):")
for split_model_name in ["Random Forest", "XGBoost"]:
    model_rows = split_comparison_table[
        split_comparison_table["Model"] == split_model_name
    ].set_index("Split")

    print(f"\n{split_model_name}:")
    for metric in ["Accuracy", "Precision", "Recall", "F1", "F2", "ROC-AUC"]:
        difference = (
            model_rows.loc["80/20", metric]
            - model_rows.loc["70/30", metric]
        )
        print(f"  {metric:10s}: {difference:+.4f}")

    f2_difference = (
        model_rows.loc["80/20", "F2"] - model_rows.loc["70/30", "F2"]
    )
    if f2_difference > 0.005:
        print("  Comment: 80/20 achieved a higher F2-score on this test split.")
    elif f2_difference < -0.005:
        print("  Comment: 70/30 achieved a higher F2-score on this test split.")
    else:
        print("  Comment: F2-score was very similar for both split sizes.")

print(
    "\nOverall split interpretation: 80/20 supplies more records for training, "
    "which may help the model learn, but its test set is smaller and its "
    "metrics may be more sensitive to individual records. 70/30 provides a "
    "larger test set for evaluation but leaves fewer records for training. "
    "The better split is determined by the observed results, especially "
    "recall and F2 for this task; a single random split is not definitive."
)
print("\nSplit comparison saved to: diabetes_80_20_vs_70_30_comparison.csv")
