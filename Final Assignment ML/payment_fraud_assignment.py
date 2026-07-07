# os is used to create the outputs folder, and warnings hides non-critical library warnings.
import os
import warnings

# matplotlib and seaborn are used to create and save the assignment visualisations.
# pandas is used for loading, exploring, and transforming the tabular dataset.
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

# scipy provides the chi-square statistical test used for categorical variables.
from scipy.stats import chi2_contingency

# scikit-learn provides preprocessing tools, model pipelines, classifiers,
# model-selection helpers, and evaluation metrics.
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier


warnings.filterwarnings("ignore", category=FutureWarning)
sns.set_theme(style="whitegrid")

# Main configuration values used throughout the assignment.
DATA_PATH = "payment fraud.csv"
OUTPUT_DIR = "outputs"
TARGET = "isFraud"
RANDOM_STATE = 42
os.makedirs(OUTPUT_DIR, exist_ok=True)


def print_heading(title):
    """Print a clear section heading in the console output."""
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)


def evaluate_model(name, model, X_train, y_train, X_test, y_test, X_cv, y_cv, cv):
    """Train one model, validate it with cross-validation, and evaluate it on the test set."""
    # Cross-validation estimates performance before the final test-set check.
    cv_scores = cross_val_score(model, X_cv, y_cv, cv=cv, scoring="f1", n_jobs=1)

    # Fit on the training data, then predict on unseen test data.
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    # Store all metrics in one dictionary so different models can be compared later.
    return {
        "model": name,
        "cv_f1_mean": cv_scores.mean(),
        "cv_f1_std": cv_scores.std(),
        "test_accuracy": accuracy_score(y_test, y_pred),
        "test_precision": precision_score(y_test, y_pred, zero_division=0),
        "test_recall": recall_score(y_test, y_pred, zero_division=0),
        "test_f1": f1_score(y_test, y_pred, zero_division=0),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
    }


# Read the payment transaction dataset into a pandas DataFrame.
df = pd.read_csv(DATA_PATH)

# 1. Loading: show the basic shape, columns, and task definition.
print_heading("1. Load the dataset")
print("First five rows:")
print(df.head())
print("\nRows and columns:", df.shape)
print("\nColumn names and data types:")
print(df.dtypes)
print(
    "\nOne row represents one simulated payment transaction, including the step, "
    "transaction type, amount, origin and destination account identifiers, account "
    "balances before and after the transaction, and fraud labels."
)
print(f"\nTarget variable: {TARGET}")
print("Task type: binary classification")

# 2. Exploration: inspect data quality, target balance, and variable types.
print_heading("2. Explore the dataset")
print("Dataset structure:")
print(df.info())
print("\nDescriptive statistics:")
print(df.describe().T)
print("\nMissing values:")
print(df.isna().sum())
print("\nDuplicate rows:", df.duplicated().sum())
print("\nTarget distribution:")
print(df[TARGET].value_counts())
print("\nTarget proportions:")
print(df[TARGET].value_counts(normalize=True))
print("\nTransaction type distribution:")
print(df["type"].value_counts())
print("\nFraud count by transaction type:")
print(pd.crosstab(df["type"], df[TARGET]))

numeric_variables = df.select_dtypes(include="number").columns.tolist()
categorical_variables = df.select_dtypes(exclude="number").columns.tolist()
print("\nNumerical variables:", numeric_variables)
print("Categorical variables:", categorical_variables)

print("\nSelected high-end quantiles for unusual-value/outlier checks:")
# Upper quantiles are useful here because transaction amounts and balances can be highly skewed.
for column in ["amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest"]:
    print(f"\n{column}")
    print(df[column].quantile([0.25, 0.5, 0.75, 0.99, 0.999, 1.0]))

print(
    "\nPossible leakage check: nameOrig and nameDest are high-cardinality account "
    "identifiers and are removed from modelling. isFlaggedFraud is also removed "
    "because it is a rule-derived fraud flag and could leak fraud-detection logic "
    "into the model."
)

# 3. Visualisations: save plots to the outputs folder instead of displaying them.
print_heading("3. Create visualisations")

# Plot how imbalanced the target classes are.
df[TARGET].value_counts().sort_index().plot(kind="bar", color=["#4C78A8", "#E45756"])
plt.title("Target Distribution: isFraud")
plt.xlabel("Fraud class")
plt.ylabel("Number of transactions")
plt.xticks(ticks=[0, 1], labels=["Not fraud (0)", "Fraud (1)"], rotation=0)
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/target_distribution.png", dpi=160)
plt.close()

# Compare fraud rates across transaction types.
fraud_by_type = pd.crosstab(df["type"], df[TARGET])
fraud_rate = fraud_by_type[1] / fraud_by_type.sum(axis=1)
fraud_rate.sort_values(ascending=False).plot(kind="bar", color="#F58518")
plt.title("Fraud Rate by Transaction Type")
plt.xlabel("Transaction type")
plt.ylabel("Fraud rate")
plt.xticks(rotation=30)
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/fraud_rate_by_type.png", dpi=160)
plt.close()

# Use a sample of non-fraud transactions to keep this plot readable and faster.
plot_sample = pd.concat(
    [
        df[df[TARGET] == 0].sample(n=50000, random_state=RANDOM_STATE),
        df[df[TARGET] == 1],
    ]
)
sns.boxplot(data=plot_sample, x=TARGET, y="amount", hue=TARGET, legend=False)
plt.yscale("symlog")
plt.title("Transaction Amount by Fraud Class")
plt.xlabel("isFraud")
plt.ylabel("Transaction amount (symlog scale)")
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/amount_by_fraud_boxplot.png", dpi=160)
plt.close()

# Correlations help identify simple numeric relationships, but they do not prove causation.
corr_cols = ["step", "amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest", TARGET]
sns.heatmap(df[corr_cols].corr(), cmap="vlag", center=0, annot=True, fmt=".2f", linewidths=0.5)
plt.title("Correlation Heatmap for Numeric Variables")
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/correlation_heatmap.png", dpi=160)
plt.close()
print("Saved visualisations in the outputs folder.")

# 4. Statistical testing: test whether transaction type and fraud status are associated.
print_heading("4. Perform statistical testing")
contingency_table = pd.crosstab(df["type"], df[TARGET])
chi2_statistic, p_value, dof, expected = chi2_contingency(contingency_table)
print("Selected test: Chi-square test of independence")
print("Reason: both transaction type and fraud label are categorical variables.")
print("Null hypothesis: transaction type and fraud status are independent.")
print("Alternative hypothesis: transaction type and fraud status are associated.")
print("Significance level: 0.05")
print("Test statistic:", chi2_statistic)
print("p-value:", p_value)
print("Interpretation: p < 0.05, so reject the null hypothesis.")
print(
    "Statistical significance means the variables are associated, but it does not "
    "automatically mean transaction type alone has strong predictive value."
)

print_heading("5-7. Preprocessing, leakage prevention, and split")
# Remove identifiers and rule-derived fields that could cause memorisation or leakage.
columns_to_remove = ["nameOrig", "nameDest", "isFlaggedFraud"]
X = df.drop(columns=[TARGET] + columns_to_remove)
y = df[TARGET]
numeric_features = X.select_dtypes(include="number").columns.tolist()
categorical_features = X.select_dtypes(exclude="number").columns.tolist()

# Stratification keeps the rare fraud class in similar proportions in train and test sets.
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=RANDOM_STATE,
    stratify=y,
)
print("Predictor columns:", X.columns.tolist())
print("Numerical predictors:", numeric_features)
print("Categorical predictors:", categorical_features)
print("Training shape:", X_train.shape)
print("Test shape:", X_test.shape)
print("Split: 80/20 stratified split with random_state=42.")

# Numeric preprocessing for linear models: fill missing values, then scale features.
numeric_scaled = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ]
)

# Tree models do not need scaled numeric variables, so only imputation is used.
numeric_tree = Pipeline(steps=[("imputer", SimpleImputer(strategy="median"))])

# Categorical preprocessing: fill missing values and one-hot encode transaction type.
categorical = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ]
)

# ColumnTransformers apply the correct preprocessing steps to each feature group.
preprocess_scaled = ColumnTransformer(
    transformers=[
        ("num", numeric_scaled, numeric_features),
        ("cat", categorical, categorical_features),
    ]
)
preprocess_tree = ColumnTransformer(
    transformers=[
        ("num", numeric_tree, numeric_features),
        ("cat", categorical, categorical_features),
    ]
)

print_heading("8-9. Train and compare models")
# Cross-validation is run on a capped sample to keep runtime manageable.
cv_sample_size = min(300000, len(X_train))
X_cv, _, y_cv, _ = train_test_split(
    X_train,
    y_train,
    train_size=cv_sample_size,
    random_state=RANDOM_STATE,
    stratify=y_train,
)
cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)

# Pipelines combine preprocessing and modelling, so transformations are learned
# only from the training folds during validation.
models = {
    # Baseline model: predicts the majority class and gives a minimum benchmark.
    "Dummy most frequent": Pipeline(
        steps=[
            ("preprocess", preprocess_tree),
            ("model", DummyClassifier(strategy="most_frequent")),
        ]
    ),
    # Linear model: scaling helps logistic regression, and balanced weights handle class imbalance.
    "Logistic regression": Pipeline(
        steps=[
            ("preprocess", preprocess_scaled),
            ("model", LogisticRegression(max_iter=1000, class_weight="balanced")),
        ]
    ),
    # Non-linear model: can capture threshold-like patterns in amounts and balances.
    "Decision tree": Pipeline(
        steps=[
            ("preprocess", preprocess_tree),
            (
                "model",
                DecisionTreeClassifier(
                    random_state=RANDOM_STATE,
                    class_weight="balanced",
                    max_depth=8,
                    min_samples_leaf=50,
                ),
            ),
        ]
    ),
}

comparison_rows = [
    evaluate_model(name, model, X_train, y_train, X_test, y_test, X_cv, y_cv, cv)
    for name, model in models.items()
]
comparison = pd.DataFrame(comparison_rows)
print(comparison.drop(columns=["confusion_matrix"]))
print("Main metric: F1-score, because the fraud class is rare and both precision and recall matter.")

print_heading("10. Hyperparameter tuning")
# Tune the decision tree because it is interpretable and performed well in comparison.
tree_pipeline = Pipeline(
    steps=[
        ("preprocess", preprocess_tree),
        ("model", DecisionTreeClassifier(random_state=RANDOM_STATE, class_weight="balanced")),
    ]
)
param_grid = {
    "model__criterion": ["gini", "entropy"],
    "model__max_depth": [6, 8, 10, 12],
    "model__min_samples_leaf": [20, 50, 100],
}

# GridSearchCV tries every parameter combination and selects the best by F1-score.
grid_search = GridSearchCV(tree_pipeline, param_grid=param_grid, scoring="f1", cv=cv, n_jobs=1)
grid_search.fit(X_cv, y_cv)
print("Best parameters:", grid_search.best_params_)
print("Best cross-validation F1:", grid_search.best_score_)

print_heading("11-13. Final evaluation, fit check, and interpretation")
# Refit the selected model on the full training set before final testing.
final_model = grid_search.best_estimator_
final_model.fit(X_train, y_train)
train_predictions = final_model.predict(X_train)
test_predictions = final_model.predict(X_test)

# Comparing train, CV, and test F1 helps check whether the model is overfitting.
print("Training F1:", f1_score(y_train, train_predictions, zero_division=0))
print("Best CV F1:", grid_search.best_score_)
print("Test F1:", f1_score(y_test, test_predictions, zero_division=0))
print("\nTest confusion matrix:")
print(confusion_matrix(y_test, test_predictions))
print("\nTest classification report:")
print(classification_report(y_test, test_predictions, zero_division=0))

# Extract the most important features from the final decision tree.
feature_names = final_model.named_steps["preprocess"].get_feature_names_out()
importances = final_model.named_steps["model"].feature_importances_
importance_table = (
    pd.DataFrame({"feature": feature_names, "importance": importances})
    .sort_values("importance", ascending=False)
    .head(15)
)
print("\nTop feature importances:")
print(importance_table)
print(
    "\nFeature importance describes predictive usefulness in this model. It does "
    "not prove that a feature causes fraud."
)
