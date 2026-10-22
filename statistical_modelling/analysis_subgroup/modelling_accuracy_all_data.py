from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor

# Load data
results_folder = Path(__file__).parent.parent / "results"
data = pd.read_parquet(results_folder / "responses.parquet").reset_index(drop=True)

# Identify users with at least 20 reviews
min_obs = 20
user_counts = data["user"].value_counts()
valid_users = user_counts[user_counts >= min_obs].index

# Filter the dataset
data = data[data["user"].isin(valid_users)].copy().reset_index()


# Logistic model on Analyst Accuracy - GLM -> Odds Ratios
# =============================================================================

# ===  Response var and Design matrix ===

X = pd.DataFrame(index=data.index)
y = (data["label"] == data["prediction"]).astype(int)

# === Categorical controls ===

X["explainer"] = data[["explanation"]].fillna("None")
X["model"] = data["model"]
X["domain"] = data["dataset"]
# X['knows_shapley'] = data['shapley_understanding']    # Only add if no Analyst
# X['knows_ml'] = data['ml_understanding']              # Only add if no Analyst
X["knows_domain"] = data["domain_knowledge"]
X["analyst"] = data[["user"]]

# === Categorical controls to dummies -> Drops Explainer 'None' ===

X["explainer"] = pd.Categorical(
    X["explainer"],
    categories=[
        "None",  # Must be first so that it becomes the dropped category
        "counterfactual_bg100",
        "conditional_bg100",
        "jointmarginal_bg100",
        "uniform_bg100",
        "baseline_mean",
        "marginal_bg100",
        "filteredconditional_bg100",
        "baseline_zero",
    ],
    ordered=True,
)

X = pd.get_dummies(X, drop_first=True, dtype=float)

# === Manual standardization for numerical controls ===


def standardize(series: pd.Series) -> pd.Series:
    return (series - series.mean()) / series.std()


X["score"] = standardize(data["model_score"])
X["score_error"] = standardize(np.abs(data["label"] - data["model_score"]))
X["score_entropy"] = standardize(
    -data["model_score"] * np.log(data["model_score"])
    - (1 - data["model_score"]) * np.log(1 - data["model_score"])
)

X["log_count_session"] = standardize(np.log(1 + data["case_counter"]))
X["log_count_total"] = standardize(
    np.log(2 + data.sort_values(by="timestamp_start").groupby("user").cumcount())
)

# Design matrix
X = sm.add_constant(X.astype(float))

# === Variance Inflation Factors ===

vif_data = pd.DataFrame()
vif_data["feature"] = X.columns
vif_data["VIF"] = [variance_inflation_factor(X.values, i) for i in range(X.shape[1])]

print(vif_data.sort_values("VIF", ascending=False))

# === Models ===

# Logistic Model
logit_model = sm.Logit(y, X).fit(maxiter=100, method="newton")
print(logit_model.summary())

# === Plotting Analyst Accuracy (Odds Ratios) ===


def extract_accuracy_effects(mod):
    params = mod.params
    conf = mod.conf_int()

    # Filter only columns related to explainers
    explainer_cols = [c for c in X.columns if c.startswith("explainer_")]

    results = []
    for col in explainer_cols:
        name = col.replace("explainer_", "")

        results.append(
            {
                "Explainer": name,
                "OR": np.exp(params[col]),
                "Lower": np.exp(conf.loc[col, 0]),
                "Upper": np.exp(conf.loc[col, 1]),
                "significant": mod.pvalues[col] < 0.05,
            }
        )

    # Add the 'None' baseline (Reference category OR is always 1.0)
    results.append(
        {
            "Explainer": "None",
            "OR": 1.0,
            "Lower": 1.0,
            "Upper": 1.0,
            "significant": True,
        }
    )
    return pd.DataFrame(results)


# Prepare Data
results = extract_accuracy_effects(logit_model).set_index("Explainer")

results_df = pd.DataFrame(index=results.index)
results_df["All Data (95% CI)"] = results.apply(
    lambda r: (
        f"{r['OR']:.2f} ({r['Lower']:.2f}, {r['Upper']:.2f}){'*' if r['significant'] else ''}"
    ),
    axis=1,
)
results_df.to_csv(
    "/home/ines.silva/Documents/SHAP-Value-Function-Evaluation/statistical_modelling/plots_rebuttal/modelling_tables/accuracy_all_data.csv"
)
