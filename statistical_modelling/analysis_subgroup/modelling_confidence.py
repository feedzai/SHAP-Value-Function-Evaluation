from pathlib import Path

import pandas as pd
from helper_functions import extract_confidence_effects, get_vif, get_X_Y_confidence
from statsmodels.miscmodels.ordinal_model import OrderedModel

# Load data
results_folder = Path(__file__).parent.parent / "results"
data = pd.read_parquet(results_folder / "responses.parquet").reset_index(drop=True)

# Identify users with at least 20 reviews
min_obs = 20
user_counts = data["user"].value_counts()
valid_users = user_counts[user_counts >= min_obs].index

# Filter the dataset
data = data[data["user"].isin(valid_users)].copy().reset_index()

# Experts vs Non-Experts
# =============================================================================

data_experts = data.loc[data["domain_knowledge"] == "Yes"]
data_non_experts = data.loc[data["domain_knowledge"] == "No"]

X_experts, y_experts = get_X_Y_confidence(data_experts)
X_non_experts, y_non_experts = get_X_Y_confidence(data_non_experts)

# Variance Inflation Factors
vif_data_experts = get_vif(X_experts)
vif_data_non_experts = get_vif(X_non_experts)

# Ordered Model
mod_ord_experts = OrderedModel(y_experts, X_experts, distr="logit").fit(
    method="bfgs", maxiter=500
)
mod_ord_non_experts = OrderedModel(y_non_experts, X_non_experts, distr="logit").fit(
    method="bfgs", maxiter=500
)

experts_df = extract_confidence_effects(mod_ord_experts).set_index("Explainer")
non_experts_df = extract_confidence_effects(mod_ord_non_experts).set_index("Explainer")

combined_df = pd.DataFrame(index=experts_df.index)
combined_df["Non-Experts OR (95% CI)"] = non_experts_df.apply(
    lambda r: (
        f"{r['OR']:.2f} ({r['Lower']:.2f}, {r['Upper']:.2f}){'*' if r['significant'] else ''}"
    ),
    axis=1,
)
combined_df["Experts OR (95% CI)"] = experts_df.apply(
    lambda r: (
        f"{r['OR']:.2f} ({r['Lower']:.2f}, {r['Upper']:.2f}){'*' if r['significant'] else ''}"
    ),
    axis=1,
)

# Ml Knowledge
# =============================================================================

data_high_ml = data.loc[data["ml_understanding"] == "Strong"]
data_med_ml = data.loc[data["ml_understanding"] == "Moderate"]
data_low_ml = data.loc[data["ml_understanding"] == "Low"]

X_high, y_high = get_X_Y_confidence(data_high_ml)
X_med, y_med = get_X_Y_confidence(data_med_ml)
X_low, y_low = get_X_Y_confidence(data_low_ml)

# Variance Inflation Factors
vif_high = get_vif(X_high)
vif_med = get_vif(X_med)
vif_low = get_vif(X_low)

# Ordered Model
mod_ord_high = OrderedModel(y_high, X_high, distr="logit").fit(
    method="bfgs", maxiter=500
)
mod_ord_med = OrderedModel(y_med, X_med, distr="logit").fit(method="bfgs", maxiter=500)
mod_ord_low = OrderedModel(y_low, X_low, distr="logit").fit(method="bfgs", maxiter=500)

high_effects = extract_confidence_effects(mod_ord_high).set_index("Explainer")
med_effects = extract_confidence_effects(mod_ord_med).set_index("Explainer")
low_effects = extract_confidence_effects(mod_ord_low).set_index("Explainer")

combined_df["Low ML Knowledge OR (95% CI)"] = low_effects.apply(
    lambda r: (
        f"{r['OR']:.2f} ({r['Lower']:.2f}, {r['Upper']:.2f}){'*' if r['significant'] else ''}"
    ),
    axis=1,
)
combined_df["Med ML Knowledge OR (95% CI)"] = med_effects.apply(
    lambda r: (
        f"{r['OR']:.2f} ({r['Lower']:.2f}, {r['Upper']:.2f}){'*' if r['significant'] else ''}"
    ),
    axis=1,
)
combined_df["High ML Knowledge OR (95% CI)"] = high_effects.apply(
    lambda r: (
        f"{r['OR']:.2f} ({r['Lower']:.2f}, {r['Upper']:.2f}){'*' if r['significant'] else ''}"
    ),
    axis=1,
)

# SHAP Knowledge
# =============================================================================

data_shap_yes = data.loc[data["shapley_understanding"] == "Yes"]
data_shap_no = data.loc[data["shapley_understanding"] == "No"]

X_shap_yes, y_shap_yes = get_X_Y_confidence(data_shap_yes)
X_shap_no, y_shap_no = get_X_Y_confidence(data_shap_no)

# Variance Inflation Factors
vif_shap_yes = get_vif(X_shap_yes)
vif_shap_no = get_vif(X_shap_no)

# Logistic Model
mod_ord_yes = OrderedModel(y_shap_yes, X_shap_yes, distr="logit").fit(
    method="bfgs", maxiter=500
)
mod_ord_no = OrderedModel(y_shap_no, X_shap_no, distr="logit").fit(
    method="bfgs", maxiter=500
)


shap_yes_effects = extract_confidence_effects(mod_ord_yes).set_index("Explainer")
shap_no_effects = extract_confidence_effects(mod_ord_no).set_index("Explainer")

combined_df["No SHAP Knowledge OR (95% CI)"] = shap_no_effects.apply(
    lambda r: (
        f"{r['OR']:.2f} ({r['Lower']:.2f}, {r['Upper']:.2f}){'*' if r['significant'] else ''}"
    ),
    axis=1,
)
combined_df["SHAP Knowledge OR (95% CI)"] = shap_yes_effects.apply(
    lambda r: (
        f"{r['OR']:.2f} ({r['Lower']:.2f}, {r['Upper']:.2f}){'*' if r['significant'] else ''}"
    ),
    axis=1,
)

save_dir = Path(__file__).parent.parent / "plots_rebuttal" / "modelling_tables"
if not save_dir.exists():
    save_dir.mkdir(parents=True, exist_ok=True)

combined_df.to_csv(save_dir / "confidence_modelling.csv")
