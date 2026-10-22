from pathlib import Path

import pandas as pd
import statsmodels.api as sm
from helper_functions import get_full_explainer_clarity, get_vif, get_X_y_clarity

# Load data
results_folder = Path(__file__).parent.parent / "results"
data = pd.read_parquet(results_folder / "responses.parquet").reset_index(drop=True)

# Remove cases without an explainer being present (cannot be used for Clarity)
data = data[~data["explanation"].isnull()]

# Identify users with at least 20 reviews
min_obs = 20
user_counts = data["user"].value_counts()
valid_users = user_counts[user_counts >= min_obs].index

# Filter the dataset
data = data[data["user"].isin(valid_users)].copy().reset_index()

reference_explainer = "baseline_zero"

# Experts vs Non-Experts
# =============================================================================

data_experts = data.loc[data["domain_knowledge"] == "Yes"]
data_non_experts = data.loc[data["domain_knowledge"] == "No"]

X_experts, y_experts = get_X_y_clarity(data_experts, reference_explainer)
X_non_experts, y_non_experts = get_X_y_clarity(data_non_experts, reference_explainer)

# Variance Inflation Factors
vif_data_experts = get_vif(X_experts)
vif_data_non_experts = get_vif(X_non_experts)

# Logistic Model
logit_model_experts = sm.Logit(y_experts, X_experts).fit(
    maxiter=200, method="lbfgs", disp=False
)
logit_model_non_experts = sm.Logit(y_non_experts, X_non_experts).fit(
    maxiter=200, method="newton"
)

# Execute extraction
experts_df = get_full_explainer_clarity(
    logit_model_experts, reference_explainer
).set_index("Explainer")
non_experts_df = get_full_explainer_clarity(
    logit_model_non_experts, reference_explainer
).set_index("Explainer")


combined_df = pd.DataFrame(index=experts_df.index)
combined_df["Non-Experts OR (95% CI)"] = non_experts_df.apply(
    lambda r: (
        f"{r['OR']:.2f} ({r['OR_Lower']:.2f}, {r['OR_Upper']:.2f}){'*' if r['significant'] else ''}"
    ),
    axis=1,
)
combined_df["Experts OR (95% CI)"] = experts_df.apply(
    lambda r: (
        f"{r['OR']:.2f} ({r['OR_Lower']:.2f}, {r['OR_Upper']:.2f}){'*' if r['significant'] else ''}"
    ),
    axis=1,
)

# ML Knowledge
# =============================================================================

data_high_ml = data.loc[data["ml_understanding"] == "Strong"]
data_med_ml = data.loc[data["ml_understanding"] == "Moderate"]
data_low_ml = data.loc[data["ml_understanding"] == "Low"]

X_high, y_high = get_X_y_clarity(data_high_ml, reference_explainer)
X_med, y_med = get_X_y_clarity(data_med_ml, reference_explainer)
X_low, y_low = get_X_y_clarity(data_low_ml, reference_explainer)

# Variance Inflation Factors
vif_high = get_vif(X_high)
vif_med = get_vif(X_med)
vif_low = get_vif(X_low)

# Logistic Model
logit_model_high = sm.Logit(y_high, X_high).fit(maxiter=200, method="newton")
logit_model_med = sm.Logit(y_med, X_med).fit(maxiter=200, method="newton")
logit_model_low = sm.Logit(y_low, X_low).fit(maxiter=200, method="newton")

# Execute extraction
experts_df = get_full_explainer_clarity(logit_model_experts, reference_explainer)
non_experts_df = get_full_explainer_clarity(
    logit_model_non_experts, reference_explainer
)

high_effects = get_full_explainer_clarity(
    logit_model_high, reference_explainer
).set_index("Explainer")
med_effects = get_full_explainer_clarity(
    logit_model_med, reference_explainer
).set_index("Explainer")
low_effects = get_full_explainer_clarity(
    logit_model_low, reference_explainer
).set_index("Explainer")

combined_df["Low ML Knowledge OR (95% CI)"] = low_effects.apply(
    lambda r: (
        f"{r['OR']:.2f} ({r['OR_Lower']:.2f}, {r['OR_Upper']:.2f}){'*' if r['significant'] else ''}"
    ),
    axis=1,
)
combined_df["Med ML Knowledge OR (95% CI)"] = med_effects.apply(
    lambda r: (
        f"{r['OR']:.2f} ({r['OR_Lower']:.2f}, {r['OR_Upper']:.2f}){'*' if r['significant'] else ''}"
    ),
    axis=1,
)
combined_df["High ML Knowledge OR (95% CI)"] = high_effects.apply(
    lambda r: (
        f"{r['OR']:.2f} ({r['OR_Lower']:.2f}, {r['OR_Upper']:.2f}){'*' if r['significant'] else ''}"
    ),
    axis=1,
)

# SHAP Knowledge
# =============================================================================

data_shap_yes = data.loc[data["shapley_understanding"] == "Yes"]
data_shap_no = data.loc[data["shapley_understanding"] == "No"]

X_shap_yes, y_shap_yes = get_X_y_clarity(data_shap_yes, reference_explainer)
X_shap_no, y_shap_no = get_X_y_clarity(data_shap_no, reference_explainer)

# Variance Inflation Factors
vif_shap_yes = get_vif(X_shap_yes)
vif_shap_no = get_vif(X_shap_no)

# Logistic Model
logit_model_shap_yes = sm.Logit(y_shap_yes, X_shap_yes).fit(
    maxiter=200, method="lbfgs", disp=False
)
logit_model_shap_no = sm.Logit(y_shap_no, X_shap_no).fit(maxiter=100, method="newton")


shap_yes_effects = get_full_explainer_clarity(
    logit_model_shap_yes, reference_explainer
).set_index("Explainer")
shap_no_effects = get_full_explainer_clarity(
    logit_model_shap_no, reference_explainer
).set_index("Explainer")

combined_df["No SHAP Knowledge OR (95% CI)"] = shap_no_effects.apply(
    lambda r: (
        f"{r['OR']:.2f} ({r['OR_Lower']:.2f}, {r['OR_Upper']:.2f}){'*' if r['significant'] else ''}"
    ),
    axis=1,
)
combined_df["SHAP Knowledge OR (95% CI)"] = shap_yes_effects.apply(
    lambda r: (
        f"{r['OR']:.2f} ({r['OR_Lower']:.2f}, {r['OR_Upper']:.2f}){'*' if r['significant'] else ''}"
    ),
    axis=1,
)

save_dir = Path(__file__).parent.parent / "plots_rebuttal" / "modelling_tables"
if not save_dir.exists():
    save_dir.mkdir(parents=True, exist_ok=True)

combined_df.to_csv(save_dir / "clarity_modelling.csv")
