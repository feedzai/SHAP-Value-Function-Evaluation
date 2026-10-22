from pathlib import Path

import pandas as pd
import statsmodels.api as sm
from helper_functions import extract_accuracy_effects, get_vif, get_X_y_accuracy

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

X_experts, y_experts = get_X_y_accuracy(data_experts)
X_non_experts, y_non_experts = get_X_y_accuracy(data_non_experts)

print(f"\nExperts: {X_experts.shape[0]}")
print(f"Non-Experts: {X_non_experts.shape[0]}\n")

# Variance Inflation Factors
vif_data_experts = get_vif(X_experts)
vif_data_non_experts = get_vif(X_non_experts)

# Logistic Model
logit_model_experts = sm.Logit(y_experts, X_experts).fit(maxiter=100, method="newton")
logit_model_non_experts = sm.Logit(y_non_experts, X_non_experts).fit(
    maxiter=100, method="newton"
)

experts_effects = extract_accuracy_effects(logit_model_experts, X_experts).set_index(
    "Explainer"
)
non_experts_effects = extract_accuracy_effects(
    logit_model_non_experts, X_non_experts
).set_index("Explainer")

combined_df = pd.DataFrame(index=experts_effects.index)
combined_df["Non-Experts OR (95% CI)"] = non_experts_effects.apply(
    lambda r: (
        f"{r['OR']:.2f} ({r['Lower']:.2f}, {r['Upper']:.2f}){'*' if r['significant'] else ''}"
    ),
    axis=1,
)
combined_df["Experts OR (95% CI)"] = experts_effects.apply(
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

X_high, y_high = get_X_y_accuracy(data_high_ml)
X_med, y_med = get_X_y_accuracy(data_med_ml)
X_low, y_low = get_X_y_accuracy(data_low_ml)

print(f"\nHigh ML Knowledge: {X_high.shape[0]}")
print(f"Moderate ML Knowledge: {X_med.shape[0]}")
print(f"Low ML Knowledge: {X_low.shape[0]}\n")


# Variance Inflation Factors
vif_high = get_vif(X_high)
vif_med = get_vif(X_med)
vif_low = get_vif(X_low)

# Logistic Model
logit_model_high = sm.Logit(y_high, X_high).fit(maxiter=100, method="newton")
logit_model_med = sm.Logit(y_med, X_med).fit(maxiter=100, method="newton")
logit_model_low = sm.Logit(y_low, X_low).fit(maxiter=200, method="lbfgs", disp=False)


high_effects = extract_accuracy_effects(logit_model_high, X_high).set_index("Explainer")
med_effects = extract_accuracy_effects(logit_model_med, X_med).set_index("Explainer")
low_effects = extract_accuracy_effects(logit_model_low, X_low).set_index("Explainer")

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
combined_df["High ML Knowledge OR"] = high_effects.apply(
    lambda r: (
        f"{r['OR']:.2f} ({r['Lower']:.2f}, {r['Upper']:.2f}){'*' if r['significant'] else ''}"
    ),
    axis=1,
)


# SHAP Knowledge
# =============================================================================

data_shap_yes = data.loc[data["shapley_understanding"] == "Yes"]
data_shap_no = data.loc[data["shapley_understanding"] == "No"]

X_shap_yes, y_shap_yes = get_X_y_accuracy(data_shap_yes)
X_shap_no, y_shap_no = get_X_y_accuracy(data_shap_no)

print(f"\nKnows SHAP: {X_shap_yes.shape[0]}")
print(f"Does not know SHAP: {X_shap_no.shape[0]}\n")


# Variance Inflation Factors
vif_shap_yes = get_vif(X_shap_yes)
vif_shap_no = get_vif(X_shap_no)

# Logistic Model
logit_model_shap_yes = sm.Logit(y_shap_yes, X_shap_yes).fit(
    maxiter=100, method="newton"
)
logit_model_shap_no = sm.Logit(y_shap_no, X_shap_no).fit(
    maxiter=200, method="lbfgs", disp=False
)


shap_yes_effects = extract_accuracy_effects(logit_model_shap_yes, X_shap_yes).set_index(
    "Explainer"
)
shap_no_effects = extract_accuracy_effects(logit_model_shap_no, X_shap_no).set_index(
    "Explainer"
)

combined_df["No SHAP Knowledge OR"] = shap_no_effects.apply(
    lambda r: (
        f"{r['OR']:.2f} ({r['Lower']:.2f}, {r['Upper']:.2f}){'*' if r['significant'] else ''}"
    ),
    axis=1,
)
combined_df["SHAP Knowledge OR"] = shap_yes_effects.apply(
    lambda r: (
        f"{r['OR']:.2f} ({r['Lower']:.2f}, {r['Upper']:.2f}){'*' if r['significant'] else ''}"
    ),
    axis=1,
)

save_dir = Path(__file__).parent.parent / "plots_rebuttal" / "modelling_tables"
if not save_dir.exists():
    save_dir.mkdir(parents=True, exist_ok=True)

combined_df.to_csv(save_dir / "accuracy_modelling.csv")
