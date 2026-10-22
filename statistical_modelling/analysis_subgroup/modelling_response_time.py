from pathlib import Path

import pandas as pd
from helper_functions import (
    get_time_df,
    get_vif,
    get_X_y_response_time,
)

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

X_experts, y_experts = get_X_y_response_time(data_experts)
X_non_experts, y_non_experts = get_X_y_response_time(data_non_experts)

# Variance Inflation Factors
vif_data_experts = get_vif(X_experts)
vif_data_non_experts = get_vif(X_non_experts)

# Models
low_time_experts, mean_time_experts, high_time_experts = get_time_df(
    X_experts, y_experts
)
low_time_non_experts, mean_time_non_experts, high_time_non_experts = get_time_df(
    X_non_experts, y_non_experts
)

combined_low_time_df = pd.DataFrame(index=low_time_experts.index)
combined_low_time_df["Non-Experts OR (95% CI)"] = low_time_non_experts.apply(
    lambda r: (
        f"{r['Effect']:.2f} ({r['Lower']:.2f}, {r['Upper']:.2f}){'*' if r['significant'] else ''}"
    ),
    axis=1,
)
combined_low_time_df["Experts OR (95% CI)"] = low_time_experts.apply(
    lambda r: (
        f"{r['Effect']:.2f} ({r['Lower']:.2f}, {r['Upper']:.2f}){'*' if r['significant'] else ''}"
    ),
    axis=1,
)

combined_mean_time_df = pd.DataFrame(index=mean_time_experts.index)
combined_mean_time_df["Non-Experts OR (95% CI)"] = mean_time_non_experts.apply(
    lambda r: (
        f"{r['Effect']:.2f} ({r['Lower']:.2f}, {r['Upper']:.2f}){'*' if r['significant'] else ''}"
    ),
    axis=1,
)
combined_mean_time_df["Experts OR (95% CI)"] = mean_time_experts.apply(
    lambda r: (
        f"{r['Effect']:.2f} ({r['Lower']:.2f}, {r['Upper']:.2f}){'*' if r['significant'] else ''}"
    ),
    axis=1,
)

combined_high_time_df = pd.DataFrame(index=high_time_experts.index)
combined_high_time_df["Non-Experts OR (95% CI)"] = high_time_non_experts.apply(
    lambda r: (
        f"{r['Effect']:.2f} ({r['Lower']:.2f}, {r['Upper']:.2f}){'*' if r['significant'] else ''}"
    ),
    axis=1,
)
combined_high_time_df["Experts OR (95% CI)"] = high_time_experts.apply(
    lambda r: (
        f"{r['Effect']:.2f} ({r['Lower']:.2f}, {r['Upper']:.2f}){'*' if r['significant'] else ''}"
    ),
    axis=1,
)

# Ml Knowledge
# =============================================================================

data_high_ml = data.loc[data["ml_understanding"] == "Strong"]
data_med_ml = data.loc[data["ml_understanding"] == "Moderate"]
data_low_ml = data.loc[data["ml_understanding"] == "Low"]

X_high, y_high = get_X_y_response_time(data_high_ml)
X_med, y_med = get_X_y_response_time(data_med_ml)
X_low, y_low = get_X_y_response_time(data_low_ml)

# Variance Inflation Factors
vif_high = get_vif(X_high)
vif_med = get_vif(X_med)
vif_low = get_vif(X_low)

# Models
low_time_low_ml, mean_time_low_ml, high_time_low_ml = get_time_df(X_low, y_low)
low_time_med_ml, mean_time_med_ml, high_time_med_ml = get_time_df(X_med, y_med)
low_time_high_ml, mean_time_high_ml, high_time_high_ml = get_time_df(X_high, y_high)


combined_low_time_df["Low ML Knowledge OR (95% CI)"] = low_time_low_ml.apply(
    lambda r: (
        f"{r['Effect']:.2f} ({r['Lower']:.2f}, {r['Upper']:.2f}){'*' if r['significant'] else ''}"
    ),
    axis=1,
)
combined_low_time_df["Med ML Knowledge OR (95% CI)"] = low_time_med_ml.apply(
    lambda r: (
        f"{r['Effect']:.2f} ({r['Lower']:.2f}, {r['Upper']:.2f}){'*' if r['significant'] else ''}"
    ),
    axis=1,
)
combined_low_time_df["High ML Knowledge OR (95% CI)"] = low_time_high_ml.apply(
    lambda r: (
        f"{r['Effect']:.2f} ({r['Lower']:.2f}, {r['Upper']:.2f}){'*' if r['significant'] else ''}"
    ),
    axis=1,
)

combined_mean_time_df["Low ML Knowledge OR (95% CI)"] = mean_time_low_ml.apply(
    lambda r: (
        f"{r['Effect']:.2f} ({r['Lower']:.2f}, {r['Upper']:.2f}){'*' if r['significant'] else ''}"
    ),
    axis=1,
)
combined_mean_time_df["Med ML Knowledge OR (95% CI)"] = mean_time_med_ml.apply(
    lambda r: (
        f"{r['Effect']:.2f} ({r['Lower']:.2f}, {r['Upper']:.2f}){'*' if r['significant'] else ''}"
    ),
    axis=1,
)
combined_mean_time_df["High ML Knowledge OR (95% CI)"] = mean_time_high_ml.apply(
    lambda r: (
        f"{r['Effect']:.2f} ({r['Lower']:.2f}, {r['Upper']:.2f}){'*' if r['significant'] else ''}"
    ),
    axis=1,
)

combined_high_time_df["Low ML Knowledge OR (95% CI)"] = high_time_low_ml.apply(
    lambda r: (
        f"{r['Effect']:.2f} ({r['Lower']:.2f}, {r['Upper']:.2f}){'*' if r['significant'] else ''}"
    ),
    axis=1,
)
combined_high_time_df["Med ML Knowledge OR (95% CI)"] = high_time_med_ml.apply(
    lambda r: (
        f"{r['Effect']:.2f} ({r['Lower']:.2f}, {r['Upper']:.2f}){'*' if r['significant'] else ''}"
    ),
    axis=1,
)
combined_high_time_df["High ML Knowledge OR (95% CI)"] = high_time_high_ml.apply(
    lambda r: (
        f"{r['Effect']:.2f} ({r['Lower']:.2f}, {r['Upper']:.2f}){'*' if r['significant'] else ''}"
    ),
    axis=1,
)

# SHAP Knowledge
# =============================================================================

data_shap_yes = data.loc[data["shapley_understanding"] == "Yes"]
data_shap_no = data.loc[data["shapley_understanding"] == "No"]

X_shap_yes, y_shap_yes = get_X_y_response_time(data_shap_yes)
X_shap_no, y_shap_no = get_X_y_response_time(data_shap_no)

# Variance Inflation Factors
vif_shap_yes = get_vif(X_shap_yes)
vif_shap_no = get_vif(X_shap_no)

# Models
low_time_shap_yes, mean_time_shap_yes, high_time_shap_yes = get_time_df(
    X_shap_yes, y_shap_yes
)
low_time_shap_no, mean_time_shap_no, high_time_shap_no = get_time_df(
    X_shap_no, y_shap_no
)

combined_low_time_df["No SHAP Knowledge OR (95% CI)"] = low_time_shap_no.apply(
    lambda r: (
        f"{r['Effect']:.2f} ({r['Lower']:.2f}, {r['Upper']:.2f}){'*' if r['significant'] else ''}"
    ),
    axis=1,
)
combined_low_time_df["SHAP Knowledge OR (95% CI)"] = low_time_shap_yes.apply(
    lambda r: (
        f"{r['Effect']:.2f} ({r['Lower']:.2f}, {r['Upper']:.2f}){'*' if r['significant'] else ''}"
    ),
    axis=1,
)

combined_mean_time_df["No SHAP Knowledge OR (95% CI)"] = mean_time_shap_no.apply(
    lambda r: (
        f"{r['Effect']:.2f} ({r['Lower']:.2f}, {r['Upper']:.2f}){'*' if r['significant'] else ''}"
    ),
    axis=1,
)
combined_mean_time_df["SHAP Knowledge OR (95% CI)"] = mean_time_shap_yes.apply(
    lambda r: (
        f"{r['Effect']:.2f} ({r['Lower']:.2f}, {r['Upper']:.2f}){'*' if r['significant'] else ''}"
    ),
    axis=1,
)

combined_high_time_df["No SHAP Knowledge OR (95% CI)"] = high_time_shap_no.apply(
    lambda r: (
        f"{r['Effect']:.2f} ({r['Lower']:.2f}, {r['Upper']:.2f}){'*' if r['significant'] else ''}"
    ),
    axis=1,
)
combined_high_time_df["SHAP Knowledge OR (95% CI)"] = high_time_shap_yes.apply(
    lambda r: (
        f"{r['Effect']:.2f} ({r['Lower']:.2f}, {r['Upper']:.2f}){'*' if r['significant'] else ''}"
    ),
    axis=1,
)

save_dir = Path(__file__).parent.parent / "plots_rebuttal" / "modelling_tables"
if not save_dir.exists():
    save_dir.mkdir(parents=True, exist_ok=True)

combined_low_time_df.to_csv(save_dir / "low_response_times_modelling.csv")
combined_mean_time_df.to_csv(save_dir / "mean_response_times_modelling.csv")
combined_high_time_df.to_csv(save_dir / "high_response_times_modelling.csv")
