import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.outliers_influence import variance_inflation_factor


def standardize(series: pd.Series) -> pd.Series:
    return (series - series.mean()) / series.std()


def get_X_y_accuracy(df: pd.DataFrame):
    # ===  Response var and Design matrix ===

    X = pd.DataFrame(index=df.index)
    y = (df["label"] == df["prediction"]).astype(int)

    # === Categorical controls ===

    X["explainer"] = df[["explanation"]].fillna("None")
    X["model"] = df["model"]
    X["domain"] = df["dataset"]
    # X['knows_shapley'] = df['shapley_understanding']    # Only add if no Analyst
    # X['knows_ml'] = df['ml_understanding']              # Only add if no Analyst
    X["knows_domain"] = df["domain_knowledge"]
    X["analyst"] = df[["user"]]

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
    X["score"] = standardize(df["model_score"])
    X["score_error"] = standardize(np.abs(df["label"] - df["model_score"]))
    X["score_entropy"] = standardize(
        -df["model_score"] * np.log(df["model_score"])
        - (1 - df["model_score"]) * np.log(1 - df["model_score"])
    )

    X["log_count_session"] = standardize(np.log(1 + df["case_counter"]))
    X["log_count_total"] = standardize(
        np.log(2 + df.sort_values(by="timestamp_start").groupby("user").cumcount())
    )

    # Design matrix
    X = sm.add_constant(X.astype(float))

    return X, y


def get_vif(X: pd.DataFrame):
    vif_data = pd.DataFrame()
    vif_data["feature"] = X.columns
    vif_data["VIF"] = [
        variance_inflation_factor(X.values, i) for i in range(X.shape[1])
    ]

    return vif_data


def extract_accuracy_effects(mod: sm.Logit, X: pd.DataFrame):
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
                "SE_OR": np.exp(params[col]) * mod.bse[col],
                "Lower": np.exp(conf.loc[col, 0]),
                "Upper": np.exp(conf.loc[col, 1]),
                "significant": mod.pvalues[col] < 0.05,
            }
        )

    # Add the 'None' baseline (Reference category OR is always 1.0)
    results.append({"Explainer": "None", "OR": 1.0, "Lower": 1.0, "Upper": 1.0})
    return pd.DataFrame(results)


def get_X_y_clarity(df: pd.DataFrame, reference_explainer: str):
    X = pd.DataFrame(index=df.index)
    y = df["clarity"].map({"Yes": 1, "No": 0})

    # === Categorical controls ===

    X["model"] = df["model"]
    X["domain"] = df["dataset"]
    X["knows_domain"] = df["domain_knowledge"]
    X["analyst"] = df[["user"]]

    X = pd.get_dummies(X, drop_first=True, dtype=float)

    # === Manual standardization for numerical controls ===

    X["score"] = standardize(df["model_score"])
    X["score_error"] = standardize(np.abs(df["label"] - df["model_score"]))
    X["score_entropy"] = standardize(
        -df["model_score"] * np.log(df["model_score"])
        - (1 - df["model_score"]) * np.log(1 - df["model_score"])
    )

    X["log_count_session"] = standardize(np.log(1 + df["case_counter"]))
    X["log_count_total"] = standardize(
        np.log(2 + df.sort_values(by="timestamp_start").groupby("user").cumcount())
    )

    # === SUM CODING for Explainers ===

    # To analyze the explainers relative to each other without a baseline
    explainer_categories = df["explanation"].fillna("None").unique()
    other_explainers = [e for e in explainer_categories if e != reference_explainer]

    # Create standard dummies (0/1)
    for exp in other_explainers:
        X[f"explainer_{exp}"] = (df["explanation"] == exp).astype(float)

    # Apply a -1 shift for the reference category
    is_reference = df["explanation"] == reference_explainer
    for exp in other_explainers:
        X.loc[is_reference, f"explainer_{exp}"] = -1.0

    # Design matrix
    X = sm.add_constant(X.astype(float))

    return X, y


def get_full_explainer_clarity(mod, ref_name, prefix="explainer_"):
    params = mod.params
    conf = mod.conf_int()
    pvalues = mod.pvalues

    explainer_cols = [c for c in params.index if c.startswith(prefix)]

    results = []
    for col in explainer_cols:
        name = col.replace(prefix, "")
        results.append(
            {
                "Explainer": name,
                "coef": params[col],
                "std err": mod.bse[col],
                "P>|z|": pvalues[col],
                "Lower": conf.loc[col, 0],
                "Upper": conf.loc[col, 1],
                "SE_OR": np.exp(params[col]) * mod.bse[col],
                "significant": pvalues[col] < 0.05,
            }
        )

    # Calculate Implicit Reference Category Stats
    # Beta_ref = -(Sum of all other Betas)
    implicit_coef = -params[explainer_cols].sum()

    # Var(Beta_ref) = Sum of all elements in the covariance sub-matrix
    cov_matrix = mod.cov_params().loc[explainer_cols, explainer_cols]
    implicit_se = np.sqrt(cov_matrix.values.sum())

    # CI and P-value for the implicit category
    z_score = 1.96
    lower_ci = implicit_coef - (z_score * implicit_se)
    upper_ci = implicit_coef + (z_score * implicit_se)
    p_val = 2 * (1 - stats.norm.cdf(np.abs(implicit_coef / implicit_se)))

    results.append(
        {
            "Explainer": ref_name,
            "coef": implicit_coef,
            "std err": implicit_se,
            "P>|z|": p_val,
            "Lower": lower_ci,
            "Upper": upper_ci,
            "significant": pvalues[col] < 0.05,
        }
    )

    df_res = pd.DataFrame(results)
    # Calculate Odds Ratios for easier interpretation
    df_res["OR"] = np.exp(df_res["coef"])
    df_res["OR_Lower"] = np.exp(df_res["Lower"])
    df_res["OR_Upper"] = np.exp(df_res["Upper"])

    return df_res


def get_X_Y_confidence(df: pd.DataFrame):
    X = pd.DataFrame(index=df.index)

    # Encode Ordered levels for a Proportional Odds model
    y = df["confidence"].map({"Weak": 0, "Moderate": 1, "Strong": 2})

    # === Categorical controls ===

    X["explainer"] = df[["explanation"]].fillna("None")
    X["model"] = df["model"]
    X["domain"] = df["dataset"]
    X["knows_domain"] = df["domain_knowledge"]
    X["analyst"] = df[["user"]]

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

    kd_cols = [c for c in X if c.startswith("knows_domain_")]
    if kd_cols and np.linalg.matrix_rank(X.values) == np.linalg.matrix_rank(
        X.drop(columns=kd_cols).values
    ):
        X = X.drop(columns=kd_cols)

    # === Manual standardization for numerical controls ===
    X["score"] = standardize(df["model_score"])
    X["score_error"] = standardize(np.abs(df["label"] - df["model_score"]))
    X["score_entropy"] = standardize(
        -df["model_score"] * np.log(df["model_score"])
        - (1 - df["model_score"]) * np.log(1 - df["model_score"])
    )

    X["log_count_session"] = standardize(np.log(1 + df["case_counter"]))
    X["log_count_total"] = standardize(
        np.log(2 + df.sort_values(by="timestamp_start").groupby("user").cumcount())
    )

    return X, y


def extract_confidence_effects(mod_res):
    params = mod_res.params
    conf = mod_res.conf_int()

    explainer_cols = [c for c in params.index if c.startswith("explainer_")]

    results = []
    for col in explainer_cols:
        name = col.replace("explainer_", "")

        results.append(
            {
                "Explainer": name,
                "OR": np.exp(params[col]),
                "Lower": np.exp(conf.loc[col, 0]),
                "Upper": np.exp(conf.loc[col, 1]),
                "SE_OR": np.exp(params[col]) * mod_res.bse[col],
                "significant": mod_res.pvalues[col] < 0.05,
            }
        )

    # Add the 'None' baseline (Reference category OR is always 1.0)
    results.append({"Explainer": "None", "OR": 1.0, "Lower": 1.0, "Upper": 1.0})
    return pd.DataFrame(results)


def get_X_y_response_time(df: pd.DataFrame):
    X = pd.DataFrame(index=df.index)
    y = np.log((df["timestamp_end"] - df["timestamp_start"]).dt.total_seconds())

    # === Categorical controls ===

    X["explainer"] = df[["explanation"]].fillna("None")
    X["model"] = df["model"]
    X["domain"] = df["dataset"]
    # X['knows_shapley'] = data['shapley_understanding']    # Only add if no Analyst
    # X['knows_ml'] = data['ml_understanding']              # Only add if no Analyst
    X["knows_domain"] = df["domain_knowledge"]
    X["analyst"] = df[["user"]]

    # === Categorical controls to dummies -> Remove Explainer 'None' ===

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
    X["score"] = standardize(df["model_score"])
    X["score_error"] = standardize(np.abs(df["label"] - df["model_score"]))
    X["score_entropy"] = standardize(
        -df["model_score"] * np.log(df["model_score"])
        - (1 - df["model_score"]) * np.log(1 - df["model_score"])
    )

    X["log_count_session"] = standardize(np.log(1 + df["case_counter"]))
    X["log_count_total"] = standardize(
        np.log(2 + df.sort_values(by="timestamp_start").groupby("user").cumcount())
    )

    # Design matrix
    X = sm.add_constant(X.astype(float))

    return X, y


def extract_explainer_time_effects(mod, X) -> list:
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
                "Effect": np.exp(params[col]),
                "Lower": np.exp(conf.loc[col, 0]),
                "Upper": np.exp(conf.loc[col, 1]),
                "SE_OR": np.exp(params[col]) * mod.bse[col],
                "significant": mod.pvalues[col] < 0.05,
            }
        )

    # Add the 'None' baseline (Reference category is always 100% with no error)
    results.append(
        {
            "Explainer": "None",
            "Effect": 1.0,
            "Lower": 1.0,
            "Upper": 1.0,
            "SE_OR": 0.0,
            "significant": True,
        }
    )
    return results


def get_time_df(X, y):
    model_ols = sm.QuantReg(y, X).fit(q=0.5)
    model_q025 = sm.QuantReg(y, X).fit(q=0.025)
    model_q975 = sm.QuantReg(y, X).fit(q=0.975)

    low_time = pd.DataFrame(extract_explainer_time_effects(model_q025, X)).set_index(
        "Explainer"
    )
    mean_time = pd.DataFrame(extract_explainer_time_effects(model_ols, X)).set_index(
        "Explainer"
    )
    high_time = pd.DataFrame(extract_explainer_time_effects(model_q975, X)).set_index(
        "Explainer"
    )

    return low_time, mean_time, high_time
