
import pandas as pd
import numpy as np

from scipy.stats import ks_2samp


def check_data_quality(reference, production):

    missing_columns = set(reference.columns) - set(production.columns)
    extra_columns = set(production.columns) - set(reference.columns)

    reference_numeric = reference.select_dtypes(include=np.number)
    production_numeric = production.select_dtypes(include=np.number)

    return {
        "Reference Rows": len(reference),
        "Production Rows": len(production),
        "Missing Columns": list(missing_columns),
        "Extra Columns": list(extra_columns),
        "Missing Values": int(production.isnull().sum().sum()),
        "Duplicate Rows": int(production.duplicated().sum()),
        "Infinite Values": int(
            np.isinf(production_numeric).sum().sum()
        ),
        "Schema Match": (
            len(missing_columns) == 0
            and len(extra_columns) == 0
        )
    }


def calculate_psi(reference, production, bins=10):

    reference = np.asarray(reference)
    production = np.asarray(production)

    quantiles = np.linspace(0, 1, bins + 1)

    edges = np.unique(
        np.quantile(reference, quantiles)
    )

    if len(edges) < 2:
        return 0.0

    edges[0] = -np.inf
    edges[-1] = np.inf

    reference_counts, _ = np.histogram(
        reference, bins=edges
    )

    production_counts, _ = np.histogram(
        production, bins=edges
    )

    epsilon = 1e-6

    reference_pct = (
        reference_counts / len(reference)
    )

    production_pct = (
        production_counts / len(production)
    )

    reference_pct = np.where(
        reference_pct == 0, epsilon, reference_pct
    )

    production_pct = np.where(
        production_pct == 0, epsilon, production_pct
    )

    psi = np.sum(
        (production_pct - reference_pct)
        * np.log(production_pct / reference_pct)
    )

    return float(psi)


def calculate_categorical_psi(reference, production):

    reference = reference.astype(str)
    production = production.astype(str)

    categories = sorted(
        set(reference.unique()) | set(production.unique())
    )

    reference_pct = (
        reference.value_counts(normalize=True)
        .reindex(categories, fill_value=0)
    )

    production_pct = (
        production.value_counts(normalize=True)
        .reindex(categories, fill_value=0)
    )

    epsilon = 1e-6

    reference_pct = reference_pct.clip(lower=epsilon)
    production_pct = production_pct.clip(lower=epsilon)

    psi = np.sum(
        (production_pct - reference_pct)
        * np.log(production_pct / reference_pct)
    )

    return float(psi)


def apply_bh_correction(p_values):

    p_values = np.asarray(p_values, dtype=float)

    m = len(p_values)

    if m == 0:
        return np.array([])

    sorted_indices = np.argsort(p_values)
    sorted_p_values = p_values[sorted_indices]

    ranks = np.arange(1, m + 1)

    adjusted = sorted_p_values * m / ranks

    adjusted = np.minimum.accumulate(
        adjusted[::-1]
    )[::-1]

    adjusted = np.minimum(adjusted, 1.0)

    result = np.empty(m)

    result[sorted_indices] = adjusted

    return result


def run_drift_detection(reference, production, features, alpha=0.05):

    results = []

    # Validate selected features
    for feature in features:

        if feature not in reference.columns:
            raise ValueError(
                f"{feature} is missing from reference data."
            )

        if feature not in production.columns:
            raise ValueError(
                f"{feature} is missing from production data."
            )

        if reference[feature].isnull().any() or production[feature].isnull().any():
            raise ValueError(
                f"{feature} contains missing values. "
                "Handle them before drift detection."
            )

        reference_numeric = pd.api.types.is_numeric_dtype(
            reference[feature]
        )

        production_numeric = pd.api.types.is_numeric_dtype(
            production[feature]
        )

        if reference_numeric != production_numeric:
            raise ValueError(
                f"{feature} has incompatible data types."
            )

        if reference_numeric:

            if (
                not np.isfinite(reference[feature]).all()
                or not np.isfinite(production[feature]).all()
            ):
                raise ValueError(
                    f"{feature} contains infinite values."
                )

    # Calculate PSI and KS statistics
    for feature in features:

        ref = reference[feature]
        prod = production[feature]

        is_numeric = pd.api.types.is_numeric_dtype(ref)

        if is_numeric:

            ks_statistic, p_value = ks_2samp(
                ref, prod
            )

            psi_score = calculate_psi(
                ref, prod
            )

            results.append({
                "Feature": feature,
                "Feature Type": "Numerical",
                "KS Statistic": ks_statistic,
                "KS P-value": p_value,
                "PSI Score": psi_score
            })

        else:

            psi_score = calculate_categorical_psi(
                ref, prod
            )

            results.append({
                "Feature": feature,
                "Feature Type": "Categorical",
                "KS Statistic": np.nan,
                "KS P-value": np.nan,
                "PSI Score": psi_score
            })

    report = pd.DataFrame(results)

    # Apply BH correction to numerical features only
    numeric_mask = report["KS P-value"].notna()

    adjusted_values = apply_bh_correction(
        report.loc[numeric_mask, "KS P-value"].values
    )

    report["KS Adjusted P-value"] = np.nan

    report.loc[
        numeric_mask, "KS Adjusted P-value"
    ] = adjusted_values

    report["KS Drift Detected"] = False

    report.loc[
        numeric_mask, "KS Drift Detected"
    ] = adjusted_values < alpha

    # PSI interpretation
    report["PSI Status"] = np.select(
        [
            report["PSI Score"] < 0.10,
            report["PSI Score"] < 0.25
        ],
        [
            "Little change",
            "Moderate change"
        ],
        default="Significant change"
    )

    #Statistical drift interpretation
    

    report["Statistical Drift"] = "Not applicable"

    numeric_mask = report["KS Adjusted P-value"].notna()

    report.loc[numeric_mask, "Statistical Drift"] = np.where(
        report.loc[numeric_mask, "KS Adjusted P-value"] < alpha,
        "Detected",
        "Not detected"
    )

    
    #Practical drift interpretation
    

    report["Practical Drift"] = np.select(
        [
            report["PSI Score"] < 0.10,
            report["PSI Score"] < 0.25
        ],
        [
            "Low",
            "Moderate"
        ],
        default="High"
    )

    
    #Combined assessment
    
    assessments = []
    explanations = []

    for _, row in report.iterrows():

        psi_score = row["PSI Score"]
        psi_drift = psi_score >= 0.10

        if row["Feature Type"] == "Numerical":

            ks_drift = row["KS Drift Detected"]

            if ks_drift and psi_drift:
                assessment = "Both methods indicate change"
                explanation = (
                    "The distribution differs statistically "
                    "and PSI indicates a meaningful shift."
                )

            elif ks_drift:
                assessment = "KS indicates change"
                explanation = (
                    "A statistical difference was detected, "
                    "but PSI indicates a relatively small shift."
                )

            elif psi_drift:
                assessment = "PSI indicates change"
                explanation = (
                    "PSI indicates a distribution shift, "
                    "but the KS test did not detect statistically "
                    "significant drift after correction."
                )

            else:
                assessment = "No significant change indicated"
                explanation = (
                    "Neither method indicates substantial "
                    "distribution change."
                )

        else:

            if psi_score >= 0.25:
                assessment = "PSI indicates change"
                explanation = (
                    "The proportions of categorical values "
                    "have changed substantially."
                )

            elif psi_score >= 0.10:
                assessment = "PSI indicates moderate change"
                explanation = (
                    "The proportions of categorical values "
                    "have changed moderately."
                )

            else:
                assessment = "No significant change indicated"
                explanation = (
                    "The categorical distribution has "
                    "changed very little."
                )

        assessments.append(assessment)
        explanations.append(explanation)

    report["Combined Assessment"] = assessments
    report["Drift Interpretation"] = explanations

    return report
