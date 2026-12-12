
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from src.monitoring_engine import (
    check_data_quality,
    run_drift_detection
)

st.set_page_config(
    page_title="Model Drift Monitor",
    layout="wide"
)

st.title("Model Drift Monitoring Platform")
st.caption(
    "Upload reference and production datasets to detect "
    "data quality issues and feature drift."
)


st.header("1. Upload datasets")

col1, col2 = st.columns(2)

with col1:
    reference_file = st.file_uploader(
        "Upload Reference CSV",
        type=["csv"],
        key="reference_upload"
    )

with col2:
    production_file = st.file_uploader(
        "Upload Production CSV",
        type=["csv"],
        key="production_upload"
    )

if reference_file is None or production_file is None:
    st.info("Upload both CSV files to continue.")
    st.stop()

try:
    reference = pd.read_csv(reference_file)
    production = pd.read_csv(production_file)

except Exception as error:
    st.error(f"Could not read the uploaded CSV: {error}")
    st.stop()

if reference.empty or production.empty:
    st.error("Both datasets must contain at least one row.")
    st.stop()

st.success("Both datasets uploaded successfully.")

#dataset overview

st.header("2. Dataset overview")

col1, col2 = st.columns(2)

with col1:
    st.subheader("Reference dataset")
    st.write(f"Rows: {reference.shape[0]}")
    st.write(f"Columns: {reference.shape[1]}")
    st.dataframe(reference.head())

with col2:
    st.subheader("Production dataset")
    st.write(f"Rows: {production.shape[0]}")
    st.write(f"Columns: {production.shape[1]}")
    st.dataframe(production.head())

#schema & quality
st.header("3. Data quality checks")

quality = check_data_quality(reference, production)

quality_col1, quality_col2, quality_col3 = st.columns(3)

quality_col1.metric(
    "Reference rows",
    quality["Reference Rows"]
)

quality_col2.metric(
    "Production rows",
    quality["Production Rows"]
)

quality_col3.metric(
    "Schema match",
    "Yes" if quality["Schema Match"] else "No"
)

st.write("Missing columns:", quality["Missing Columns"])
st.write("Extra columns:", quality["Extra Columns"])
st.write("Production missing values:", quality["Missing Values"])
st.write("Production duplicate rows:", quality["Duplicate Rows"])
st.write("Production infinite values:", quality["Infinite Values"])

#feature selection

st.header("4. Select features for monitoring")

common_columns = [
    column for column in reference.columns
    if column in production.columns
]

if not common_columns:
    st.error("The datasets have no common columns.")
    st.stop()

compatible_columns = []

for column in common_columns:

    ref_numeric = pd.api.types.is_numeric_dtype(
        reference[column]
    )

    prod_numeric = pd.api.types.is_numeric_dtype(
        production[column]
    )

    if ref_numeric == prod_numeric:
        compatible_columns.append(column)

incompatible_columns = [
    column for column in common_columns
    if column not in compatible_columns
]

if incompatible_columns:
    st.warning(
        "These columns have incompatible data types and "
        f"cannot be monitored: {incompatible_columns}"
    )

if not compatible_columns:
    st.error("No compatible features are available.")
    st.stop()

selected_features = st.multiselect(
    "Choose the features to monitor",
    options=compatible_columns,
    default=compatible_columns
)

alpha = st.slider(
    "KS significance level",
    min_value=0.01,
    max_value=0.10,
    value=0.05,
    step=0.01
)

# run monitoring

st.header("5. Run drift detection")

if st.button("Run Monitoring", type="primary"):

    if not selected_features:
        st.error("Select at least one feature.")
        st.stop()

    invalid_features = []

    for feature in selected_features:

        if (
            reference[feature].isnull().any()
            or production[feature].isnull().any()
        ):
            invalid_features.append(
                f"{feature}: contains missing values"
            )
            continue

        if pd.api.types.is_numeric_dtype(reference[feature]):

            if (
                not np.isfinite(reference[feature]).all()
                or not np.isfinite(production[feature]).all()
            ):
                invalid_features.append(
                    f"{feature}: contains infinite values"
                )

    if invalid_features:
        st.error(
            "Please clean these selected features before "
            "running monitoring:\n\n"
            + "\n".join(invalid_features)
        )
        st.stop()

    try:
        report = run_drift_detection(
            reference,
            production,
            selected_features,
            alpha=alpha
        )

        st.session_state["drift_report"] = report
        st.session_state["monitored_features"] = selected_features

    except Exception as error:
        st.error(f"Monitoring failed: {error}")
        st.stop()


#results

if "drift_report" in st.session_state:

    report = st.session_state["drift_report"]

    st.header("6. Drift detection results")

    drifted_count = (
        report["Combined Assessment"]
        .str.contains("indicate change|indicates change")
        .sum()
    )

    col1, col2, col3 = st.columns(3)

    col1.metric("Features monitored", len(report))

    col2.metric(
        "Features showing change",
        int(drifted_count)
    )

    col3.metric(
        "Features with no indicated change",
        len(report) - int(drifted_count)
    )

    #drift report

    st.subheader("Drift report")

    display_report = report.style.format({
        "KS Statistic": "{:.4f}",
        "KS P-value": lambda x: (
            "<1e-300" if pd.notna(x) and x == 0
            else f"{x:.3e}" if pd.notna(x)
            else "N/A"
        ),
        "KS Adjusted P-value": lambda x: (
            "<1e-300" if pd.notna(x) and x == 0
            else f"{x:.3e}" if pd.notna(x)
            else "N/A"
        ),
        "PSI Score": "{:.4f}"
    })

    st.dataframe(
        display_report,
        use_container_width=True,
        hide_index=True
    )

    csv_data = report.to_csv(index=False).encode("utf-8")

    st.download_button(
        "Download drift report",
        data=csv_data,
        file_name="drift_report.csv",
        mime="text/csv"
    )

    #PSI chart
    st.subheader("PSI scores")

    st.caption(
        "Logarithmic scale is used to make both small and "
        "large PSI scores visible."
    )

    psi_data = report.sort_values(
        "PSI Score",
        ascending=True
    )

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.barh(
        psi_data["Feature"],
        psi_data["PSI Score"]
    )

    ax.axvline(
        0.10,
        linestyle="--",
        label="Moderate change threshold (0.10)"
    )

    ax.axvline(
        0.25,
        linestyle="--",
        label="High change threshold (0.25)"
    )

    ax.set_xscale("symlog", linthresh=0.01)
    ax.set_xlabel("PSI Score (symlog scale)")
    ax.set_ylabel("Feature")
    ax.set_title("Feature-wise Population Stability Index")

    ax.legend()
    plt.tight_layout()

    st.pyplot(fig)
    plt.close(fig)

    #feature drift

    st.subheader("Understanding feature drift")

    for _, row in report.iterrows():

        with st.expander(
            f"{row['Feature']} — {row['Combined Assessment']}"
        ):

            st.write(
                f"**Feature type:** {row['Feature Type']}"
            )

            st.write(
                f"**Statistical drift:** {row['Statistical Drift']}"
            )

            st.write(
                f"**Practical drift:** {row['Practical Drift']}"
            )

            st.write(
                f"**PSI score:** {row['PSI Score']:.4f}"
            )

            st.info(row["Drift Interpretation"])

    #feature distribution comparison

    st.subheader("Feature distribution comparison")

    monitored_features = st.session_state["monitored_features"]

    selected_feature = st.selectbox(
        "Choose a feature to investigate",
        monitored_features,
        key="distribution_feature"
    )

    fig, ax = plt.subplots(figsize=(10, 4))

    if pd.api.types.is_numeric_dtype(reference[selected_feature]):

        ax.hist(
            reference[selected_feature],
            bins=30,
            alpha=0.5,
            density=True,
            label="Reference"
        )

        ax.hist(
            production[selected_feature],
            bins=30,
            alpha=0.5,
            density=True,
            label="Production"
        )

        ax.set_ylabel("Density")
        ax.set_xlabel(selected_feature)

    else:

        ref_counts = (
            reference[selected_feature]
            .astype(str)
            .value_counts(normalize=True)
        )

        prod_counts = (
            production[selected_feature]
            .astype(str)
            .value_counts(normalize=True)
        )

        categories = sorted(
            set(ref_counts.index) | set(prod_counts.index)
        )

        comparison = pd.DataFrame({
            "Reference": ref_counts.reindex(
                categories, fill_value=0
            ),
            "Production": prod_counts.reindex(
                categories, fill_value=0
            )
        })

        comparison.plot(
            kind="bar",
            ax=ax
        )

        ax.set_ylabel("Proportion")
        ax.set_xlabel(selected_feature)

    ax.set_title(f"Reference vs Production: {selected_feature}")
    ax.legend()
    plt.tight_layout()

    st.pyplot(fig)
    plt.close(fig)

    st.caption(
        "KS testing is applied to numerical features only. "
        "PSI is used for both numerical and categorical features. "
        "PSI thresholds are practical monitoring guidelines, "
        "not universal statistical rules."
    )

    #model performance 

    st.header("Model Performance Monitoring")

    performance_path = (
        "data/bank_marketing/performance_results.csv"
    )

    try:
        performance = pd.read_csv(performance_path)

        st.subheader("Reference vs Production Performance")

        metric_columns = [
            "Accuracy",
            "Precision",
            "Recall",
            "F1 Score",
            "ROC AUC"
        ]

        for metric in metric_columns:

            reference_value = performance.loc[
                performance["Dataset"] == "Reference Validation",
                metric
            ].iloc[0]

            production_value = performance.loc[
                performance["Dataset"] == "Production",
                metric
            ].iloc[0]

            st.metric(
                metric,
                f"{production_value:.4f}",
                delta=f"{production_value - reference_value:+.4f}",
                delta_color="inverse"
            )

        st.dataframe(
            performance,
            use_container_width=True,
            hide_index=True
        )

        st.caption(
            "Production metrics use actual production labels. "
            "Reference metrics use a held-out validation set."
        )

    except FileNotFoundError:
        st.warning(
            "Run bank_marketing_performance.py to generate "
            "performance results."
        )
