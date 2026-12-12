
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="ML Model Monitoring",
    layout="wide"
)


# --------------------------------------------------
# CUSTOM STYLING
# --------------------------------------------------

st.markdown("""
<style>

/* Main background */
.stApp {
    background-color: #F5F7FB;
}

/* Page spacing */
.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
}

/* KPI cards */
[data-testid="stMetric"] {
    background-color: white;
    border: 1px solid #E4E9F2;
    padding: 18px;
    border-radius: 12px;
    box-shadow: 0 2px 8px rgba(20, 40, 80, 0.04);
}

[data-testid="stMetricLabel"] {
    color: #64748B !important;
    font-size: 14px;
}

[data-testid="stMetricValue"] {
    color: #172B4D !important;
    font-weight: 700;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background-color: #172B4D;
}

[data-testid="stSidebar"] * {
    color: white;
}

/* Data tables */
div[data-testid="stDataFrame"] {
    border: 1px solid #E4E9F2;
    border-radius: 10px;
    overflow: hidden;
}

/* Dashboard header */
.dashboard-header {
    background: linear-gradient(110deg, #172B4D, #244C7A);
    padding: 28px 32px;
    border-radius: 14px;
    margin-bottom: 25px;
}

.dashboard-header h1 {
    color: #FFFFFF !important;
    margin: 0;
    font-size: 30px;
    font-weight: 700;
}

.dashboard-header p {
    color: #D5E3F5 !important;
    margin-top: 8px;
    margin-bottom: 0;
    font-size: 14px;
}

/* Section descriptions */
.section-caption {
    color: #64748B !important;
    font-size: 14px;
    margin-top: -5px;
    margin-bottom: 18px;

}


/* FORCE ALL DASHBOARD HEADINGS TO BE VISIBLE */

.stApp h1,
.stApp h2,
.stApp h3,
.stApp h4,
[data-testid="stMarkdownContainer"] h1,
[data-testid="stMarkdownContainer"] h2,
[data-testid="stMarkdownContainer"] h3 {
    color: #172B4D !important;
    opacity: 1 !important;
    visibility: visible !important;
}

/* Keep main banner heading white */
.dashboard-header h1 {
    color: #FFFFFF !important;
}

/* Subsection headings */
[data-testid="stMarkdownContainer"] h3 {
    color: #244C7A !important;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# CUSTOM HEADING FUNCTIONS
# --------------------------------------------------

def section_title(text):
    st.markdown(f"## {text}")


def subsection_title(text):
    st.markdown(f"### {text}")


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

@st.cache_data
def load_data():

    drift = pd.read_csv(
        "data/production/unified_drift_report.csv"
    )

    performance = pd.read_csv(
        "data/production/performance_results.csv"
    )

    reference = pd.read_csv(
        "data/reference/reference_data.csv"
    )

    production = pd.read_csv(
        "data/production/production_data.csv"
    )

    return drift, performance, reference, production


drift, performance, reference, production = load_data()


# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.markdown("""
<div class="dashboard-header">
    <h1>ML Model Monitoring Platform</h1>
    <p>
        Monitor feature distribution shifts, data quality
        and model performance across reference and
        simulated production data.
    </p>
</div>
""", unsafe_allow_html=True)


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

st.sidebar.markdown("## MONITORING")
st.sidebar.markdown("---")

st.sidebar.success("Monitoring data loaded")

st.sidebar.markdown("### Dataset Information")

st.sidebar.write(
    "Reference records:",
    len(reference)
)

st.sidebar.write(
    "Production records:",
    len(production)
)

st.sidebar.markdown("---")

st.sidebar.caption("ML Model Monitoring Platform")
st.sidebar.caption("California Housing Dataset")


# --------------------------------------------------
# MONITORING OVERVIEW
# --------------------------------------------------

section_title("Monitoring Overview")

st.markdown(
    '<p class="section-caption">'
    'A high-level view of the current monitoring results.'
    '</p>',
    unsafe_allow_html=True
)

drift_count = int(
    drift["KS Drift Detected"].sum()
)

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric(
        "Features Monitored",
        len(drift)
    )

with col2:
    st.metric(
        "Features with Drift",
        drift_count,
        delta=f"{drift_count} detected",
        delta_color="off"
    )

with col3:
    st.metric(
        "Stable Features",
        len(drift) - drift_count
    )

with col4:
    st.metric(
        "Production Records",
        f"{len(production):,}"
    )

st.divider()


# --------------------------------------------------
# DATA QUALITY MONITORING
# --------------------------------------------------

section_title("Data Quality Monitoring")

st.markdown(
    '<p class="section-caption">'
    'Checks for missing values, duplicates, infinite values '
    'and schema consistency.'
    '</p>',
    unsafe_allow_html=True
)

# Schema validation
missing_columns = (
    set(reference.columns) - set(production.columns)
)

extra_columns = (
    set(production.columns) - set(reference.columns)
)

schema_ok = (
    len(missing_columns) == 0
    and len(extra_columns) == 0
)

# Missing values
production_missing = int(
    production.isnull().sum().sum()
)

# Duplicate records
reference_duplicates = int(
    reference.duplicated().sum()
)

production_duplicates = int(
    production.duplicated().sum()
)

# Infinite values
production_infinite = int(
    np.isinf(
        production.select_dtypes(include=np.number)
    ).sum().sum()
)

# Quality metric cards
q1, q2, q3, q4 = st.columns(4)

with q1:
    st.metric(
        "Missing Values",
        production_missing
    )

with q2:
    st.metric(
        "Duplicate Records",
        production_duplicates
    )

with q3:
    st.metric(
        "Infinite Values",
        production_infinite
    )

with q4:
    st.metric(
        "Schema Validation",
        "Passed" if schema_ok else "Failed"
    )

# Quality status
if (
    production_missing > 0
    or production_infinite > 0
    or not schema_ok
):

    st.warning(
        "Potential data quality issues detected. "
        "Investigate before using production data."
    )

else:

    st.success(
        "No missing values, infinite values or "
        "schema mismatches detected."
    )

st.caption(
    f"Reference duplicates: {reference_duplicates} | "
    f"Production duplicates: {production_duplicates}. "
    "Duplicates are expected because the synthetic "
    "simulator samples with replacement."
)

st.divider()


# --------------------------------------------------
# DATA DRIFT DETECTION
# --------------------------------------------------

section_title("Data Drift Detection")

st.markdown(
    '<p class="section-caption">'
    'Identify changes in feature distributions using '
    'KS testing and Population Stability Index.'
    '</p>',
    unsafe_allow_html=True
)

subsection_title("Unified Drift Report")

display_drift = drift.copy()

# Format p-values
for column in [
    "KS P-value",
    "KS Adjusted P-value"
]:

    if column in display_drift.columns:

        display_drift[column] = (
            display_drift[column].apply(
                lambda x: f"{x:.2e}"
            )
        )

st.dataframe(
    display_drift,
    use_container_width=True,
    hide_index=True
)


# PSI chart
subsection_title("Population Stability Index")

fig, ax = plt.subplots(figsize=(11, 4))

ax.bar(
    drift["Feature"],
    drift["PSI Score"],
    width=0.6
)

ax.axhline(
    y=0.10,
    linestyle="--",
    linewidth=1.5,
    label="Moderate change (0.10)"
)

ax.axhline(
    y=0.25,
    linestyle="--",
    linewidth=1.5,
    label="Significant change (0.25)"
)

ax.set_ylabel("PSI Score")
ax.set_title("Feature-wise Distribution Shift")

ax.tick_params(
    axis="x",
    rotation=25
)

ax.legend(frameon=False)

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

fig.tight_layout()

st.pyplot(fig)
plt.close(fig)

st.caption(
    "PSI interpretation: below 0.10 = little change; "
    "0.10–0.25 = moderate change; "
    "0.25 or above = significant change. "
    "These are commonly used heuristics."
)

st.divider()


# --------------------------------------------------
# FEATURE DISTRIBUTION ANALYSIS
# --------------------------------------------------

section_title("Feature Distribution Analysis")

st.markdown(
    '<p class="section-caption">'
    'Compare reference and production distributions '
    'for individual features.'
    '</p>',
    unsafe_allow_html=True
)

selected_feature = st.selectbox(
    "Choose a feature to investigate",
    reference.columns
)

fig, ax = plt.subplots(figsize=(10, 4))

ax.hist(
    reference[selected_feature],
    bins=30,
    alpha=0.55,
    density=True,
    label="Reference"
)

ax.hist(
    production[selected_feature],
    bins=30,
    alpha=0.55,
    density=True,
    label="Production"
)

ax.set_title(
    f"Distribution Comparison: {selected_feature}"
)

ax.set_xlabel(selected_feature)
ax.set_ylabel("Density")

ax.legend(frameon=False)

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

fig.tight_layout()

st.pyplot(fig)
plt.close(fig)


# --------------------------------------------------
# MODEL PERFORMANCE MONITORING
# --------------------------------------------------

st.divider()

section_title("Model Performance Monitoring")

st.markdown(
    '<p class="section-caption">'
    'Compare baseline and simulated production performance.'
    '</p>',
    unsafe_allow_html=True
)

st.info(
    "Production performance uses proxy labels from the "
    "synthetic drift experiment, not actual ground-truth "
    "production labels."
)

st.dataframe(
    performance,
    use_container_width=True,
    hide_index=True
)

# Extract performance metrics
mae = performance.loc[
    performance["Metric"] == "MAE"
].iloc[0]

rmse = performance.loc[
    performance["Metric"] == "RMSE"
].iloc[0]

r2 = performance.loc[
    performance["Metric"] == "R2"
].iloc[0]


# Performance metric cards
p1, p2, p3 = st.columns(3)

with p1:
    st.metric(
        "Production MAE",
        f'{mae["Production Performance"]:.4f}',
        f'{mae["Change"]:+.4f}',
        delta_color="inverse"
    )

with p2:
    st.metric(
        "Production RMSE",
        f'{rmse["Production Performance"]:.4f}',
        f'{rmse["Change"]:+.4f}',
        delta_color="inverse"
    )

with p3:
    st.metric(
        "Production R²",
        f'{r2["Production Performance"]:.4f}',
        f'{r2["Change"]:+.4f}',
        delta_color="normal"
    )


# --------------------------------------------------
# MONITORING SUMMARY
# --------------------------------------------------

st.divider()

section_title("Monitoring Summary")

if drift_count > 0:

    st.warning(
        f"Distribution changes detected in {drift_count} "
        "features. Further investigation is recommended."
    )

else:

    st.success(
        "No feature drift detected."
    )

st.info(
    "This platform uses simulated production data. "
    "Performance results are illustrative because production "
    "labels are proxy labels rather than genuine ground truth."
)


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.markdown("---")

st.caption(
    "ML Model Monitoring & Drift Detection Platform | "
    "Python • Scikit-learn • Pandas • SciPy • Streamlit"
)
