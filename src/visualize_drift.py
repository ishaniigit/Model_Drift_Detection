
import pandas as pd
import matplotlib.pyplot as plt

# Load reference and production data
reference = pd.read_csv(
    "data/reference/reference_data.csv"
)

production = pd.read_csv(
    "data/production/production_data.csv"
)

# Features to visualize
features = reference.columns

# Create one histogram comparison per feature
for feature in features:

    plt.figure(figsize=(8, 5))

    plt.hist(
        reference[feature],
        bins=30,
        alpha=0.5,
        label="Reference Data",
        density=True
    )

    plt.hist(
        production[feature],
        bins=30,
        alpha=0.5,
        label="Production Data",
        density=True
    )

    plt.title(f"Distribution Comparison: {feature}")
    plt.xlabel(feature)
    plt.ylabel("Density")
    plt.legend()
    plt.grid(alpha=0.2)

    plt.tight_layout()

    # Save each plot
    plt.savefig(
        f"data/production/{feature}_drift.png"
    )

    plt.show()
    plt.close()

print("All drift visualizations generated successfully!")
