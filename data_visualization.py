from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

DATA_PATH = Path("data/Womens Clothing E-Commerce Reviews.csv")
OUT_DIR = Path("visuals")
OUT_DIR.mkdir(exist_ok=True)
sns.set_theme(style="white", context="notebook", palette="colorblind")


def load_data(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, index_col=0).drop_duplicates().copy()
    df["Review Text"] = df["Review Text"].fillna("")
    for col in ["Division Name", "Department Name", "Class Name"]:
        df[col] = df[col].fillna("Unknown")
    df["Review_Length"] = df["Review Text"].str.len()
    df["Recommendation"] = df["Recommended IND"].map({1: "Recommended", 0: "Not Recommended"})
    df["Age_Group"] = pd.cut(
        df["Age"],
        bins=[17, 25, 35, 45, 55, 65, 105],
        labels=["18-25", "26-35", "36-45", "46-55", "56-65", "66+"],
    )
    return df


def build_charts(df: pd.DataFrame) -> None:
    counts = df["Rating"].value_counts().sort_index()
    pcts = counts / len(df) * 100
    fig, ax = plt.subplots(figsize=(8, 4.8))
    bars = ax.bar(counts.index, pcts, color=sns.color_palette("viridis", 5))
    for bar, p in zip(bars, pcts):
        ax.text(bar.get_x() + bar.get_width() / 2, p + 0.8, f"{p:.1f}%", ha="center", fontweight="bold")
    ax.set_title("Customer Ratings Are Heavily Skewed Toward 4 and 5 Stars", loc="left", fontweight="bold")
    ax.set_xlabel("Star Rating")
    ax.set_ylabel("Share of Reviews (%)")
    sns.despine()
    plt.tight_layout()
    plt.savefig(OUT_DIR / "01_rating_distribution.png", dpi=300)
    plt.close()

    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    sns.kdeplot(data=df, x="Age", hue="Recommendation", fill=True, common_norm=False, alpha=0.35, ax=ax)
    ax.set_title("Customer Age Distribution: Recommended vs Not Recommended", loc="left", fontweight="bold")
    ax.set_xlabel("Customer Age (Years)")
    ax.set_ylabel("Density")
    sns.despine()
    plt.tight_layout()
    plt.savefig(OUT_DIR / "02_age_vs_recommendation.png", dpi=300)
    plt.close()

    dept = (
        df[df["Department Name"] != "Unknown"]
        .groupby("Department Name")["Recommended IND"]
        .mean()
        .mul(100)
        .sort_values()
    )
    fig, ax = plt.subplots(figsize=(8, 4.8))
    bars = ax.barh(dept.index, dept.values, color="#2b6cb0")
    for bar, val in zip(bars, dept.values):
        ax.text(val + 0.8, bar.get_y() + bar.get_height() / 2, f"{val:.1f}%", va="center", fontweight="bold")
    ax.set_xlim(0, 105)
    ax.set_title("Recommendation Rate Exceeds 74% Across All Departments", loc="left", fontweight="bold")
    ax.set_xlabel("Recommendation Rate (%)")
    sns.despine()
    plt.tight_layout()
    plt.savefig(OUT_DIR / "03_department_recommendation_rate.png", dpi=300)
    plt.close()

    piv = df[df["Division Name"] != "Unknown"].pivot_table(
        index="Age_Group", columns="Division Name", values="Rating", aggfunc="mean", observed=False
    )
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.heatmap(piv, annot=True, fmt=".2f", cmap="YlGnBu", linewidths=0.5, ax=ax)
    ax.set_title("Average Star Rating by Age Group and Division", loc="left", fontweight="bold")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "04_rating_by_age_and_division.png", dpi=300)
    plt.close()

    fig, ax = plt.subplots(figsize=(8.5, 5))
    sns.boxplot(
        data=df,
        x="Rating",
        y="Review_Length",
        hue="Rating",
        showfliers=False,
        palette="Set2",
        legend=False,
        ax=ax,
    )
    ax.set_title("Moderate Reviews (2-3 Stars) Tend to Be Slightly Longer", loc="left", fontweight="bold")
    ax.set_xlabel("Star Rating")
    ax.set_ylabel("Review Length (Characters)")
    sns.despine()
    plt.tight_layout()
    plt.savefig(OUT_DIR / "05_review_length_vs_rating.png", dpi=300)
    plt.close()

    top_cls = df["Class Name"].value_counts().head(8).index
    sub = df[df["Class Name"].isin(top_cls)].groupby("Class Name").agg(
        count=("Rating", "size"), mean_rating=("Rating", "mean")
    ).sort_values("count")
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    axes[0].barh(sub.index, sub["count"], color="#3182ce")
    axes[0].set_title("Review Volume (Top 8 Classes)")
    axes[0].set_xlabel("Count")
    axes[1].barh(sub.index, sub["mean_rating"], color="#38a169")
    axes[1].set_title("Average Rating")
    axes[1].set_xlabel("Mean Rating")
    axes[1].set_xlim(3.5, 5.0)
    sns.despine()
    plt.tight_layout()
    plt.savefig(OUT_DIR / "06_top_classes_volume_rating.png", dpi=300)
    plt.close()

    cols = ["Age", "Rating", "Recommended IND", "Positive Feedback Count", "Review_Length"]
    corr = df[cols].corr(method="spearman")
    mask = np.triu(np.ones_like(corr, dtype=bool))
    fig, ax = plt.subplots(figsize=(7.5, 6))
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1, ax=ax)
    ax.set_title("Spearman Correlation Matrix of Numeric Features", loc="left", fontweight="bold")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "07_correlation_matrix.png", dpi=300)
    plt.close()
    print("Saved 7 charts to visuals/")


if __name__ == "__main__":
    build_charts(load_data(DATA_PATH))
