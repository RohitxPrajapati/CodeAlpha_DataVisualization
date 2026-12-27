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
    sns.kdeplot(data=df, x="Age", hue="Recommended IND", fill=True, common_norm=False, alpha=0.35, ax=ax)
    ax.set_title("Customer Age Distribution: Recommended vs Not Recommended", loc="left", fontweight="bold")
    sns.despine()
    plt.tight_layout()
    plt.savefig(OUT_DIR / "02_age_vs_recommendation.png", dpi=300)
    plt.close()

    dept = df[df["Department Name"] != "Unknown"].groupby("Department Name")["Recommended IND"].mean().mul(100).sort_values()
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    bars = ax.barh(dept.index, dept.values, color="#2b6cb0")
    for bar, val in zip(bars, dept.values):
        ax.text(val + 0.5, bar.get_y() + bar.get_height() / 2, f"{val:.1f}%", va="center", fontweight="bold")
    ax.set_xlim(0, 105)
    ax.set_title("Recommendation Rate Across Product Departments", loc="left", fontweight="bold")
    ax.set_xlabel("Recommended Reviews (%)")
    sns.despine()
    plt.tight_layout()
    plt.savefig(OUT_DIR / "03_department_recommendation_rate.png", dpi=300)
    plt.close()

    pivot = df[df["Division Name"] != "Unknown"].pivot_table(
        index="Age_Group", columns="Division Name", values="Rating", aggfunc="mean", observed=False
    )
    fig, ax = plt.subplots(figsize=(7.5, 5))
    sns.heatmap(pivot, annot=True, fmt=".2f", cmap="YlGnBu", linewidths=0.5, ax=ax)
    ax.set_title("Average Rating by Age Group and Division", loc="left", fontweight="bold")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "04_rating_by_age_and_division.png", dpi=300)
    plt.close()

    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    sns.boxplot(data=df, x="Rating", y="Review_Length", showfliers=False, palette="Set2", ax=ax)
    ax.set_title("How Review Length Varies Across Star Ratings", loc="left", fontweight="bold")
    sns.despine()
    plt.tight_layout()
    plt.savefig(OUT_DIR / "05_review_length_vs_rating.png", dpi=300)
    plt.close()

    top_cls = df[df["Class Name"] != "Unknown"].groupby("Class Name").agg(
        count=("Rating", "count"), mean_rating=("Rating", "mean")
    ).sort_values("count", ascending=False).head(10).sort_values("count")
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2), sharey=True)
    axes[0].barh(top_cls.index, top_cls["count"], color="#3182ce")
    axes[0].set_title("Review Volume (Top 10 Classes)")
    axes[1].barh(top_cls.index, top_cls["mean_rating"], color="#38a169")
    axes[1].set_xlim(3.5, 5.0)
    axes[1].set_title("Average Star Rating")
    for ax in axes:
        sns.despine(ax=ax)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "06_top_classes_volume_rating.png", dpi=300)
    plt.close()

    num_cols = ["Age", "Rating", "Recommended IND", "Positive Feedback Count", "Review_Length"]
    corr = df[num_cols].corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1, ax=ax)
    ax.set_title("Feature Correlation Matrix", loc="left", fontweight="bold")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "07_correlation_matrix.png", dpi=300)
    plt.close()
    print(f"Saved 7 charts to {OUT_DIR.resolve()}")


if __name__ == "__main__":
    build_charts(load_data(DATA_PATH))
