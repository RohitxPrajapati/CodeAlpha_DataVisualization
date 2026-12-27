# CodeAlpha_DataVisualization - Data Visualization & Storytelling

CodeAlpha Data Analytics Internship (M1) | Task 3  
Author: Rohit Prajapati (RohitxPrajapati) | B.Tech CSE (Data Science & AI)

## Overview
Seven publication-grade Matplotlib and Seaborn charts exploring the Women's E-Commerce Clothing Reviews dataset (Kaggle: nicapotato/womens-ecommerce-clothing-reviews), designed for clear storytelling and portfolio presentation.

## Charts Generated (visuals/)
1. `01_rating_distribution.png` - Star rating share with percentage labels.
2. `02_age_vs_recommendation.png` - Age distribution by recommendation status.
3. `03_department_recommendation_rate.png` - Ranked recommendation rates by department.
4. `04_rating_by_age_and_division.png` - Mean rating heatmap across age group and division.
5. `05_review_length_vs_rating.png` - Review length boxplot by star rating.
6. `06_top_classes_volume_rating.png` - Dual-panel top 10 clothing classes by volume and mean rating.
7. `07_correlation_matrix.png` - Lower-triangle numeric feature correlation matrix.

## How to Run
1. Place `Womens Clothing E-Commerce Reviews.csv` in `data/`.
2. Run: `pip install -r requirements.txt` and `python data_visualization.py`.

Optional BI extension: Import `data/cleaned_reviews.csv` from `CodeAlpha_EDA` into Tableau Public or Power BI for an interactive dashboard.
