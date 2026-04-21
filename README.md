# Voyage - Travel Recommendation System

A data-driven travel recommendation system using **K-Means Clustering** and **K-Nearest Neighbors (KNN)**, built as a course project for Data Science and Algorithms (DSA).

## Overview

Given user preferences (category, country, minimum rating, accommodation), the system recommends the top-5 most similar travel destinations from a curated dataset of **1,311 locations across 23 countries**.

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Run the Jupyter notebooks in order
jupyter notebook notebooks/01_EDA.ipynb
jupyter notebook notebooks/02_Preprocessing_and_Clustering.ipynb
jupyter notebook notebooks/03_Recommendation_and_Evaluation.ipynb

# Launch the interactive web app
streamlit run app.py

# (Optional) Pre-fetch all destination images for faster loading
python prewarm_images.py
```

## Project Structure

```
├── app.py              # Streamlit web application
├── image_fetch.py      # Multi-source image resolution with caching
├── precompute_geo.py   # Batch geocoding (Nominatim)
├── prewarm_images.py   # Offline image pre-fetcher
├── requirements.txt    # Python dependencies
├── data/
│   ├── tourism_dataset.csv       # Original dataset (1,311 destinations)
│   └── tourism_clustered.csv     # Processed dataset with clusters & coordinates
├── models/
│   ├── kmeans_model.pkl          # Trained K-Means model
│   ├── scaler.pkl                # StandardScaler
│   ├── label_encoders.pkl        # Label encoders for category/country
│   └── pca.pkl                   # PCA model for visualization
├── notebooks/
│   ├── 01_EDA.ipynb              # Exploratory Data Analysis
│   ├── 02_Preprocessing_and_Clustering.ipynb  # Preprocessing & K-Means
│   └── 03_Recommendation_and_Evaluation.ipynb  # KNN & Evaluation
└── outputs/                       # Generated visualization PNGs
```

## Algorithms

| Algorithm | Role | Course Topic |
|-----------|------|-------------|
| K-Means Clustering | Groups destinations into clusters | 5.3.8 Clustering |
| KNN (K-Nearest Neighbors) | Finds similar destinations by feature distance | 5.1.2 Metric-based Models |
| PCA | Dimensionality reduction for cluster visualization | 5.1.7 Performance Analysis |
| Cosine Similarity | Measures recommendation relevance | 5.1.2 Metric-based Models |

### Feature Pipeline

1. **Label Encoding** for Category and Country
2. **Log Transform** for Visitors and Revenue (heavy-tailed)
3. **StandardScaler** normalization
4. **6 features**: Category_Enc, Country_Enc, log(Visitors), Rating, log(Revenue), Accommodation_Enc

## Evaluation

### Clustering Metrics
- **Silhouette Score**: 0.7302 (> 0.5 = strong separation)
- **Davies-Bouldin Index**: 0.6358 (< 1.0 = compact clusters)
- **Calinski-Harabasz Index**: 414.3

### Recommendation Metrics
- **Coverage**: 100% (all category-country combinations return results)
- **Cosine Similarity**: measures relevance of recommendations vs query
- **Diversity & Novelty**: recommendation quality beyond accuracy

### Baseline Comparison
KNN recommendations are compared against Random and Popularity-based baselines across cosine similarity, diversity, novelty, and average rating.
