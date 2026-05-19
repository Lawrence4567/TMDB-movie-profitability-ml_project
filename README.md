# Popcorn & Predictions: What Makes a Movie a Hit?

This project uses TMDB movie data to explore what factors are associated with movie profitability and popularity. It combines data preprocessing, feature engineering, supervised learning, and clustering to support business-style decision making for movie studios, investors, and streaming platforms.

## Project Overview

**Business question:** Can we use movie characteristics such as budget, genre, runtime, production company, and release timing to understand or predict movie success?

**Dataset:** TMDB movie metadata, including budget, revenue, genres, popularity, ratings, release dates, runtime, and production companies.

**Main tasks:**

- Clean and prepare raw TMDB data for machine learning.
- Engineer features from release dates, genres, production companies, budget, runtime, and popularity metrics.
- Build supervised learning models to predict profitability.
- Use clustering to group similar movies and identify patterns among movie segments.
- Visualize model results with confusion matrices, ROC curves, feature importance charts, and distribution plots.

## Methods

### 1. Data Preprocessing

The preprocessing workflow handles missing values, outliers, feature type conversion, datetime extraction, and multi-valued columns such as genres and production companies.

Key preprocessing steps:

- Filtered to movies with enough vote activity and valid budget/revenue data.
- Removed unreleased or incomplete records.
- Converted genres and production companies into binary indicator features.
- Extracted release year, month, quarter, day of week, weekend flag, decade, and seasonal indicators.
- Created profitability, popularity, rating, and engagement metrics.

### 2. Supervised Learning

The supervised models use pre-release features where possible, such as budget, runtime, genre, production company, and release timing.

Models included:

- Random Forest Regressor for continuous profitability prediction.
- Random Forest Classifier for profitability category prediction.
- Binary Random Forest Classifier for predicting whether a movie is profitable.

Example binary classification results:

- Accuracy: approximately 0.71
- Weighted F1 score: approximately 0.68
- ROC-AUC: approximately 0.74

### 3. Clustering

The clustering workflow compares several unsupervised learning methods:

- K-Means
- Hierarchical clustering
- DBSCAN
- Gaussian Mixture Model

The project includes helper functions for finding an appropriate number of clusters, comparing models, and explaining cluster profiles.

## Key Files

| File | Purpose |
| --- | --- |
| `tmdb_5000_movies.csv` | Raw TMDB movie metadata |
| `tmdb_5000_credits.csv` | Raw cast and crew metadata |
| `tmdb_clustered.csv` | Processed dataset used for modeling |
| `data_preprocessing_project.py` | Data cleaning and feature engineering helper functions |
| `tmdb_preprocess.py` | Small preprocessing demo script |
| `run_binary_model.py` | Reproducible script for the binary profitability model |
| `clustering_workbook.py` | Clustering helper functions |
| `example_clustering_workflow.py` | Template workflow for clustering experiments |
| `Supervised_Learning_Model.ipynb` | Regression and multi-class classification notebook |
| `Binary_model.ipynb` | Binary profitability classification notebook |
| `PREPROCESSING_SUMMARY.md` | Detailed explanation of preprocessing decisions |
| `*.png` | Model evaluation and visualization outputs |

## How to Run

Create a virtual environment and install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Then open the notebooks:

```bash
jupyter notebook
```

To quickly reproduce the binary classification model from the command line:

```bash
python run_binary_model.py
```

Recommended reading order:

1. `PREPROCESSING_SUMMARY.md`
2. `Supervised_Learning_Model.ipynb`
3. `Binary_model.ipynb`
4. `clustering_workbook.py`

## Results and Visuals

The repository includes several exported result images:

- `confusion_matrix_is_profitable.png`
- `ROC Curve – Binary Profitability Model.png`
- `Top 10 Feature Importances – Binary Model.png`
- `Distribution.png`

These visuals summarize model performance, profitability distribution, and the most influential predictive features.

### Binary Profitability Model

![Confusion Matrix](confusion_matrix_is_profitable.png)

![ROC Curve](<ROC Curve – Binary Profitability Model.png>)

![Top Feature Importances](<Top 10 Feature Importances – Binary Model.png>)

## Notes

This was a course team project. Private course documents and peer assessment files are intentionally excluded from the public repository. The focus of this GitHub version is the reproducible machine learning workflow and the business interpretation of the results.
