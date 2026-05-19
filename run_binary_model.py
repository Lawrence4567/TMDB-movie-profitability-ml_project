import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, classification_report
from sklearn.model_selection import train_test_split


def build_feature_matrix(df):
    base_features = [
        "budget", "runtime",
        "release_date_year", "release_date_quarter", "release_date_month",
        "release_date_day", "release_date_day_of_week",
        "release_date_week_of_year", "release_date_day_of_year",
        "release_date_is_month_start", "release_date_is_month_end",
        "release_date_is_quarter_start", "release_date_is_quarter_end",
        "release_date_is_year_start", "release_date_is_year_end",
        "release_date_is_weekend", "release_date_is_weekday",
        "release_date_decade",
        "genre_count", "major_studio_count", "has_major_studio",
        "decade", "season",
        "budget_category", "runtime_category",
        "is_summer_release", "is_holiday_release", "is_weekend_release",
        "cluster",
    ]

    genre_cols = [c for c in df.columns if c.startswith("genres_")]
    company_cols = [c for c in df.columns if c.startswith("production_companies_")]
    feature_cols = base_features + genre_cols + company_cols

    X = df[feature_cols].copy()
    X = pd.get_dummies(
        X,
        columns=["season", "budget_category", "runtime_category"],
        drop_first=True,
    )
    return X


def main():
    df = pd.read_csv("tmdb_clustered.csv")
    X = build_feature_matrix(df)
    y = df["is_profitable"].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    model = RandomForestClassifier(
        n_estimators=300,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    print("Binary Classification: is_profitable")
    print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
    print(f"Weighted F1: {f1_score(y_test, y_pred, average='weighted'):.4f}")
    print(f"ROC-AUC: {roc_auc_score(y_test, y_proba):.4f}")
    print("\nClassification report:")
    print(classification_report(y_test, y_pred))


if __name__ == "__main__":
    main()
