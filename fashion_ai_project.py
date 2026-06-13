# fashion_ai_project.py
# AI 2010 Final Project: U.S.-Focused Fashion Retail Analysis
# This script analyzes only real files in your data folder.
# It does NOT create fake rows, fake scores, fake trends, or fake results.

from pathlib import Path
from collections import Counter
import re
import gzip
import json

import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# Folder paths
# ============================================================

INPUT_DIR = Path("data")
OUTPUT_DIR = Path("outputs")


# ============================================================
# Setup and helper functions
# ============================================================

def make_output_folder():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def clean_column_name(name):
    name = str(name).strip().lower()
    name = re.sub(r"[^a-z0-9]+", "_", name)
    name = re.sub(r"_+", "_", name)
    return name.strip("_")


def clean_all_columns(df):
    df = df.copy()
    df.columns = [clean_column_name(c) for c in df.columns]
    return df


def safe_read_csv(path):
    try:
        df = pd.read_csv(path)
        df = clean_all_columns(df)
        print(f"Loaded {path.name}: {df.shape[0]} rows, {df.shape[1]} columns")
        return df
    except Exception as e:
        print(f"Could not read {path.name}: {e}")
        return pd.DataFrame()


def safe_read_json_gz(path):
    """
    Reads compressed .json.gz files like Rent the Runway and ModCloth.
    VS Code cannot open these normally, but Python can read them.
    """
    if not path.exists():
        print(f"Missing file: {path.name}")
        return pd.DataFrame()

    try:
        df = pd.read_json(path, lines=True, compression="gzip")
        df = clean_all_columns(df)
        print(f"Loaded {path.name}: {df.shape[0]} rows, {df.shape[1]} columns")
        return df
    except Exception as e:
        print(f"pandas could not read {path.name}: {e}")
        print("Trying manual gzip/json reader...")

    rows = []

    try:
        with gzip.open(path, "rt", encoding="utf-8", errors="replace") as file:
            for line in file:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))

        df = pd.DataFrame(rows)
        df = clean_all_columns(df)
        print(f"Loaded {path.name}: {df.shape[0]} rows, {df.shape[1]} columns")
        return df

    except Exception as e:
        print(f"Could not read {path.name}: {e}")
        return pd.DataFrame()


def save_bar_chart(series, title, xlabel, ylabel, filename, top_n=15):
    """
    Saves a bar chart from a pandas Series.
    Does not invent any values.
    """
    if series is None:
        print(f"Skipped chart because data is None: {filename}")
        return

    series = series.dropna()
    series = series[series.index.astype(str).str.strip() != ""]

    if series.empty:
        print(f"Skipped chart because there was no data: {filename}")
        return

    series = series.head(top_n)

    plt.figure(figsize=(10, 6))
    series.plot(kind="bar")
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / filename, dpi=200)
    plt.close()

    print(f"Created chart: {filename}")


def save_histogram(series, title, xlabel, ylabel, filename, bins=10):
    series = pd.to_numeric(series, errors="coerce").dropna()

    if series.empty:
        print(f"Skipped histogram because there was no numeric data: {filename}")
        return

    plt.figure(figsize=(10, 6))
    series.plot(kind="hist", bins=bins)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / filename, dpi=200)
    plt.close()

    print(f"Created chart: {filename}")


def save_grouped_bar(df, title, xlabel, ylabel, filename):
    if df is None or df.empty:
        print(f"Skipped grouped bar chart because data is empty: {filename}")
        return

    plt.figure(figsize=(11, 6))
    df.plot(kind="bar", ax=plt.gca())
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / filename, dpi=200)
    plt.close()

    print(f"Created chart: {filename}")


def write_text_file(filename, lines):
    path = OUTPUT_DIR / filename
    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Created text file: {filename}")


def get_existing_columns(df, possible_columns):
    return [col for col in possible_columns if col in df.columns]


def safe_value_counts(df, column):
    if df.empty or column not in df.columns:
        return pd.Series(dtype="int64")

    return (
        df[column]
        .dropna()
        .astype(str)
        .str.strip()
        .replace("", pd.NA)
        .dropna()
        .value_counts()
    )


def save_counts(df, column, output_csv, chart_title, chart_filename, top_n=15):
    counts = safe_value_counts(df, column)

    if counts.empty:
        print(f"No usable values found for column: {column}")
        return counts

    counts.to_csv(OUTPUT_DIR / output_csv, header=["count"])

    save_bar_chart(
        counts,
        chart_title,
        column.replace("_", " ").title(),
        "Count",
        chart_filename,
        top_n=top_n
    )

    return counts


def clean_text_series(series):
    return (
        series
        .dropna()
        .astype(str)
        .str.lower()
        .str.replace(r"[^a-z\s]", " ", regex=True)
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )


def get_common_words(series, top_n=25):
    stopwords = {
        "the", "and", "for", "with", "this", "that", "was", "were", "are", "but",
        "not", "you", "have", "had", "too", "very", "just", "like", "from", "they",
        "them", "will", "would", "could", "should", "when", "what", "how", "why",
        "can", "all", "out", "has", "she", "her", "him", "his", "our", "your",
        "its", "it", "is", "in", "on", "of", "to", "a", "i", "my", "me", "as",
        "at", "be", "so", "if", "or", "an", "we", "do", "did"
    }

    words = []

    for text in clean_text_series(series):
        words.extend([w for w in text.split() if len(w) > 2 and w not in stopwords])

    return pd.Series(Counter(words)).sort_values(ascending=False).head(top_n)


def calculate_top_concentration(counts):
    """
    Calculates basic benchmark percentages from real category counts.
    """
    if counts is None or counts.empty:
        return {}

    total = counts.sum()
    top_3 = counts.head(3).sum()
    top_5 = counts.head(5).sum()

    return {
        "total_count": int(total),
        "unique_values": int(len(counts)),
        "top_3_count": int(top_3),
        "top_3_percentage": round((top_3 / total) * 100, 2) if total else None,
        "top_5_count": int(top_5),
        "top_5_percentage": round((top_5 / total) * 100, 2) if total else None
    }


# ============================================================
# Dataset 1: images.csv
# ============================================================

def analyze_images_csv():
    """
    Handles the alexeygrigorev clothing dataset images.csv.
    Expected columns are usually:
    image, sender_id, label, kids
    But this function also accepts image_id.
    """
    path = INPUT_DIR / "images.csv"

    if not path.exists():
        print("No images.csv found.")
        return None

    df = safe_read_csv(path)

    if df.empty:
        return None

    # Rename image column if needed.
    if "image" in df.columns and "image_id" not in df.columns:
        df = df.rename(columns={"image": "image_id"})

    required = ["label"]

    for col in required:
        if col not in df.columns:
            print(f"images.csv is missing required column: {col}")
            return None

    df["label"] = df["label"].astype(str).str.strip()

    if "kids" in df.columns:
        df["kids"] = df["kids"].astype(str).str.strip()

    df.to_csv(OUTPUT_DIR / "clean_images_dataset.csv", index=False)

    label_counts = save_counts(
        df,
        "label",
        "images_category_counts.csv",
        "Clothing Dataset: Category Counts",
        "images_category_counts.png",
        top_n=20
    )

    kids_counts = pd.Series(dtype="int64")

    if "kids" in df.columns:
        kids_counts = save_counts(
            df,
            "kids",
            "images_kids_counts.csv",
            "Clothing Dataset: Kids vs Non-Kids Items",
            "images_kids_counts.png",
            top_n=10
        )

        category_by_kids = pd.crosstab(df["label"], df["kids"])
        category_by_kids.to_csv(OUTPUT_DIR / "images_category_by_kids.csv")

        save_grouped_bar(
            category_by_kids.head(15),
            "Clothing Categories by Kids Status",
            "Clothing Category",
            "Number of Items",
            "images_category_by_kids.png"
        )

    benchmark = calculate_top_concentration(label_counts)

    return {
        "rows": len(df),
        "columns": len(df.columns),
        "unique_categories": df["label"].nunique(),
        "top_category": label_counts.index[0] if not label_counts.empty else "N/A",
        "top_category_count": int(label_counts.iloc[0]) if not label_counts.empty else 0,
        "top_3_category_percentage": benchmark.get("top_3_percentage")
    }


# ============================================================
# Dataset 2: googleClothingDataset.csv
# ============================================================

def analyze_google_clothing_dataset():
    """
    Flexible analysis for googleClothingDataset.csv.
    Since this dataset can have different column names depending on source,
    the script analyzes useful text/category columns that actually exist.
    """
    path = INPUT_DIR / "googleClothingDataset.csv"

    if not path.exists():
        print("No googleClothingDataset.csv found.")
        return None

    df = safe_read_csv(path)

    if df.empty:
        return None

    df.to_csv(OUTPUT_DIR / "clean_google_clothing_dataset.csv", index=False)

    print("googleClothingDataset.csv columns:")
    print(df.columns.tolist())

    possible_category_columns = [
        "label", "category", "class", "product_type", "product_type_name",
        "pattern", "clothing_type", "type", "sub_category", "article_type"
    ]

    usable_category_columns = get_existing_columns(df, possible_category_columns)

    results = {
        "rows": len(df),
        "columns": len(df.columns),
        "analyzed_columns": []
    }

    for col in usable_category_columns:
        counts = save_counts(
            df,
            col,
            f"google_clothing_{col}_counts.csv",
            f"Google Clothing Dataset: {col.replace('_', ' ').title()} Counts",
            f"google_clothing_{col}_counts.png",
            top_n=20
        )

        if not counts.empty:
            results["analyzed_columns"].append(col)

    # Also analyze the first few text columns if no obvious category column exists.
    if not usable_category_columns:
        object_cols = df.select_dtypes(include=["object"]).columns.tolist()

        for col in object_cols[:3]:
            counts = save_counts(
                df,
                col,
                f"google_clothing_{col}_counts.csv",
                f"Google Clothing Dataset: {col.replace('_', ' ').title()} Counts",
                f"google_clothing_{col}_counts.png",
                top_n=20
            )

            if not counts.empty:
                results["analyzed_columns"].append(col)

    return results


# ============================================================
# Dataset 3: womens_clothing_reviews.csv
# ============================================================

def analyze_womens_clothing_reviews():
    """
    Handles Women's E-Commerce Clothing Reviews CSV.
    Common columns after cleaning:
    clothing_id, age, title, review_text, rating, recommended_ind,
    positive_feedback_count, division_name, department_name, class_name
    """
    path = INPUT_DIR / "womens_clothing_reviews.csv"

    if not path.exists():
        print("No womens_clothing_reviews.csv found.")
        return None

    df = safe_read_csv(path)

    if df.empty:
        return None

    df.to_csv(OUTPUT_DIR / "clean_womens_clothing_reviews.csv", index=False)

    print("womens_clothing_reviews.csv columns:")
    print(df.columns.tolist())

    results = {
        "rows": len(df),
        "columns": len(df.columns)
    }

    # Rating analysis
    if "rating" in df.columns:
        df["rating"] = pd.to_numeric(df["rating"], errors="coerce")

        rating_counts = df["rating"].value_counts().sort_index()
        rating_counts.to_csv(OUTPUT_DIR / "womens_rating_counts.csv", header=["count"])

        save_bar_chart(
            rating_counts,
            "Women's Clothing Reviews: Rating Distribution",
            "Rating",
            "Number of Reviews",
            "womens_rating_distribution.png",
            top_n=10
        )

        results["average_rating"] = round(df["rating"].mean(), 2)

    # Recommendation analysis
    if "recommended_ind" in df.columns:
        recommendation_counts = df["recommended_ind"].value_counts().sort_index()
        recommendation_counts.to_csv(OUTPUT_DIR / "womens_recommendation_counts.csv", header=["count"])

        save_bar_chart(
            recommendation_counts,
            "Women's Clothing Reviews: Recommended vs Not Recommended",
            "Recommended Indicator",
            "Number of Reviews",
            "womens_recommendation_counts.png",
            top_n=10
        )

        valid_recs = pd.to_numeric(df["recommended_ind"], errors="coerce").dropna()
        if not valid_recs.empty:
            results["recommendation_rate_percentage"] = round(valid_recs.mean() * 100, 2)

    # Department and class analysis
    if "department_name" in df.columns:
        department_counts = save_counts(
            df,
            "department_name",
            "womens_department_counts.csv",
            "Women's Clothing Reviews: Department Counts",
            "womens_department_counts.png",
            top_n=15
        )
        results["unique_departments"] = df["department_name"].nunique()

    if "class_name" in df.columns:
        class_counts = save_counts(
            df,
            "class_name",
            "womens_class_counts.csv",
            "Women's Clothing Reviews: Product Class Counts",
            "womens_class_counts.png",
            top_n=20
        )
        results["unique_classes"] = df["class_name"].nunique()

    # Average rating by class
    if "class_name" in df.columns and "rating" in df.columns:
        class_rating = (
            df.dropna(subset=["class_name", "rating"])
            .groupby("class_name")["rating"]
            .mean()
            .sort_values(ascending=False)
        )

        class_rating.to_csv(OUTPUT_DIR / "womens_average_rating_by_class.csv", header=["average_rating"])

        save_bar_chart(
            class_rating,
            "Women's Clothing Reviews: Average Rating by Class",
            "Class Name",
            "Average Rating",
            "womens_average_rating_by_class.png",
            top_n=20
        )

    # Age distribution
    if "age" in df.columns:
        df["age"] = pd.to_numeric(df["age"], errors="coerce")

        save_histogram(
            df["age"],
            "Women's Clothing Reviews: Customer Age Distribution",
            "Age",
            "Number of Reviews",
            "womens_age_distribution.png",
            bins=20
        )

        results["average_age"] = round(df["age"].mean(), 2)

    # Common review words
    if "review_text" in df.columns:
        word_counts = get_common_words(df["review_text"], top_n=30)
        word_counts.to_csv(OUTPUT_DIR / "womens_common_review_words.csv", header=["count"])

        save_bar_chart(
            word_counts,
            "Women's Clothing Reviews: Common Review Words",
            "Word",
            "Count",
            "womens_common_review_words.png",
            top_n=20
        )

    # Optional simple AI/ML benchmark
    ml_results = run_recommendation_prediction_model(df)

    if ml_results is not None:
        results.update(ml_results)

    return results


# ============================================================
# Optional AI/ML benchmark for Women's Reviews
# ============================================================

def run_recommendation_prediction_model(df):
    """
    This is the applied AI component.
    It trains a simple text classification model using real review text
    to predict whether a product was recommended.

    If scikit-learn is not installed, it skips this section.
    """

    if "review_text" not in df.columns or "recommended_ind" not in df.columns:
        print("Skipping ML model because review_text or recommended_ind is missing.")
        return None

    model_df = df[["review_text", "recommended_ind"]].dropna().copy()

    model_df["review_text"] = model_df["review_text"].astype(str)
    model_df["recommended_ind"] = pd.to_numeric(model_df["recommended_ind"], errors="coerce")
    model_df = model_df.dropna(subset=["recommended_ind"])

    model_df["recommended_ind"] = model_df["recommended_ind"].astype(int)

    if model_df["recommended_ind"].nunique() < 2:
        print("Skipping ML model because target column has fewer than 2 classes.")
        return None

    try:
        from sklearn.model_selection import train_test_split
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import Pipeline
        from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
    except Exception:
        print("scikit-learn is not installed. Skipping ML model.")
        print("To enable ML model, run: pip install scikit-learn")
        return None

    X = model_df["review_text"]
    y = model_df["recommended_ind"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        random_state=42,
        stratify=y
    )

    baseline_prediction = y_train.mode()[0]
    baseline_accuracy = accuracy_score(y_test, [baseline_prediction] * len(y_test))

    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(stop_words="english", max_features=5000)),
        ("model", LogisticRegression(max_iter=1000))
    ])

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)
    model_accuracy = accuracy_score(y_test, predictions)

    improvement = model_accuracy - baseline_accuracy

    report = classification_report(y_test, predictions)
    matrix = confusion_matrix(y_test, predictions)

    # Save ML results
    ml_summary = pd.DataFrame({
        "metric": [
            "test_rows",
            "baseline_accuracy",
            "model_accuracy",
            "accuracy_improvement"
        ],
        "value": [
            len(y_test),
            round(baseline_accuracy, 4),
            round(model_accuracy, 4),
            round(improvement, 4)
        ]
    })

    ml_summary.to_csv(OUTPUT_DIR / "ml_recommendation_model_summary.csv", index=False)

    with open(OUTPUT_DIR / "ml_classification_report.txt", "w", encoding="utf-8") as file:
        file.write("Classification Report\n")
        file.write("=====================\n\n")
        file.write(report)
        file.write("\n\nConfusion Matrix\n")
        file.write("================\n")
        file.write(str(matrix))

    print("Created ML benchmark: ml_recommendation_model_summary.csv")
    print("Created ML report: ml_classification_report.txt")

    return {
        "ml_test_rows": len(y_test),
        "ml_baseline_accuracy": round(baseline_accuracy, 4),
        "ml_model_accuracy": round(model_accuracy, 4),
        "ml_accuracy_improvement": round(improvement, 4)
    }


# ============================================================
# Dataset 4: Rent the Runway
# ============================================================

def analyze_rent_the_runway():
    path = INPUT_DIR / "renttherunway_final_data.json.gz"

    if not path.exists():
        print("No renttherunway_final_data.json.gz found.")
        return None

    df = safe_read_json_gz(path)

    if df.empty:
        return None

    df.to_csv(OUTPUT_DIR / "clean_renttherunway.csv", index=False)

    print("Rent the Runway columns:")
    print(df.columns.tolist())

    results = {
        "rows": len(df),
        "columns": len(df.columns)
    }

    # Category analysis
    if "category" in df.columns:
        category_counts = save_counts(
            df,
            "category",
            "rtr_category_counts.csv",
            "Rent the Runway: Category Counts",
            "rtr_category_counts.png",
            top_n=20
        )

        benchmark = calculate_top_concentration(category_counts)
        results["unique_categories"] = df["category"].nunique()
        results["top_3_category_percentage"] = benchmark.get("top_3_percentage")

    # Fit analysis
    if "fit" in df.columns:
        fit_counts = save_counts(
            df,
            "fit",
            "rtr_fit_counts.csv",
            "Rent the Runway: Fit Feedback Counts",
            "rtr_fit_counts.png",
            top_n=10
        )

        total_fit = fit_counts.sum() if not fit_counts.empty else 0
        non_fit_count = fit_counts.drop(labels=["fit"], errors="ignore").sum() if not fit_counts.empty else 0

        if total_fit:
            results["fit_issue_rate_percentage"] = round((non_fit_count / total_fit) * 100, 2)

    # Rating analysis
    if "rating" in df.columns:
        df["rating"] = pd.to_numeric(df["rating"], errors="coerce")

        rating_counts = df["rating"].value_counts().sort_index()
        rating_counts.to_csv(OUTPUT_DIR / "rtr_rating_counts.csv", header=["count"])

        save_bar_chart(
            rating_counts,
            "Rent the Runway: Rating Distribution",
            "Rating",
            "Number of Reviews",
            "rtr_rating_distribution.png",
            top_n=20
        )

        results["average_rating"] = round(df["rating"].mean(), 2)

    # Average rating by category
    if "category" in df.columns and "rating" in df.columns:
        category_rating = (
            df.dropna(subset=["category", "rating"])
            .groupby("category")["rating"]
            .mean()
            .sort_values(ascending=False)
        )

        category_rating.to_csv(OUTPUT_DIR / "rtr_average_rating_by_category.csv", header=["average_rating"])

        save_bar_chart(
            category_rating,
            "Rent the Runway: Average Rating by Category",
            "Category",
            "Average Rating",
            "rtr_average_rating_by_category.png",
            top_n=20
        )

    # Rented-for occasion
    if "rented_for" in df.columns:
        save_counts(
            df,
            "rented_for",
            "rtr_rented_for_counts.csv",
            "Rent the Runway: Rental Occasion Counts",
            "rtr_rented_for_counts.png",
            top_n=15
        )

    # Body type
    if "body_type" in df.columns:
        save_counts(
            df,
            "body_type",
            "rtr_body_type_counts.csv",
            "Rent the Runway: Body Type Counts",
            "rtr_body_type_counts.png",
            top_n=15
        )

    # Review text common words
    if "review_text" in df.columns:
        word_counts = get_common_words(df["review_text"], top_n=30)
        word_counts.to_csv(OUTPUT_DIR / "rtr_common_review_words.csv", header=["count"])

        save_bar_chart(
            word_counts,
            "Rent the Runway: Common Review Words",
            "Word",
            "Count",
            "rtr_common_review_words.png",
            top_n=20
        )

    return results


# ============================================================
# Dataset 5: ModCloth
# ============================================================

def analyze_modcloth():
    path = INPUT_DIR / "modcloth_final_data.json.gz"

    if not path.exists():
        print("No modcloth_final_data.json.gz found.")
        return None

    df = safe_read_json_gz(path)

    if df.empty:
        return None

    df.to_csv(OUTPUT_DIR / "clean_modcloth.csv", index=False)

    print("ModCloth columns:")
    print(df.columns.tolist())

    results = {
        "rows": len(df),
        "columns": len(df.columns)
    }

    # Category analysis
    if "category" in df.columns:
        category_counts = save_counts(
            df,
            "category",
            "modcloth_category_counts.csv",
            "ModCloth: Category Counts",
            "modcloth_category_counts.png",
            top_n=20
        )

        benchmark = calculate_top_concentration(category_counts)
        results["unique_categories"] = df["category"].nunique()
        results["top_3_category_percentage"] = benchmark.get("top_3_percentage")

    # Fit analysis
    if "fit" in df.columns:
        fit_counts = save_counts(
            df,
            "fit",
            "modcloth_fit_counts.csv",
            "ModCloth: Fit Feedback Counts",
            "modcloth_fit_counts.png",
            top_n=10
        )

        total_fit = fit_counts.sum() if not fit_counts.empty else 0
        non_fit_count = fit_counts.drop(labels=["fit"], errors="ignore").sum() if not fit_counts.empty else 0

        if total_fit:
            results["fit_issue_rate_percentage"] = round((non_fit_count / total_fit) * 100, 2)

    # Quality analysis
    if "quality" in df.columns:
        df["quality"] = pd.to_numeric(df["quality"], errors="coerce")

        quality_counts = df["quality"].value_counts().sort_index()
        quality_counts.to_csv(OUTPUT_DIR / "modcloth_quality_counts.csv", header=["count"])

        save_bar_chart(
            quality_counts,
            "ModCloth: Quality Rating Distribution",
            "Quality Rating",
            "Number of Reviews",
            "modcloth_quality_distribution.png",
            top_n=10
        )

        results["average_quality"] = round(df["quality"].mean(), 2)

    # Length analysis
    if "length" in df.columns:
        save_counts(
        df,
        "length",
        "modcloth_length_counts.csv",
        "ModCloth: Length Feedback Counts",
        "modcloth_length_counts.png",
        top_n=10
    )

    # Average quality by category
    if "category" in df.columns and "quality" in df.columns:
        category_quality = (
            df.dropna(subset=["category", "quality"])
            .groupby("category")["quality"]
            .mean()
            .sort_values(ascending=False)
        )

        category_quality.to_csv(OUTPUT_DIR / "modcloth_average_quality_by_category.csv", header=["average_quality"])

        save_bar_chart(
            category_quality,
            "ModCloth: Average Quality by Category",
            "Category",
            "Average Quality",
            "modcloth_average_quality_by_category.png",
            top_n=20
        )

    # Review text common words
    if "review_text" in df.columns:
        word_counts = get_common_words(df["review_text"], top_n=30)
        word_counts.to_csv(OUTPUT_DIR / "modcloth_common_review_words.csv", header=["count"])

        save_bar_chart(
            word_counts,
            "ModCloth: Common Review Words",
            "Word",
            "Count",
            "modcloth_common_review_words.png",
            top_n=20
        )

    return results


# ============================================================
# Cross-dataset comparison
# ============================================================

def build_cross_dataset_summary():
    """
    Compares common categories across available cleaned datasets.
    This is a simple measurable benchmark.
    """
    rows = []

    cleaned_files = {
        "images_dataset": OUTPUT_DIR / "clean_images_dataset.csv",
        "google_clothing_dataset": OUTPUT_DIR / "clean_google_clothing_dataset.csv",
        "womens_reviews": OUTPUT_DIR / "clean_womens_clothing_reviews.csv",
        "rent_the_runway": OUTPUT_DIR / "clean_renttherunway.csv",
        "modcloth": OUTPUT_DIR / "clean_modcloth.csv"
    }

    for dataset_name, path in cleaned_files.items():
        if not path.exists():
            continue

        df = safe_read_csv(path)

        if df.empty:
            continue

        possible_category_cols = [
            "label",
            "category",
            "class_name",
            "department_name",
            "product_type",
            "pattern"
        ]

        category_cols = get_existing_columns(df, possible_category_cols)

        for col in category_cols:
            counts = safe_value_counts(df, col)

            for value, count in counts.head(20).items():
                rows.append({
                    "dataset": dataset_name,
                    "column": col,
                    "term": str(value).lower(),
                    "count": int(count)
                })

    if not rows:
        print("No cross-dataset category terms found.")
        return None

    comparison_df = pd.DataFrame(rows)
    comparison_df.to_csv(OUTPUT_DIR / "cross_dataset_category_summary.csv", index=False)

    term_support = (
        comparison_df.groupby("term")["dataset"]
        .nunique()
        .sort_values(ascending=False)
    )

    term_support.to_csv(OUTPUT_DIR / "cross_dataset_term_support.csv", header=["number_of_datasets"])

    save_bar_chart(
        term_support,
        "Cross-Dataset Term Support",
        "Term",
        "Number of Datasets Where Term Appears",
        "cross_dataset_term_support.png",
        top_n=20
    )

    return {
        "terms_compared": comparison_df["term"].nunique(),
        "datasets_used": comparison_df["dataset"].nunique(),
        "multi_dataset_terms": int((term_support >= 2).sum())
    }


# ============================================================
# Prompt input file for AI tools
# ============================================================

def create_prompt_input_summary(results):
    """
    Creates a clean text file that you can paste into ChatGPT, Claude,
    or an open-source LLM for the GenAI comparison part.
    """
    lines = []

    lines.append("AI-Assisted Fashion Retail Analysis: Data Summary")
    lines.append("=================================================")
    lines.append("")
    lines.append("Instruction for AI model:")
    lines.append("Use only the dataset summary below. Do not invent data.")
    lines.append("If a conclusion is not supported, say it is not supported.")
    lines.append("")

    for section, result in results.items():
        lines.append(f"{section}")
        lines.append("-" * len(section))

        if result is None:
            lines.append("No usable data or section skipped.")
        else:
            for key, value in result.items():
                lines.append(f"{key}: {value}")

        lines.append("")

    lines.append("Suggested 10 prompts for model comparison:")
    lines.append("1. Identify the strongest clothing category patterns supported by the data.")
    lines.append("2. Summarize the main customer fit issues shown in the datasets.")
    lines.append("3. Identify which categories appear most frequently across datasets.")
    lines.append("4. Explain what the rating and quality results suggest about customer satisfaction.")
    lines.append("5. Generate three business recommendations based only on the provided data.")
    lines.append("6. Identify limitations of the datasets and analysis.")
    lines.append("7. Compare Rent the Runway and ModCloth fit feedback patterns.")
    lines.append("8. Explain how review text could help a fashion retailer improve product descriptions.")
    lines.append("9. Decide which findings are strongest based on measurable evidence.")
    lines.append("10. Write a concise executive summary without adding unsupported claims.")

    write_text_file("prompt_input_summary_for_llms.txt", lines)


# ============================================================
# Final markdown summary
# ============================================================

def write_project_summary(results):
    lines = []

    lines.append("# AI-Assisted U.S. Fashion Retail Analysis")
    lines.append("")
    lines.append("This summary was generated by the Python script using only files in the `data` folder.")
    lines.append("The script did not create fake rows, fake scores, fake trends, or fake results.")
    lines.append("")

    lines.append("## Datasets Processed")
    lines.append("")

    for section, result in results.items():
        lines.append(f"### {section}")

        if result is None:
            lines.append("- Not found, skipped, or missing usable columns.")
        else:
            for key, value in result.items():
                lines.append(f"- **{key}:** {value}")

        lines.append("")

    lines.append("## Main Analysis Types Completed")
    lines.append("")
    lines.append("- Clothing category frequency analysis")
    lines.append("- Fit feedback analysis")
    lines.append("- Rating and quality analysis")
    lines.append("- Review word frequency analysis")
    lines.append("- Cross-dataset category support benchmark")
    lines.append("- Optional machine learning benchmark for review-based recommendation prediction")
    lines.append("")

    lines.append("## How This Supports the Applied AI Project")
    lines.append("")
    lines.append(
        "The project uses Python to convert real fashion retail datasets into structured evidence. "
        "The results can then be used as input for generative AI tools such as ChatGPT, Claude, "
        "or open-source LLMs. The AI tools can summarize the findings, generate business recommendations, "
        "and be compared using the same set of prompts."
    )
    lines.append("")

    lines.append("## Safe Claims for Report")
    lines.append("")
    lines.append("- The analysis is based on real downloaded fashion retail datasets.")
    lines.append("- The project focuses on U.S.-relevant online fashion retail datasets, especially Rent the Runway and ModCloth.")
    lines.append("- The script calculates category counts, fit issue rates, rating distributions, and review-text word frequencies.")
    lines.append("- The machine learning section, if enabled by scikit-learn, predicts recommendation status from real review text.")
    lines.append("- Any trend or business recommendation should be described as an evidence-based interpretation, not a guaranteed prediction.")
    lines.append("")

    lines.append("## Important Limitation")
    lines.append("")
    lines.append(
        "These datasets describe historical product reviews, clothing categories, ratings, and fit feedback. "
        "They do not directly prove future fashion trends. Future-looking claims should be framed carefully."
    )
    lines.append("")

    lines.append("## Useful Output Files")
    lines.append("")

    useful_files = [
        "images_category_counts.png",
        "images_kids_counts.png",
        "google_clothing_label_counts.png",
        "womens_rating_distribution.png",
        "womens_recommendation_counts.png",
        "womens_class_counts.png",
        "womens_average_rating_by_class.png",
        "womens_common_review_words.png",
        "rtr_category_counts.png",
        "rtr_fit_counts.png",
        "rtr_rating_distribution.png",
        "rtr_average_rating_by_category.png",
        "modcloth_category_counts.png",
        "modcloth_fit_counts.png",
        "modcloth_quality_distribution.png",
        "modcloth_average_quality_by_category.png",
        "cross_dataset_term_support.png",
        "ml_recommendation_model_summary.csv",
        "prompt_input_summary_for_llms.txt"
    ]

    for filename in useful_files:
        if (OUTPUT_DIR / filename).exists():
            lines.append(f"- `{filename}` — created")
        else:
            lines.append(f"- `{filename}` — not created")

    write_text_file("project_results_summary.md", lines)


# ============================================================
# Main
# ============================================================

def main():
    print("Starting AI 2010 Final Project fashion analysis...")
    print("No fake data will be created.")
    print("")

    if not INPUT_DIR.exists():
        print("ERROR: data folder not found.")
        print("Create a folder named data and put your files inside it.")
        return

    make_output_folder()

    results = {}

    print("\n--- Dataset 1: images.csv ---")
    results["Images Clothing Dataset"] = analyze_images_csv()

    print("\n--- Dataset 2: googleClothingDataset.csv ---")
    results["Google Clothing Pattern Dataset"] = analyze_google_clothing_dataset()

    print("\n--- Dataset 3: womens_clothing_reviews.csv ---")
    results["Women's Clothing Reviews"] = analyze_womens_clothing_reviews()

    print("\n--- Dataset 4: Rent the Runway ---")
    results["Rent the Runway"] = analyze_rent_the_runway()

    print("\n--- Dataset 5: ModCloth ---")
    results["ModCloth"] = analyze_modcloth()

    print("\n--- Cross-Dataset Summary ---")
    results["Cross-Dataset Category Support"] = build_cross_dataset_summary()

    print("\n--- Writing Summary Files ---")
    create_prompt_input_summary(results)
    write_project_summary(results)

    print("")
    print("Done.")
    print("Check the outputs folder.")
    print("Open this file first:")
    print("outputs/project_results_summary.md")


if __name__ == "__main__":
    main()