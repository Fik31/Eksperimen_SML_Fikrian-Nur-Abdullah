from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

NUMERIC_COLS = ["tenure", "MonthlyCharges", "TotalCharges"]


def load_data(raw_path: Path) -> pd.DataFrame:
    """Memuat dataset mentah Telco Customer Churn dari file CSV."""
    return pd.read_csv(raw_path)


def handle_missing_and_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Menghapus ID, menangani nilai kosong pada TotalCharges, dan membuang duplikat."""
    cleaned = df.copy()
    if "customerID" in cleaned.columns:
        cleaned = cleaned.drop(columns=["customerID"])

    cleaned["TotalCharges"] = pd.to_numeric(cleaned["TotalCharges"], errors="coerce")
    cleaned["TotalCharges"] = cleaned["TotalCharges"].fillna(
        cleaned["TotalCharges"].median()
    )
    return cleaned.drop_duplicates().reset_index(drop=True)


def clip_outliers_iqr(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Membatasi nilai outlier fitur numerik menggunakan batas IQR."""
    clipped = df.copy()
    for col in columns:
        q1 = clipped[col].quantile(0.25)
        q3 = clipped[col].quantile(0.75)
        iqr = q3 - q1
        clipped[col] = clipped[col].clip(lower=q1 - 1.5 * iqr, upper=q3 + 1.5 * iqr)
    return clipped


def engineer_and_encode_features(df: pd.DataFrame) -> pd.DataFrame:
    """Melakukan binning tenure, encoding target, one-hot encoding, dan standarisasi."""
    processed = df.copy()
    processed["tenure_group"] = pd.cut(
        processed["tenure"],
        bins=[-1, 12, 24, 48, 60, np.inf],
        labels=["0-12", "13-24", "25-48", "49-60", "61+"],
    ).astype(str)

    processed["Churn"] = processed["Churn"].map({"Yes": 1, "No": 0}).astype(int)

    cat_cols = processed.select_dtypes(include=["object", "category"]).columns.tolist()
    encoded = pd.get_dummies(processed, columns=cat_cols, drop_first=True, dtype=int)

    feature_cols = sorted([c for c in encoded.columns if c != "Churn"])
    encoded = encoded[feature_cols + ["Churn"]]

    scaler = StandardScaler()
    encoded[NUMERIC_COLS] = scaler.fit_transform(encoded[NUMERIC_COLS])
    return encoded


def preprocess_data(df: pd.DataFrame) -> pd.DataFrame:
    """Menjalankan seluruh pipeline preprocessing secara berurutan."""
    step1 = handle_missing_and_duplicates(df)
    step2 = clip_outliers_iqr(step1, NUMERIC_COLS)
    return engineer_and_encode_features(step2)


def automate_preprocessing(
    raw_path: Path | None = None,
    output_path: Path | None = None,
) -> pd.DataFrame:
    """Memuat raw dataset, menjalankan preprocessing, dan menyimpan hasilnya ke CSV."""
    base_dir = Path(__file__).resolve().parent
    resolved_raw = raw_path or (base_dir.parent / "telco_churn_raw" / "telco_churn.csv")
    resolved_out = output_path or (
        base_dir / "telco_churn_preprocessing" / "telco_churn_preprocessed.csv"
    )

    raw_df = load_data(resolved_raw)
    processed_df = preprocess_data(raw_df)

    resolved_out.parent.mkdir(parents=True, exist_ok=True)
    processed_df.to_csv(resolved_out, index=False)
    print(f"Preprocessed data saved to {resolved_out} with shape {processed_df.shape}")
    return processed_df


if __name__ == "__main__":
    automate_preprocessing()
