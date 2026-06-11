import pandas as pd

from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import StandardScaler


def preprocess_data(file_path, save_path=None):
    """
    Melakukan preprocessing dataset Telco Customer Churn.

    Parameters
    ----------
    file_path : str
        Lokasi file dataset mentah.

    save_path : str, optional
        Lokasi penyimpanan dataset hasil preprocessing.

    Returns
    -------
    pandas.DataFrame
        Dataset yang sudah siap digunakan untuk training.
    """

    # =========================
    # Load Dataset
    # =========================
    df = pd.read_csv(file_path)

    # =========================
    # Missing Value Awal
    # =========================
    df.dropna(inplace=True)

    # =========================
    # Duplikat
    # =========================
    df.drop_duplicates(inplace=True)

    # =========================
    # Konversi TotalCharges
    # =========================
    df["TotalCharges"] = pd.to_numeric(
        df["TotalCharges"],
        errors="coerce"
    )

    df.dropna(subset=["TotalCharges"], inplace=True)

    # =========================
    # Hapus customerID
    # =========================
    df.drop("customerID", axis=1, inplace=True)

    # =========================
    # Encoding
    # =========================
    df_encode = df.copy()

    # Label Encoding
    label_cols = [
        "gender",
        "Partner",
        "Dependents",
        "PhoneService",
        "PaperlessBilling",
        "PaymentMethod",
        "Churn"
    ]

    for col in label_cols:
        encoder = LabelEncoder()
        df_encode[col] = encoder.fit_transform(
            df_encode[col]
        )

    # Service Features
    service_cols = [
        "OnlineSecurity",
        "OnlineBackup",
        "DeviceProtection",
        "TechSupport",
        "StreamingTV",
        "StreamingMovies"
    ]

    service_mapping = {
        "No internet service": 0,
        "No": 1,
        "Yes": 2
    }

    for col in service_cols:
        df_encode[col] = df_encode[col].map(
            service_mapping
        )

    # MultipleLines
    df_encode["MultipleLines"] = (
        df_encode["MultipleLines"]
        .map({
            "No phone service": 0,
            "No": 1,
            "Yes": 2
        })
    )

    # InternetService
    df_encode["InternetService"] = (
        df_encode["InternetService"]
        .map({
            "No": 0,
            "DSL": 1,
            "Fiber optic": 2
        })
    )

    # Contract
    df_encode["Contract"] = (
        df_encode["Contract"]
        .map({
            "Month-to-month": 2,
            "One year": 1,
            "Two year": 0
        })
    )

    # =========================
    # Feature Scaling
    # =========================
    scaler = StandardScaler()

    feature_cols = df_encode.drop(
        columns=["Churn"]
    ).columns

    df_encode[feature_cols] = scaler.fit_transform(
        df_encode[feature_cols]
    )

    # =========================
    # Simpan Hasil
    # =========================
    if save_path:
        df_encode.to_csv(
            save_path,
            index=False
        )

    return df_encode


if __name__ == "__main__":

    df_clean = preprocess_data(
        file_path="../Telco Customer Churn.csv",
        save_path="churn_clean.csv"
    )

    print("Preprocessing selesai")
    print(df_clean.head())