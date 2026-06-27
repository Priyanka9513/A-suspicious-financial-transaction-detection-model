import os
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.ensemble import ExtraTreesClassifier, GradientBoostingClassifier
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.preprocessing import MinMaxScaler
from database import get_connection

# Ensure models folder exists
os.makedirs("models", exist_ok=True)


# -------------------------------------------------
# Save results into DB
# -------------------------------------------------
def save_results_to_db(model_name, accuracy):
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS model_results (
            id INT AUTO_INCREMENT PRIMARY KEY,
            model VARCHAR(100),
            accuracy FLOAT
        )
    """)
    cursor.execute("DELETE FROM model_results WHERE model=%s", (model_name,))
    cursor.execute("INSERT INTO model_results (model, accuracy) VALUES (%s,%s)",
                   (model_name, round(accuracy * 100, 2)))
    conn.commit()
    conn.close()


# -------------------------------------------------
# Quality Ratio Table
# -------------------------------------------------
def save_quality_ratio(df):
    df["quality"] = df["Label"].apply(lambda x: "Suspicious" if x == 1 else "Not Suspicious")
    total = len(df)

    suspicious_ratio = round((df["quality"].value_counts().get("Suspicious", 0) / total) * 100, 1)
    not_suspicious_ratio = round((df["quality"].value_counts().get("Not Suspicious", 0) / total) * 100, 1)

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""CREATE TABLE IF NOT EXISTS quality_ratio (
        id INT AUTO_INCREMENT PRIMARY KEY,
        type VARCHAR(50),
        ratio FLOAT
    )""")

    cursor.execute("DELETE FROM quality_ratio")
    cursor.execute("INSERT INTO quality_ratio (type, ratio) VALUES (%s, %s)", ("Suspicious", suspicious_ratio))
    cursor.execute("INSERT INTO quality_ratio (type, ratio) VALUES (%s, %s)", ("Not Suspicious", not_suspicious_ratio))

    conn.commit()
    conn.close()


# -------------------------------------------------
# AUTOENCODER TRAINING (SKLEARN)
# -------------------------------------------------
def train_autoencoder(X):
    scaler = MinMaxScaler()
    X_scaled = scaler.fit_transform(X)

    ae = MLPRegressor(hidden_layer_sizes=(32, 16, 32),
                       activation="relu",
                       max_iter=300,
                       random_state=42)

    ae.fit(X_scaled, X_scaled)

    joblib.dump(ae, "models/autoencoder.pkl")
    joblib.dump(scaler, "models/ae_scaler.pkl")

    # Compute reconstruction error threshold
    recon = ae.predict(X_scaled)
    reconstruction_error = ((X_scaled - recon) ** 2).mean(axis=1)
    threshold = reconstruction_error.mean() + 2 * reconstruction_error.std()

    joblib.dump(threshold, "models/ae_threshold.pkl")

    return ae, threshold


# -------------------------------------------------
# RISK-BASED APPROACH
# -------------------------------------------------
def calculate_risk_score(df):
    score = 0

    # Rule 1 – High Amount Transfer
    if df["AmountPaid"] > 50000:
        score += 40

    # Rule 2 – Currency Mismatch
    if df["ReceivingCurrency"] != df["PaymentCurrency"]:
        score += 20

    # Rule 3 – Multiple Banks
    if df["FromBank"] != df["ToBank"]:
        score += 20

    # Rule 4 – High amount received
    if df["AmountReceived"] > 30000:
        score += 20

    return score


# -------------------------------------------------
# Train all models + autoencoder + risk logic
# -------------------------------------------------
def train_and_save_models():
    print("🚀 Training models...")

    df = pd.read_csv("dataset.csv", encoding="latin-1")
    df = df.drop(columns=["Cid", "Timestamp"], errors="ignore")

    X = df.drop(columns=["Label"])
    y = df["Label"]

    # Dummy encoding
    X = pd.get_dummies(X, drop_first=True)

    # ---------- Train Autoencoder ----------
    print("⚡ Training Autoencoder...")
    train_autoencoder(X)

    # ---------- Risk Scores ----------
    df["RiskScore"] = df.apply(calculate_risk_score, axis=1)

    # ---------- Classification Models ----------
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    models = {
        "ExtraTrees": ExtraTreesClassifier(n_estimators=200, random_state=42),
        "GradientBoosting": GradientBoostingClassifier(random_state=42),
        "ANN": MLPClassifier(hidden_layer_sizes=(64, 32), activation="relu",
                             solver="adam", max_iter=500, random_state=42)
    }

    for name, model in models.items():
        print(f"Training {name}...")
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        acc = accuracy_score(y_test, preds)

        save_results_to_db(name, acc)
        joblib.dump(model, f"models/{name}.pkl")

    save_quality_ratio(df)

    print("✅ All models + autoencoder + risk approach saved successfully.")


if __name__ == "__main__":
    train_and_save_models()