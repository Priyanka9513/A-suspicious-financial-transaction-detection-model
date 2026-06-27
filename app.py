from flask import Flask, render_template, request, redirect, session, url_for, send_file
from database import get_connection
import pandas as pd
import pymysql
import os, joblib

app = Flask(__name__)
app.secret_key = "your_secret_key"

MODEL_FILE = "best_model.pkl"
RESULTS_FILE = "model_results.csv"

# -----------------------------
# Load dataset + preprocessing
# -----------------------------
def load_dataset():
    df = pd.read_csv("dataset.csv", encoding="latin-1")
    drop_cols = ["Cid", "Timestamp"]
    df = df.drop(columns=drop_cols, errors="ignore")
    return df

# -----------------------------
# Load results (DB first, CSV fallback)
# -----------------------------
def load_results():
    results = {}
    try:
        conn = get_connection()
        cursor = conn.cursor(pymysql.cursors.DictCursor)
        cursor.execute("SELECT model, accuracy FROM model_results")
        rows = cursor.fetchall()
        conn.close()

        if rows:
            for row in rows:
                results[row["model"]] = {"accuracy": float(row["accuracy"])}
            pd.DataFrame(rows).to_csv(RESULTS_FILE, index=False)
            return results
    except Exception as e:
        print("⚠️ DB load failed:", e)

    if os.path.exists(RESULTS_FILE):
        df = pd.read_csv(RESULTS_FILE)
        for _, row in df.iterrows():
            results[row["model"]] = {"accuracy": float(row["accuracy"])}
    return results

print("⚡ Loading pre-trained results...")
results_cache = load_results()

# Pick best model
best_model = None
if os.path.exists(MODEL_FILE):
    best_model = joblib.load(MODEL_FILE)

# -----------------------------
# Routes
# -----------------------------
# @app.route('/index')
# def index():
#    return render_template("remote_user/index.html")

@app.route('/')
def index():
    return render_template('remote_user/index.html')

@app.route('/login')
def login():
    return render_template('remote_user/login.html')

@app.route('/login', methods=['POST'])
def do_login():
    username = request.form['username']
    password = request.form['password']

    if username == "admin" and password == "admin":
        session["role"] = "service_provider"
        return redirect(url_for('service_provider_home'))

    conn = get_connection()
    cursor = conn.cursor(pymysql.cursors.DictCursor)
    cursor.execute("SELECT * FROM users WHERE username=%s AND password=%s", (username, password))
    user = cursor.fetchone()
    conn.close()

    if user:
        session["user_id"] = user["id"]
        session["role"] = "remote_user"
        return redirect(url_for('remote_user_home'))
    else:
        return render_template('remote_user/login.html', error="❌ Invalid login!")

# -----------------------------
# Register
# -----------------------------
@app.route('/register', methods=['GET', 'POST'])
def register():
    message = None
    if request.method == 'POST':
        try:
            username = request.form['username']
            password = request.form['password']
            email = request.form['email']
            address = request.form['address']
            gender = request.form['gender']
            mobile_no = request.form['mobile_no']
            country = request.form['country']
            state = request.form['state']
            city = request.form['city']

            data = (username, password, email, address, gender, mobile_no, country, state, city)

            conn = get_connection()
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO users (username, password, email, address, gender, mobile_no, country, state, city)
                VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s)
            """, data)
            conn.commit()
            conn.close()

            message = "✅ Registered Successfully!"

        except Exception as e:
            message = f"❌ Registration Failed: {str(e)}"

    return render_template('remote_user/register.html', message=message)

# -----------------------------
# Remote User Home
# -----------------------------
@app.route('/remote_user')
def remote_user_home():
    return redirect(url_for('view_profile'))

# -----------------------------
# Prediction Route
# -----------------------------
@app.route('/predict', methods=['GET', 'POST'])
def predict():
    if request.method == 'POST':
        try:
            # ------------ 1. Fetch Input ------------
            cid = request.form['Cid']
            timestamp = request.form['Timestamp']
            from_bank = request.form['FromBank']
            from_account = request.form['FromAccount']
            to_bank = request.form['ToBank']
            to_account = request.form['ToAccount']
            amount_received = float(request.form['AmountReceived'])
            receiving_currency = request.form['ReceivingCurrency']
            amount_paid = float(request.form['AmountPaid'])
            payment_currency = request.form['PaymentCurrency']
            payment_format = request.form['PaymentFormat']

            input_dict = {
                "Cid": cid,
                "Timestamp": timestamp,
                "FromBank": from_bank,
                "FromAccount": from_account,
                "ToBank": to_bank,
                "ToAccount": to_account,
                "AmountReceived": amount_received,
                "ReceivingCurrency": receiving_currency,
                "AmountPaid": amount_paid,
                "PaymentCurrency": payment_currency,
                "PaymentFormat": payment_format
            }
            df_input = pd.DataFrame([input_dict])

            # ------------ 2. Prepare ML Model ------------
            df_full = load_dataset()
            X = df_full.drop(columns=["Label"])
            X = pd.get_dummies(X, drop_first=True)

            df_input = pd.get_dummies(df_input)
            df_input = df_input.reindex(columns=X.columns, fill_value=0)

            # ------------ 3. Autoencoder Anomaly Score ------------
            ae = joblib.load("models/autoencoder.pkl")
            scaler = joblib.load("models/ae_scaler.pkl")
            threshold = joblib.load("models/ae_threshold.pkl")

            scaled = scaler.transform(df_input)
            recon = ae.predict(scaled)
            recon_error = float(((scaled - recon) ** 2).mean())

            is_ae_suspicious = recon_error > threshold

            # ------------ 4. Risk Score Logic ------------
            risk_score = 0
            if amount_paid > 50000:
                risk_score += 40
            if receiving_currency != payment_currency:
                risk_score += 20
            if from_bank != to_bank:
                risk_score += 20
            if amount_received > 30000:
                risk_score += 20

            is_risk_suspicious = risk_score >= 60

            # ------------ 5. ML Model Prediction ------------
            ml_pred = best_model.predict(df_input)[0]

            # ------------ 6. Final Suspicious Decision ------------
            suspicious = (ml_pred == 1) or is_ae_suspicious or is_risk_suspicious
            predicted_label = "🚨 Suspicious Transaction" if suspicious else "✅ Not Suspicious Transaction"

            # ------------ 7. Risk Level ------------
            if suspicious:
                risk_level = "High Risk"
            elif is_ae_suspicious or is_risk_suspicious:
                risk_level = "Medium Risk"
            else:
                risk_level = "Low Risk"

            # ------------ 8. Save to Database ------------
            conn = get_connection()
            cursor = conn.cursor()
            user_id = session.get("user_id")

            cursor.execute("""
                INSERT INTO predictions 
                (user_id, cid, timestamp, from_bank, from_account, to_bank, to_account,
                 amount_received, receiving_currency, amount_paid, payment_currency, 
                 payment_format, predicted_label, recon_error, risk_score, risk_level)
                VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
            """, (
                user_id, cid, timestamp, from_bank, from_account, to_bank, to_account,
                amount_received, receiving_currency, amount_paid, payment_currency,
                payment_format, predicted_label, recon_error, risk_score, risk_level
            ))

            conn.commit()
            conn.close()

            # ------------ 9. Send Data to Template ------------
            return render_template(
                'remote_user/predict.html',
                prediction=predicted_label,
                recon_error=recon_error,
                risk_score=risk_score,
                risk_level=risk_level,
                ae_flag=is_ae_suspicious,
                risk_flag=is_risk_suspicious,
                ml_output=int(ml_pred)
            )

        except Exception as e:
            return f"Error: {e}"

    return render_template('remote_user/predict.html')

@app.route('/view_profile')
def view_profile():
    conn = get_connection()
    cursor = conn.cursor(pymysql.cursors.DictCursor)
    cursor.execute("SELECT * FROM users WHERE id=%s", (session.get("user_id"),))
    user = cursor.fetchone()
    conn.close()
    return render_template('remote_user/view_profile.html', user=user)

@app.route('/service_provider_login', methods=['GET', 'POST'])
def service_provider_login():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        if username == "admin" and password == "admin":
            session["role"] = "service_provider"
            return redirect(url_for('view_remote_users'))
        else:
            return render_template('service_provider/login.html', error="❌ Invalid Admin Credentials!")
    return render_template('service_provider/login.html')

@app.route('/service_provider')
def service_provider_home():
    return redirect(url_for('view_remote_users'))

@app.route('/train_test_datasets')
def train_and_show():
    if session.get("role") != "service_provider":
        return redirect(url_for('login'))

    conn = get_connection()
    cursor = conn.cursor(pymysql.cursors.DictCursor)
    cursor.execute("SELECT model, accuracy FROM model_results ORDER BY id DESC")
    rows = cursor.fetchall()
    conn.close()

    objs = [{"model": row["model"], "accuracy": round(float(row["accuracy"]), 2)} for row in rows]

    return render_template("service_provider/train_test_dataset.html", objs=objs)

# -----------------------------
# Accuracy Charts (one route only)
# -----------------------------
@app.route('/charts')
def charts():
    conn = get_connection()
    cursor = conn.cursor(pymysql.cursors.DictCursor)
    cursor.execute("SELECT model, accuracy FROM model_results ORDER BY id DESC")
    rows = cursor.fetchall()
    conn.close()

    data = [{"names": row["model"], "dcount": round(float(row["accuracy"]), 2)} for row in rows]

    return render_template('service_provider/charts.html', form=data)

# -----------------------------
# Other Pages
# -----------------------------
@app.route('/View_Predicted_Financial_Transaction_Type')
def view_predicted_financial_transaction():
    conn = get_connection()
    cursor = conn.cursor(pymysql.cursors.DictCursor)
    cursor.execute("SELECT * FROM predictions")
    data = cursor.fetchall()
    conn.close()
    return render_template('service_provider/View_Predicted_Financial_Transaction_Type.html', list_objects=data)

@app.route('/View_Predicted_Financial_Transaction_Type_Ratio')
def view_predicted_financial_transaction_ratio():
    conn = get_connection()
    cursor = conn.cursor(pymysql.cursors.DictCursor)
    cursor.execute("SELECT type AS names, ratio FROM quality_ratio")
    data = cursor.fetchall()
    conn.close()
    return render_template('service_provider/View_Predicted_Financial_Transaction_Type_Ratio.html', objs=data)

@app.route('/download_trained_datasets')
def download_trained_datasets():
    conn = get_connection()
    df_predictions = pd.read_sql("SELECT * FROM predictions", conn)
    try:
        df_updates = pd.read_sql("SELECT * FROM training_samples", conn)
    except Exception:
        df_updates = pd.DataFrame()
    conn.close()

    if not df_updates.empty:
        df_combined = pd.concat([df_predictions, df_updates], ignore_index=True)
    else:
        df_combined = df_predictions

    filename = "trained_datasets.csv"
    df_combined.to_csv(filename, index=False)
    return send_file(filename, as_attachment=True)

@app.route('/View_Remote_Users')
def view_remote_users():
    conn = get_connection()
    cursor = conn.cursor(pymysql.cursors.DictCursor)
    cursor.execute("SELECT * FROM users")
    data = cursor.fetchall()
    conn.close()
    return render_template('service_provider/view_remote_users.html', objects=data)

@app.route('/logout')
def logout():
    session.clear()
    return redirect('/')

if __name__ == "__main__":
    app.run(debug=True)
