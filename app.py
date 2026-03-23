from flask import Flask, render_template, request, redirect, url_for
from flask_sqlalchemy import SQLAlchemy
from flask_login import LoginManager, UserMixin, login_user, login_required, logout_user
import pickle
import random
import numpy as np

app = Flask(__name__)
app.secret_key = "secret123"

# ================= DATABASE =================
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///database.db'
db = SQLAlchemy(app)

# ================= LOGIN =================
login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = "login"

# ================= LOAD MODEL =================
model = pickle.load(open("model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))

# ================= AI EXPLANATION FUNCTION =================
def explain_transaction(amt, lat, long, city_pop, merch_lat, merch_long, distance):

    reasons = []

    if amt > 5000:
        reasons.append("High transaction amount detected")

    if distance > 50:
        reasons.append("Merchant location is very far from user location")

    if city_pop < 1000:
        reasons.append("Transaction from unusually small population area")

    if abs(lat - merch_lat) > 20 or abs(long - merch_long) > 20:
        reasons.append("Unusual geographic transaction pattern")

    if len(reasons) == 0:
        reasons.append("Transaction behavior appears normal")

    return reasons

# ================= MODELS =================
class User(UserMixin, db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(100))
    password = db.Column(db.String(100))

class Transaction(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    amount = db.Column(db.Float)
    result = db.Column(db.String(50))

# ================= LOGIN LOAD =================
@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))

# ================= ROUTES =================

@app.route("/")
def index():
    return redirect(url_for("login"))

# 🔐 LOGIN
@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        user = User.query.filter_by(username=request.form['username']).first()

        if user and user.password == request.form['password']:
            login_user(user)
            return redirect(url_for("home"))

    return render_template("login.html")

# 🔓 LOGOUT
@app.route("/logout")
@login_required
def logout():
    logout_user()
    return redirect(url_for("login"))

# 🏠 HOME
@app.route("/home")
@login_required
def home():

    transactions = Transaction.query.all()

    fraud_count = sum(1 for t in transactions if "Fraud" in t.result)
    legit_count = sum(1 for t in transactions if "Legit" in t.result)

    return render_template(
        "index.html",
        history=transactions,
        fraud_count=fraud_count,
        legit_count=legit_count,
        fraud_prob=0,
        legit_prob=0
    )

# 🤖 PREDICT
@app.route("/predict", methods=["POST"])
@login_required
def predict():

    amt = float(request.form["amt"])
    lat = float(request.form["lat"])
    long = float(request.form["long"])
    city_pop = float(request.form["city_pop"])
    unix_time = float(request.form["unix_time"])
    merch_lat = float(request.form["merch_lat"])
    merch_long = float(request.form["merch_long"])

    # 🔥 distance feature
    distance = ((lat - merch_lat)**2 + (long - merch_long)**2)**0.5

    features = [[
        amt,
        lat,
        long,
        city_pop,
        unix_time,
        merch_lat,
        merch_long,
        distance
    ]]

    features_scaled = scaler.transform(features)

    prediction = model.predict(features_scaled)
    prob = model.predict_proba(features_scaled)

    fraud_prob = round(prob[0][1] * 100, 2)
    legit_prob = round(prob[0][0] * 100, 2)

    if prediction[0] == 1:
        result = "Fraud ❌"
    else:
        result = "Legit ✅"

    # 🧠 AI explanation
    reasons = explain_transaction(
        amt, lat, long, city_pop, merch_lat, merch_long, distance
    )

    # Save transaction
    new_txn = Transaction(amount=amt, result=result)
    db.session.add(new_txn)
    db.session.commit()

    transactions = Transaction.query.all()

    fraud_count = sum(1 for t in transactions if "Fraud" in t.result)
    legit_count = sum(1 for t in transactions if "Legit" in t.result)

    return render_template(
        "index.html",
        prediction_text=result,
        fraud_prob=fraud_prob,
        legit_prob=legit_prob,
        fraud_count=fraud_count,
        legit_count=legit_count,
        history=transactions,
        explanations=reasons
    )

# 📊 GENERATE TEST DATA
@app.route("/generate")
@login_required
def generate():

    fraud_count = 0
    legit_count = 0

    for _ in range(50):

        amt = random.uniform(10, 10000)
        lat = random.uniform(-90, 90)
        long = random.uniform(-180, 180)
        city_pop = random.randint(1000, 10000000)
        unix_time = random.randint(1600000000, 1800000000)
        merch_lat = random.uniform(-90, 90)
        merch_long = random.uniform(-180, 180)

        distance = ((lat - merch_lat)**2 + (long - merch_long)**2)**0.5

        sample = [[
            amt,
            lat,
            long,
            city_pop,
            unix_time,
            merch_lat,
            merch_long,
            distance
        ]]

        sample_scaled = scaler.transform(sample)

        pred = model.predict(sample_scaled)[0]

        if pred == 1:
            fraud_count += 1
        else:
            legit_count += 1

    transactions = Transaction.query.all()

    return render_template(
        "index.html",
        fraud_count=fraud_count,
        legit_count=legit_count,
        fraud_prob=round((fraud_count/50)*100, 2),
        legit_prob=round((legit_count/50)*100, 2),
        history=transactions
    )

# ================= RUN =================
if __name__ == "__main__":
    with app.app_context():
        db.create_all()
    app.run(host="0.0.0.0", port=5000)