from flask import Flask, render_template, request, redirect, session, jsonify
import pandas as pd
import json, os
from datetime import datetime
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import LabelEncoder
import warnings

# 🔐 SAFE API KEY
import os
from openai import OpenAI
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

warnings.filterwarnings('ignore')

app = Flask(__name__)
app.secret_key = 'mental_health_digital_twin_secret_key'

USERS_FILE = 'users.json'
HISTORY_DIR = 'user_history'
DATASET_FILE = 'mental_health_dataset.csv'

os.makedirs(HISTORY_DIR, exist_ok=True)

# USERS 
def load_users():
    try:
        with open(USERS_FILE, 'r') as f:
            return json.load(f)
    except:
        return {}

def save_users(users):
    with open(USERS_FILE, 'w') as f:
        json.dump(users, f, indent=2)

def load_user_history(username):
    path = os.path.join(HISTORY_DIR, f"{username}.json")
    if os.path.exists(path):
        return json.load(open(path))
    return []

def save_user_history(username, history):
    path = os.path.join(HISTORY_DIR, f"{username}.json")
    json.dump(history, open(path, "w"), indent=2)

# ================= LOGIC =================
def get_risk_level(score):
    if score < 25:
        return "Low"
    elif score < 50:
        return "Mild"
    elif score < 75:
        return "Moderate"
    else:
        return "High"

def get_advice(level):
    return {
        "Low": "You're doing well. Maintain your routine.",
        "Mild": "Try improving sleep and reducing stress.",
        "Moderate": "Practice relaxation and manage workload.",
        "High": "Consider consulting a mental health professional."
    }.get(level, "")

# 🧬 DIGITAL TWIN
def get_digital_twin(d, a, p, avg):
    if d > 70:
        return "You show signs of emotional exhaustion and low motivation."
    elif a > 70:
        return "You may be experiencing high anxiety and overthinking."
    elif p > 70:
        return "Your body shows strong stress reactions and panic symptoms."
    elif avg < 30:
        return "Your mental health appears stable and balanced."
    else:
        return "You may be experiencing moderate emotional stress."

# ================= ML =================
def train_ml_models():
    try:
        df = pd.read_csv(DATASET_FILE)

        X = df.drop(columns=['Depression_Risk'], errors='ignore')
        y = df['Depression_Risk'] if 'Depression_Risk' in df else None

        for col in X.columns:
            if X[col].dtype == 'object':
                X[col] = LabelEncoder().fit_transform(X[col].astype(str))

        X = X.fillna(X.mean())

        if y is None:
            y = (X.mean(axis=1) > X.mean(axis=1).median()).astype(int)

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

        models = {
            "Random Forest": RandomForestClassifier(),
            "Logistic Regression": LogisticRegression(max_iter=1000),
            "Decision Tree": DecisionTreeClassifier(),
            "Naive Bayes": GaussianNB()
        }

        results = {}
        for name, model in models.items():
            model.fit(X_train, y_train)
            pred = model.predict(X_test)
            results[name] = round(accuracy_score(y_test, pred) * 100, 2)

        return results
    except:
        return {}

# ================= ROUTES =================
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/login', methods=['GET','POST'])
def login():
    if request.method == 'POST':
        users = load_users()
        u = request.form['username']
        p = request.form['password']

        if u in users and users[u]['password'] == p:
            session['username'] = u
            session['logged_in'] = True
            return redirect('/dashboard')

        return render_template('login.html', error="Invalid credentials")

    return render_template('login.html')

@app.route('/signup', methods=['GET','POST'])
def signup():
    if request.method == 'POST':
        users = load_users()

        u = request.form['username']
        p = request.form['password']

        if u in users:
            return render_template('signup.html', error="User exists")

        users[u] = {"password": p}
        save_users(users)

        return redirect('/login')

    return render_template('signup.html')

@app.route('/dashboard')
def dashboard():
    if not session.get('logged_in'):
        return redirect('/login')
    return render_template('dashboard.html')

@app.route('/depression')
def depression():
    return render_template('depression.html')

@app.route('/anxiety')
def anxiety():
    return render_template('anxiety.html')

@app.route('/panic')
def panic():
    return render_template('panic.html')

# ================= ANALYSIS =================
@app.route('/analyze', methods=['POST'])
def analyze():

    data = request.get_json()

    dep = sum(data.get('depression', []))
    anx = sum(data.get('anxiety', []))
    pan = sum(data.get('panic', []))

    MAX = 15

    d = round((dep / MAX) * 100, 1)
    a = round((anx / MAX) * 100, 1)
    p = round((pan / MAX) * 100, 1)

    avg = round((d + a + p) / 3, 1)

    risk = get_risk_level(avg)
    advice = get_advice(risk)
    twin = get_digital_twin(d, a, p, avg)

    result = {
        "depression": d,
        "anxiety": a,
        "panic": p,
        "average": avg,
        "risk": risk,
        "advice": advice,
        "twin": twin
    }

    user = session.get('username')
    history = load_user_history(user)
    history.append(result)
    save_user_history(user, history)

    session['latest_result'] = result

    return jsonify(result)

@app.route('/result')
def result():
    return render_template('result.html', result=session.get('latest_result'))

@app.route('/history')
def history():
    return render_template('history.html', history=load_user_history(session.get('username')))

@app.route('/ml_analysis')
def ml_analysis():
    return render_template('ml_analysis.html', results=train_ml_models())

# ================= CHATBOT =================
@app.route("/chatbot", methods=["POST"])
def chatbot():

    import random

    msg = request.json["message"].lower()

    # 🎯 PRIORITY BASED DETECTION (IMPORTANT FIX)
    if any(word in msg for word in ["depressed","sad","low","hopeless"]):
        emotion = "sad"

    elif any(word in msg for word in ["anxiety","worried","nervous"]):
        emotion = "anxiety"

    elif any(word in msg for word in ["stress","pressure","overwhelmed"]):
        emotion = "stress"

    elif any(word in msg for word in ["panic","fear","scared"]):
        emotion = "panic"

    elif any(word in msg for word in ["tired","burnout","exhausted"]):
        emotion = "fatigue"

    else:
        emotion = "neutral"


    responses = {

        "sad": [
            "I'm really sorry you're feeling this way. Do you want to share what's making you feel low?",
            "That sounds really hard. I'm here with you — what’s been bothering you lately?",
            "Feeling depressed can be heavy. You're not alone. Want to talk about it?"
        ],

        "anxiety": [
            "Anxiety can feel overwhelming. Try slow breathing — I'm here with you.",
            "What’s making you feel anxious right now?",
            "Let’s take it step by step. You’re safe."
        ],

        "stress": [
            "It sounds like you're under a lot of pressure. What’s stressing you most?",
            "Stress can build up. When did you start feeling this way?",
            "Want to talk about what’s overwhelming you?"
        ],

        "panic": [
            "You're safe. Panic can feel intense but it will pass.",
            "Try grounding yourself — name 5 things you see.",
            "Focus on breathing slowly. I’m here with you."
        ],

        "fatigue": [
            "You seem mentally tired. Have you been resting enough?",
            "Burnout can be tough. When was your last break?",
            "Your body might need rest. How’s your sleep?"
        ],

        "neutral": [
            "I'm here to listen. Tell me more about how you're feeling.",
            "That sounds important. Can you explain a bit more?",
            "I’m here for you. What’s on your mind?"
        ]
    }

    reply = random.choice(responses[emotion])

    return jsonify({"reply": reply})

@app.route('/logout')
def logout():
    session.clear()
    return redirect('/')

if __name__ == '__main__':
    app.run(debug=True)