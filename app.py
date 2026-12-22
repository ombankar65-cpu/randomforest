import os
import pickle
from pathlib import Path

import pandas as pd
from flask import Flask, render_template_string, request

app = Flask(__name__)

with open(Path(__file__).parent / "random.pkl", "rb") as f:
    model = pickle.load(f)

# Assumed LabelEncoder mapping (alphabetical: first item = 0).
# Change these lists if your training notebook encoded them differently.
CHOICES = {
    "Gender": ["Female", "Male"],
    "Blood Type": ["A+", "A-", "AB+", "AB-", "B+", "B-", "O+", "O-"],
    "Medical Condition": ["Arthritis", "Asthma", "Cancer", "Diabetes", "Hypertension", "Obesity"],
    "Insurance Provider": ["Aetna", "Blue Cross", "Cigna", "Medicare", "UnitedHealthcare"],
    "Admission Type": ["Elective", "Emergency", "Urgent"],
    "Medication": ["Aspirin", "Ibuprofen", "Lipitor", "Paracetamol", "Penicillin"],
}
NUMBERS = {"Age": (1, 120, "1"), "Billing Amount": (-5000, 100000, "0.01")}

PAGE = """<!doctype html>
<html lang="en"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Test Result Predictor</title>
<link href="https://fonts.googleapis.com/css2?family=Fraunces:wght@600&family=Source+Sans+3:wght@400;600&display=swap" rel="stylesheet">
<style>
*{box-sizing:border-box}
body{margin:0;font:17px/1.5 'Source Sans 3',sans-serif;background:#dfeceb;color:#12343b}
header{background:#12505b;color:#fff;padding:40px 20px 90px}
.wrap{max-width:760px;margin:auto}
h1{font:600 2.4rem/1.15 Fraunces,serif;margin:0 0 8px}
header p{margin:0;color:#cfe5e4}
main{margin:-60px auto 40px;padding:0 16px}
.card{background:#fff;border-radius:6px;border-top:8px solid #e4606d;padding:28px;box-shadow:0 14px 34px #12505b26}
form{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:18px}
label{font-weight:600;display:block}
input,select{width:100%;margin-top:4px;padding:11px;font:inherit;color:inherit;background:#f7fbfb;border:1px solid #a9c6c6;border-radius:4px}
input:focus,select:focus,button:focus{outline:3px solid #e4606d;outline-offset:1px}
button{grid-column:1/-1;padding:14px;font:600 1.1rem 'Source Sans 3',sans-serif;color:#fff;background:#12505b;border:0;border-radius:4px;cursor:pointer}
button:hover{background:#0c3a43}
.result{margin-bottom:20px;border-top-color:#12505b}
.result h2{font:600 2rem Fraunces,serif;margin:0 0 14px}
.row{display:grid;grid-template-columns:110px 1fr 48px;gap:10px;align-items:center}
.bar{height:10px;background:#e3eeee}.bar i{display:block;height:100%;background:#e4606d}
.error{color:#a3202e;font-weight:600}
footer{text-align:center;font-size:.9rem;padding:0 16px 30px}
</style></head><body>
<header><div class="wrap"><h1>Test result predictor</h1>
<p>Enter the patient's admission details to see the model's estimate.</p></div></header>
<main class="wrap">
{% if result %}<section class="card result" id="result"><h2>{{ result }}</h2>
{% for name, p in probs %}<div class="row"><span>{{ name }}</span><div class="bar"><i style="width:{{ p }}%"></i></div><span>{{ p }}%</span></div>{% endfor %}
</section>{% endif %}
<section class="card">
{% if error %}<p class="error">{{ error }}</p>{% endif %}
<form method="post" action="/#result">
{% for name in features %}<label>{{ name }}
{% if name in choices %}<select name="{{ name }}" required>
{% for o in choices[name] %}<option {% if values.get(name) == o %}selected{% endif %}>{{ o }}</option>{% endfor %}
</select>
{% else %}<input type="number" name="{{ name }}" min="{{ numbers[name][0] }}" max="{{ numbers[name][1] }}" step="{{ numbers[name][2] }}" value="{{ values.get(name, '') }}" required>
{% endif %}</label>{% endfor %}
<button>Predict result</button>
</form></section></main>
<footer>For learning and demonstration only. Not medical advice.</footer>
</body></html>"""


@app.route("/", methods=["GET", "POST"])
def home():
    result, probs, error = None, [], None
    features = list(model.feature_names_in_)
    if request.method == "POST":
        try:
            row = {}
            for name in features:
                raw = request.form[name]
                if name in CHOICES:
                    row[name] = CHOICES[name].index(raw)
                else:
                    value = float(raw)
                    low, high, _ = NUMBERS[name]
                    if not low <= value <= high:
                        raise ValueError
                    row[name] = value
            p = model.predict_proba(pd.DataFrame([row], columns=features))[0]
            result = str(model.classes_[p.argmax()])
            probs = [(str(c), round(float(x) * 100)) for c, x in zip(model.classes_, p)]
        except (KeyError, ValueError):
            error = "Check that every field has a valid value, then try again."
    return render_template_string(
        PAGE, features=features, choices=CHOICES, numbers=NUMBERS,
        values=request.form, result=result, probs=probs, error=error)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))
