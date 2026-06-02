import pandas as pd
from sklearn.preprocessing import LabelEncoder

# load dataset
data = pd.read_csv("Student Mental health.csv")

# clean column names
data.columns = data.columns.str.strip()

# encode yes/no columns
encoder = LabelEncoder()

for col in data.columns:
    if data[col].dtype == "object":
        data[col] = encoder.fit_transform(data[col].astype(str))

# compute dataset averages
avg_depression = data["Do you have Depression?"].mean()
avg_anxiety = data["Do you have Anxiety?"].mean()
avg_panic = data["Do you have Panic attack?"].mean()


def analyze_user(user_scores):

    depression = user_scores["depression"]
    anxiety = user_scores["anxiety"]
    panic = user_scores["panic"]

    advice = []

    if depression > avg_depression:
        advice.append("Students with similar depression levels often report sleep problems. Improving sleep schedule may help.")

    if anxiety > avg_anxiety:
        advice.append("Dataset shows anxiety is often linked with excessive worrying. Try breathing exercises and mindfulness.")

    if panic > avg_panic:
        advice.append("Students with panic attacks often benefit from relaxation techniques and reducing caffeine.")

    if len(advice) == 0:
        advice.append("Your scores are below dataset average. Maintain healthy habits like exercise and good sleep.")

    return {
        "dataset_avg_depression": round(avg_depression,2),
        "dataset_avg_anxiety": round(avg_anxiety,2),
        "dataset_avg_panic": round(avg_panic,2),
        "advice": advice
    }