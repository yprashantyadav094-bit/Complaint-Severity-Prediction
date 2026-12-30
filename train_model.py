import os
import re
import pandas as pd
import joblib
import matplotlib.pyplot as plt

from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# ==================================
# 1. DATASET
# ==================================

CSV_FILE = "Complaints_ history.csv"

training_data = [
    ("There is a fire in my building", "HIGH"),
    ("A serious accident happened", "HIGH"),
    ("Someone is in immediate danger", "HIGH"),
    ("There is a medical emergency", "HIGH"),
    ("Electric wire is sparking dangerously", "HIGH"),
    ("Building is collapsing", "HIGH"),

    ("Water supply is delayed", "MEDIUM"),
    ("Street light is not working", "MEDIUM"),
    ("Road needs repair", "MEDIUM"),
    ("Garbage collection is delayed", "MEDIUM"),
    ("There is a drainage problem", "MEDIUM"),
    ("Public service is not working properly", "MEDIUM"),

    ("I need general information", "LOW"),
    ("Please tell me office timings", "LOW"),
    ("I have a general enquiry", "LOW"),
    ("I want information about services", "LOW"),
    ("Please guide me about the process", "LOW"),
    ("I need help with an application", "LOW")
]

df = pd.DataFrame(
    training_data,
    columns=["complaint", "severity"]
)

# ==================================
# 2. LOAD ADDITIONAL DATA
# ==================================

if os.path.exists(CSV_FILE):
    history = pd.read_csv(CSV_FILE)
    history.columns = history.columns.str.strip().str.lower()

    if {"complaint", "severity"}.issubset(history.columns):
        history = history[["complaint", "severity"]].dropna()
        df = pd.concat([df, history], ignore_index=True)

# ==================================
# 3. NLP PREPROCESSING
# ==================================

def preprocess_text(text):
    text = str(text).lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()

df["complaint"] = df["complaint"].apply(preprocess_text)
df["severity"] = df["severity"].astype(str).str.strip().str.upper()

df = df.dropna()
df = df[df["complaint"] != ""]
df = df[df["severity"].isin(["HIGH", "MEDIUM", "LOW"])]
df = df.drop_duplicates(subset=["complaint", "severity"])

print("Total training examples:", len(df))

if df["severity"].nunique() < 3 or df["severity"].value_counts().min() < 2:
    raise ValueError("At least two examples per severity category are required.")

# ==================================
# 4. BERT EMBEDDINGS
# ==================================

print("\nLoading BERT-based embedding model...")

bert_model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

print("Generating NLP embeddings...")

X = bert_model.encode(
    df["complaint"].tolist(),
    show_progress_bar=True
)

y = df["severity"]

# ==================================
# 5. TRAIN AND TEST SPLIT
# ==================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42,
    stratify=y
)

# ==================================
# 6. TRAIN CLASSIFIER
# ==================================

print("\nTraining Machine Learning classifier...")

classifier = LogisticRegression(
    max_iter=1000,
    class_weight="balanced"
)

classifier.fit(X_train, y_train)

# ==================================
# 7. MODEL EVALUATION
# ==================================

predictions = classifier.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("\n===== TEST EVALUATION =====")
print(f"Test Accuracy: {accuracy * 100:.2f}%")

print("\nClassification Report:")

print(classification_report(
    y_test,
    predictions,
    labels=["HIGH", "MEDIUM", "LOW"],
    zero_division=0
))

# ==================================
# 8. CONFUSION MATRIX
# ==================================

cm = confusion_matrix(
    y_test,
    predictions,
    labels=["HIGH", "MEDIUM", "LOW"]
)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["HIGH", "MEDIUM", "LOW"]
)

display.plot(cmap="Blues")
plt.title("Complaint Severity Confusion Matrix")
plt.tight_layout()
plt.savefig("confusion_matrix.png")
plt.close()

print("\nConfusion Matrix saved successfully!")

# ==================================
# 9. SAVE TRAINED MODEL
# ==================================

joblib.dump(classifier, "complaint_classifier.pkl")

print("\nModel training completed successfully!")
print("Available categories:", list(classifier.classes_))
print("Total training examples:", len(df))