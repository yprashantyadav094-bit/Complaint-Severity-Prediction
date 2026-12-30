import csv
import os
import joblib
from datetime import datetime
from sentence_transformers import SentenceTransformer

# Load trained models
print("Loading BERT model...")
bert_model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

classifier = joblib.load("complaint_classifier.pkl")

def predict_severity(complaint):
    embedding = bert_model.encode([complaint])
    prediction = classifier.predict(embedding)
    return prediction[0]

print("================================")
print(" COMPLAINT SEVERITY PREDICTION ")
print("================================")

complaint = input("Enter your complaint: ")

result = predict_severity(complaint)

print("\nComplaint:", complaint)
print("Predicted Severity:", result)

file_name = "complaint_history.csv"

file_exists = os.path.isfile(file_name)

with open(file_name, "a", newline="", encoding="utf-8") as file:
    writer = csv.writer(file)

    if not file_exists:
        writer.writerow(["Date", "Complaint", "Severity"])

    writer.writerow([
        datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        complaint,
        result
    ])

print("\nComplaint saved successfully!")
print("\n===== COMPLAINT HISTORY =====")

with open(file_name, "r", encoding="utf-8") as file:
    reader = csv.reader(file)

    for row in reader:
        print(row)