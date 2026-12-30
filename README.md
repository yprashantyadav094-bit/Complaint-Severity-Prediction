Complaint Severity Prediction Using BERT and NLP

Project Overview

This project uses Natural Language Processing (NLP) and BERT-based sentence embeddings to analyze public complaints and automatically classify their severity into three categories: HIGH, MEDIUM, and LOW.

Technologies Used

- Python
- Natural Language Processing (NLP)
- BERT Sentence Embeddings
- Sentence Transformers
- Scikit-learn
- Logistic Regression
- Pandas
- Matplotlib

Key Features

- Automatic complaint severity classification.
- BERT-based text embeddings.
- HIGH, MEDIUM, and LOW severity categories.
- Model training and evaluation.
- Confusion Matrix visualization.
- Complaint history stored in CSV format.

Project Files

- "app.py" – Complaint prediction application.
- "train_model.py" – Model training and evaluation.
- "complaint_classifier.pkl" – Trained classification model.
- "confusion_matrix.png" – Model evaluation visualization.
- "complaint_history.csv" – Complaint history.
- "data/" – Dataset folder.
- "model/" – Model folder.

How to Run

1. Install required libraries:
   "pip install pandas scikit-learn sentence-transformers joblib matplotlib"

2. Train the model:
   "python train_model.py"

3. Run the application:
   "python app.py"

Severity Categories

- HIGH – Emergency or serious complaints.
- MEDIUM – Important service-related complaints.
- LOW – General enquiries or information requests.

Project Objective

To automate complaint severity categorization using NLP and machine learning, helping prioritize complaints efficiently.