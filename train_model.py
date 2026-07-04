import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
import joblib

# Load dataset
df = pd.read_csv("phishing_dataset.csv")

# Drop rows with missing text or label
df = df.dropna(subset=["text", "label"]).reset_index(drop=True)

# Optional sanity check
print("After cleaning:", df.isnull().sum())
print(f"Training samples: {len(df)}")


# Split train/test
X_train, X_test, y_train, y_test = train_test_split(df["text"], df["label"], test_size=0.2, random_state=42)

# Create pipeline: TF-IDF + Logistic Regression
model = Pipeline([
    (
        "tfidf",
        TfidfVectorizer(
            stop_words="english",
            max_features=5000,
            ngram_range=(1, 2)
        )
    ),
    ("clf", LogisticRegression(max_iter=300))
])

# Train
model.fit(X_train, y_train)

# Evaluate
print("Model accuracy:", model.score(X_test, y_test))

# Save model
joblib.dump(model, "phishing_model.joblib")
print("✅ Model saved as phishing_model.joblib")
