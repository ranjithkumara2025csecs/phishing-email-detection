
import re
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, ConfusionMatrixDisplay


def prepare_text(subject, body):
    text = str(subject) + " " + str(body)

    urls = re.findall(r'https?://\S+|www\.\S+', text, re.IGNORECASE)

    keywords = [
        "urgent", "verify", "password", "winner",
        "free", "claim", "suspended", "immediately",
        "click", "prize", "banking", "bonus"
    ]

    keyword_count = sum(text.lower().count(word) for word in keywords)

    features = [
        len(text),
        len(urls),
        keyword_count,
        text.count("!"),
        int("@" in text)
    ]

    feature_text = " ".join(
        f"feature_{i}_{value}" for i, value in enumerate(features)
    )

    return text + " " + feature_text


data = pd.read_csv("dataset/emails.csv")
data = data.dropna(subset=["subject", "body", "label"])

data["label"] = data["label"].str.lower()

data["text"] = data.apply(
    lambda row: prepare_text(row["subject"], row["body"]),
    axis=1
)

X = data["text"]
y = data["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

vectorizer = TfidfVectorizer(
    lowercase=True,
    stop_words="english",
    ngram_range=(1, 2)
)

X_train = vectorizer.fit_transform(X_train)
X_test = vectorizer.transform(X_test)

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("PHISHING EMAIL DETECTION")
print("------------------------")
print("Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(y_test, predictions, zero_division=0))

cm = confusion_matrix(
    y_test, predictions, labels=["phishing", "safe"]
)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Phishing", "Safe"]
)

display.plot(cmap="Blues")
plt.title("Phishing Email Confusion Matrix")
plt.savefig("confusion_matrix.png")
plt.show()

joblib.dump(
    {"model": model, "vectorizer": vectorizer},
    "phishing_model.pkl"
)

print("\nModel saved successfully!")
