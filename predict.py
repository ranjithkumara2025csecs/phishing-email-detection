
import joblib
from model import prepare_text

saved_data = joblib.load("phishing_model.pkl")

model = saved_data["model"]
vectorizer = saved_data["vectorizer"]

print("PHISHING EMAIL DETECTION SYSTEM")
print("--------------------------------")

subject = input("Enter email subject: ")
body = input("Enter email message: ")

email = prepare_text(subject, body)

email_vector = vectorizer.transform([email])

prediction = model.predict(email_vector)[0]

print("\nEmail Classification:")

if prediction == "phishing":
    print("PHISHING EMAIL")
else:
    print("SAFE EMAIL")

print("\nThis is an educational prediction, not a security guarantee.")
