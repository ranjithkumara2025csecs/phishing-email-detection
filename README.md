
# Phishing Email Detection Using Machine Learning

## About the Project
This project detects phishing and legitimate emails using Machine Learning.

## Technologies Used
- Python
- Pandas
- Scikit-learn
- Matplotlib
- Joblib

## Features
- Phishing email detection
- Safe email detection
- URL extraction
- Suspicious keyword analysis
- Accuracy calculation
- Confusion matrix visualization

## Project Structure
```text
Phishing-Email-Detection/
│
├── dataset/
│   └── emails.csv
├── screenshots/
├── model.py
├── predict.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation

```bash
pip install -r requirements.txt
```

## Run the Project

Train the model:

```bash
python model.py
```

Test an email:

```bash
python predict.py
```

## Output
The model classifies emails as:
- Phishing
- Safe

It also displays accuracy and a confusion matrix.

## Disclaimer
This project is for educational purposes only.

