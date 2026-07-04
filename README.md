# Phishing Detection API

A machine learning based API that detects phishing messages from chat text and classifies them as **phishing** or **safe** with probability scoring.

## Features
- Real-time phishing detection
- ML-based classification
- Probability score output
- Message history storage
- Model retraining support
- AWS EC2 deployment

## Tech Stack
- Python
- FastAPI
- Scikit-learn
- SQLite
- AWS EC2

## ML Approach
The project uses:

### TF-IDF (Term Frequency – Inverse Document Frequency)
Converts text messages into numerical vectors.

### Logistic Regression
Binary classification model used to classify:
- phishing
- safe

### Heuristic Fallback
Before ML integration, rule-based detection was used using:
- suspicious keywords
- URL detection
- urgency words
- OTP/payment requests

If ML model fails, heuristic detection can still classify messages.

## Architecture

```text
Client
  ↓
FastAPI Server
  ↓
ML Prediction Engine
  ↓
SQLite Database
```

## API Endpoints

### POST /predict
Predicts phishing probability.

### GET /history
Returns message history.

### GET /health
Checks API health.

### POST /retrain
Retrains model with updated dataset.

## Setup

Install dependencies:
```bash
pip install -r requirements.txt
```

Train model:
```bash
python train_model.py
```

Run server:
```bash
uvicorn chat_server:app --host 0.0.0.0 --port 8000
```

Open API docs:
```text
http://127.0.0.1:8000/docs
```

## Sample Prediction

Input:
```json
{
  "text":"Verify your account immediately"
}
```

Output:
```json
{
  "label":"phishing",
  "probability":0.91
}
```
 //checking if the files exist
C:\phishing_api>dir

//checking if .venv is installed
C:\phishing_api>dir /a 

//command for activating .venv
C:\phishing_api>.venv\Scripts\activate  

//checking python version and make sure to download the pacckages related
// to pyhton incase if it's not download yet

(.venv) C:\phishing_api>python --version
Python 3.11.0

(.venv) C:\phishing_api>pip --version

//start the local server 
(.venv) C:\phishing_api>uvicorn chat_server:app --host 127.0.0.1 --port 8000 --reload

## Architecture Diagram
![Architecture](screenshots/phishing_arc.png)




