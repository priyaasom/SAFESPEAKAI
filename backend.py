from fastapi import FastAPI
from pydantic import BaseModel
import joblib

from fastapi.middleware.cors import CORSMiddleware

# Load trained model
model = joblib.load("model/safespeak_model.pkl")

app = FastAPI(title="SafeSpeakAI API")

# Enable CORS (Allow React to connect)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Request format
class Message(BaseModel):
    text: str


@app.get("/")
def home():
    return {"message": "SafeSpeakAI Backend is Running"}


@app.post("/predict")
def predict(msg: Message):

    message = msg.text

    prediction = model.predict([message])[0]
    prob = max(model.predict_proba([message])[0])

    risk_score = int(prob * 100)

    if prediction == "spam":
        status = "High Risk ⚠️"
    else:
        status = "Safe ✅"

    return {
        "input": message,
        "prediction": prediction,
        "status": status,
        "risk_score": risk_score
    }
