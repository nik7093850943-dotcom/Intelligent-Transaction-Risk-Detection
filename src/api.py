"""Task 7 demo: the model as a REST service.

Start:  uvicorn src.api:app --port 8000      Try it:  http://localhost:8000/docs
"""
from fastapi import FastAPI, HTTPException

from src.predict import load_model, predict_transaction

app = FastAPI(title="Transaction Risk Service")


@app.get("/health")
def health():
    _, metadata = load_model()
    return {"status": "ok", "model": metadata["model"],
            "trained_at": metadata["trained_at_utc"]}


@app.post("/predict")
def predict(transaction: dict):
    try:
        return predict_transaction(transaction)
    except ValueError as error:                 # bad input from the caller
        raise HTTPException(status_code=422, detail=str(error)) from None
