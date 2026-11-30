"""FastAPI entry point."""
from fastapi import FastAPI, WebSocket
from fastapi.middleware.cors import CORSMiddleware
from backend.websocket import workout_websocket
from backend.config import settings

app = FastAPI(title="FitAI API", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
def root():
    return {"status": "ok", "service": "FitAI"}

@app.get("/health")
def health():
    return {"status": "healthy", "dataset_path": settings.DATASET_PATH}

@app.websocket("/ws/workout")
async def ws_workout(websocket: WebSocket):
    await workout_websocket(websocket)
