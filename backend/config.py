"""Environment configuration loader.
Report reference: §5.2 System Architecture
"""
import os
from pathlib import Path
from dotenv import load_dotenv

# Load .env from project root (or backend/.env)
ROOT = Path(__file__).resolve().parent.parent
for p in (ROOT / ".env", ROOT / "backend" / ".env"):
    if p.exists():
        load_dotenv(p)
        break


class Settings:
    # Dataset
    DATASET_PATH: str = os.getenv("DATASET_PATH", "D:/Medley")
    PROCESSED_PATH: str = os.getenv("PROCESSED_PATH", "D:/Medley/processed")

    # Supabase
    SUPABASE_URL: str = os.getenv("SUPABASE_URL", "")
    SUPABASE_ANON_KEY: str = os.getenv("SUPABASE_ANON_KEY", "")
    SUPABASE_SERVICE_ROLE_KEY: str = os.getenv("SUPABASE_SERVICE_ROLE_KEY", "")

    # Model
    WINDOW_SIZE: int = int(os.getenv("WINDOW_SIZE", "30"))
    NUM_ANGLES: int = int(os.getenv("NUM_ANGLES", "8"))

    # Server
    HOST: str = os.getenv("HOST", "0.0.0.0")
    PORT: int = int(os.getenv("PORT", "8000"))


settings = Settings()