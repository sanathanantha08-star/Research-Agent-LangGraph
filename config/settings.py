"""
Configuration – all values loaded from .env
"""
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv(dotenv_path=Path(__file__).parent.parent / ".env")


class Settings:
    # Cohere
    COHERE_API_KEY: str = os.getenv("COHERE_API_KEY", "")
    COHERE_MODEL: str = os.getenv("COHERE_MODEL", "command-r-plus")

    # MongoDB  (checkpointer + episodic memory)
    MONGODB_URI: str = os.getenv("MONGODB_URI", "mongodb://localhost:27017")
    MONGODB_DB: str = os.getenv("MONGODB_DB", "research_agent")

    # News API (optional)
    NEWS_API_KEY: str = os.getenv("NEWS_API_KEY", "")

    # Agent
    MAX_SEARCH_RESULTS: int = int(os.getenv("MAX_SEARCH_RESULTS", "5"))
    MAX_ITERATIONS: int = int(os.getenv("MAX_ITERATIONS", "10"))

    # Logging
    LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")

    def validate(self):
        if not self.COHERE_API_KEY:
            raise ValueError(
                "COHERE_API_KEY is not set. Copy .env.example → .env and add your key."
            )
        return True


settings = Settings()