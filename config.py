import os
from dotenv import load_dotenv

# Load environment variables from .env
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(BASE_DIR, ".env"))

# Gemini API configuration
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

# Optional: without a key, forensics.py falls back to its built-in rules.



# File Upload Configuration
UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")

MAX_CONTENT_LENGTH = 10 * 1024 * 1024  # 10 MB

ALLOWED_EXTENSIONS = {"pdf", "png", "jpg", "jpeg"}


def allowed_file(filename):
    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS
    )

