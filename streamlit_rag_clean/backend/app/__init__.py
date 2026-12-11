# Read settings (GROQ_API_KEY, SENTIMENT_MODEL_DIR, ...) from the .env file before anything else.
try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass
