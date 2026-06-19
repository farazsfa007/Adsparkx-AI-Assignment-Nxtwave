import os
from dotenv import load_dotenv

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
CHROMA_DB_DIR = "./chroma_db"
COLLECTION_NAME = "support_kb"

# Configurable Escalation Criteria
CONFIDENCE_THRESHOLD = 0.45
SENSITIVE_KEYWORDS = ["billing", "refund", "legal", "lawsuit", "chargeback", "account modification"]