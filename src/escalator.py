import json
from src.config import CONFIDENCE_THRESHOLD, SENSITIVE_KEYWORDS

def assess_escalation_triggers(user_query: str, context_chunks: list) -> bool:
    # Trigger 1: Check sensitive keywords
    if any(word in user_query.lower() for word in SENSITIVE_KEYWORDS):
        return True
        
    # Trigger 2: If no chunks were returned, escalate
    if not context_chunks:
        return True
        
    # Trigger 3: Read scores safely with a fallback default value
    best_score = max([chunk.get("score", 0.0) for chunk in context_chunks])
    if best_score < CONFIDENCE_THRESHOLD:
        return True
        
    return False

def generate_handoff_summary(user_query: str, persona: str, context_chunks: list) -> str:
    # Use fallback .get() methods to safely construct the handoff summary
    best_score = max([chunk.get("score", 0.0) for chunk in context_chunks]) if context_chunks else 0.0
    sources = list(set([chunk.get("source", "Unknown Document") for chunk in context_chunks]))
    
    handoff_data = {
        "persona": persona,
        "detected_issue": user_query,
        "retrieved_sources": sources,
        "confidence_score": best_score,
        "recommended_action": "Manually inspect backend access credentials or coordinate finance adjustments immediately."
    }
    return json.dumps(handoff_data, indent=2)