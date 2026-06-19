from google import genai
from google.genai import types
from src.config import GEMINI_API_KEY

def generate_persona_response(user_query: str, persona: str, context_chunks: list) -> str:
    if persona == "Technical Expert":
        persona_instructions = (
            "You are a Senior Systems Engineer. Provide technical configurations, "
            "root-cause insights, exact API pathways, and detailed step-by-step troubleshooting. Keep text structured."
        )
    elif persona == "Frustrated User":
        persona_instructions = (
            "You are an empathetic Customer Care Specialist. Begin immediately with warm validation "
            "of their issue. Use simple language, and provide action-oriented bullet points. Avoid complex jargon."
        )
    else:  # Business Executive
        persona_instructions = (
            "You are a concise Client Relations Director. Focus on high-level operational impact, "
            "resolution timelines, and summaries. Avoid technical jargon and long paragraphs."
        )

    context_text = "\n\n".join([f"Source [{c['source']}]: {c['text']}" for c in context_chunks])
    
    full_system_prompt = (
        f"{persona_instructions}\n\n"
        "CRITICAL RULE: Base your responses ONLY on factual facts contained inside the context documents. "
        "Do not hallucinate or extrapolate.\n\n"
        f"FACTUAL CONTEXT:\n{context_text}"
    )

    client = genai.Client(api_key=GEMINI_API_KEY)
    # Change the model string inside your adaptive response generation block
    response = client.models.generate_content(
        model='gemini-2.5-flash',  # <-- Change this here as well
        contents=user_query,
        config=types.GenerateContentConfig(
            system_instruction=full_system_prompt,
            temperature=0.2
        )
    )
    return response.text