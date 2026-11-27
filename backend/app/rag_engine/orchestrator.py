"""
Real RAG Orchestrator for AgroPulse.
Retrieves agronomic context and uses Groq to generate safe, localized advice.
"""

import os
import json
from pathlib import Path
from dotenv import load_dotenv
from groq import Groq

# Load the .env file from the root directory so Python can read the API key
load_dotenv()

# Load Knowledge Base
KB_PATH = Path("knowledge_base.json")
with open(KB_PATH, "r", encoding="utf-8") as f:
    KNOWLEDGE_BASE = json.load(f)

# Initialize Groq Client with the key explicitly passed from the .env file
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

def generate_agronomic_advice(disease_id: str, humidity: float, temp: float) -> dict:
    """Retrieves context and generates bilingual advice."""
    
    # 1. RETRIEVAL: Get exact agronomic facts
    context = KNOWLEDGE_BASE.get(disease_id, KNOWLEDGE_BASE.get("Pepper__bell___healthy"))
    
    # 2. GENERATION: Prompt the LLM with strict guardrails
    prompt = f"""
    You are an expert agronomist helping a smallholder farmer in Pakistan.
    
    DIAGNOSIS: {context['disease_name_english']} ({context['disease_name_urdu']})
    ENVIRONMENT: Humidity is {humidity}%, Temperature is {temp}°C.
    FACTS: {context['cause']} | {context['organic_treatment']} | {context['chemical_treatment']}
    
    TASK:
    1. Explain the diagnosis simply in Urdu.
    2. Provide the treatment steps clearly in Urdu.
    3. Add a specific warning if Humidity > 75% (as it worsens bacterial diseases).
    4. Keep the tone empathetic and professional.
    
    OUTPUT FORMAT: Return ONLY the Urdu advice. Do not include English.
    """
    
    try:
        # Call Groq (Using Llama 3 for fast, high-quality Urdu generation)
        completion = client.chat.completions.create(
            model="qwen/qwen3.8-27b",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3, # Low temp for factual accuracy
            max_tokens=500
        )
        urdu_advice = completion.choices[0].message.content
        
        return {
            "status": "success",
            "disease": context['disease_name_english'],
            "advice_urdu": urdu_advice,
            "retrieved_facts": context
        }
        
    except Exception as e:
        print(f"❌ GROQ RAG ERROR: {e}")# Failsafe if Groq API is down or key is invalid
        return {
            "status": "fallback",
            "disease": context['disease_name_english'],
            "advice_urdu": f"ماہر سے مشورہ کریں۔ (Consult an expert for {context['disease_name_english']})",
            "retrieved_facts": context,
            "error": str(e)
        }