import json
from typing import Tuple, Dict, List

class AppraisalEngine:
    def __init__(self, llm_client):
        # A lightweight LLM client used purely for fast classification
        self.llm = llm_client 
        
    def evaluate_input(self, user_text: str) -> Tuple[Dict[str, float], List[str]]:
        """Asks an LLM to score the emotional impact and extract entities."""
        
        system_prompt = """
        Analyze the following user message. How should the receiver feel, and what are the core entities discussed?
        Output ONLY a JSON object with these exact keys, using floats from 0.0 to 1.0 for emotions:
        {
            "emotions": {"joy": 0.0, "sadness": 0.0, "fear": 0.0, "anger": 0.0, "affection": 0.0, "surprise": 0.0},
            "entities": ["list", "of", "noun", "entities"]
        }
        """
        
        # We need to construct a message list for the llm.chat interface if it's Jasmine2Pipeline's llm
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_text}
        ]
        
        fallback = (
            {"joy": 0.0, "sadness": 0.0, "fear": 0.0, "anger": 0.0, "affection": 0.0, "surprise": 0.0},
            []
        )
        
        try:
            response = self.llm.chat(messages)
            raw_json = response.get("content", "{}").strip()
            
            # Remove markdown formatting if the model wrapped it
            if raw_json.startswith("```json"):
                raw_json = raw_json[7:]
            if raw_json.startswith("```"):
                raw_json = raw_json[3:]
            if raw_json.endswith("```"):
                raw_json = raw_json[:-3]
                
            data = json.loads(raw_json.strip())
            emotions = data.get("emotions", fallback[0])
            entities = data.get("entities", [])
            return emotions, entities
        except Exception as e:
            print(f"[AppraisalEngine] Error evaluating input: {e}")
            return fallback
