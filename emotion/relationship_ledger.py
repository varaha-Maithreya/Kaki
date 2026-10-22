import json
import os

class RelationshipLedger:
    def __init__(self, user_id: str, llm_client, storage_dir="data/relationships/"):
        self.filepath = os.path.join(storage_dir, f"{user_id}.json")
        self.journal_path = os.path.join(storage_dir, f"{user_id}_journal.txt")
        self.llm = llm_client
        
        # Current metrics
        self.trust = 0.5      
        self.intimacy = 0.0   
        self.friction = 0.0   
        
        # Snapshots from the last journal generation
        self.last_log_trust = 0.5
        self.last_log_intimacy = 0.0
        self.last_log_friction = 0.0
        
        # The delta required to trigger a new entry (a 20% shift)
        self.JOURNAL_THRESHOLD = 0.20 
        
        self.load()

    def load(self):
        if os.path.exists(self.filepath):
            with open(self.filepath, 'r') as f:
                data = json.load(f)
                self.trust = data.get('trust', 0.5)
                self.intimacy = data.get('intimacy', 0.0)
                self.friction = data.get('friction', 0.0)
                
                self.last_log_trust = data.get('last_log_trust', self.trust)
                self.last_log_intimacy = data.get('last_log_intimacy', self.intimacy)
                self.last_log_friction = data.get('last_log_friction', self.friction)

    def save(self):
        os.makedirs(os.path.dirname(self.filepath), exist_ok=True)
        with open(self.filepath, 'w') as f:
            json.dump({
                "trust": self.trust,
                "intimacy": self.intimacy,
                "friction": self.friction,
                "last_log_trust": self.last_log_trust,
                "last_log_intimacy": self.last_log_intimacy,
                "last_log_friction": self.last_log_friction
            }, f)

    def process_interaction(self, emotion_weights: dict, recent_chat_history: str):
        """Updates metrics and checks if a semantic memory should be written."""
        lr = 0.02
        
        # Positive emotions slowly build trust and intimacy
        positive = emotion_weights.get("affection", 0) + emotion_weights.get("joy", 0)
        self.trust = min(1.0, self.trust + (positive * lr))
        self.intimacy = min(1.0, self.intimacy + (positive * (lr / 2)))

        # Hostile emotions build friction and rapidly destroy trust
        hostile = emotion_weights.get("anger", 0) + emotion_weights.get("fear", 0)
        self.trust = max(0.0, self.trust - (hostile * (lr * 2.0))) # Trust breaks faster than it builds
        self.friction = min(1.0, self.friction + (hostile * lr))
        
        # Vulnerable emotions (sadness) increase intimacy but don't build trust directly
        vulnerable = emotion_weights.get("sadness", 0)
        self.intimacy = min(1.0, self.intimacy + (vulnerable * lr))
        
        # Check if the relationship has shifted enough to warrant a memory
        self._check_journal_thresholds(recent_chat_history)
        self.save()

    def _check_journal_thresholds(self, recent_chat_history: str):
        """Measures drift and triggers the LLM if the threshold is crossed."""
        trust_drift = abs(self.trust - self.last_log_trust)
        intimacy_drift = abs(self.intimacy - self.last_log_intimacy)
        friction_drift = abs(self.friction - self.last_log_friction)
        
        # If any metric has moved by 0.20 or more since the last log
        if max(trust_drift, intimacy_drift, friction_drift) >= self.JOURNAL_THRESHOLD:
            self._generate_journal_entry(recent_chat_history)
            
            # Reset snapshots to the new baseline
            self.last_log_trust = self.trust
            self.last_log_intimacy = self.intimacy
            self.last_log_friction = self.friction

    def _generate_journal_entry(self, recent_chat_history: str):
        """Synthesizes the numerical shift into a semantic narrative."""
        if self.llm is None:         # no helper model configured: the numbers still update, no journal
            return
        prompt = f"""
        You are an AI reflecting on your evolving relationship with a user.
        Previous state: Trust({self.last_log_trust:.2f}), Intimacy({self.last_log_intimacy:.2f}), Friction({self.last_log_friction:.2f})
        New state: Trust({self.trust:.2f}), Intimacy({self.intimacy:.2f}), Friction({self.friction:.2f})
        
        Recent conversation context:
        {recent_chat_history}
        
        Write a brief, first-person journal entry (1-2 sentences) explaining WHY your feelings changed based on the conversation context. 
        Focus strictly on the emotional shift. Do not use numbers.
        """
        
        try:
            messages = [{"role": "system", "content": prompt}]
            response = self.llm.chat(messages)
            entry = response.get("content", "").strip()
            if entry:
                # Append the new memory to a running text log
                with open(self.journal_path, "a") as f:
                    f.write(f"- {entry}\n")
        except Exception as e:
            print(f"[Ledger] Failed to generate journal entry: {e}")

    def generate_relationship_context(self) -> str:
        """Translates the mathematical bond into a prompt injection."""
        if self.trust > 0.8:
            dynamic = "You deeply trust this user. You speak to them like a close confidant."
        elif self.trust < 0.3:
            dynamic = "You distrust this user. You are guarded, brief, and highly defensive."
        else:
            dynamic = "You are warmly neutral toward this user."
            
        # Words, not numbers: the model gets a felt sense of the bond, never its raw metrics.
        closeness = ("You feel close to them." if self.intimacy > 0.6 else
                     "You're getting to know each other." if self.intimacy > 0.25 else "You don't know them well yet.")
        tension = ("There has been real tension between you lately." if self.friction > 0.5 else
                   "There's been a little friction." if self.friction > 0.2 else "")
        return "<RELATIONSHIP>\n" + " ".join(x for x in (dynamic, closeness, tension) if x) + "\n</RELATIONSHIP>"
