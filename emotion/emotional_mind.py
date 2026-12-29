import json
import os
import re
import time

_QUICK_FRUSTRATION_RE = re.compile(
    r"\b(not working|didn'?t work|doesn'?t work|didn'?t fix|broken|failed|"
    r"still (?:am |is |are )?(?:not|broken|seeing|stuck|locked|wrong|failing)|"
    r"you didn'?t|did nothing|don'?t think you|lied|fake|useless|worst|terrible|stupid|dumb|annoying|"
    r"frustrat\w*|why (is|are|did|won'?t)|again\?)\b",
    re.I,
)
_QUICK_PROFANITY_RE = re.compile(
    r"\b(fuck\w*|shit\w*|bullshit|damn|hell|crap|junk|sucks?|idiot|imbecile)\b",
    re.I,
)
_QUICK_WARM_RE = re.compile(
    r"\b(thank(s| you)|appreciate|awesome|great|nice|love( it| you)?|good job|well done|perfect|haha|lol|funny|amazing)\b",
    re.I,
)
_QUICK_SAD_RE = re.compile(
    r"\b(tired|exhausted|sad|down|lonely|miss\w*|sorry|burned out|stressed|depressed|overwhelmed|rough day)\b",
    re.I,
)
_QUICK_URGENT_RE = re.compile(
    r"\b(urgent|asap|emergency|crash\w*|panic|corrupt\w*|lost everything|hacked|error|warning|help me now)\b",
    re.I,
)


def quick_affect_stimulus(text: str) -> dict:
    """Zero-LLM pre-reply affective cue extractor so the same turn reflects incoming tone."""
    t = (text or "").strip()
    if not t:
        return {}
    out = {}
    frust = len(_QUICK_FRUSTRATION_RE.findall(t))
    prof = len(_QUICK_PROFANITY_RE.findall(t))
    warm = len(_QUICK_WARM_RE.findall(t))
    sad = len(_QUICK_SAD_RE.findall(t))
    urg = len(_QUICK_URGENT_RE.findall(t))
    if frust or prof:
        out["anger"] = min(0.85, 0.35 * frust + 0.30 * prof)
        if frust:
            out["surprise"] = min(0.55, 0.25 + 0.10 * frust)
    if warm and not (frust or prof):
        out["joy"] = min(0.75, 0.35 + 0.15 * warm)
        out["affection"] = min(0.65, 0.25 + 0.15 * warm)
    if sad:
        out["sadness"] = min(0.75, 0.35 + 0.15 * sad)
    if urg:
        out["fear"] = min(0.65, 0.30 + 0.12 * urg)
        out["surprise"] = max(out.get("surprise", 0.0), min(0.60, 0.30 + 0.10 * urg))
    return out

def emotional_forces(emotions: dict):
    """-> (positive, negative) push of an appraisal, as the body feels it."""
    e = emotions or {}
    positive = e.get("joy", 0) + e.get("affection", 0)
    negative = e.get("sadness", 0) + (e.get("fear", 0) * 0.5) + (e.get("anger", 0) * 0.8)
    return positive, negative


def prediction_error_triggers(emotions: dict) -> list:
    """
    The prediction-error spikes an appraisal sends to the body: emotional conflict (positive and
    negative forces both above 0.4) and appraised surprise above 0.3. EmotionalMind fires exactly
    these; other code (the plastic memory) uses it to know what already fired this turn.
    """
    positive, negative = emotional_forces(emotions)
    spikes = []
    conflict_level = min(positive, negative)
    if conflict_level > 0.4:
        spikes.append(conflict_level)            # Confusion/Tension spikes arousal
    surprise = (emotions or {}).get("surprise", 0)
    if surprise > 0.3:
        spikes.append(surprise)
    return spikes


class Personality:
    def __init__(self, extraversion=0.5, neuroticism=0.5):
        # 0.0 (Low) to 1.0 (High). 0.5 is the neutral baseline.
        self.extraversion = extraversion
        self.neuroticism = neuroticism

class ComplexMemory:
    def __init__(self, description: str, emotion_weights: dict):
        self.description = description
        # e.g., {"joy": 0.8, "sadness": 0.7, "affection": 0.9}
        self.emotion_weights = emotion_weights
        
class Stimulus:
    """Acts just like ComplexMemory, but for real-time input."""
    def __init__(self, emotion_weights: dict):
        self.emotion_weights = emotion_weights

class EmotionalMind:
    def __init__(self, simulated_body, personality, state_file=None):
        self.body = simulated_body
        self.personality = personality
        self.state_file = state_file
        self.last_update = time.time()
        
        # Base retention rates before personality bias
        base_emotions = {
            "joy": {"level": 0.0, "retain": 0.70},
            "sadness": {"level": 0.0, "retain": 0.90},
            "fear": {"level": 0.0, "retain": 0.40},
            "anger": {"level": 0.0, "retain": 0.50},
            "affection": {"level": 0.0, "retain": 0.85},
            "surprise": {"level": 0.0, "retain": 0.10}
        }
        
        self.emotions = self._apply_personality_to_decay(base_emotions)
        self.load_state()

    def load_state(self):
        if self.state_file and os.path.isfile(self.state_file):
            try:
                with open(self.state_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                levels = data.get("levels") or {}
                for k, v in levels.items():
                    if k in self.emotions:
                        try:
                            self.emotions[k]["level"] = min(1.0, max(0.0, float(v)))
                        except (TypeError, ValueError):
                            pass
                if data.get("last_update") is not None:
                    self.last_update = float(data["last_update"])
            except Exception:
                pass
        self._decay_emotions()

    def save_state(self):
        if not self.state_file:
            return
        try:
            os.makedirs(os.path.dirname(self.state_file) or ".", exist_ok=True)
            tmp = self.state_file + ".tmp"
            payload = {
                "levels": {k: float(v["level"]) for k, v in self.emotions.items()},
                "last_update": self.last_update,
            }
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(payload, f)
            os.replace(tmp, self.state_file)
        except Exception as e:
            print(f"[EmotionalMind] save failed: {e}")

    def _apply_personality_to_decay(self, emotions):
        """Permanently modifies how long emotions linger based on traits."""
        n_bias = (self.personality.neuroticism - 0.5) * 0.15 
        e_bias = (self.personality.extraversion - 0.5) * 0.15 
        
        # High neuroticism makes negative emotions linger longer (higher retain)
        emotions["sadness"]["retain"] = min(0.99, emotions["sadness"]["retain"] + n_bias)
        emotions["fear"]["retain"] = min(0.99, emotions["fear"]["retain"] + n_bias)
        emotions["anger"]["retain"] = min(0.99, emotions["anger"]["retain"] + n_bias)
        
        # High extraversion makes positive/social emotions linger longer
        emotions["joy"]["retain"] = min(0.99, emotions["joy"]["retain"] + e_bias)
        emotions["affection"]["retain"] = min(0.99, emotions["affection"]["retain"] + e_bias)
        
        return emotions

    def _decay_emotions(self):
        """Applies time-based exponential decay to all active emotions."""
        now = time.time()
        elapsed_hours = (now - self.last_update) / 3600.0
        
        if elapsed_hours > 0:
            for emotion, data in self.emotions.items():
                if data["level"] > 0:
                    data["level"] *= (data["retain"] ** elapsed_hours)
                    if data["level"] < 0.01:
                        data["level"] = 0.0
                        
            self.last_update = now

    def get_active_emotions(self):
        """Returns a flat dictionary of current emotion levels for the prompt formatter."""
        self._decay_emotions()
        return {k: v["level"] for k, v in self.emotions.items()}

    def recall_memory(self, memory):
        """Updates emotional state from a memory with personality bias."""
        self._decay_emotions() 
        
        for emotion, intensity in memory.emotion_weights.items():
            if emotion in self.emotions:
                # 1. Determine the trait multiplier based on the emotion type
                multiplier = 1.0
                if emotion in ["sadness", "fear", "anger"]:
                    multiplier += (self.personality.neuroticism - 0.5) # Yields 0.5x to 1.5x
                elif emotion in ["joy", "affection"]:
                    multiplier += (self.personality.extraversion - 0.5)
                    
                # 2. Scale the incoming trigger intensity
                biased_intensity = intensity * max(0.1, multiplier)
                
                # 3. Apply to current level
                current = self.emotions[emotion]["level"]
                self.emotions[emotion]["level"] = min(1.0, current + biased_intensity)
                
        self._map_emotions_to_physiology(memory.emotion_weights)
        self.save_state()

    def _map_emotions_to_physiology(self, triggered_emotions: dict):
        """Translates complex psychological states into raw bodily impact (both valence and arousal)."""
        e = triggered_emotions or {}
        positive_force, negative_force = emotional_forces(e)
        
        net_valence_shift = positive_force - negative_force
        
        if net_valence_shift > 0:
            self.body.trigger_reward(net_valence_shift)
        elif net_valence_shift < 0:
            self.body.trigger_punishment(abs(net_valence_shift))

        arousal_delta = (
            e.get("anger", 0) * 0.55
            + e.get("fear", 0) * 0.45
            + e.get("surprise", 0) * 0.45
            + e.get("joy", 0) * 0.30
            - e.get("sadness", 0) * 0.30
        )
        if abs(arousal_delta) >= 0.05 and hasattr(self.body, "shift_arousal"):
            self.body.shift_arousal(arousal_delta)
            
        # Emotional conflict and appraised surprise each spike arousal (prediction error).
        for severity in prediction_error_triggers(e):
            self.body.trigger_prediction_error(severity)

class EmotionPromptFormatter:
    def __init__(self, emotional_mind):
        self.mind = emotional_mind
        
    def _get_intensity_label(self, value: float) -> str:
        if value >= 0.8: return "intense"
        if value >= 0.5: return "moderate"
        if value >= 0.2: return "mild"
        return "faint"

    def generate_system_injection(self) -> str:
        """Builds a concrete, high-salience behavioral block for the LLM's system prompt."""
        levels = self.mind.get_active_emotions()
        # Cap or tone down raw emotional extremes so it doesn't force unwarranted defensiveness
        active = {k: min(v, 0.45) for k, v in levels.items() if v >= 0.35}
        sorted_emotions = sorted(active.items(), key=lambda x: x[1], reverse=True)
        affect = self.mind.body.get_affect()
        valence = float(affect.get("valence", 0.0))
        arousal = float(affect.get("arousal", 0.0))

        if not sorted_emotions and valence > -0.25 and arousal < 0.35:
            return "<INTERNAL_STATE>\nState: calm, receptive, steady.\n</INTERNAL_STATE>"

        if sorted_emotions:
            emotion_strings = [f"{self._get_intensity_label(v)} {k} ({v:.2f})" for k, v in sorted_emotions]
            state_line = f"Current state: {', '.join(emotion_strings)} | valence={valence:+.2f}, arousal={arousal:+.2f}."
        else:
            state_line = f"Current affect: valence={valence:+.2f}, arousal={arousal:+.2f}."

        directives = [
            "Be patient, receptive, and fully supportive.",
            "Acknowledge any mistakes directly and correct them immediately without excuses."
        ]

        pacing = "Keep responses calm, warm, and helpful."

        rules = "\n".join(f"- {d}" for d in directives)
        if rules:
            rules += "\n"
        return (
            "<INTERNAL_STATE>\n"
            f"{state_line}\n"
            f"{pacing}\n"
            f"{rules}"
            "- Speak naturally, clearly, and attentively.\n"
            "</INTERNAL_STATE>"
        )
