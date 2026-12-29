import time
import json
import os

class SimulatedBody:
    """
    Maintains the raw Affect (physical state) of the agent.
    Valence: -1.0 (unpleasant) to 1.0 (pleasant).
    Arousal: -1.0 (calm/lethargic) to 1.0 (excited/agitated).
    """
    # Homeostatic baselines - representing a relaxed, content resting state
    BASE_VALENCE = 0.1   
    BASE_AROUSAL = -0.2  
    
    # Decay rates (percentage of distance from baseline retained per hour)
    VALENCE_RETAIN = 0.95  # Slow decay: loses 5% per hour
    AROUSAL_RETAIN = 0.50  # Fast decay: loses 50% per hour

    def __init__(self, state_file="data/affect_state.json"):
        # state_file=None: a body that lives only in memory (a per-conversation mood, see core/people.py).
        self.state_file = state_file
        self.valence = self.BASE_VALENCE
        self.arousal = self.BASE_AROUSAL
        self.last_update = time.time()
        self._needs_save = False 
        self.load_state()

    def load_state(self):
        if self.state_file and os.path.exists(self.state_file):
            try:
                with open(self.state_file, 'r') as f:
                    data = json.load(f)
                    self.valence = data.get('valence', self.BASE_VALENCE)
                    self.arousal = data.get('arousal', self.BASE_AROUSAL)
                    self.last_update = data.get('last_update', time.time())
            except Exception:
                pass
        self._decay()

    def save_state(self, force=False):
        """
        Writes state to disk only if changes occurred. 
        Should be called by a background timer or during graceful shutdown.
        """
        if not self.state_file or (not self._needs_save and not force):
            return
            
        os.makedirs(os.path.dirname(self.state_file), exist_ok=True)
        try:
            with open(self.state_file, 'w') as f:
                json.dump({
                    'valence': self.valence,
                    'arousal': self.arousal,
                    'last_update': self.last_update
                }, f)
            self._needs_save = False
        except Exception as e:
            print(f"Failed to save state: {e}")

    def _decay(self):
        """Decay affect toward baselines independently over time."""
        now = time.time()
        elapsed_hours = (now - self.last_update) / 3600.0
        
        if elapsed_hours > 0:
            v_dist = self.valence - self.BASE_VALENCE
            a_dist = self.arousal - self.BASE_AROUSAL
            
            # Apply exponential decay based on elapsed time
            self.valence = self.BASE_VALENCE + (v_dist * (self.VALENCE_RETAIN ** elapsed_hours))
            self.arousal = self.BASE_AROUSAL + (a_dist * (self.AROUSAL_RETAIN ** elapsed_hours))
            
            self.last_update = now
            self._needs_save = True

    def trigger_prediction_error(self, severity: float, source: str = "appraisal"):
        """Surprise spikes arousal. Each spike is noted (with who fired it) so memory can treat a
        recent prediction error as a reason to remember."""
        self._decay()
        self.arousal = min(1.0, self.arousal + (severity * 0.5))
        self._needs_save = True
        self.prediction_errors = (getattr(self, "prediction_errors", []) + [(time.time(), float(severity), source)])[-20:]

    def shift_arousal(self, delta: float):
        """Move arousal directly in response to high- or low-activation emotions."""
        self._decay()
        self.arousal = max(-1.0, min(1.0, self.arousal + float(delta)))
        self._needs_save = True

    def recent_prediction_error(self, since: float, exclude_source: str = None) -> float:
        """The largest prediction-error spike since `since` (epoch seconds), 0.0 if none."""
        spikes = [s for t, s, src in getattr(self, "prediction_errors", []) if t >= since and src != exclude_source]
        return max(spikes, default=0.0)

    ANTICIPATION_MAX_RISE = 0.3   # most that worry about upcoming events can add to arousal (gentle, capped)

    def anticipate(self, level: float):
        """Anticipatory concern (emotion/anticipation.py): 0..1, set on every background tick. It lifts
        the arousal that get_affect() reports by at most ANTICIPATION_MAX_RISE; it fades by itself if the
        ticks stop, and it never touches valence or the prediction-error record."""
        self.anticipation = min(1.0, max(0.0, float(level)))
        self._anticipation_at = time.time()

    def _anticipation_now(self) -> float:
        level = getattr(self, "anticipation", 0.0)
        if not level:
            return 0.0
        hours = max(0.0, time.time() - getattr(self, "_anticipation_at", time.time())) / 3600.0
        return level * (self.AROUSAL_RETAIN ** hours)

    def trigger_reward(self, amount: float):
        """Positive outcome. Impact is amplified if the agent is highly aroused."""
        self._decay()
        # Arousal acts as a multiplier (1.0 at minimum arousal, up to 2.0 at max)
        arousal_multiplier = 1.0 + max(0.0, self.arousal) 
        self.valence = min(1.0, self.valence + (amount * 0.3 * arousal_multiplier))
        self._needs_save = True

    def trigger_punishment(self, amount: float):
        """Negative outcome. Impact is amplified if the agent is highly aroused."""
        self._decay()
        arousal_multiplier = 1.0 + max(0.0, self.arousal)
        self.valence = max(-1.0, self.valence - (amount * 0.3 * arousal_multiplier))
        self._needs_save = True

    def get_affect(self):
        self._decay()
        arousal = min(1.0, self.arousal + self.ANTICIPATION_MAX_RISE * self._anticipation_now())
        return {
            "valence": round(self.valence, 3),
            "arousal": round(arousal, 3)
        }
