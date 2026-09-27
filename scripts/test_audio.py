import os
import sys
import re
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from audio.model import CSMAudioGenerator
from audio.audio_puppeteer import AudioPuppeteer
from emotion.emotional_mind import EmotionalMind, Personality
from emotion.simulated_body import SimulatedBody

class SmartAudioBuffer:
    """Wraps the AudioPuppeteer to ensure chunks are long enough for natural prosody."""
    def __init__(self, puppeteer, min_words=4):
        self.puppeteer = puppeteer
        self.buffer = ""
        self.min_words = min_words

    def stream(self, word_stream):
        for token in word_stream:
            self.buffer += token
            
            # Strip paralinguistic tags [pause], [sigh] to get an accurate spoken word count
            clean_words = re.sub(r'\[.*?\]', '', self.buffer).split()
            word_count = len(clean_words)
            
            # Hard stops ALWAYS trigger a flush, ending the intonation contour naturally
            is_hard_stop = bool(re.search(r'[.!?]', token))
            
            # Soft stops only trigger if the chunk has enough words to sound natural
            is_soft_stop = bool(re.search(r'[,:\-]', token)) and word_count >= self.min_words
            
            if is_hard_stop or is_soft_stop:
                self._flush()

        if self.buffer.strip():
            self._flush()

    def _flush(self):
        text_to_render = self.buffer.strip()
        if not text_to_render:
            return
            
        print(f"🎵 Rendering chunk: '{text_to_render}'")
        
        # Bypass the naive stream_to_audio loop and hit the rendering logic directly
        self.puppeteer._render_chunk(text_to_render) 
        self.buffer = ""

def main():
    print("Loading CSM-1B generator and Audio Puppeteer...")
    csm = CSMAudioGenerator()
    body = SimulatedBody()
    personality = Personality()
    mind = EmotionalMind(body, personality)
    puppeteer = AudioPuppeteer(mind, csm)
    
    # Wrap the puppeteer in the lookahead buffer
    smart_buffer = SmartAudioBuffer(puppeteer, min_words=4)
    
    # Spike arousal to test [stutter] logic!
    body.trigger_prediction_error(1.0)
    
    long_text = (
        "I just... [pause] I don't know what to do. [sigh] It's... [stutter] it's overwhelming. "
        "[breath] Yes! I would love to see that, [laugh] it sounds amazing."
    )
    
    print(f"\nOriginal text from LLM:\n{long_text}\n")
    print("Streaming through SmartAudioBuffer...\n")
    
    word_stream = (word + " " for word in long_text.split())
    
    # Use the smart buffer instead of the naive puppeteer.stream_to_audio
    smart_buffer.stream(word_stream)
    
    # Save the streamed audio that was accumulated
    csm.save_buffer("test_long_audio.wav")
    
    print("\nDone testing AudioPuppeteer!")

if __name__ == "__main__":
    main()