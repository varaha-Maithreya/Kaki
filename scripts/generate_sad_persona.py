import torch
import soundfile as sf
import numpy as np
import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from audio.model import CSMAudioGenerator

def main():
    print("Initializing CSM-1B to generate SAD Jasmine persona...")
    csm = CSMAudioGenerator("sesame/csm-1b", device="cuda" if torch.cuda.is_available() else "cpu")
    
    reference_audio = "persona/jasmine.wav"
    with open("persona/jasmine.txt", "r", encoding="utf-8") as f:
        reference_text = f.read().strip()
    
    # A slow, low-energy, heartbroken text to anchor the TTS to a sad timbre.
    sad_persona_text = "I'm Jasmine... I'm here if you need me... but honestly, I'm just feeling really, really down today."
    
    print(f"Generating SAD persona voice with text: '{sad_persona_text}'")
    
    audio = csm.generate(
        sad_persona_text, 
        emotion="sad", # Force temperature drop
        reference_audio_path=reference_audio, 
        reference_text=reference_text
    )
    
    if isinstance(audio, list):
        audio = audio[0]
        
    audio_np = audio.cpu().numpy()
    if audio_np.dtype == np.float16:
        audio_np = audio_np.astype(np.float32)
    if audio_np.ndim > 1:
        audio_np = audio_np.squeeze()
        
    sf.write("persona/jasmine_sad.wav", audio_np, csm.sample_rate)
    
    with open("persona/jasmine_sad.txt", "w", encoding="utf-8") as f:
        f.write(sad_persona_text)
        
    print("Successfully generated and saved persona/jasmine_sad.wav and persona/jasmine_sad.txt!")

if __name__ == "__main__":
    main()
