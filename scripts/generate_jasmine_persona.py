import torch
import soundfile as sf
import numpy as np
import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from audio.model import CSMAudioGenerator

def main():
    print("Initializing CSM-1B to generate native Jasmine persona...")
    csm = CSMAudioGenerator("sesame/csm-1b", device="cuda" if torch.cuda.is_available() else "cpu")
    
    reference_audio = "persona/archive/persona.wav"
    with open("persona/archive/persona.txt", "r", encoding="utf-8") as f:
        reference_text = f.read().strip()
    
    # The new foundational text that Jasmine will be built on. 
    # Must be highly expressive to capture dynamic range.
    new_persona_text = "Hey there, I'm Jasmine! I'm your new AI teleoperator. Let me dive into your sales pipeline and track down those sweet, sweet deals for you."
    
    print(f"Generating new persona voice with text: '{new_persona_text}'")
    
    audio = csm.generate(
        new_persona_text, 
        emotion="happy", # Force an upbeat generation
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
        
    sf.write("persona/jasmine.wav", audio_np, csm.sample_rate)
    
    with open("persona/jasmine.txt", "w", encoding="utf-8") as f:
        f.write(new_persona_text)
        
    print("Successfully generated and saved persona/jasmine.wav and persona/jasmine.txt!")

if __name__ == "__main__":
    main()
