import os
import sys
import time
import torch
import soundfile as sf
import numpy as np

if sys.stdout.encoding != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8')

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from audio.model import CSMAudioGenerator

def get_long_text():
    return """Oh, goody—another tale of a shiny man in metal pants going up against a giant, misunderstood reptile. Fine, let's do this! Our "hero" is Sir Alistair, and honestly? The guy was dripping sweat before he even reached the cave. He’s standing at the mouth of the Brimstone Crag—which smells exactly like sulfur and poor life choices—clutching a sword that's frankly a little too heavy for him. He tries to look majestic, but—um—it’s a bit hard to carry off the "noble protector of the realm" vibe when your knees are quite literally knocking together inside your greaves.

Then, the main event arrives. Out of the pitch-black cavern slithers Vermithrax. This isn't just some oversized lizard—it's a mountain of crimson scales, claws the size of scythes, and eyes that glow like dying embers. Alistair, instead of doing the sensible thing and running for his life, decides this is the perfect moment to deliver his rehearsed monologue about the "honor of the crown" and "eternal justice." Vermithrax just blinks, lets out a low rumble that vibrates right through Alistair's dental work, and exhales a casual plume of black smoke. Ah! There is nothing quite like the smell of charred hope in the morning.

The actual fight is a total, chaotic mess. Vermithrax unleashes a torrent of white-hot flame, and Alistair does this spectacularly undignified, armor-clanking dive behind a boulder. His gorgeous silk helmet plume? Toast. But, somehow—by some absolute miracle—the knight scrambles up the rock face while the beast is inhaling, and leaps. He drives his family heirloom sword right into the one unarmored patch under the dragon's throat. The beast roars, thrashes, and collapses with a final, dramatic shudder. Alistair wins, I guess—if you count standing in a pile of ash, covered in blue monster blood, and smelling like singed hair as winning. But hey, he got his legend!"""

def main():
    print("=== CSM-1B Chunking Strategies Test ===\n")
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading CSM-1B on {device}...")
    
    # Initialize only the CSM generator (skip LLM to save memory)
    csm = CSMAudioGenerator("sesame/csm-1b", device=device)
    
    long_text = get_long_text()
    reference_audio = "persona/jasmine.wav" if os.path.exists("persona/jasmine.wav") else None
    
    reference_text = None
    if reference_audio and os.path.exists("persona/jasmine.txt"):
        with open("persona/jasmine.txt", "r", encoding="utf-8") as f:
            reference_text = f.read().strip()
            
    print(f"\n[Test Text Loaded]: {len(long_text.split())} words, {len(long_text)} characters.")
    print("Ready to run strategies.")

    print("\n--- STRATEGY 3: Incremental Context Feeding ---")
    history = []
    
    # 1. Initialize anchor context
    if reference_audio and reference_text:
        audio_array, _ = sf.read(reference_audio)
        history.append({
            "role": "0",
            "content": [
                {"type": "text", "text": reference_text},
                {"type": "audio", "path": audio_array}
            ]
        })
        
    sentences = [s.strip() for s in long_text.split('.') if s.strip()]
    merged_audio = []
    
    start_time = time.time()
    for i, sentence in enumerate(sentences[:3]): # Test with first 3 sentences
        sentence = sentence + "."
        print(f"Generating Chunk {i+1}: '{sentence}'")
        
        # 2. Append new text
        history.append({
            "role": "0",
            "content": [{"type": "text", "text": sentence}]
        })
        
        # 3. Generate
        inputs = csm.processor.apply_chat_template(
            history,
            tokenize=True,
            return_dict=True,
        ).to(device)
        
        for k, v in inputs.items():
            if torch.is_tensor(v) and v.is_floating_point():
                inputs[k] = v.to(csm.model.dtype)
        with torch.no_grad():
            output = csm.model.generate(**inputs, output_audio=True, do_sample=False, max_new_tokens=500)
            
        if isinstance(output, list) or isinstance(output, tuple):
            output = output[0]
            
        chunk_audio = output.cpu().numpy().astype(np.float32)
        if chunk_audio.ndim > 1:
            chunk_audio = chunk_audio.squeeze()
        merged_audio.append(chunk_audio)
        
        # 4. Append generated audio to the current message's content
        history[-1]["content"].append({"type": "audio", "path": chunk_audio})
        
    print(f"Strategy 3 completed in {time.time() - start_time:.2f}s")
    
    final_audio = np.concatenate(merged_audio)
    sf.write("tests/strategy3_output.wav", final_audio, 24000)
    print("Saved to tests/strategy3_output.wav")

if __name__ == "__main__":
    main()
