import asyncio
import time
from audio.dual_pipeline import DualEnginePipeline

async def main():
    print("Initializing Dual Engine Pipeline...")
    start = time.time()
    
    # Initialize the pipeline (this loads CSM-1B and the Jacobi MLP Head)
    pipeline = DualEnginePipeline(device="cuda")
    print(f"Pipeline initialized in {time.time() - start:.2f}s")
    
    print("\nStarting generation...")
    # Generate the filler instantly and CSM-1B asynchronously
    # (F5-TTS will trigger a subprocess and return instantly)
    # (CSM-1B will use the O(1) MLP head in a thread)
    filler_audio, csm_audio = await pipeline.stream_generate(
        filler_text="Well... let me think.",
        main_text="The dual engine architecture works perfectly by handing off the audio stream."
    )
    
    print(f"\nGeneration complete!")
    print(f"Filler Audio Path: {filler_audio}")
    print(f"Main Audio Path: {csm_audio}")

if __name__ == "__main__":
    asyncio.run(main())
