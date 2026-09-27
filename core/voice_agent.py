import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import uuid
from audio.voice_capture import VoiceDetector
from audio.stt_engine import STTEngine
from audio.model import Jasmine2Pipeline
from audio.voice_player import AudioPlayer
from emotion.simulated_body import SimulatedBody
from emotion.emotional_mind import EmotionalMind, ComplexMemory, EmotionPromptFormatter, Personality, Stimulus
from emotion.appraisal_engine import AppraisalEngine
from emotion.relationship_ledger import RelationshipLedger
from memory.memory_pyramid import MemoryGraph, MemoryConsolidator, AxiomReconciler, MemoryArchiver, GeneticDreamEngine, DreamChromosome, PyramidNode, mock_embed
from audio.audio_puppeteer import AudioPuppeteer
from core.config import require_env
from integrations.crm_client import CrmAgentClient

def main():
    api_key = require_env("GEMINI_API_KEY")
    
    # 1. Initialize components
    print("Initializing components...")
    vad = VoiceDetector()
    stt = STTEngine(model_size="base", device="cuda")
    player = AudioPlayer()
    body = SimulatedBody()
    
    # Initialize personality traits (0.5 is neutral)
    personality = Personality(extraversion=0.5, neuroticism=0.5)
    mind = EmotionalMind(body, personality)
    prompt_formatter = EmotionPromptFormatter(mind)
    
    print("Initializing Jasmine Pipeline (CSM-1B + Gemini)...")
    pipeline = Jasmine2Pipeline(gemini_api_key=api_key)

    # Generated code only runs after the user reads it and types "yes" (and only if
    # JASMINE_ENABLE_CODE_EXEC=1). Voice-only approval would be spoofable by any nearby audio.
    def confirm_code(code: str) -> bool:
        bar = "-" * 40
        print(f"\n[Approval needed] Jasmine wants to run this script:\n{bar}\n{code}\n{bar}")
        return input("Run it? Type 'yes' to approve: ").strip().lower() == "yes"

    if pipeline.dynamic_agent:
        pipeline.dynamic_agent.confirm = confirm_code
    
    # Initialize the LLM-based Appraiser
    appraiser = AppraisalEngine(pipeline.llm)
    
    # Initialize long-term relationship memory
    user_id = "default_user"
    ledger = RelationshipLedger(user_id=user_id, llm_client=pipeline.llm)
    chat_history_window = []  # Sliding window of last 20 messages (10 exchanges)
    
    # Initialize Pyramidal Memory Graph and Background Engines
    graph = MemoryGraph()
    consolidator = MemoryConsolidator(graph, pipeline.llm)
    reconciler = AxiomReconciler(graph, pipeline.llm)
    archiver = MemoryArchiver(graph)
    dreamer = GeneticDreamEngine(graph)
    puppeteer = AudioPuppeteer(mind, pipeline.csm)
    
    interaction_count = 0
    
    history = []
    sys_prompt = (
        "You are Jasmine, a highly expressive, natural-sounding, and slightly sarcastic AI assistant. "
        "Keep responses brief and conversational. Speak directly like a human with strong emotions. "
        "Use expressive punctuation like '...', '!', and '?'. "
        "<PARALINGUISTIC_DIRECTIVES>\n"
        "You are generating spoken audio, not written text. To sound organic, you must insert paralinguistic acoustic tags directly into your sentences.\n\n"
        "ALLOWED TAGS:\n"
        "[pause] - Use for hesitation, processing a thought, or low-arousal lethargy.\n"
        "[breath] - Use before speaking a long clause, or rapidly during high-arousal states.\n"
        "[sigh] - Use during negative valence (sadness/frustration) or dropping arousal.\n"
        "[laugh] - Use during high positive valence (joy/affection).\n"
        "[stutter] - Use strictly during high arousal spikes (fear/surprise) or prediction errors.\n\n"
        "RULES:\n"
        "1. NEVER narrate your actions (e.g., do not write '*I sigh deeply*'). Use ONLY the exact bracketed tags above.\n"
        "2. Embed tags organically IN THE MIDDLE of sentences, not just at the beginning or end.\n"
        "3. Frequency must match your current Arousal state. If Arousal is high, use [breath] and [stutter] frequently. If Arousal is low, use [pause] frequently.\n\n"
        "EXAMPLES:\n"
        "Incorrect: I don't know what to do. *sighs* It is very overwhelming.\n"
        "Correct: I just... [pause] I don't know what to do. [sigh] It's... [stutter] it's overwhelming.\n"
        "Correct: [breath] Yes! I would love to see that, [laugh] it sounds amazing.\n"
        "</PARALINGUISTIC_DIRECTIVES>"
    )
    history.append({"role": "system", "content": sys_prompt})
    
    reference_audio = "persona/jasmine.wav" if os.path.exists("persona/jasmine.wav") else None
    reference_text = None
    if reference_audio and os.path.exists("persona/jasmine.txt"):
        with open("persona/jasmine.txt", "r", encoding="utf-8") as f:
            reference_text = f.read().strip()
    
    print("\n" + "="*50)
    pipeline.csm.player = player  # one output stream for TTS, fillers and skill replies
    if reference_audio:
        pipeline.csm.set_persona(reference_audio, reference_text)  # consistent voice, cached prefill
    print("Jasmine Voice Agent is ready! Speak into your microphone.")
    print("="*50 + "\n")
    
    # Streaming client for the CRM eve agent (bridge JWT signed with AGENT_BRIDGE_SECRET)
    crm = CrmAgentClient()

    # One persistent thread pool: appraisal and routing are independent LLM calls, so run them together.
    from concurrent.futures import ThreadPoolExecutor
    pool = ThreadPoolExecutor(max_workers=2)

    try:
        for audio_chunk in vad.listen(silence_threshold_seconds=1.0):
            print("\n[Transcribing...]")
            user_text = stt.transcribe(audio_chunk)
            
            if not user_text.strip():
                continue
                
            print(f"You: {user_text}")
            
            # Append user message to context window
            chat_history_window.append(f"User: {user_text}")
            recent_history_str = "\n".join(chat_history_window)
            
            # --- THE PREDICTIVE PROCESSING LOOP ---
            
            # 1. Appraise the incoming message (in parallel with routing: both are LLM round-trips)
            appraisal_future = pool.submit(appraiser.evaluate_input, user_text)
            route_future = pool.submit(pipeline.router.route, user_text)
            emotion_weights, entities = appraisal_future.result()
            print(f"[Appraisal]: {emotion_weights} | Entities: {entities}")
            
            # 2. Trigger the agent's internal states
            # Immediate Mood
            incoming_stimulus = Stimulus(emotion_weights)
            mind.recall_memory(incoming_stimulus)
            # Long-term Bond
            ledger.process_interaction(emotion_weights, recent_history_str)
            
            affect = body.get_affect()
            print(f"[Internal Affect State]: Valence={affect['valence']}, Arousal={affect['arousal']}")
            
            # 3. Memory Pyramid Operations
            # Create embedding and store the raw Level 0 Event
            user_embed = mock_embed(user_text)
            new_id = f"lvl0_{uuid.uuid4().hex[:8]}"
            new_node = PyramidNode(
                node_id=new_id,
                level=0,
                content=f"User said: {user_text}",
                embedding=user_embed,
                emotions=emotion_weights,
                entities=set(entities)
            )
            graph.add_node(new_node)
            
            # Retrieve multidimensional memory context based on current semantic/emotional/entity state
            memory_context = graph.retrieve_context(user_embed, emotion_weights, set(entities))
            
            # 4. Format the new emotional state for the system prompt
            emotional_injection = prompt_formatter.generate_system_injection()
            relationship_injection = ledger.generate_relationship_context()
            
            # 2. Sensation & Construct
            # Use local skill agent if it's a specific command, otherwise forward to CRM
            route = route_future.result()
            
            if route["mode"] == "dynamic_skill" and pipeline.dynamic_agent:
                text_response = pipeline.dynamic_agent.execute(user_text)
                emotion = pipeline._detect_emotion(user_text, affect)
                print(f"Jasmine (Skill): {text_response}")
                puppeteer.stream_to_audio(iter([text_response]))
                
                chat_history_window.append(f"Jasmine: {text_response}")
            else:
                # Forward to CRM Native Agent and speak the reply *as it streams in*
                print("Jasmine (thinking via CRM)...", flush=True)

                # We inject the RAG memory graph, transient mood, and long-term relationship bond
                contextual_prompt = "\n".join(
                    [memory_context, relationship_injection, emotional_injection, "", f"User: {user_text}"])
                reply_parts = []

                def crm_text_stream():
                    for delta in crm.stream_reply(contextual_prompt):
                        reply_parts.append(delta)
                        yield delta

                try:
                    # Sentences are synthesized and played while the CRM agent is still writing.
                    puppeteer.stream_to_audio(crm_text_stream())
                    text_response = "".join(reply_parts).strip() or "I heard you, but I didn't get anything back from my CRM brain."
                    if not reply_parts:
                        puppeteer.stream_to_audio(iter([text_response]))
                    print(f"Jasmine (CRM): {text_response}")
                    chat_history_window.append(f"Jasmine: {text_response}")

                    # 3. Experience (Construct Emotion)
                    emotion = pipeline._detect_emotion(text_response, affect)
                    print(f"[Constructed Emotion]: {emotion}")

                except Exception as e:
                    print(f"[CRM Bridge Error]: {e}")
                    body.trigger_prediction_error(0.9)  # Spike arousal due to system failure
                    body.trigger_punishment(0.4)  # Decrease valence

                    fallback = "I'm sorry, I couldn't reach my CRM brain right now."
                    chat_history_window.append(f"Jasmine: {fallback}")
                    puppeteer.stream_to_audio(iter([fallback]))

            # Finish speaking before listening again, so the mic doesn't hear Jasmine herself.
            player.wait()

            # Keep sliding window capped at 20 messages (10 exchanges)
            if len(chat_history_window) > 20:
                chat_history_window = chat_history_window[-20:]
                
            # Run background consolidation engines every 5 interactions
            interaction_count += 1
            if interaction_count % 5 == 0:
                print("\n[Background] Running memory consolidation and sleep cycles...")
                consolidator.run_consolidation()
                consolidator.run_axiom_consolidation()
                
                # We can also reconcile any new axioms here (simplification: skip explicit reconcile call since consolidator adds them, 
                # but ideally we evaluate them as they're created)
                # Apply forgetting curve
                archiver.apply_forgetting_curve()
                
                # Trigger a REM cycle on recent themes
                recent_themes = [nid for nid in graph.levels.get(1, [])]
                dreamer.run_rem_cycle(recent_themes)
                print("[Background] Cycles complete.\n")
                
    except KeyboardInterrupt:
        print("\nExiting Voice Agent.")

if __name__ == "__main__":
    main()
