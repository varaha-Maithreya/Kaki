"""
The console voice agent: microphone -> STT -> emotion/memory -> tools or the CRM brain -> CSM voice.

After appraisal, each user turn is also learned by the emotion-gated plastic memory (memory/
plastic_memory.py) with the current valence, arousal and surprise, and what it recalls goes into the
brain's prompt next to the memory pyramid. It sleeps (consolidates) in the background when Kaki is idle.

Kaki's inner life (core/inner_life.py) rides along: the constitution, her felt urges and her purpose
go into the prompt (words only), and each turn feeds her drives with what actually happened: thanks
or corrections, the relationship ledger's trust change, tool outcomes, surprise per topic, and the
resources the turn used. Its slow sleep (purpose refinement, one evolution step) runs on the
engine's background tick.

Reasoning side jobs (appraisal, memory consolidation, tool routing, the code-writing fallback) use
the helper LLM chosen in Settings > Brain, so any provider works. Tool calls that need approval are
shown here and run only after you type "yes".
"""
import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import threading
import time
import uuid
from audio.voice_capture import VoiceDetector
from audio.stt_engine import STTEngine
from audio.voice_player import AudioPlayer
from emotion.simulated_body import SimulatedBody
from emotion.emotional_mind import EmotionalMind, ComplexMemory, EmotionPromptFormatter, Personality, Stimulus
from emotion.appraisal_engine import AppraisalEngine
from emotion.relationship_ledger import RelationshipLedger
from memory.memory_pyramid import MemoryGraph, MemoryConsolidator, AxiomReconciler, MemoryArchiver, GeneticDreamEngine, DreamChromosome, PyramidNode
from memory.embeddings import embed
from audio.audio_puppeteer import AudioPuppeteer
from core.agent import ToolAgent
from core.config import get_env
from core.engine import engine


def _build_pipeline(helper):
    """
    Kaki2Pipeline (audio/model.py) builds its reasoning LLM itself: Gemini when given a key, else a
    local Qwen model on the GPU. When a helper LLM is configured in Settings > Brain (any provider),
    hand that in instead, so no particular provider or SDK is required.
    """
    from audio import model as kaki_model
    if helper is None:
        key = get_env("GEMINI_API_KEY")
        if not key:
            print("No helper LLM is configured (Settings > Brain), so the local reasoning model will load.")
        return kaki_model.Kaki2Pipeline(gemini_api_key=key)
    return kaki_model.Kaki2Pipeline(llm=helper)


def main():
    helper = engine.helper_llm()
    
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
    
    print(f"Initializing Kaki Pipeline (CSM-1B + {helper.cfg.spec.name if helper else 'local reasoning model'})...")
    pipeline = _build_pipeline(helper)

    # Generated code and every approval-required tool call (lights, MQTT, robots, calendar, MCP
    # skills) only run after the user reads them and types "yes". Voice-only approval would be
    # spoofable by any nearby audio.
    def confirm_code(code: str) -> bool:
        bar = "-" * 40
        print(f"\n[Approval needed] Kaki wants to run this script:\n{bar}\n{code}\n{bar}")
        return input("Run it? Type 'yes' to approve: ").strip().lower() == "yes"

    def confirm_action(tool_name: str, summary: str) -> bool:
        bar = "-" * 40
        print(f"\n[Approval needed] Kaki wants to do this ({tool_name}):\n{bar}\n{summary}\n{bar}")
        return input("Allow it? Type 'yes' to approve: ").strip().lower() == "yes"

    if pipeline.dynamic_agent:
        pipeline.dynamic_agent.confirm = confirm_code

    # Structured tools (tools/): one LLM pass picks a tool or passes the turn to the conversation brain.
    engine.approvals.confirm = confirm_action
    engine.start_tools()
    tool_agent = ToolAgent(helper, engine.tools, engine.approvals) if helper else None

    def route_turn(text: str) -> dict:
        if tool_agent is not None and len(engine.tools):
            decision = tool_agent.decide(text)
            return decision if decision["mode"] == "tools" else {"mode": "cloud", "handler": "crm"}
        # No tools configured: the old intent classifier decides whether to write code instead.
        return pipeline.router.route(text)
    
    # Initialize the LLM-based Appraiser
    appraiser = AppraisalEngine(pipeline.llm, priorities=lambda: engine.inner_life().self_model.priorities)
    
    # Initialize long-term relationship memory. The console is the owner's own microphone: it stays
    # single-owner (this file name is kept so existing data loads). Other people get their own ledger in
    # data/people/<person_id>/ through core/people.py, and never touch this one.
    user_id = "default_user"
    ledger = RelationshipLedger(user_id=user_id, llm_client=pipeline.llm)
    chat_history_window = []  # Sliding window of last 20 messages (10 exchanges)
    
    # Initialize Pyramidal Memory Graph and Background Engines
    graph = MemoryGraph()
    from core import identity
    identity.seed_pyramid(graph)        # her origin story as a few axioms at the top (the owner's pyramid only)
    consolidator = MemoryConsolidator(graph, pipeline.llm)
    reconciler = AxiomReconciler(graph, pipeline.llm)
    archiver = MemoryArchiver(graph)
    dreamer = GeneticDreamEngine(graph)
    puppeteer = AudioPuppeteer(mind, pipeline.csm)

    # Emotion-gated plastic memory (None when turned off). Its sleep phase runs on the engine's
    # background tick and protects pyramid events whose plastic twin has hardened.
    plastic = engine.memory_hook()
    engine.pyramid = graph
    if plastic is not None:
        from memory.plastic_memory import ContradictionResolver
        cfg = engine.settings.memory_config()
        plastic.body = body                  # its spikes count as surprise; confirmed contradictions spike it
        plastic.pyramid = graph
        # Contradiction checks use the same reasoning model as appraisal (the pyramid's resolver prompt).
        plastic.memory.resolver = ContradictionResolver(pipeline.llm, cfg["resolver_interval_seconds"],
                                                        cfg["resolver_per_hour"])
        reconciler.on_merge.append(plastic.pyramid_merged)   # pyramid merges retire stale plastic traces

    # Drives, purpose and constitution. Rewards go to this console's body, so mood follows the needs.
    inner = engine.inner_life()
    inner.body = body
    
    interaction_count = 0
    cycles_due = False
    
    history = []
    sys_prompt = (
        "You are Kaki, a highly expressive, natural-sounding, and slightly sarcastic AI assistant. "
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
    
    reference_audio = "persona/kaki.wav" if os.path.exists("persona/kaki.wav") else None
    reference_text = None
    if reference_audio and os.path.exists("persona/kaki.txt"):
        with open("persona/kaki.txt", "r", encoding="utf-8") as f:
            reference_text = f.read().strip()
    
    print("\n" + "="*50)
    pipeline.csm.player = player  # one output stream for TTS, fillers and skill replies
    if reference_audio:
        pipeline.csm.set_persona(reference_audio, reference_text)  # consistent voice, cached prefill
    print("Kaki Voice Agent is ready! Speak into your microphone.")
    print("="*50 + "\n")
    
    # Streaming client for the CRM eve agent (bridge JWT signed with AGENT_BRIDGE_SECRET). The CRM lives in the
    # optional enterprise/ package; without it this console agent has no conversation brain and says so.
    try:
        from enterprise.crm.client import CrmAgentClient
        crm = CrmAgentClient()
    except ImportError:
        raise SystemExit("The console voice agent talks to the CRM agent, which is part of the optional enterprise/ "
                         "package (see enterprise/README.md). Use the web UI (server.py) with any brain instead.")

    # Reminders fire on a background thread; speak them between turns, never over Kaki herself.
    speak_lock = threading.Lock()

    def announce(note: dict):
        text = f"Hey, a reminder: {note['text']}" if note.get("type") == "reminder" else note.get("text", "")
        if not text:
            return
        with speak_lock:
            print(f"Kaki (Reminder): {text}")
            puppeteer.stream_to_audio(iter([text]))
            player.wait()

    engine.add_listener(announce)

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
            appraisal_future = pool.submit(appraiser.appraise, user_text)
            route_future = pool.submit(route_turn, user_text)
            appraisal = appraisal_future.result()
            emotion_weights, entities = appraisal.emotions, appraisal.entities
            print(f"[Appraisal]: {emotion_weights} | Entities: {entities}")
            
            # 2. Trigger the agent's internal states
            # Immediate Mood
            incoming_stimulus = Stimulus(emotion_weights)
            mind.recall_memory(incoming_stimulus)
            # Long-term Bond (its change this turn is a connection signal for the drives)
            trust_before, friction_before = ledger.trust, ledger.friction
            ledger.process_interaction(emotion_weights, recent_history_str)
            trust_delta, friction_delta = ledger.trust - trust_before, ledger.friction - friction_before
            
            affect = body.get_affect()
            print(f"[Internal Affect State]: Valence={affect['valence']}, Arousal={affect['arousal']}")
            
            # 3. Memory Pyramid Operations
            # Create embedding and store the raw Level 0 Event
            user_embed = embed(user_text)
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

            # Emotion-gated plastic memory: recall what stuck, then learn this moment with the current
            # affect as the learning signal (surprise from appraisal, or novelty when appraisal failed).
            engine.mark_activity()
            plastic_context, learned = (plastic.turn(user_text, affect, emotion_weights, new_id,
                                                    goal_relevance=appraisal.goal_relevance,
                                                    event_time=appraisal.event_epoch) if plastic else ("", None))
            if learned is not None:
                print(f"[Plastic memory]: {learned.action} (rate {learned.rate:.2f}, salience {learned.salience:.2f}, "
                      f"surprise {learned.surprise:.2f}" + (f", contradiction via {learned.resolved_by}" if learned.softened else "")
                      + ")")
            
            # 4. Format the new emotional state for the system prompt
            emotional_injection = prompt_formatter.generate_system_injection()
            relationship_injection = ledger.generate_relationship_context()
            inner_injection = inner.prompt_block(user_text)     # constitution, felt urges, purpose
            
            # 2. Sensation & Construct
            # Tools already ran if the routing pass picked any; otherwise the code fallback or the CRM brain answers
            route = route_future.result()
            text_response = None
            contextual_prompt = ""
            speak_started = time.time()

            with speak_lock:     # a reminder waits until this turn has been spoken
                if route["mode"] == "tools":
                    text_response = route["reply"]
                    print(f"Kaki (Tools): {text_response}")
                    puppeteer.stream_to_audio(iter([text_response]))
                    chat_history_window.append(f"Kaki: {text_response}")
                elif route["mode"] == "dynamic_skill" and pipeline.dynamic_agent:
                    text_response = pipeline.dynamic_agent.execute(user_text)
                    emotion = pipeline._detect_emotion(user_text, affect)
                    print(f"Kaki (Skill): {text_response}")
                    puppeteer.stream_to_audio(iter([text_response]))
                
                    chat_history_window.append(f"Kaki: {text_response}")
                else:
                    # Forward to CRM Native Agent and speak the reply *as it streams in*
                    print("Kaki (thinking via CRM)...", flush=True)

                    # We inject the RAG memory graph, transient mood, and long-term relationship bond
                    contextual_prompt = "\n".join(
                        [inner_injection, memory_context, plastic_context, relationship_injection, emotional_injection,
                         "", f"User: {user_text}"])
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
                        print(f"Kaki (CRM): {text_response}")
                        chat_history_window.append(f"Kaki: {text_response}")

                        # 3. Experience (Construct Emotion)
                        emotion = pipeline._detect_emotion(text_response, affect)
                        print(f"[Constructed Emotion]: {emotion}")

                    except Exception as e:
                        print(f"[CRM Bridge Error]: {e}")
                        body.trigger_prediction_error(0.9)  # Spike arousal due to system failure
                        body.trigger_punishment(0.4)  # Decrease valence

                        fallback = "I'm sorry, I couldn't reach my CRM brain right now."
                        chat_history_window.append(f"Kaki: {fallback}")
                        puppeteer.stream_to_audio(iter([fallback]))

                # Finish speaking before listening again, so the mic doesn't hear Kaki herself.
                player.wait()

            if learned is not None and text_response:
                plastic.memory.attach_reply(learned.id, text_response)
            engine.mark_activity()

            # Feed the drives with what this turn actually was. The CRM agent's tokens aren't metered
            # by core/llm.py (it runs elsewhere), so they're estimated from the text sent and received;
            # speech time stands in for TTS/GPU seconds.
            if contextual_prompt:
                inner.record_usage(len(contextual_prompt) / 4.0, len(text_response or "") / 4.0)
            inner.record_usage(tts_seconds=max(0.0, time.time() - speak_started))
            appraised = any(float(v or 0) > 0 for v in emotion_weights.values())
            inner.after_turn(user_text, text_response or "",
                             tools=[c.name for c, _ in route.get("results", [])] if route["mode"] == "tools" else [],
                             trust_delta=trust_delta, friction_delta=friction_delta,
                             prediction_error=float(emotion_weights.get("surprise", 0) or 0) if appraised else None,
                             contradicted=bool(learned is not None and learned.softened))

            # Keep sliding window capped at 20 messages (10 exchanges)
            if len(chat_history_window) > 20:
                chat_history_window = chat_history_window[-20:]
                
            # Run background consolidation engines every 5 interactions
            interaction_count += 1
            if interaction_count % 5 == 0:
                cycles_due = True
            # These cycles call the model and nobody is waiting for them: while Kaki is over her budget they
            # wait (frugal, never withholding help), and run once she has headroom again.
            if cycles_due and not inner.frugal_plan().get("defer_background"):
                cycles_due = False
                print("\n[Background] Running memory consolidation and sleep cycles...")
                consolidator.run_consolidation()
                axioms_before = set(graph.levels.get(2, []))
                consolidator.run_axiom_consolidation()
                # Reconcile each new axiom with the old ones (merges also retire stale plastic traces).
                for nid in [n for n in graph.levels.get(2, []) if n not in axioms_before]:
                    if nid in graph.nodes:
                        reconciler.evaluate_new_axiom(graph.nodes[nid])
                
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
    finally:
        engine.shutdown()

if __name__ == "__main__":
    main()
