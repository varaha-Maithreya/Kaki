from core.chunker import SentenceChunker
from core.delivery import parse_delivery, temperature_for


class AudioPuppeteer:
    """
    Bridge between the brain's text and the TTS engine.

    Text is cut into sentences as it streams in; each sentence is split into speech and
    non-speech segments (see core/delivery.py) and rendered in order. The voice is always the
    persona seed; only delivery (pauses, tags, sampling temperature) reacts to emotion.
    """
    def __init__(self, emotional_mind, tts_engine):
        self.mind = emotional_mind
        self.tts = tts_engine

    def stream_to_audio(self, llm_text_stream):
        """
        Speak text as it arrives. Each sentence is synthesized and played while the rest is
        still coming in (first chunk is flushed early at a clause boundary).
        """
        chunker = SentenceChunker()
        for delta in llm_text_stream:
            for chunk in chunker.push(delta):
                self._render_chunk(chunk)
        for chunk in chunker.flush():
            self._render_chunk(chunk)

    def _render_chunk(self, text_chunk):
        if not text_chunk or not text_chunk.strip():
            return

        arousal = self.mind.body.get_affect()['arousal']
        temperature = temperature_for(arousal)
        emotions = self.mind.get_active_emotions()

        for kind, value in parse_delivery(text_chunk, arousal):
            if kind == "silence":
                self.tts.insert_silence(duration=value)
            elif kind == "file":
                self.tts.play_audio_file(value)
            else:
                self.tts.generate_audio(
                    text=value,
                    speed=1.0 + arousal * 0.3,
                    pitch=int(arousal * 5),
                    emotion_conditioning=emotions,
                    temperature=temperature,
                )
