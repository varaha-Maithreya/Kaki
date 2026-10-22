"""GPU integration: CRM text stream -> puppeteer -> streaming CSM -> player (recorded, no audio device).

Run: python tests/enterprise/test_local_stream.py
"""
import os, sys, threading, time
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.path.insert(0, os.path.dirname(__file__))
from http.server import ThreadingHTTPServer

import test_crm_client as fake          # reuses the fake eve server
from enterprise.crm.client import CrmAgentClient
from audio.model import CSMAudioGenerator
from audio.audio_puppeteer import AudioPuppeteer


class RecordingPlayer:
    def __init__(self): self.events = []; self.t0 = None
    def play_pcm(self, pcm): self.events.append((time.time() - self.t0, len(pcm) // 2 / 24000))
    def play(self, a): pass


class StubMind:
    class body:
        @staticmethod
        def get_affect(): return {"arousal": 0.1, "valence": 0.0}
    @staticmethod
    def get_active_emotions(): return {}


def main():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), fake.H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    crm = CrmAgentClient(base_url=f"http://127.0.0.1:{srv.server_port}", secret=fake.SECRET)

    csm = CSMAudioGenerator("sesame/csm-1b", device="cuda")
    csm.apply_fast_depth()
    csm.set_persona("persona/kaki.wav", open("persona/kaki.txt", encoding="utf-8").read().strip())
    csm.generate_stream("Warm up.", lambda b: None)
    player = RecordingPlayer(); csm.player = player
    puppeteer = AudioPuppeteer(StubMind, csm)

    player.t0 = time.time(); reply_end = []
    def text():
        for d in crm.stream_reply("hello"):
            yield d
        reply_end.append(time.time() - player.t0)
    puppeteer.stream_to_audio(text())
    total = time.time() - player.t0
    first = player.events[0][0]
    print(f"\nfirst audio {first:.2f}s after sending | CRM finished writing at {reply_end[0]:.2f}s | all audio done {total:.2f}s | "
          f"{len(player.events)} chunks, {sum(e[1] for e in player.events):.1f}s of speech")
    assert first < reply_end[0], "speech must start before the CRM reply is complete"
    print("OK: playback began before the reply finished streaming")


if __name__ == "__main__":
    main()
