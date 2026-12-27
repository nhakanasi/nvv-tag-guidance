"""Any TTS model behind an OpenAI-style POST /v1/audio/speech endpoint, such as Drama 3 served by vLLM-Omni.

The reference voice goes inline with every request, as a base64 data URI. One request at a time.

    python -m bench.run_baseline --model drama --backend speech_api --server http://127.0.0.1:8091 \\
        --served_model drama-3 --extra '{"max_new_tokens": 768}' --out out
"""
import base64
import json

from bench import superbench as sb


class SpeechAPI:
    def __init__(self, server, model, extra=None):
        import requests

        self.http, self.url = requests.Session(), server.rstrip("/")
        self.http.trust_env = False  # a local server: never through a proxy
        self.body = {"model": model, "voice": "default", "response_format": "wav", **(extra or {})}
        self.refs = {}

    def ref(self, path):
        if path not in self.refs:
            self.refs[path] = "data:audio/wav;base64," + base64.b64encode(path.read_bytes()).decode()
        return self.refs[path]

    def __call__(self, it, seed):
        ref_wav, ref_text = sb.ref_for(it["id"])
        r = self.http.post(f"{self.url}/v1/audio/speech", timeout=600, json={
            **self.body, "input": it["text"], "ref_audio": self.ref(ref_wav), "ref_text": ref_text, "seed": seed})
        if not r.ok or not r.content.startswith(b"RIFF"):
            raise RuntimeError(f"speech {r.status_code}: {r.text[:300]}")
        return r.content, None


def load(args, checkpoint):
    return SpeechAPI(args.server, args.served_model or checkpoint, json.loads(args.extra))
