"""LLM judge calls with a disk cache.

Every raw API response is stored in a jsonl cache keyed by the
item id, the model name, and a hash of the prompt. The cache file
is the dataset: reruns read from it and never call the API again.
The API key comes from the ANTHROPIC_API_KEY environment variable.
"""
import hashlib
import json
import os
import threading
from pathlib import Path


def prompt_hash(prompt):
    return hashlib.sha256(prompt.encode()).hexdigest()[:16]


class JudgeCache:
    def __init__(self, cache_path, model):
        self.path = Path(cache_path)
        self.model = model
        self.mem = {}
        if self.path.exists():
            for line in open(self.path):
                r = json.loads(line)
                self.mem[(r["uid"], r["model"], r["phash"])] = r
        self._client = None
        self._lock = threading.Lock()

    def _get_client(self):
        if self._client is None:
            if not os.environ.get("ANTHROPIC_API_KEY"):
                env_file = Path(__file__).resolve().parents[1] / ".env"
                if env_file.exists():
                    for line in open(env_file):
                        line = line.strip()
                        if line.startswith("ANTHROPIC_API_KEY=") and                                 len(line.split("=", 1)[1]) > 0:
                            os.environ["ANTHROPIC_API_KEY"] =                                 line.split("=", 1)[1]
                            break
            if not os.environ.get("ANTHROPIC_API_KEY"):
                raise RuntimeError(
                    "no key found. Put it in the .env file one level "
                    "above fgppi, after ANTHROPIC_API_KEY=. Cached "
                    "items are still served without a key.")
            import anthropic
            self._client = anthropic.Anthropic()
        return self._client

    def ask(self, uid, prompt, max_tokens=8):
        """Return the raw text answer for this uid and prompt.
        Serves from cache when present, else calls the API and
        appends to the cache file."""
        key = (uid, self.model, prompt_hash(prompt))
        if key in self.mem:
            return self.mem[key]["answer"]
        client = self._get_client()
        kwargs = dict(model=self.model, max_tokens=max_tokens,
                      messages=[{"role": "user", "content": prompt}])
        # capability flags are learned once per model, not per call
        if not hasattr(self, "_caps"):
            self._caps = {"temperature": True, "no_thinking": True}
        resp = None
        attempts = 0
        while resp is None:
            attempts += 1
            extra = {}
            if self._caps["temperature"]:
                extra["temperature"] = 0
            if self._caps["no_thinking"]:
                extra["thinking"] = {"type": "disabled"}
            try:
                resp = client.messages.create(**kwargs, **extra)
            except Exception as e:
                msg = str(e)
                if attempts >= 4:
                    raise
                if "temperature" in msg:
                    self._caps["temperature"] = False
                elif "thinking" in msg:
                    self._caps["no_thinking"] = False
                else:
                    raise
        answer = ""
        for block in resp.content:
            if getattr(block, "type", "") == "text":
                answer = block.text.strip()
                break
        rec = dict(uid=uid, model=self.model, phash=key[2],
                   answer=answer, resolved=resp.model,
                   in_tokens=resp.usage.input_tokens,
                   out_tokens=resp.usage.output_tokens)
        with self._lock:
            with open(self.path, "a") as fh:
                fh.write(json.dumps(rec) + "\n")
            self.mem[key] = rec
        return answer

    def usage(self):
        it = sum(r["in_tokens"] for r in self.mem.values())
        ot = sum(r["out_tokens"] for r in self.mem.values())
        return len(self.mem), it, ot
