import json
import os
import time


def json_object(text):
    decoder = json.JSONDecoder()
    for pos,char in enumerate(text):
        if char != "{":
            continue
        try:
            value,_ = decoder.raw_decode(text[pos:])
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value
    raise ValueError("no JSON object in model output")


class JSONClient:
    def __init__(self, base_url, model, key_env, *, temperature=0, max_tokens=8192, timeout=240, retries=2):
        from openai import OpenAI
        key = os.environ.get(key_env)
        if not key:
            raise ValueError(f"missing environment variable {key_env}")
        self.client = OpenAI(base_url=base_url, api_key=key, timeout=timeout, max_retries=0)
        self.model,self.temperature,self.max_tokens,self.retries = model,temperature,max_tokens,retries

    def request(self, system, value, validate=None):
        user = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
        messages = [{"role":"system", "content":system}, {"role":"user", "content":user}]
        last = None
        for attempt in range(self.retries+1):
            begin = time.monotonic()
            try:
                response = self.client.chat.completions.create(model=self.model, messages=messages, temperature=self.temperature, max_tokens=self.max_tokens)
                raw = response.choices[0].message.content or ""
                parsed = json_object(raw)
                if validate:
                    validate(parsed)
                return parsed,{"messages":messages, "raw_output":raw, "model":response.model, "attempt":attempt, "latency_seconds":time.monotonic()-begin, "usage":response.usage.model_dump() if response.usage else None}
            except Exception as exc:
                last = exc
        # Provider exceptions may contain request details; keep only the type in output.
        raise RuntimeError(f"request failed after retries ({type(last).__name__})") from last
