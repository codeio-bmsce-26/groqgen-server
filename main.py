import os
import re
import secrets

from fastapi import FastAPI, Header, HTTPException
from groq import Groq
from pydantic import BaseModel, Field

GROQ_API_KEY = os.environ["GROQ_API_KEY"]
APP_TOKEN = os.environ["APP_TOKEN"]  # shared secret your clients must send
ALLOWED_MODELS = {"openai/gpt-oss-120b", "llama-3.1-8b-instant"}

app = FastAPI()
client = Groq(api_key=GROQ_API_KEY)


class GenerateRequest(BaseModel):
    template: str = Field(max_length=8000)
    variables: dict[str, str] = {}
    system: str | None = Field(default=None, max_length=2000)
    model: str = "openai/gpt-oss-120b"
    temperature: float = Field(default=0.7, ge=0, le=2)
    max_tokens: int = Field(default=1024, ge=1, le=2048)


def render(template: str, variables: dict[str, str]) -> str:
    # Safe {name} substitution (avoids str.format attribute-access tricks)
    names = set(re.findall(r"\{(\w+)\}", template))
    missing = names - variables.keys()
    if missing:
        raise HTTPException(400, f"Missing placeholders: {', '.join(sorted(missing))}")
    return re.sub(r"\{(\w+)\}", lambda m: variables[m.group(1)], template)


@app.get("/health")
def health():
    return {"ok": True}


@app.post("/generate")
def generate(req: GenerateRequest, x_api_token: str = Header(default="")):
    if not secrets.compare_digest(x_api_token, APP_TOKEN):
        raise HTTPException(401, "Invalid token")
    if req.model not in ALLOWED_MODELS:
        raise HTTPException(400, f"Model not allowed. Use one of: {sorted(ALLOWED_MODELS)}")

    messages = []
    if req.system:
        messages.append({"role": "system", "content": req.system})
    messages.append({"role": "user", "content": render(req.template, req.variables)})

    try:
        resp = client.chat.completions.create(
            model=req.model,
            messages=messages,
            temperature=req.temperature,
            max_tokens=req.max_tokens,
        )
    except Exception as e:
        raise HTTPException(502, f"Groq error: {e}")
    return {"text": resp.choices[0].message.content}