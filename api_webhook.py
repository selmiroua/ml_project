import asyncio
import hashlib
import hmac
import json
import os
import subprocess  # nosec B404
import sys

from fastapi import FastAPI, HTTPException, Request

app = FastAPI()

SECRET = os.environ.get("WEBHOOK_SECRET", "changeme")
BRANCH_REF = "refs/heads/main"
DEPLOYMENT = "all/ml-pipeline-all"


def verify_signature(body: bytes, signature: str) -> bool:
    """Vérifie la signature HMAC SHA-256 envoyée par GitHub."""
    expected = "sha256=" + hmac.new(SECRET.encode(), body, hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, signature or "")


def trigger_deployment(name: str):
    cmd = [sys.executable, "-m", "prefect", "deployment", "run", name]
    return subprocess.run(cmd, check=False)  # nosec B603


@app.get("/")
def health():
    return {"status": "ok"}


@app.post("/webhook")
async def webhook(request: Request):
    body = await request.body()
    signature = request.headers.get("X-Hub-Signature-256", "")
    if not verify_signature(body, signature):
        raise HTTPException(status_code=401, detail="Signature invalide")

    event = request.headers.get("X-GitHub-Event", "")
    if event == "ping":
        return {"message": "pong"}
    if event == "push":
        payload = json.loads(body or b"{}")
        if payload.get("ref") != BRANCH_REF:
            return {"message": "branche ignorée"}
        await asyncio.to_thread(trigger_deployment, DEPLOYMENT)
        return {"message": f"{DEPLOYMENT} déclenché"}
    return {"message": f"événement ignoré : {event}"}
