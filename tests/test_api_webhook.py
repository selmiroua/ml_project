import hashlib
import hmac

from fastapi.testclient import TestClient

import api_webhook as ws

client = TestClient(ws.app)


def sign(body: bytes) -> str:
    digest = hmac.new(ws.SECRET.encode(), body, hashlib.sha256).hexdigest()
    return "sha256=" + digest


def post(event: str, body: bytes):
    return client.post(
        "/webhook",
        content=body,
        headers={"X-GitHub-Event": event, "X-Hub-Signature-256": sign(body)},
    )


def test_health():
    assert client.get("/").json() == {"status": "ok"}


def test_verify_signature_valid_and_invalid():
    assert ws.verify_signature(b"x", sign(b"x"))
    assert not ws.verify_signature(b"x", "sha256=faux")
    assert not ws.verify_signature(b"x", "")


def test_missing_signature_rejected():
    r = client.post("/webhook", content=b"{}")
    assert r.status_code == 401


def test_invalid_signature_rejected():
    r = client.post("/webhook", content=b"{}", headers={"X-Hub-Signature-256": "bad"})
    assert r.status_code == 401


def test_ping():
    assert post("ping", b"{}").json() == {"message": "pong"}


def test_push_on_main_triggers_deployment(monkeypatch):
    called = []
    monkeypatch.setattr(ws, "trigger_deployment", lambda name: called.append(name))
    r = post("push", b'{"ref": "refs/heads/main"}')
    assert r.status_code == 200
    assert called == [ws.DEPLOYMENT]


def test_push_on_other_branch_ignored(monkeypatch):
    called = []
    monkeypatch.setattr(ws, "trigger_deployment", lambda name: called.append(name))
    r = post("push", b'{"ref": "refs/heads/autre"}')
    assert r.json() == {"message": "branche ignorée"}
    assert called == []


def test_other_event_ignored(monkeypatch):
    called = []
    monkeypatch.setattr(ws, "trigger_deployment", lambda name: called.append(name))
    assert "ignoré" in post("issues", b"{}").json()["message"]
    assert called == []
