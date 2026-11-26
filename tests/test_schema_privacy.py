from local_rl.privacy import Anonymizer, ConsentManifest, PrivacyPipeline, redact_text, scan_text
from local_rl.privacy.consent import ConsentError
from local_rl.schema import Episode, Event
from local_rl.storage import LocalStore
import pytest


def test_event_roundtrip_tolerates_unknown_keys():
    e = Event(source="codex", actor="agent", kind="tool_call", tool="shell", args={"command": "ls"})
    d = e.to_dict(); d["future_field"] = 1
    e2 = Event.from_dict(d)
    assert e2.tool == "shell" and e2.extra["_unknown"] == {"future_field": 1}
    ep = Episode(source="codex", events=[e])
    assert Episode.from_dict(ep.to_dict()).events[0].args == {"command": "ls"}


@pytest.mark.parametrize("secret,rule", [
    ("ghp_" + "a1B2" * 9, "github_token"),
    ("sk-ant-api03-" + "x9Y8z7" * 5, "anthropic_key"),
    ("AKIA" + "ABCDEFGHIJKLMNOP", "aws_access_key"),
    ("AIza" + "S" * 35, "google_api_key"),
])
def test_regex_secrets(secret, rule):
    out, f = redact_text(f"export TOKEN_X={secret} && run")
    assert secret not in out and f"[REDACTED:" in out


def test_generic_assignment_and_private_key():
    txt = 'password = "Tr0ub4dor&3xyzQ"\n-----BEGIN RSA PRIVATE KEY-----\nMIIabc\n-----END RSA PRIVATE KEY-----'
    out, f = redact_text(txt)
    assert "Tr0ub4dor" not in out and "MIIabc" not in out
    assert not scan_text("just normal text about passwords")


def test_anonymizer():
    a = Anonymizer(salt="t", usernames=["tenghu"])
    s = a.text("cd /Users/tenghu/proj && echo tenghu@example.com; ssh 10.1.2.3")
    assert "/Users" not in s and "tenghu" not in s and "10.1.2.3" not in s and s.startswith("cd ~/proj")
    assert a.text("tenghu") == a.text("tenghu")  # stable


def test_consent_gate_and_pipeline(tmp_path):
    m = ConsentManifest()
    with pytest.raises(ConsentError):
        m.require("codex")
    ep = Episode(source="codex", events=[
        Event(source="codex", actor="user", kind="message", text="key sk-proj-" + "A" * 30),
        Event(source="codex", actor="agent", kind="reasoning", text="secret thoughts"),
        Event(source="codex", actor="agent", kind="tool_call", text="cat ~/.ssh/id_rsa"),
    ])
    pipe = PrivacyPipeline(m, Anonymizer(salt="t"), use_gitleaks=False)
    assert pipe.process(ep)[0] is None  # no consent -> dropped entirely
    m.grant("codex")
    out, rep = pipe.process(ep)
    assert len(out.events) == 1 and "REDACTED" in out.events[0].text  # reasoning + ~/.ssh dropped
    assert rep.dropped_events == 2
    p = m.save(str(tmp_path / "c.json"))
    assert ConsentManifest.load(p).allows("codex")


def test_store_local_only(tmp_path):
    with pytest.raises(ValueError):
        LocalStore("/Users/x/Library/CloudStorage/GoogleDrive/data")
    s = LocalStore(str(tmp_path / "store"))
    s.append([Episode(source="sandbox", events=[Event(source="sandbox", actor="user", kind="message", text="hi")])])
    assert len(list(s.iter("sandbox"))) == 1


def test_gitleaks_if_available():
    from local_rl.privacy.secrets import gitleaks_available, gitleaks_scan
    if not gitleaks_available():
        pytest.skip("gitleaks not installed")
    import random, string
    rnd = random.Random(7)
    tok = "ghp_" + "".join(rnd.choice(string.ascii_letters + string.digits) for _ in range(36))
    hits = gitleaks_scan(f'token = "{tok}"\n')
    assert hits
