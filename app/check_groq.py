"""
check_groq.py - find out which Groq models YOUR API key can use.

Run from the project root:
    python -m app.check_groq

It lists the models, then sends a tiny test message to each chat model and
prints OK or the error. It never prints your key.
"""

from groq import Groq

from app import config

SKIP_WORDS = ("whisper", "guard", "orpheus", "tts", "safeguard")  # not chat models

try:
    client = Groq(api_key=config.get_groq_api_key())
    models = sorted(m.id for m in client.models.list().data)
except Exception as e:
    print(f"Could not list models: {e}")
    raise SystemExit(1)

print(f"Your key can see {len(models)} model(s):")
for m in models:
    print("  -", m)

print("\nTesting chat models with a 1-word request...")
working = []
for m in models:
    if any(w in m.lower() for w in SKIP_WORDS):
        continue
    try:
        client.chat.completions.create(
            model=m, messages=[{"role": "user", "content": "Say OK"}], max_tokens=5
        )
        print(f"  OK    {m}")
        working.append(m)
    except Exception as e:
        print(f"  FAIL  {m}: {str(e)[:120]}")

print("\nWorking chat models:", ", ".join(working) or "none")
