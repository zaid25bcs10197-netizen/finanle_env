"""
test_key.py  — Run this FIRST to verify your Groq API key works.
Usage:  python3 test_key.py
"""
import os, json
import urllib.request, urllib.error

KEY = os.environ.get("GROQ_API_KEY", "")
if not KEY:
    print("❌ GROQ_API_KEY is not set in this shell.")
    print("   Fix: export GROQ_API_KEY=your_key_here")
    raise SystemExit(1)

print(f"Testing key: {KEY[:12]}...")

req = urllib.request.Request(
    "https://api.groq.com/openai/v1/chat/completions",
    method="POST",
    headers={
        "Authorization": f"Bearer {KEY}",
        "Content-Type": "application/json",
    },
    data=json.dumps({
        "model": "llama3-8b-8192",
        "messages": [{"role": "user", "content": "Say OK"}],
        "max_tokens": 5,
    }).encode(),
)

try:
    with urllib.request.urlopen(req) as resp:
        body = json.loads(resp.read())
        reply = body["choices"][0]["message"]["content"]
        print(f"✅ Key works! Model replied: {reply!r}")
except urllib.error.HTTPError as e:
    body = e.read().decode()
    print(f"❌ HTTP {e.code}: {body}")
    if e.code == 401:
        print("   → Key is invalid or revoked. Get a new one at https://console.groq.com/keys")
    elif e.code == 400:
        print("   → Bad request (likely model name issue or malformed payload)")
    elif e.code == 429:
        print("   → Rate limit hit. Wait 60 seconds and try again.")
