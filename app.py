
import os
import requests

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, Response
from pydantic import BaseModel, Field
from openai import OpenAI

app = FastAPI(title="SHORAHIM AI")

OPENAI_KEY = os.getenv("OPENAI_API_KEY")
ELEVEN_KEY = os.getenv("ELEVENLABS_API_KEY")
VOICE_ID = os.getenv("ELEVENLABS_VOICE_ID")
VOICE_MODEL = os.getenv(
    "ELEVENLABS_MODEL_ID", "eleven_v3"
)

client = OpenAI(api_key=OPENAI_KEY) if OPENAI_KEY else None

# Vaqtinchalik suhbat xotirasi
memory = {}

SYSTEM_PROMPT = """
Sening isming Shorahim.
Sen Alisher Zafarjonovning shaxsiy AI yordamchisisan.
Asosan o'zbek tilida gaplash.
Savollarga aniq, aqlli va tushunarli javob ber.
Do'stona va professional bo'l.
Agar bilmasang, bilmasligingni ayt.
Ruxsatsiz hech qanday tashqi amalni bajarilgan deb aytma.
"""

class ChatInput(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    session_id: str = Field(default="alisher", max_length=80)


@app.get("/")
def home():
    with open("index.html", encoding="utf-8") as file:
        return HTMLResponse(file.read())


@app.get("/health")
def health():
    return {
        "assistant": "Shorahim AI",
        "status": "online",
        "voice_ready": bool(ELEVEN_KEY and VOICE_ID),
        "ai_ready": bool(OPENAI_KEY)
    }


@app.post("/chat")
def chat(data: ChatInput):
    if not client:
        raise HTTPException(503, "OpenAI API token sozlanmagan.")

    session = data.session_id
    history = memory.setdefault(session, [])

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT}
    ]

    messages.extend(history[-20:])
    messages.append({
        "role": "user",
        "content": data.message
    })

    try:
        result = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=messages,
            temperature=0.7
        )

        answer = result.choices[0].message.content or ""

        history.extend([
            {"role": "user", "content": data.message},
            {"role": "assistant", "content": answer}
        ])

        memory[session] = history[-30:]

        return {"answer": answer}

    except Exception:
        raise HTTPException(502, "AI xizmatida xatolik yuz berdi.")


@app.post("/speak")
def speak(data: ChatInput):
    if not ELEVEN_KEY or not VOICE_ID:
        raise HTTPException(503, "ElevenLabs sozlanmagan.")

    url = (
        "https://api.elevenlabs.io/v1/text-to-speech/"
        + VOICE_ID
    )

    headers = {
        "xi-api-key": ELEVEN_KEY,
        "Content-Type": "application/json",
        "Accept": "audio/mpeg"
    }

    payload = {
        "text": data.message,
        "model_id": VOICE_MODEL,
        "voice_settings": {
            "stability": 0.5,
            "similarity_boost": 0.75
        }
    }

    try:
        result = requests.post(
            url,
            headers=headers,
            json=payload,
            params={"output_format": "mp3_44100_128"},
            timeout=60
        )

        if result.status_code != 200:
            raise HTTPException(
                502, "ElevenLabs ovoz yaratishda xatolik berdi."
            )

        return Response(
            content=result.content,
            media_type="audio/mpeg"
        )

    except requests.RequestException:
        raise HTTPException(502, "Ovoz serveriga ulanib bo'lmadi.")
