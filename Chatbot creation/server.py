from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from sqlmodel import SQLModel, Field, create_engine, Session, select
from dotenv import load_dotenv
import httpx
import os
import uuid

# ---------------- ENV & CONFIG ---------------- #
load_dotenv()
API_KEY = os.getenv("GEMINI_API_KEY")

if not API_KEY:
    raise ValueError("❌ GEMINI_API_KEY not found in .env file!")

app = FastAPI(title="Chatbot Backend")

# Allow local frontend requests
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # For production, replace with your domain
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------- DATABASE SETUP ---------------- #
DB_URL = "sqlite:///chat_history.db"
engine = create_engine(DB_URL, echo=False)


class Chat(SQLModel, table=True):
    id: int | None = Field(default=None, primary_key=True)
    session_id: str = Field(index=True)
    user_message: str
    bot_reply: str


def create_db_and_tables():
    SQLModel.metadata.create_all(engine)


@app.on_event("startup")
def on_startup():
    create_db_and_tables()


# ---------------- CHAT ROUTE ---------------- #
@app.post("/chat/{session_id}")
async def chat(session_id: str, request: Request):
    """Handle a single user message and return AI response"""
    data = await request.json()
    user_message = data.get("message", "").strip()

    if not user_message:
        return {"error": "Message cannot be empty."}

    url = (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        f"gemini-2.0-flash:generateContent?key={API_KEY}"
    )

    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            response = await client.post(
                url,
                json={"contents": [{"parts": [{"text": user_message}]}]},
            )

        if response.status_code != 200:
            return {
                "error": f"Gemini API error: {response.status_code}",
                "details": response.text,
            }

        data = response.json()
        reply = (
            data.get("candidates", [{}])[0]
            .get("content", {})
            .get("parts", [{}])[0]
            .get("text", "Sorry, I couldn’t understand that.")
        )

        # Save chat to DB
        with Session(engine) as session:
            entry = Chat(
                session_id=session_id,
                user_message=user_message,
                bot_reply=reply,
            )
            session.add(entry)
            session.commit()

        return {"reply": reply, "session_id": session_id}

    except httpx.RequestError as e:
        return {"error": "Failed to reach Gemini API", "details": str(e)}
    except Exception as e:
        return {"error": "Unexpected server error", "details": str(e)}


# ---------------- NEW CHAT ---------------- #
@app.get("/new_chat")
def new_chat():
    """Create a new chat session"""
    new_session_id = str(uuid.uuid4())
    return {"session_id": new_session_id}


# ---------------- CHAT HISTORY ---------------- #
@app.get("/history")
def get_history():
    """Get a list of chat sessions with previews"""
    with Session(engine) as session:
        session_ids = session.exec(select(Chat.session_id).distinct()).all()

        previews = []
        for sid in session_ids:
            first = session.exec(select(Chat).where(Chat.session_id == sid)).first()
            if first:
                previews.append(
                    {
                        "session_id": sid,
                        "preview": (
                            first.user_message[:40] + "..."
                            if len(first.user_message) > 40
                            else first.user_message
                        ),
                    }
                )
        return previews


@app.get("/history/{session_id}")
def get_session_history(session_id: str):
    """Retrieve full conversation by session"""
    with Session(engine) as session:
        messages = session.exec(
            select(Chat).where(Chat.session_id == session_id)
        ).all()

        return [
            {"user_message": m.user_message, "bot_reply": m.bot_reply}
            for m in messages
        ]
