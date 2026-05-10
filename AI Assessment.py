import json
import logging
import queue
import sqlite3
import time
from pathlib import Path
from typing import Any, Literal

from fastapi import BackgroundTasks, FastAPI, HTTPException
from pydantic import BaseModel, Field, validator

DB_PATH = Path("varynt_leads.db")
LeadStatus = Literal["Hot", "Warm", "Cold"]
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("varynt_lead_ai")


class LeadInput(BaseModel):
    name: str = Field(default="Unknown", max_length=100)
    email: str | None = None
    company: str | None = Field(default=None, max_length=120)
    message: str = Field(..., min_length=3, max_length=3000)
    source: Literal["form", "chat"] = "form"
    budget: str | None = None
    timeline: str | None = None

    @validator("message")
    def clean_message(cls, value: str) -> str:
        cleaned = " ".join(value.strip().split())
        if len(cleaned) < 3:
            raise ValueError("Lead message is too short")
        return cleaned

    @validator("email")
    def clean_email(cls, value: str | None) -> str | None:
        if value and "@" not in value:
            raise ValueError("Invalid email format")
        return value


class LeadResult(BaseModel):
    lead_id: int
    classification: LeadStatus
    score: int
    reasons: list[str]
    response: str
    needs_human_review: bool


class LeadStore:
    def __init__(self, db_path: Path = DB_PATH) -> None:
        self.db_path = db_path
        self.init_db()

    def connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def init_db(self) -> None:
        conn = self.connect()
        conn.execute(
            "CREATE TABLE IF NOT EXISTS leads (id INTEGER PRIMARY KEY AUTOINCREMENT, "
            "name TEXT, email TEXT, company TEXT, message TEXT, source TEXT, budget TEXT, "
            "timeline TEXT, classification TEXT, score INTEGER, reasons TEXT, response TEXT, "
            "needs_human_review INTEGER, created_at DATETIME DEFAULT CURRENT_TIMESTAMP)"
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_classification ON leads(classification)")
        conn.commit()
        conn.close()

    def save(self, lead: LeadInput, result: dict[str, Any]) -> int:
        try:
            conn = self.connect()
            cursor = conn.execute(
                "INSERT INTO leads (name,email,company,message,source,budget,timeline,"
                "classification,score,reasons,response,needs_human_review) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    lead.name, lead.email, lead.company, lead.message, lead.source,
                    lead.budget, lead.timeline, result["classification"], result["score"],
                    json.dumps(result["reasons"]), result["response"],
                    int(result["needs_human_review"]),
                ),
            )
            conn.commit()
            lead_id = int(cursor.lastrowid)
            conn.close()
            return lead_id
        except sqlite3.Error as exc:
            raise RuntimeError("Database save failed") from exc

    def get(self, lead_id: int) -> dict[str, Any] | None:
        conn = self.connect()
        row = conn.execute("SELECT * FROM leads WHERE id = ?", (lead_id,)).fetchone()
        conn.close()
        if not row:
            return None
        lead = dict(row)
        lead["reasons"] = json.loads(lead["reasons"] or "[]")
        lead["needs_human_review"] = bool(lead["needs_human_review"])
        return lead

    def stats(self) -> dict[str, Any]:
        conn = self.connect()
        total = conn.execute("SELECT COUNT(*) FROM leads").fetchone()[0]
        rows = conn.execute("SELECT classification, COUNT(*) count FROM leads GROUP BY classification").fetchall()
        conn.close()
        return {"total_leads": total, "by_classification": {r["classification"]: r["count"] for r in rows}}


class LeadClassifier:
    hot_words = {"urgent", "asap", "demo", "call", "pricing", "buy", "proposal", "this week"}
    warm_words = {"interested", "exploring", "need", "looking", "automation", "growth", "follow up"}
    cold_words = {"maybe", "later", "student", "no budget", "not sure", "just checking"}

    def classify(self, lead: LeadInput) -> dict[str, Any]:
        text = f"{lead.message} {lead.budget or ''} {lead.timeline or ''}".lower()
        score, reasons = 0, []
        if any(word in text for word in self.hot_words):
            score += 45
            reasons.append("Strong buying intent")
        if any(word in text for word in self.warm_words):
            score += 25
            reasons.append("Relevant interest")
        if lead.email:
            score += 10
            reasons.append("Contact email provided")
        if lead.company:
            score += 10
            reasons.append("Company context provided")
        if lead.budget and lead.budget.lower() not in {"none", "no budget", "not sure"}:
            score += 15
            reasons.append("Budget signal available")
        if lead.timeline and any(x in lead.timeline.lower() for x in ["today", "week", "month", "asap"]):
            score += 15
            reasons.append("Timeline suggests urgency")
        if any(word in text for word in self.cold_words):
            score -= 25
            reasons.append("Weak buying signal")

        score = max(0, min(score, 100))
        status: LeadStatus = "Hot" if score >= 70 else "Warm" if score >= 35 else "Cold"
        weak_input = len(lead.message.split()) < 6
        ambiguous = 30 <= score <= 45 or 65 <= score <= 75
        return {
            "classification": status,
            "score": score,
            "reasons": reasons or ["Not enough qualification signals"],
            "needs_human_review": weak_input or ambiguous,
        }


class ResponseGenerator:
    def generate(self, lead: LeadInput, status: LeadStatus) -> str:
        name = lead.name if lead.name != "Unknown" else "there"
        company = f" at {lead.company}" if lead.company else ""
        context = self.context(lead.message)
        if status == "Hot":
            return (
                f"Hi {name}, thanks for reaching out{company}. Based on your interest in {context}, "
                "this seems like a priority. I recommend a short discovery call to understand your "
                "goals, timeline, and best AI workflow. Are you available today or tomorrow?"
            )
        if status == "Warm":
            return (
                f"Hi {name}, thanks for sharing the details{company}. Your interest in {context} "
                "sounds relevant. I can suggest a simple next-step plan after understanding your "
                "current process and expected outcome."
            )
        return (
            f"Hi {name}, thanks for your message. I need a little more context before suggesting "
            "the right solution. Could you share your goal, timeline, budget range, and use case?"
        )

    def context(self, message: str) -> str:
        text = message.lower()
        if "chatbot" in text or "support" in text:
            return "chatbot or support automation"
        if "lead" in text or "sales" in text:
            return "lead qualification and sales automation"
        if "content" in text or "video" in text:
            return "AI-assisted content workflows"
        return "AI automation"


class LeadPipeline:
    def __init__(self) -> None:
        self.store = LeadStore()
        self.classifier = LeadClassifier()
        self.generator = ResponseGenerator()
        self.dead_letters: queue.Queue[dict[str, Any]] = queue.Queue()

    def process(self, lead: LeadInput) -> LeadResult:
        started = time.perf_counter()
        try:
            result = self.classifier.classify(lead)
            result["response"] = self.generator.generate(lead, result["classification"])
            lead_id = self.store.save(lead, result)
            logger.info("Processed lead %s in %.2f ms", lead_id, (time.perf_counter() - started) * 1000)
            return LeadResult(lead_id=lead_id, **result)
        except Exception as exc:
            logger.exception("Lead processing failed")
            self.dead_letters.put({"lead": lead.dict(), "error": str(exc)})
            raise RuntimeError("Lead processing failed") from exc


pipeline = LeadPipeline()
app = FastAPI(title="VARYNT AI Lead Qualification System", version="1.0")


@app.get("/health")
def health() -> dict[str, Any]:
    return {"status": "ok", "dead_letter_count": pipeline.dead_letters.qsize()}


@app.post("/leads/qualify", response_model=LeadResult)
def qualify_lead(lead: LeadInput) -> LeadResult:
    try:
        return pipeline.process(lead)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/leads/qualify-async")
def qualify_lead_async(lead: LeadInput, background_tasks: BackgroundTasks) -> dict[str, str]:
    background_tasks.add_task(pipeline.process, lead)
    return {"status": "accepted", "message": "Lead will be processed asynchronously"}


@app.get("/leads/{lead_id}")
def get_lead(lead_id: int) -> dict[str, Any]:
    lead = pipeline.store.get(lead_id)
    if not lead:
        raise HTTPException(status_code=404, detail="Lead not found")
    return lead


@app.get("/metrics")
def metrics() -> dict[str, Any]:
    return {**pipeline.store.stats(), "dead_letter_count": pipeline.dead_letters.qsize()}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("varynt_lead_ai_system:app", host="127.0.0.1", port=8000, reload=True)
