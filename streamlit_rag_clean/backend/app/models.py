"""Database tables."""
from datetime import datetime, timezone

from sqlalchemy import DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from app.database import Base


class Complaint(Base):
    __tablename__ = "complaints"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    source: Mapped[str] = mapped_column(String(10))            # "text" or "audio"
    text: Mapped[str] = mapped_column(Text)                    # PII-masked text (typed, or ASR transcript)
    audio_path: Mapped[str | None] = mapped_column(String(255), nullable=True)

    # Outputs of the AI models (department: LLM, sentiment: MARBERT, urgency: rule for now)
    department: Mapped[str | None] = mapped_column(String(50), nullable=True)
    urgency: Mapped[str | None] = mapped_column(String(20), nullable=True)
    sentiment: Mapped[str | None] = mapped_column(String(20), nullable=True)
    sentiment_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    model_version: Mapped[str | None] = mapped_column(String(50), nullable=True)

    # RAG suggested reply
    suggested_reply: Mapped[str | None] = mapped_column(Text, nullable=True)

    # Routing
    assigned_queue: Mapped[str | None] = mapped_column(String(50), nullable=True)
    priority_score: Mapped[int] = mapped_column(Integer, default=0)
    needs_human_review: Mapped[bool] = mapped_column(default=False)
    review_reason: Mapped[str | None] = mapped_column(Text, nullable=True)

    status: Mapped[str] = mapped_column(String(20), default="received")  # received/routed/resolved/failed
    agent_id: Mapped[int | None] = mapped_column(ForeignKey("agents.id"), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=lambda: datetime.now(timezone.utc))


class Agent(Base):
    __tablename__ = "agents"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(100))
    department: Mapped[str] = mapped_column(String(50))
    compliance_score: Mapped[float] = mapped_column(Float, default=0.0)
