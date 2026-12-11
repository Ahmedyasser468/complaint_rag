"""Shapes of the JSON going in and out of the API (the contract with the frontend)."""
from datetime import datetime, timezone
from enum import Enum

from pydantic import BaseModel, ConfigDict, Field, field_validator

# ---- Allowed values: agree on these with the model team ----
DEPARTMENTS = ["Access Management", "Application Support", "Hardware Support",
               "Network Team", "Security Team", "Service Desk", "Unknown"]   # same as department_llm.py


class Urgency(str, Enum):
    low = "low"
    medium = "medium"
    high = "high"
    critical = "critical"


class Sentiment(str, Enum):
    positive = "positive"
    neutral = "neutral"
    negative = "negative"


class AnalysisResult(BaseModel):
    """What the classification model MUST return (Transformer or LLM)."""
    department: str
    urgency: Urgency
    sentiment: Sentiment
    sentiment_score: float | None = Field(default=None, ge=0, le=1)
    needs_review: bool = False
    review_reason: str | None = None
    model_version: str = "unknown"


# ---- Requests ----
class TextComplaintIn(BaseModel):
    text: str = Field(min_length=3, max_length=5000, examples=["النت فاصل من امبارح ومحدش بيرد عليا والشغل واقف"])


class StatusUpdate(BaseModel):
    status: str = Field(pattern="^(received|routed|in_progress|resolved)$")


# ---- Responses ----
class ComplaintOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    source: str
    text: str
    department: str | None
    urgency: str | None
    sentiment: str | None
    sentiment_score: float | None
    model_version: str | None
    suggested_reply: str | None
    assigned_queue: str | None
    priority_score: int
    needs_human_review: bool
    review_reason: str | None
    status: str
    created_at: datetime

    @field_validator("created_at")
    @classmethod
    def _utc(cls, v: datetime) -> datetime:
        # SQLite drops the timezone; the value is stored in UTC, so say so (the frontend converts to Cairo time)
        return v.replace(tzinfo=timezone.utc) if v.tzinfo is None else v


class AgentOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    name: str
    department: str
    compliance_score: float


class TrendsOut(BaseModel):
    total: int
    by_department: dict[str, int]
    by_sentiment: dict[str, int]
    by_urgency: dict[str, int]
    by_status: dict[str, int]


class HealthOut(BaseModel):
    status: str
    models: dict[str, str]
