"""Automatic routing: decide queue + priority from the models' outputs (your own logic)."""
from app.schemas import AnalysisResult

URGENCY_POINTS = {"low": 10, "medium": 40, "high": 70, "critical": 100}
SENTIMENT_POINTS = {"negative": 15, "neutral": 5, "positive": 0}


def route(result: AnalysisResult) -> dict:
    priority = URGENCY_POINTS[result.urgency.value] + SENTIMENT_POINTS[result.sentiment.value]

    # Unknown department -> a person decides where it goes.
    # needs_review with a known department -> stays in that department's queue, flagged for a check.
    queue = "Manual Review" if result.department == "Unknown" else result.department

    return {
        "assigned_queue": queue,
        "priority_score": min(priority, 100),
        "needs_human_review": result.needs_review or result.department == "Unknown",
        "review_reason": result.review_reason,
    }
