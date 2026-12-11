"""Endpoints the Manager Dashboard (Member 4) needs."""
from fastapi import APIRouter, Depends, Query
from sqlalchemy import func
from sqlalchemy.orm import Session

from app.database import get_db
from app.models import Agent, Complaint
from app.schemas import AgentOut, ComplaintOut, TrendsOut

router = APIRouter(prefix="/dashboard", tags=["Dashboard"])


@router.get("/urgent", response_model=list[ComplaintOut])
def urgency_queue(limit: int = Query(20, le=200), db: Session = Depends(get_db)):
    """Open complaints, most urgent first."""
    return (
        db.query(Complaint)
        .filter(Complaint.status != "resolved")
        .order_by(Complaint.priority_score.desc(), Complaint.created_at.asc())
        .limit(limit)
        .all()
    )


@router.get("/trends", response_model=TrendsOut)
def department_trends(db: Session = Depends(get_db)):
    """Complaint counts per department, plus sentiment and urgency breakdowns."""
    def count_by(col):
        rows = db.query(col, func.count()).group_by(col).all()
        return {k or "unknown": v for k, v in rows}

    return {
        "total": db.query(func.count(Complaint.id)).scalar(),
        "by_department": count_by(Complaint.department),
        "by_sentiment": count_by(Complaint.sentiment),
        "by_urgency": count_by(Complaint.urgency),
        "by_status": count_by(Complaint.status),
    }


@router.get("/agents", response_model=list[AgentOut])
def agent_compliance(db: Session = Depends(get_db)):
    return db.query(Agent).order_by(Agent.compliance_score.desc()).all()

