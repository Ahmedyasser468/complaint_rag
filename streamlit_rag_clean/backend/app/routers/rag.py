"""Ask the RAG directly, without creating a complaint (e.g. a help/chat box in the frontend)."""
from fastapi import APIRouter
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field

from app.services import analyzer, rag

router = APIRouter(prefix="/rag", tags=["RAG"])


class Question(BaseModel):
    question: str = Field(min_length=3, max_length=2000, examples=["الأوتلوك بيعمل Not Responding كل ما أفتحه"])


class Case(BaseModel):
    case: int
    row_index: int
    score: float
    description: str
    solution: str


class RagAnswer(BaseModel):
    mode: str
    answer: str
    cases: list[Case]


@router.post("/ask", response_model=RagAnswer)
async def ask(q: Question):
    question = analyzer.mask_pii(q.question.strip())        # never send phone numbers/emails to the LLM
    return await run_in_threadpool(rag.ask, question)
