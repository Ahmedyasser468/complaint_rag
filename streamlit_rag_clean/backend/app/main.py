"""App entry point.  Run:  uvicorn app.main:app --reload --reload-dir app   then open http://127.0.0.1:8000/docs"""
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.database import Base, SessionLocal, engine
from app.models import Agent
from app.schemas import HealthOut
from app.routers import complaints, dashboard
from app.routers import rag as rag_router
from app.services import analyzer, asr, rag


def seed_agents():
    """Sample agents so the dashboard has data (replace with real data later)."""
    db = SessionLocal()
    try:
        if db.query(Agent).count() == 0:
            db.add_all([
                Agent(name="Ahmed Ali", department="Network Team", compliance_score=0.92),
                Agent(name="Sara Mohamed", department="Application Support", compliance_score=0.87),
                Agent(name="Omar Hassan", department="Hardware Support", compliance_score=0.78),
                Agent(name="Mona Adel", department="Access Management", compliance_score=0.95),
                Agent(name="Karim Samy", department="Security Team", compliance_score=0.90),
                Agent(name="Nour Tarek", department="Service Desk", compliance_score=0.84),
            ])
            db.commit()
    finally:
        db.close()


@asynccontextmanager
async def lifespan(app: FastAPI):
    Base.metadata.create_all(bind=engine)   # create tables if missing
    seed_agents()
    analyzer.load_models()                  # load the real models once (mock for any that is missing)
    rag.load()
    print("Models:", models_status())
    yield


app = FastAPI(title="Complaint Management API", version="0.1.0", lifespan=lifespan)

# Allow the frontend (Member 4) to call the API from the browser
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(complaints.router)
app.include_router(dashboard.router)
app.include_router(rag_router.router)


def models_status():
    asr._load()
    return {**analyzer.STATUS, "asr": asr.MODE, "rag": rag.MODE}


@app.get("/health", tags=["Health"], response_model=HealthOut)
def health():
    """Shows which models are real and which are still mock."""
    return {"status": "ok", "models": models_status()}
