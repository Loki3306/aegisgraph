"""FastAPI entrypoint for AegisGraph backend."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import router as api_router
from app.config import CORS_ORIGINS
from app.database import SessionLocal, init_db
from app.services.pipeline import build_runtime_state
from experiments.run_all_experiments import evaluate_all_experiments


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    db = SessionLocal()
    try:
        state = build_runtime_state(db, persist=True)
        state.experiment_results = evaluate_all_experiments(state)
        app.state.aegis = state
    finally:
        db.close()
    yield


app = FastAPI(
    title="AegisGraph API",
    description=(
        "Graph-Aware Financial Crime Intelligence platform implementing DETECT, CONNECT, "
        "MONITOR (Graph-Aware Drift Attribution), and FEEDBACK workflows."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(api_router)
