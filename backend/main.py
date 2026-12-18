"""FastAPI entrypoint for Deep-Tech Autonomous Due Diligence & IC Memo Agent."""

from __future__ import annotations

import asyncio
import json
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from core.agent_pipeline import FullDueDiligenceResponse, run_due_diligence_pipeline
from core.finance_engine import (
    DeterministicFinancialReport,
    StartupFinancialInput,
    calculate_financial_metrics,
)
from core.vc_returns_engine import (
    DealSimulationOverrides,
    VcReturnAnalysisReport,
    simulate_vc_returns,
)
from ml.predictor import _load_artifacts

BASE_DIR = Path(__file__).resolve().parent
PRESETS_PATH = BASE_DIR / "data" / "presets.json"

load_dotenv(BASE_DIR / ".env", override=True)


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Preload XGBoost model and SHAP explainer on server startup."""
    _load_artifacts()
    yield


app = FastAPI(
    title="Deep-Tech Autonomous Due Diligence & IC Memo Agent",
    description="ODTÜ Teknokent & Arz Portföy Yatırım Komitesi İçin Otonom DD ve IC Memo Sistemi",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class AnalyzeRequest(StartupFinancialInput):
    """Startup financial & technical input payload with optional LLM provider preference."""

    preferred_provider: Optional[str] = None


class SimulateDealRequest(BaseModel):
    """Stateless, ultra-fast Term Sheet & Exit negotiation simulation payload."""

    startup: StartupFinancialInput
    deal_overrides: DealSimulationOverrides = Field(default_factory=DealSimulationOverrides)


class SimulateDealResponse(BaseModel):
    """Synchronized deterministic financial metrics and VC return/Monte Carlo simulation."""

    financial_report: DeterministicFinancialReport
    vc_returns: VcReturnAnalysisReport


@app.get("/api/health")
def health_check() -> Dict[str, Any]:
    """Check backend health, ML artifact status, and configured LLM providers."""
    bundle = _load_artifacts()
    return {
        "status": "ok",
        "ml_model_loaded": True,
        "model_metrics": bundle.get("metrics", {}),
        "llm_configured": {
            "gemini": bool(os.getenv("GEMINI_API_KEY", "").strip()),
            "gemini_model": os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip(),
            "openai": bool(os.getenv("OPENAI_API_KEY", "").strip()),
            "openai_model": os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip(),
        },
    }


@app.get("/api/presets")
def get_presets() -> List[Dict[str, Any]]:
    """Return pre-configured ODTÜ Teknokent deep-tech demo startup cases."""
    if not PRESETS_PATH.exists():
        raise HTTPException(status_code=404, detail="Presets file not found.")
    with open(PRESETS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


@app.post("/api/simulate-deal", response_model=SimulateDealResponse)
def simulate_deal_terms(payload: SimulateDealRequest) -> SimulateDealResponse:
    """Recompute deterministic financials, Cap Table dilution, and 2,000-run Monte Carlo returns instantly."""
    ov = payload.deal_overrides
    effective_startup = payload.startup.model_copy(
        update={
            "ask_amount_usd": ov.ask_amount_usd if ov.ask_amount_usd is not None else payload.startup.ask_amount_usd,
            "pre_money_valuation_usd": (
                ov.pre_money_valuation_usd
                if ov.pre_money_valuation_usd is not None
                else payload.startup.pre_money_valuation_usd
            ),
        }
    )
    fin_report = calculate_financial_metrics(effective_startup)
    vc_report = simulate_vc_returns(effective_startup, fin_report, overrides=ov)
    return SimulateDealResponse(financial_report=fin_report, vc_returns=vc_report)


@app.post("/api/analyze", response_model=FullDueDiligenceResponse)
async def analyze_startup(payload: AnalyzeRequest) -> FullDueDiligenceResponse:
    """Run the full deterministic, ML/SHAP, and multi-agent DD pipeline."""
    startup_data = StartupFinancialInput(**payload.model_dump(exclude={"preferred_provider"}))
    return await run_due_diligence_pipeline(
        startup=startup_data,
        preferred_provider=payload.preferred_provider,
    )


@app.post("/api/analyze/stream")
async def analyze_startup_stream(payload: AnalyzeRequest) -> StreamingResponse:
    """Stream real-time step progress and the final DD result via Server-Sent Events (SSE)."""
    startup_data = StartupFinancialInput(**payload.model_dump(exclude={"preferred_provider"}))
    queue: asyncio.Queue[Optional[str]] = asyncio.Queue()

    async def on_progress(step_id: str, status: str, detail: str) -> None:
        event = {"type": "progress", "step_id": step_id, "status": status, "detail": detail}
        await queue.put(f"data: {json.dumps(event, ensure_ascii=False)}\n\n")

    async def worker() -> None:
        try:
            result = await run_due_diligence_pipeline(
                startup=startup_data,
                preferred_provider=payload.preferred_provider,
                on_progress=on_progress,
            )
            done_event = {"type": "result", "payload": result.model_dump()}
            await queue.put(f"data: {json.dumps(done_event, ensure_ascii=False)}\n\n")
        except Exception as exc:
            err_event = {"type": "error", "detail": f"{type(exc).__name__}: {exc}"}
            await queue.put(f"data: {json.dumps(err_event, ensure_ascii=False)}\n\n")
        finally:
            await queue.put(None)

    asyncio.create_task(worker())

    async def event_generator():
        while True:
            item = await queue.get()
            if item is None:
                break
            yield item

    return StreamingResponse(event_generator(), media_type="text/event-stream")
