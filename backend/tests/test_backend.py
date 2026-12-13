"""Backend unit and integration tests for finance engine, ML/SHAP, and FastAPI."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from core.finance_engine import StartupFinancialInput, calculate_financial_metrics
from main import app
from ml.predictor import predict_with_shap


def _load_presets():
    with open(BACKEND_DIR / "data" / "presets.json", "r", encoding="utf-8") as f:
        return json.load(f)


def test_deterministic_finance_calculations():
    """Verify exact deterministic math for unit economics and macro stress."""
    sample = StartupFinancialInput(
        company_name="TestDeepTech",
        sector="Fotonik",
        technology_summary="Test photonic optical interconnect chip for datacenters.",
        cash_balance_usd=500000,
        monthly_revenue_usd=20000,
        monthly_gross_burn_usd=70000,
        monthly_growth_rate_pct=10.0,
        gross_margin_pct=80.0,
        cac_usd=10000,
        arpu_monthly_usd=2000,
        monthly_churn_pct=2.0,
        try_cost_ratio_pct=50.0,
        fx_revenue_ratio_pct=100.0,
        ask_amount_usd=1000000,
        pre_money_valuation_usd=4000000,
        tr_inflation_annual_pct=40.0,
        usd_try_depreciation_annual_pct=25.0,
        revenue_haircut_pct=25.0,
    )
    rep = calculate_financial_metrics(sample)

    # Net burn = 70k - 20k = 50k; runway = 500k / 50k = 10.0 months
    assert rep.arr_usd == 240000.0
    assert rep.net_burn_usd == 50000.0
    assert rep.runway_months == 10.0
    assert rep.post_investment_runway_months == 30.0

    # LTV = (2000 * 0.8) / 0.02 = 80,000; LTV/CAC = 8.0
    assert rep.ltv_usd == 80000.0
    assert rep.ltv_cac_ratio == 8.0
    assert rep.cac_payback_months == 6.2 or rep.cac_payback_months == 6.3  # 10000 / 1600 = 6.25

    # Post-money = 5M, dilution = 1M / 5M = 20%
    assert rep.post_money_valuation_usd == 5000000.0
    assert rep.dilution_pct == 20.0

    # Real TRY cost multiplier = 1.40 / 1.25 = 1.12
    assert rep.real_try_cost_multiplier == 1.12
    assert len(rep.stress_scenarios) == 3
    assert len(rep.cash_projections) == 19


def test_ml_and_shap_ordering_across_presets():
    """Verify real-data ML model + SHAP values work cleanly and differentiate strong vs risky startups."""
    with open(BACKEND_DIR / "ml" / "model_artifacts" / "feature_names.json", "r", encoding="utf-8") as f:
        meta = json.load(f)
    assert meta["dataset_info"]["is_synthetic"] is False
    assert meta["dataset_info"]["crunchbase_labeled_rows"] >= 6000

    presets = _load_presets()
    scores = {}
    for preset in presets:
        startup = StartupFinancialInput(**preset["data"])
        fin = calculate_financial_metrics(startup)
        ml_res = predict_with_shap(startup, fin)
        assert 0.0 <= ml_res.investability_probability <= 1.0
        assert len(ml_res.shap_contributions) == 12
        assert ml_res.training_rows >= 6000
        scores[preset["id"]] = ml_res.investability_score_pct

    assert scores["buyutech"] > scores["adbioink"]
    assert scores["upstash"] > scores["adbioink"]


def test_api_endpoints():
    """Test /api/health, /api/presets, and /api/analyze endpoints."""
    with TestClient(app) as client:
        health = client.get("/api/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"
        assert health.json()["ml_model_loaded"] is True

        presets_resp = client.get("/api/presets")
        assert presets_resp.status_code == 200
        presets = presets_resp.json()
        assert len(presets) == 5

        analyze_resp = client.post("/api/analyze", json=presets[0]["data"])
        assert analyze_resp.status_code == 200
        body = analyze_resp.json()
        assert body["startup"]["company_name"] == "Büyütech Teknoloji A.Ş."
        assert body["financial_report"]["ltv_cac_ratio"] > 3.0
        assert len(body["ml_prediction"]["shap_contributions"]) == 12
        assert body["ic_memo"]["recommendation"] in [
            "YATIRIM (INVEST)",
            "KOŞULLU TAKİP (WATCHLIST)",
            "RET (PASS)",
        ]

        # Verify SSE streaming endpoint emits progress steps and final result
        stream_resp = client.post("/api/analyze/stream", json=presets[1]["data"])
        assert stream_resp.status_code == 200
        assert "event" not in stream_resp.text or '"type": "result"' in stream_resp.text
        assert '"step_id": "ic_agent"' in stream_resp.text
        assert '"type": "result"' in stream_resp.text
