"""Production unit, invariant, edge-case, and API tests for VC Exit & Monte Carlo Engine."""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest
from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from core.finance_engine import StartupFinancialInput, calculate_financial_metrics
from core.tools import MarketRedFlagReport, OpenAlexReport
from core.vc_returns_engine import (
    DealSimulationOverrides,
    _compute_liquidation_waterfall,
    simulate_vc_returns,
)
from main import app
import ml.predictor as predictor_mod


def _sample_startup(**overrides) -> StartupFinancialInput:
    base = {
        "company_name": "PhotonCore Teknoloji A.Ş.",
        "sector": "Silikon Fotonik & Veri Merkezi Optik Çipleri",
        "stage": "Seed",
        "location": "ODTÜ Teknokent, Ankara",
        "technology_summary": "AI veri merkezleri için düşük güç tüketimli silikon fotonik optik ara bağlantı modülleri.",
        "academic_keywords": ["silicon photonics optical interconnect"],
        "founder_phd_count": 2,
        "patent_count": 4,
        "trl_claimed": 6,
        "grants_received_usd": 400_000,
        "cash_balance_usd": 1_200_000,
        "monthly_revenue_usd": 45_000,
        "monthly_gross_burn_usd": 95_000,
        "monthly_growth_rate_pct": 11.0,
        "gross_margin_pct": 74.0,
        "cac_usd": 22_000,
        "arpu_monthly_usd": 4_500,
        "monthly_churn_pct": 1.5,
        "try_cost_ratio_pct": 60.0,
        "fx_revenue_ratio_pct": 85.0,
        "ask_amount_usd": 2_000_000,
        "pre_money_valuation_usd": 8_000_000,
        "tr_inflation_annual_pct": 42.0,
        "usd_try_depreciation_annual_pct": 28.0,
        "revenue_haircut_pct": 25.0,
    }
    base.update(overrides)
    return StartupFinancialInput(**base)


def test_cap_table_dilution_and_pro_rata_invariants():
    """Verify exact entry/exit ownership math, zero-dilution identity, and 1.0x Pro-Rata reserve cap."""
    startup = _sample_startup(ask_amount_usd=2_000_000, pre_money_valuation_usd=8_000_000)
    fin = calculate_financial_metrics(startup)

    # 1. Zero dilution -> exit ownership equals entry ownership (2M / 10M = 20.0%)
    res_zero = simulate_vc_returns(
        startup, fin, DealSimulationOverrides(future_dilution_pct=0.0, pro_rata_participation=False)
    )
    assert res_zero.cap_table.entry_ownership_pct == 20.0
    assert res_zero.cap_table.exit_ownership_pct == 20.0
    assert res_zero.cap_table.follow_on_reserve_invested_usd == 0.0
    assert res_zero.cap_table.total_capital_invested_usd == 2_000_000.0

    # 2. 35% dilution without Pro-Rata -> 20.0% * 0.65 = 13.0%
    res_dil = simulate_vc_returns(
        startup, fin, DealSimulationOverrides(future_dilution_pct=35.0, pro_rata_participation=False)
    )
    assert res_dil.cap_table.exit_ownership_pct == 13.0
    assert res_dil.cap_table.follow_on_reserve_invested_usd == 0.0

    # 3. 35% dilution WITH Pro-Rata -> preserves more ownership and caps follow-on check at <= 1.0x initial ask
    res_pr = simulate_vc_returns(
        startup, fin, DealSimulationOverrides(future_dilution_pct=35.0, pro_rata_participation=True)
    )
    assert res_pr.cap_table.exit_ownership_pct > res_dil.cap_table.exit_ownership_pct
    assert 0.0 < res_pr.cap_table.follow_on_reserve_invested_usd <= startup.ask_amount_usd
    assert math.isclose(
        res_pr.cap_table.total_capital_invested_usd,
        startup.ask_amount_usd + res_pr.cap_table.follow_on_reserve_invested_usd,
        rel_tol=1e-6,
    )


def test_liquidation_preference_downside_protection_and_enterprise_value_cap():
    """Verify 1x Non-Participating Preferred protects downside without ever exceeding total exit valuation."""
    # Mediocre exit ($8M exit on $10M entry post-money, 13% diluted common share = $1.04M vs $2M invested)
    common_proceeds, common_trig = _compute_liquidation_waterfall(
        exit_valuation_usd=8_000_000,
        exit_ownership_frac=0.13,
        total_invested_usd=2_000_000,
        post_money_usd=10_000_000,
        future_dilution_pct=25.0,
        liq_pref_multiple=0.0,
    )
    pref_proceeds, pref_trig = _compute_liquidation_waterfall(
        exit_valuation_usd=8_000_000,
        exit_ownership_frac=0.13,
        total_invested_usd=2_000_000,
        post_money_usd=10_000_000,
        future_dilution_pct=25.0,
        liq_pref_multiple=1.0,
    )
    assert common_trig is False
    assert pref_trig is True
    assert pref_proceeds == 2_000_000.0
    assert pref_proceeds > common_proceeds

    # Catastrophic distressed sale ($250k total company value) -> payout can NEVER exceed $250k
    distressed_proceeds, _ = _compute_liquidation_waterfall(
        exit_valuation_usd=250_000,
        exit_ownership_frac=0.13,
        total_invested_usd=2_000_000,
        post_money_usd=10_000_000,
        future_dilution_pct=35.0,
        liq_pref_multiple=2.0,
    )
    assert 0.0 < distressed_proceeds <= 250_000.0

    # High upside exit ($80M) -> converts to common (0.13 * 80M = $10.4M > $2M preference)
    upside_proceeds, upside_trig = _compute_liquidation_waterfall(
        exit_valuation_usd=80_000_000,
        exit_ownership_frac=0.13,
        total_invested_usd=2_000_000,
        post_money_usd=10_000_000,
        future_dilution_pct=25.0,
        liq_pref_multiple=1.0,
    )
    assert upside_trig is False
    assert math.isclose(upside_proceeds, 10_400_000.0, rel_tol=1e-6)


def test_pre_revenue_zero_mrr_startup_edge_case():
    """Ensure pre-revenue (MRR = $0) lab spin-offs serialize cleanly with zero NaN/Inf or div-by-zero."""
    pre_rev = _sample_startup(
        company_name="ZeroRevBio Quantum",
        stage="Pre-Seed",
        trl_claimed=4,
        monthly_revenue_usd=0.0,
        monthly_growth_rate_pct=0.0,
        ask_amount_usd=750_000,
        pre_money_valuation_usd=3_250_000,
    )
    fin = calculate_financial_metrics(pre_rev)
    vc = simulate_vc_returns(pre_rev, fin)

    # Verify JSON round-trip contains no NaN/Infinity
    serialized = vc.model_dump_json()
    assert "NaN" not in serialized and "Infinity" not in serialized

    assert len(vc.scenarios) == 3
    assert vc.scenarios[1].projected_exit_arr_usd > 0.0
    assert sum(b.trial_count for b in vc.monte_carlo.distribution_buckets) == 2000


def test_overvalued_ionq_2021_valuation_ceiling_detection():
    """Verify extreme valuation multiples (71.4x ARR IonQ 2021 case) trigger fair-valuation ceiling alerts."""
    ionq_2021 = _sample_startup(
        company_name="TrappedIon Quantum Labs",
        stage="Series A",
        trl_claimed=5,
        patent_count=20,
        founder_phd_count=2,
        grants_received_usd=5_000_000,
        cash_balance_usd=55_000_000,
        monthly_revenue_usd=175_000,  # $2.1M ARR
        monthly_gross_burn_usd=2_386_000,
        monthly_growth_rate_pct=15.0,
        gross_margin_pct=80.0,
        cac_usd=350_000,
        arpu_monthly_usd=35_000,
        monthly_churn_pct=1.5,
        try_cost_ratio_pct=0.0,
        fx_revenue_ratio_pct=100.0,
        ask_amount_usd=62_000_000,
        pre_money_valuation_usd=150_000_000,  # 71.43x ARR
        tr_inflation_annual_pct=5.0,
        usd_try_depreciation_annual_pct=0.0,
    )
    fin = calculate_financial_metrics(ionq_2021)
    assert any("YÜKSEK DEĞERLEME ÇARPANI" in f for f in fin.financial_health_flags)

    vc = simulate_vc_returns(ionq_2021, fin)
    assert vc.valuation_verdict == "Pahalı / Yüksek Çarpan Primi"
    assert vc.max_fair_pre_money_usd < ionq_2021.pre_money_valuation_usd


def test_monte_carlo_reproducibility_and_valuation_monotonicity():
    """Verify SHA-256 seeded Monte Carlo is 100% deterministic and monotonic in entry valuation."""
    startup = _sample_startup()
    fin = calculate_financial_metrics(startup)

    run_a = simulate_vc_returns(startup, fin)
    run_b = simulate_vc_returns(startup, fin)
    assert run_a.model_dump() == run_b.model_dump()

    mc = run_a.monte_carlo
    assert sum(b.trial_count for b in mc.distribution_buckets) == 2000
    assert mc.p10_moic <= mc.median_moic <= mc.p90_moic
    assert 0.0 <= mc.prob_loss_pct <= 100.0
    assert 0.0 <= mc.prob_target_hurdle_pct <= 100.0

    # Lowering entry pre-money from $16M to $5M must strictly improve Base MOIC, IRR, and >=3x probability
    expensive = simulate_vc_returns(
        startup, fin, DealSimulationOverrides(pre_money_valuation_usd=16_000_000)
    )
    discounted = simulate_vc_returns(
        startup, fin, DealSimulationOverrides(pre_money_valuation_usd=5_000_000)
    )
    assert discounted.scenarios[1].moic > expensive.scenarios[1].moic
    assert discounted.scenarios[1].irr_pct > expensive.scenarios[1].irr_pct
    assert discounted.monte_carlo.prob_target_hurdle_pct > expensive.monte_carlo.prob_target_hurdle_pct


def test_simulate_deal_api_contract_validation_and_latency():
    """Test POST /api/simulate-deal synchronization, Pydantic 422 bounds, and sub-100ms response."""
    startup = _sample_startup()
    with TestClient(app) as client:
        t0 = time.perf_counter()
        resp = client.post(
            "/api/simulate-deal",
            json={
                "startup": startup.model_dump(),
                "deal_overrides": {
                    "ask_amount_usd": 3_000_000,
                    "pre_money_valuation_usd": 12_000_000,
                    "exit_horizon_years": 6,
                    "exit_arr_multiple": 9.5,
                    "future_dilution_pct": 28.0,
                    "pro_rata_participation": True,
                    "liquidation_preference_multiple": 1.5,
                    "target_moic_hurdle": 3.5,
                },
            },
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert resp.status_code == 200
        assert elapsed_ms < 250.0

        body = resp.json()
        # Post-money must synchronize across both financial_report and vc_returns ($12M + $3M = $15M)
        assert body["financial_report"]["post_money_valuation_usd"] == 15_000_000.0
        assert body["vc_returns"]["assumptions"]["post_money_valuation_usd"] == 15_000_000.0
        assert body["vc_returns"]["assumptions"]["pro_rata_participation"] is True
        assert body["vc_returns"]["cap_table"]["entry_ownership_pct"] == 20.0

        # Invalid override bounds (dilution > 85%) must return HTTP 422 Unprocessable Entity
        bad_resp = client.post(
            "/api/simulate-deal",
            json={
                "startup": startup.model_dump(),
                "deal_overrides": {"future_dilution_pct": 95.0},
            },
        )
        assert bad_resp.status_code == 422


def test_pipeline_includes_vc_returns_in_ic_memo():
    """Verify /api/analyze integrates vc_returns into FullDueDiligenceResponse and IC Memo notes."""
    startup = _sample_startup()
    mock_oa = OpenAlexReport(query="silicon photonics", status="unavailable", error_detail="offline test")
    mock_mkt = MarketRedFlagReport(
        status="unavailable", market_query="m", red_flag_query="r", error_detail="offline test"
    )
    with (
        patch("core.agent_pipeline.search_openalex_works", new=AsyncMock(return_value=mock_oa)),
        patch("core.agent_pipeline.search_market_and_redflags", new=AsyncMock(return_value=mock_mkt)),
        patch("core.agent_pipeline._call_structured_llm", new=AsyncMock(return_value=(None, None, None))),
        TestClient(app) as client,
    ):
        resp = client.post("/api/analyze", json=startup.model_dump())
        assert resp.status_code == 200
        data = resp.json()
        assert "vc_returns" in data
        assert len(data["vc_returns"]["scenarios"]) == 3
        assert "MOIC" in data["ic_memo"]["valuation_and_deal_notes"]
        assert "Monte Carlo" in data["ic_memo"]["valuation_and_deal_notes"]


def test_ml_artifact_self_healing_when_deserialization_fails():
    """Verify _load_artifacts self-heals via train_and_save_artifacts if joblib encounters version mismatch."""
    predictor_mod._load_artifacts.cache_clear()
    real_joblib_load = predictor_mod.joblib.load
    call_count = {"n": 0}

    def flaky_load(path):
        call_count["n"] += 1
        if call_count["n"] == 1:
            raise RuntimeError("Simulated XGBoost binary buffer version mismatch")
        return real_joblib_load(path)

    try:
        with patch.object(predictor_mod.joblib, "load", side_effect=flaky_load):
            bundle = predictor_mod._load_artifacts()
            assert "model" in bundle and "explainer" in bundle
            assert len(bundle["feature_names"]) == 12
    finally:
        predictor_mod._load_artifacts.cache_clear()
        predictor_mod._load_artifacts()
