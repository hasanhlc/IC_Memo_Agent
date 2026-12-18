"""Deterministic Venture Capital Exit, Cap Table Dilution & Monte Carlo Return Engine.

GOLDEN RULE: All Cap Table dilution, liquidation waterfall, IRR/MOIC, fair valuation ceiling,
and Monte Carlo exit distribution calculations run exclusively in deterministic pure Python/NumPy.
Identical inputs always produce bit-for-bit identical outputs (SHA-256 seeded RNG).
"""

from __future__ import annotations

import hashlib
import json
from typing import List, Literal, Optional

import numpy as np
from pydantic import BaseModel, Field

from core.finance_engine import DeterministicFinancialReport, StartupFinancialInput


class DealSimulationOverrides(BaseModel):
    """Optional interactive Term Sheet & Exit parameters for IC negotiation simulation."""

    ask_amount_usd: Optional[float] = Field(
        default=None, gt=0.0, le=1e10, description="Yatırım tutarı / Ticket size (USD)"
    )
    pre_money_valuation_usd: Optional[float] = Field(
        default=None, gt=0.0, le=1e11, description="Giriş Pre-Money değerleme (USD)"
    )
    exit_horizon_years: Optional[int] = Field(
        default=None, ge=2, le=10, description="Hedef çıkış (M&A / IPO) vadesi (Yıl)"
    )
    exit_arr_multiple: Optional[float] = Field(
        default=None, ge=1.0, le=60.0, description="Çıkış EV/ARR değerleme çarpanı (x)"
    )
    future_dilution_pct: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=85.0,
        description="Çıkışa kadar sonraki turlar + ESOP toplam seyrelme oranı (%)",
    )
    pro_rata_participation: bool = Field(
        default=False,
        description="Sonraki turlarda Pro-Rata takip yatırımı hakkı kullanımı",
    )
    liquidation_preference_multiple: float = Field(
        default=1.0,
        ge=0.0,
        le=3.0,
        description="Tasfiye imtiyazı çarpanı (0 = Adi Hisse, 1.0 = 1x Non-Participating Preferred)",
    )
    target_moic_hurdle: float = Field(
        default=3.0,
        ge=1.2,
        le=20.0,
        description="GSYF hedef baz getiri eşiği (MOIC x)",
    )


class AppliedDealAssumptions(BaseModel):
    """Resolved deal and exit parameters actually used in the simulation."""

    ask_amount_usd: float
    pre_money_valuation_usd: float
    post_money_valuation_usd: float
    exit_horizon_years: int
    exit_arr_multiple: float
    future_dilution_pct: float
    pro_rata_participation: bool
    liquidation_preference_multiple: float
    target_moic_hurdle: float


class CapTableSummary(BaseModel):
    """Fund ownership evolution from entry through follow-on dilution to exit."""

    entry_ownership_pct: float
    future_round_dilution_pct: float
    esop_dilution_share_pct: float
    follow_on_reserve_invested_usd: float
    total_capital_invested_usd: float
    exit_ownership_pct: float
    ownership_retention_ratio_pct: float


class ExitScenarioOutcome(BaseModel):
    """Deterministic Bear / Base / Bull exit outcome for the VC fund."""

    scenario_key: Literal["bear", "base", "bull"]
    scenario_name: str
    assumptions_note: str
    projected_exit_arr_usd: float
    applied_exit_multiple: float
    exit_valuation_usd: float
    fund_exit_ownership_pct: float
    liquidation_preference_triggered: bool
    net_proceeds_usd: float
    net_profit_usd: float
    moic: float
    irr_pct: float


class MoicDistributionBucket(BaseModel):
    """Histogram bin for Monte Carlo MOIC probability distribution."""

    bucket_label: str
    min_moic: float
    max_moic: Optional[float]
    probability_pct: float
    trial_count: int
    zone: Literal["loss", "sub_hurdle", "target", "outlier"]


class MonteCarloSummary(BaseModel):
    """2,000-trial seeded probabilistic VC return & risk distribution."""

    trials: int
    mean_moic: float
    median_moic: float
    p10_moic: float
    p90_moic: float
    median_irr_pct: float
    prob_loss_pct: float
    prob_target_hurdle_pct: float
    prob_home_run_10x_pct: float
    expected_net_profit_usd: float
    distribution_buckets: List[MoicDistributionBucket]


class VcReturnAnalysisReport(BaseModel):
    """Complete deterministic VC exit, cap table, valuation ceiling & Monte Carlo report."""

    assumptions: AppliedDealAssumptions
    cap_table: CapTableSummary
    scenarios: List[ExitScenarioOutcome]
    breakeven_exit_valuation_usd: float
    max_fair_pre_money_usd: float
    valuation_premium_pct: Optional[float]
    valuation_verdict: Literal["İskontolu / Cazip", "Makul / Pazarlık Bandında", "Pahalı / Yüksek Çarpan Primi"]
    ic_deal_structuring_notes: List[str]
    monte_carlo: MonteCarloSummary


def _default_horizon_years(stage: str) -> int:
    s = stage.strip().lower()
    if "pre" in s:
        return 6
    if "series a" in s or "series b" in s:
        return 4
    return 5


def _default_future_dilution_pct(stage: str) -> float:
    s = stage.strip().lower()
    if "pre" in s:
        return 45.0
    if "series a" in s or "series b" in s:
        return 22.0
    return 35.0


def _default_exit_arr_multiple(startup: StartupFinancialInput) -> float:
    """Calibrate baseline Deep-Tech EV/ARR exit multiple from margin, IP moat, and export share."""
    mult = 7.5
    if startup.gross_margin_pct >= 75.0:
        mult += 2.0
    elif startup.gross_margin_pct < 55.0:
        mult -= 1.5

    if startup.patent_count >= 4 or startup.founder_phd_count >= 2:
        mult += 1.5
    elif startup.patent_count == 0 and startup.founder_phd_count == 0:
        mult -= 0.5

    if startup.fx_revenue_ratio_pct >= 80.0:
        mult += 1.0
    elif startup.fx_revenue_ratio_pct < 40.0:
        mult -= 0.5

    clamped = max(4.5, min(14.0, mult))
    return round(clamped * 2.0) / 2.0


def _compute_cap_table(
    ask_usd: float,
    pre_money_usd: float,
    future_dilution_pct: float,
    pro_rata: bool,
) -> CapTableSummary:
    """Compute entry ownership, follow-on pro-rata deployment, and diluted exit ownership."""
    post_money_usd = pre_money_usd + ask_usd
    entry_ownership = ask_usd / post_money_usd  # 0..1
    d_total = max(0.0, min(0.85, future_dilution_pct / 100.0))

    # Split total future dilution into primary equity rounds (80%) and uncompensated ESOP expansion (20%)
    d_esop = 0.20 * d_total
    d_equity = 0.80 * d_total

    if not pro_rata or d_total <= 1e-6:
        follow_on_usd = 0.0
        exit_ownership = entry_ownership * (1.0 - d_total)
    else:
        # Blended follow-on round valuation step-up (~2.4x entry post-money)
        blended_follow_on_val = post_money_usd * 2.4
        post_esop_ownership = entry_ownership * (1.0 - d_esop)
        full_pro_rata_ticket = post_esop_ownership * d_equity * blended_follow_on_val
        # Institutional VC fund caps follow-on reserve at 1.0x initial ticket
        max_reserve_usd = ask_usd * 1.0
        if full_pro_rata_ticket <= 1e-6:
            follow_on_usd = 0.0
            participation_ratio = 1.0
        elif full_pro_rata_ticket <= max_reserve_usd:
            follow_on_usd = full_pro_rata_ticket
            participation_ratio = 1.0
        else:
            follow_on_usd = max_reserve_usd
            participation_ratio = max_reserve_usd / full_pro_rata_ticket

        uncompensated_equity_dilution = d_equity * (1.0 - participation_ratio)
        exit_ownership = post_esop_ownership * (1.0 - uncompensated_equity_dilution)

    total_invested = ask_usd + follow_on_usd
    retention_pct = (exit_ownership / max(entry_ownership, 1e-9)) * 100.0

    return CapTableSummary(
        entry_ownership_pct=round(entry_ownership * 100.0, 2),
        future_round_dilution_pct=round(future_dilution_pct, 1),
        esop_dilution_share_pct=round(d_esop * 100.0, 2),
        follow_on_reserve_invested_usd=round(follow_on_usd, 2),
        total_capital_invested_usd=round(total_invested, 2),
        exit_ownership_pct=round(exit_ownership * 100.0, 2),
        ownership_retention_ratio_pct=round(retention_pct, 1),
    )


def _compute_liquidation_waterfall(
    exit_valuation_usd: float,
    exit_ownership_frac: float,
    total_invested_usd: float,
    post_money_usd: float,
    future_dilution_pct: float,
    liq_pref_multiple: float,
) -> tuple[float, bool]:
    """Compute fund net proceeds under Non-Participating Preferred vs Common waterfall.

    Guarantees 0 <= net_proceeds <= exit_valuation_usd under all regimes.
    """
    if exit_valuation_usd <= 0.0:
        return 0.0, False

    common_payout = exit_valuation_usd * exit_ownership_frac
    if liq_pref_multiple <= 0.0:
        return min(exit_valuation_usd, common_payout), False

    fund_pref_claim = total_invested_usd * liq_pref_multiple
    # Estimate co-investor & follow-on pari-passu preferred stack so exit proceeds never exceed enterprise value
    other_pref_claims = max(0.0, (future_dilution_pct / 100.0) * 0.80 * post_money_usd * 1.4)
    total_pref_stack = max(fund_pref_claim, fund_pref_claim + other_pref_claims)

    if exit_valuation_usd >= total_pref_stack:
        pref_payout = fund_pref_claim
    else:
        pref_payout = exit_valuation_usd * (fund_pref_claim / max(total_pref_stack, 1.0))

    if pref_payout > common_payout + 1.0:
        return min(exit_valuation_usd, pref_payout), True
    return min(exit_valuation_usd, common_payout), False


def _compute_irr_pct(
    initial_ask_usd: float,
    follow_on_usd: float,
    net_proceeds_usd: float,
    horizon_years: int,
) -> float:
    """Solve exact annualized IRR (%) for initial + mid-hold follow-on VC cashflows."""
    total_in = initial_ask_usd + follow_on_usd
    if total_in <= 0.0 or horizon_years <= 0:
        return 0.0
    if net_proceeds_usd <= 1.0:
        return -100.0

    if follow_on_usd <= 1e-6:
        moic = net_proceeds_usd / initial_ask_usd
        irr = (moic ** (1.0 / float(horizon_years)) - 1.0) * 100.0
        return round(max(-100.0, min(999.0, irr)), 1)

    # Exact bisection root of NPV(r) = -Ask_0 - FollowOn / (1+r)^(0.4*T) + Proceeds / (1+r)^T = 0
    t_follow = 0.4 * float(horizon_years)
    t_exit = float(horizon_years)
    low, high = -0.995, 12.0  # -99.5% to +1200% annual IRR

    def npv(rate: float) -> float:
        base = 1.0 + rate
        return -initial_ask_usd - follow_on_usd * (base ** (-t_follow)) + net_proceeds_usd * (base ** (-t_exit))

    if npv(low) <= 0.0:
        return -99.5
    if npv(high) >= 0.0:
        return 999.0

    for _ in range(48):
        mid = 0.5 * (low + high)
        if npv(mid) > 0.0:
            low = mid
        else:
            high = mid

    return round(max(-100.0, min(999.0, 0.5 * (low + high) * 100.0)), 1)


def _project_exit_arr(
    startup: StartupFinancialInput,
    fin: DeterministicFinancialReport,
    ask_usd: float,
    horizon_years: int,
    velocity_multiplier: float,
    terminal_growth: float,
) -> float:
    """Project multi-year Deep-Tech ARR using logistic stage decay and TRL commercialization floor."""
    current_arr = startup.monthly_revenue_usd * 12.0
    if current_arr >= 60_000.0:
        seed_arr = current_arr
    else:
        # Pre-revenue / lab-stage commercialization seed enabled by new R&D round & TRL maturity
        trl_factor = 0.20 + 0.10 * max(0, startup.trl_claimed - 3)
        seed_arr = max(current_arr, min(240_000.0, ask_usd * 0.10 * trl_factor))

    # Map current MoM momentum to sustainable Year-1 YoY growth, bounded to realistic VC bands
    base_y1_growth = min(1.35, max(0.08, (startup.monthly_growth_rate_pct * 9.0) / 100.0))

    quality_adj = 1.0
    if fin.ltv_cac_ratio >= 3.5:
        quality_adj += 0.08
    elif fin.ltv_cac_ratio < 2.0:
        quality_adj -= 0.14

    # Turkey real FX cost pressure drag on capital-constrained expansion
    fx_drag = min(0.16, max(0.0, fin.macro_fx_pressure_pct - 8.0) * 0.008)
    quality_adj = max(0.55, quality_adj - fx_drag)

    arr = seed_arr
    for yr in range(1, horizon_years + 1):
        decay = 0.62 ** (yr - 1)
        g_yr = (base_y1_growth * quality_adj * velocity_multiplier) * decay + terminal_growth * (1.0 - decay)
        g_yr = max(-0.25, min(1.80, g_yr))
        arr = max(0.0, arr * (1.0 + g_yr))

    return round(arr, 2)


def _solve_max_fair_pre_money(
    base_exit_valuation_usd: float,
    ask_usd: float,
    future_dilution_pct: float,
    pro_rata: bool,
    liq_pref_multiple: float,
    target_moic_hurdle: float,
) -> float:
    """Solve maximum entry Pre-Money Valuation (USD) that still achieves target Base MOIC."""
    if base_exit_valuation_usd <= 0.0 or target_moic_hurdle <= 0.0:
        return 0.0

    def moic_at_pre_money(candidate_pre_money: float) -> float:
        cap = _compute_cap_table(ask_usd, candidate_pre_money, future_dilution_pct, pro_rata)
        post_m = candidate_pre_money + ask_usd
        proceeds, _ = _compute_liquidation_waterfall(
            exit_valuation_usd=base_exit_valuation_usd,
            exit_ownership_frac=cap.exit_ownership_pct / 100.0,
            total_invested_usd=cap.total_capital_invested_usd,
            post_money_usd=post_m,
            future_dilution_pct=future_dilution_pct,
            liq_pref_multiple=liq_pref_multiple,
        )
        return proceeds / max(cap.total_capital_invested_usd, 1.0)

    low_pm = 50_000.0
    high_pm = max(base_exit_valuation_usd * 2.0, ask_usd * 50.0)
    if moic_at_pre_money(low_pm) < target_moic_hurdle:
        return 0.0

    for _ in range(44):
        mid = 0.5 * (low_pm + high_pm)
        if moic_at_pre_money(mid) >= target_moic_hurdle:
            low_pm = mid
        else:
            high_pm = mid

    return round(low_pm, 0)


def _deterministic_rng_seed(
    startup: StartupFinancialInput,
    assumptions: AppliedDealAssumptions,
) -> int:
    """Create platform-independent 32-bit seed from startup + deal parameters."""
    payload = {
        "company": startup.company_name,
        "mrr": round(startup.monthly_revenue_usd, 2),
        "burn": round(startup.monthly_gross_burn_usd, 2),
        "growth": round(startup.monthly_growth_rate_pct, 3),
        "trl": startup.trl_claimed,
        "patents": startup.patent_count,
        "ask": round(assumptions.ask_amount_usd, 2),
        "pre": round(assumptions.pre_money_valuation_usd, 2),
        "horizon": assumptions.exit_horizon_years,
        "mult": round(assumptions.exit_arr_multiple, 3),
        "dil": round(assumptions.future_dilution_pct, 2),
        "prorata": assumptions.pro_rata_participation,
        "liq": round(assumptions.liquidation_preference_multiple, 2),
    }
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).digest()
    return int.from_bytes(digest[:4], byteorder="big", signed=False)


def _run_monte_carlo_simulation(
    startup: StartupFinancialInput,
    fin: DeterministicFinancialReport,
    assumptions: AppliedDealAssumptions,
    base_exit_arr_usd: float,
    trials: int = 2000,
) -> MonteCarloSummary:
    """Run vectorized 2,000-trial Monte Carlo VC exit simulation."""
    rng = np.random.default_rng(_deterministic_rng_seed(startup, assumptions))

    # 1. Technical & runway execution failure probability (calibrated to TRL, runway, unit economics)
    trl_failure_base = max(0.04, 0.28 - 0.03 * startup.trl_claimed)
    runway_penalty = 0.08 if (fin.post_investment_runway_months is not None and fin.post_investment_runway_months < 16.0) else 0.0
    unit_econ_penalty = 0.06 if fin.ltv_cac_ratio < 2.2 else 0.0
    distress_prob = min(0.45, trl_failure_base + runway_penalty + unit_econ_penalty)

    is_distressed = rng.random(trials) < distress_prob

    # 2. Stochastic ARR realization (log-normal dispersion around base exit ARR; power-law upside tail)
    stage_lower = startup.stage.strip().lower()
    arr_sigma = 0.62 if "pre" in stage_lower else (0.42 if "series a" in stage_lower else 0.52)
    macro_vol_bump = min(0.15, max(0.0, fin.macro_fx_pressure_pct) * 0.005)
    total_arr_sigma = arr_sigma + macro_vol_bump
    # Bias-corrected log-normal so median matches base_exit_arr_usd on surviving paths
    arr_multipliers = rng.lognormal(mean=0.0, sigma=total_arr_sigma, size=trials)
    sim_arr = base_exit_arr_usd * arr_multipliers

    # 3. Stochastic Exit EV/ARR multiple dispersion
    mult_shocks = rng.lognormal(mean=-0.04, sigma=0.28, size=trials)
    sim_multiples = np.clip(assumptions.exit_arr_multiple * mult_shocks, 1.5, 45.0)

    sim_exit_valuations = sim_arr * sim_multiples
    # Distressed paths end in asset sale / write-off (0% to 35% of post-money)
    distress_recovery = rng.uniform(0.0, 0.35, size=trials) * assumptions.post_money_valuation_usd
    # Half of distressed paths are complete zero write-offs
    zero_wipeout = rng.random(trials) < 0.55
    distress_recovery = np.where(zero_wipeout, 0.0, distress_recovery)
    sim_exit_valuations = np.where(is_distressed, distress_recovery, sim_exit_valuations)

    # 4. Stochastic dilution jitter (+/- 6 percentage points around expected future dilution)
    dil_jitter = rng.normal(loc=0.0, scale=6.0, size=trials)
    # Slower ARR realizations require extra bridge dilution
    bridge_penalty = np.where(arr_multipliers < 0.7, 7.5, 0.0)
    sim_dilutions = np.clip(assumptions.future_dilution_pct + dil_jitter + bridge_penalty, 0.0, 85.0)

    # 5. Pure vectorized NumPy Cap Table & Liquidation Waterfall evaluation across all 2,000 trials
    ask_usd = assumptions.ask_amount_usd
    post_money_usd = assumptions.post_money_valuation_usd
    entry_ownership = ask_usd / post_money_usd
    d_total = np.clip(sim_dilutions / 100.0, 0.0, 0.85)
    d_esop = 0.20 * d_total
    d_equity = 0.80 * d_total

    if not assumptions.pro_rata_participation:
        follow_on_arr = np.zeros(trials, dtype=float)
        exit_own_arr = entry_ownership * (1.0 - d_total)
    else:
        blended_follow_on_val = post_money_usd * 2.4
        post_esop_own = entry_ownership * (1.0 - d_esop)
        full_ticket = post_esop_own * d_equity * blended_follow_on_val
        max_res = ask_usd * 1.0
        follow_on_arr = np.where(d_total <= 1e-6, 0.0, np.minimum(full_ticket, max_res))
        part_ratio = np.where(
            full_ticket <= 1e-6,
            1.0,
            np.minimum(1.0, max_res / np.maximum(full_ticket, 1e-9)),
        )
        exit_own_arr = np.where(
            d_total <= 1e-6,
            entry_ownership,
            post_esop_own * (1.0 - d_equity * (1.0 - part_ratio)),
        )

    total_inv_arr = ask_usd + follow_on_arr
    common_payout = sim_exit_valuations * exit_own_arr
    liq_mult = assumptions.liquidation_preference_multiple

    if liq_mult <= 0.0:
        proceeds_arr = np.minimum(sim_exit_valuations, common_payout)
    else:
        fund_pref_claim = total_inv_arr * liq_mult
        other_pref_claims = np.maximum(0.0, (sim_dilutions / 100.0) * 0.80 * post_money_usd * 1.4)
        total_pref_stack = np.maximum(fund_pref_claim, fund_pref_claim + other_pref_claims)
        pref_payout = np.where(
            sim_exit_valuations >= total_pref_stack,
            fund_pref_claim,
            sim_exit_valuations * (fund_pref_claim / np.maximum(total_pref_stack, 1.0)),
        )
        proceeds_arr = np.minimum(sim_exit_valuations, np.maximum(pref_payout, common_payout))

    proceeds_arr = np.where(sim_exit_valuations <= 0.0, 0.0, proceeds_arr)
    moics = proceeds_arr / np.maximum(total_inv_arr, 1.0)
    profits = proceeds_arr - total_inv_arr

    median_moic = float(np.median(moics))
    base_cap = _compute_cap_table(
        assumptions.ask_amount_usd,
        assumptions.pre_money_valuation_usd,
        assumptions.future_dilution_pct,
        assumptions.pro_rata_participation,
    )
    median_proceeds = median_moic * base_cap.total_capital_invested_usd
    median_irr = _compute_irr_pct(
        initial_ask_usd=assumptions.ask_amount_usd,
        follow_on_usd=base_cap.follow_on_reserve_invested_usd,
        net_proceeds_usd=median_proceeds,
        horizon_years=assumptions.exit_horizon_years,
    )

    bucket_specs: List[tuple[str, float, Optional[float], Literal["loss", "sub_hurdle", "target", "outlier"]]] = [
        ("< 0.5x", 0.0, 0.5, "loss"),
        ("0.5–1.0x", 0.5, 1.0, "loss"),
        ("1.0–2.0x", 1.0, 2.0, "sub_hurdle"),
        ("2.0–3.0x", 2.0, 3.0, "sub_hurdle"),
        ("3.0–5.0x", 3.0, 5.0, "target"),
        ("5.0–10x", 5.0, 10.0, "target"),
        ("10x+", 10.0, None, "outlier"),
    ]

    buckets: List[MoicDistributionBucket] = []
    for label, lo, hi, zone in bucket_specs:
        if hi is None:
            mask = moics >= lo
        else:
            mask = (moics >= lo) & (moics < hi)
        cnt = int(np.sum(mask))
        buckets.append(
            MoicDistributionBucket(
                bucket_label=label,
                min_moic=lo,
                max_moic=hi,
                probability_pct=round((cnt / float(trials)) * 100.0, 1),
                trial_count=cnt,
                zone=zone,
            )
        )

    return MonteCarloSummary(
        trials=trials,
        mean_moic=round(float(np.mean(moics)), 2),
        median_moic=round(median_moic, 2),
        p10_moic=round(float(np.percentile(moics, 10)), 2),
        p90_moic=round(float(np.percentile(moics, 90)), 2),
        median_irr_pct=median_irr,
        prob_loss_pct=round(float(np.mean(moics < 1.0) * 100.0), 1),
        prob_target_hurdle_pct=round(float(np.mean(moics >= assumptions.target_moic_hurdle) * 100.0), 1),
        prob_home_run_10x_pct=round(float(np.mean(moics >= 10.0) * 100.0), 1),
        expected_net_profit_usd=round(float(np.mean(profits)), 0),
        distribution_buckets=buckets,
    )


def simulate_vc_returns(
    startup: StartupFinancialInput,
    fin: DeterministicFinancialReport,
    overrides: Optional[DealSimulationOverrides] = None,
) -> VcReturnAnalysisReport:
    """Execute full deterministic Cap Table, Exit Scenarios, Fair Valuation & Monte Carlo analysis."""
    ov = overrides or DealSimulationOverrides()

    ask_usd = float(ov.ask_amount_usd if ov.ask_amount_usd is not None else startup.ask_amount_usd)
    pre_money_usd = float(
        ov.pre_money_valuation_usd if ov.pre_money_valuation_usd is not None else startup.pre_money_valuation_usd
    )
    post_money_usd = pre_money_usd + ask_usd
    horizon_years = int(
        ov.exit_horizon_years if ov.exit_horizon_years is not None else _default_horizon_years(startup.stage)
    )
    exit_multiple = float(
        ov.exit_arr_multiple if ov.exit_arr_multiple is not None else _default_exit_arr_multiple(startup)
    )
    future_dilution = float(
        ov.future_dilution_pct if ov.future_dilution_pct is not None else _default_future_dilution_pct(startup.stage)
    )

    assumptions = AppliedDealAssumptions(
        ask_amount_usd=round(ask_usd, 2),
        pre_money_valuation_usd=round(pre_money_usd, 2),
        post_money_valuation_usd=round(post_money_usd, 2),
        exit_horizon_years=horizon_years,
        exit_arr_multiple=round(exit_multiple, 2),
        future_dilution_pct=round(future_dilution, 1),
        pro_rata_participation=ov.pro_rata_participation,
        liquidation_preference_multiple=round(ov.liquidation_preference_multiple, 2),
        target_moic_hurdle=round(ov.target_moic_hurdle, 2),
    )

    cap_table = _compute_cap_table(
        ask_usd=ask_usd,
        pre_money_usd=pre_money_usd,
        future_dilution_pct=future_dilution,
        pro_rata=ov.pro_rata_participation,
    )

    # Bear / Base / Bull deterministic exit scenarios
    scenario_configs: List[
        tuple[Literal["bear", "base", "bull"], str, str, float, float, float, float]
    ] = [
        (
            "bear",
            "Ayı Çıkışı (Bear)",
            "Büyüme yavaşlaması, Ar-Ge/satış gecikmesi, +%10 ek köprü tur seyrelmesi ve çarpan daralması.",
            0.48,
            0.08,
            0.65,
            min(85.0, future_dilution + 10.0),
        ),
        (
            "base",
            "Baz Çıkış (Base)",
            f"{horizon_years} yıllık kademeli büyüme yakınsaması, %{future_dilution:.0f} beklenen seyrelme ve {exit_multiple:.1f}x ARR çarpanı.",
            1.00,
            0.22,
            1.00,
            future_dilution,
        ),
        (
            "bull",
            "Boğa Çıkışı (Bull)",
            "Küresel ölçeklenme ivmesi, güçlü IP/stratejik M&A primi ve düşük seyrelme.",
            1.35,
            0.34,
            1.30,
            max(0.0, future_dilution - 6.0),
        ),
    ]

    scenarios: List[ExitScenarioOutcome] = []
    base_exit_val = 0.0
    base_exit_arr = 0.0

    for key, name, note, vel_mult, term_g, mult_factor, scen_dilution in scenario_configs:
        scen_cap = _compute_cap_table(
            ask_usd=ask_usd,
            pre_money_usd=pre_money_usd,
            future_dilution_pct=scen_dilution,
            pro_rata=ov.pro_rata_participation,
        )
        proj_arr = _project_exit_arr(
            startup=startup,
            fin=fin,
            ask_usd=ask_usd,
            horizon_years=horizon_years,
            velocity_multiplier=vel_mult,
            terminal_growth=term_g,
        )
        scen_mult = round(max(1.5, exit_multiple * mult_factor), 2)
        exit_val = round(proj_arr * scen_mult, 2)

        proceeds, liq_triggered = _compute_liquidation_waterfall(
            exit_valuation_usd=exit_val,
            exit_ownership_frac=scen_cap.exit_ownership_pct / 100.0,
            total_invested_usd=scen_cap.total_capital_invested_usd,
            post_money_usd=post_money_usd,
            future_dilution_pct=scen_dilution,
            liq_pref_multiple=ov.liquidation_preference_multiple,
        )
        moic = proceeds / max(scen_cap.total_capital_invested_usd, 1.0)
        irr_pct = _compute_irr_pct(
            initial_ask_usd=ask_usd,
            follow_on_usd=scen_cap.follow_on_reserve_invested_usd,
            net_proceeds_usd=proceeds,
            horizon_years=horizon_years,
        )

        if key == "base":
            base_exit_val = exit_val
            base_exit_arr = proj_arr

        scenarios.append(
            ExitScenarioOutcome(
                scenario_key=key,
                scenario_name=name,
                assumptions_note=note,
                projected_exit_arr_usd=proj_arr,
                applied_exit_multiple=scen_mult,
                exit_valuation_usd=exit_val,
                fund_exit_ownership_pct=scen_cap.exit_ownership_pct,
                liquidation_preference_triggered=liq_triggered,
                net_proceeds_usd=round(proceeds, 2),
                net_profit_usd=round(proceeds - scen_cap.total_capital_invested_usd, 2),
                moic=round(moic, 2),
                irr_pct=irr_pct,
            )
        )

    # Breakeven company exit valuation for 1.0x capital recovery
    exit_own_frac = max(cap_table.exit_ownership_pct / 100.0, 1e-6)
    common_breakeven = cap_table.total_capital_invested_usd / exit_own_frac
    if ov.liquidation_preference_multiple >= 1.0:
        other_pref = max(0.0, (future_dilution / 100.0) * 0.80 * post_money_usd * 1.4)
        pref_breakeven = (cap_table.total_capital_invested_usd + other_pref) / ov.liquidation_preference_multiple
        breakeven_exit_val = min(common_breakeven, pref_breakeven)
    else:
        breakeven_exit_val = common_breakeven

    max_fair_pre_money = _solve_max_fair_pre_money(
        base_exit_valuation_usd=base_exit_val,
        ask_usd=ask_usd,
        future_dilution_pct=future_dilution,
        pro_rata=ov.pro_rata_participation,
        liq_pref_multiple=ov.liquidation_preference_multiple,
        target_moic_hurdle=ov.target_moic_hurdle,
    )

    if max_fair_pre_money > 0.0:
        premium_pct: Optional[float] = round(((pre_money_usd - max_fair_pre_money) / max_fair_pre_money) * 100.0, 1)
    else:
        premium_pct = None

    if max_fair_pre_money <= 0.0 or (premium_pct is not None and premium_pct > 20.0):
        verdict: Literal[
            "İskontolu / Cazip", "Makul / Pazarlık Bandında", "Pahalı / Yüksek Çarpan Primi"
        ] = "Pahalı / Yüksek Çarpan Primi"
    elif premium_pct is not None and premium_pct < -10.0:
        verdict = "İskontolu / Cazip"
    else:
        verdict = "Makul / Pazarlık Bandında"

    monte_carlo = _run_monte_carlo_simulation(
        startup=startup,
        fin=fin,
        assumptions=assumptions,
        base_exit_arr_usd=base_exit_arr,
        trials=2000,
    )

    # Actionable institutional Term Sheet structuring recommendations
    base_scen = scenarios[1]
    bear_scen = scenarios[0]
    notes: List[str] = []

    if verdict == "Pahalı / Yüksek Çarpan Primi":
        if max_fair_pre_money > 0:
            notes.append(
                f"Değerleme Pazarlığı: Talep edilen ${pre_money_usd:,.0f} Pre-Money, {ov.target_moic_hurdle:.1f}x hedef MOIC "
                f"tavanı olan ${max_fair_pre_money:,.0f} seviyesinin +%{premium_pct:.1f} üzerindedir; pre-money indirimi veya "
                "ARR kilometre taşına bağlı dilimli (tranche) değerleme mekanizması önerilir."
            )
        else:
            notes.append(
                f"Değerleme Uyarısı: Mevcut büyüme hızıyla baz senaryoda {ov.target_moic_hurdle:.1f}x hedef MOIC eşiğine "
                f"(mevcut Baz MOIC: {base_scen.moic:.2f}x) ulaşılamamaktadır; değerleme revizyonu şarttır."
            )
    elif verdict == "İskontolu / Cazip":
        notes.append(
            f"Cazip Giriş Değerlemesi: ${pre_money_usd:,.0f} Pre-Money, ${max_fair_pre_money:,.0f} makul tavan değerlemeye "
            f"göre %{abs(premium_pct or 0.0):.1f} iskonto sunmakta ve baz senaryoda {base_scen.moic:.2f}x MOIC (%{base_scen.irr_pct:.1f} IRR) üretmektedir."
        )
    else:
        notes.append(
            f"Dengeli Fiyatlama: ${pre_money_usd:,.0f} Pre-Money, ${max_fair_pre_money:,.0f} hedef getiri tavanıyla uyumlu "
            f"pazarlık bandındadır (Baz MOIC: {base_scen.moic:.2f}x, IRR: %{base_scen.irr_pct:.1f})."
        )

    if bear_scen.liquidation_preference_triggered:
        notes.append(
            f"Aşağı Yönlü Koruma Aktif: Ayı çıkış senaryosunda (${bear_scen.exit_valuation_usd:,.0f} çıkış) "
            f"{ov.liquidation_preference_multiple:.1f}x Non-Participating Tasfiye İmtiyazı devreye girerek fon geri dönüşünü "
            f"${bear_scen.net_proceeds_usd:,.0f} ({bear_scen.moic:.2f}x MOIC) seviyesinde korumaktadır."
        )
    elif ov.liquidation_preference_multiple < 1.0:
        notes.append(
            "Term Sheet Koruması: Aşağı yönlü çıkış riskine karşı sözleşmeye en az 1.0x Non-Participating Liquidation Preference "
            "ve Broad-Based Weighted Average Anti-Dilution maddesi eklenmelidir."
        )

    if not ov.pro_rata_participation and future_dilution >= 30.0:
        notes.append(
            f"Seyrelme Koruması: Çıkışa kadar beklenen %{future_dilution:.0f} seyrelme fon payını "
            f"%{cap_table.entry_ownership_pct:.2f}'den %{cap_table.exit_ownership_pct:.2f}'e düşürmektedir; "
            "kazanan girişimde pay korumak için Super Pro-Rata hakkı talep edilmelidir."
        )

    notes.append(
        f"Monte Carlo Risk Özeti (2.000 Senaryo): Medyan {monte_carlo.median_moic:.2f}x MOIC | "
        f">={ov.target_moic_hurdle:.1f}x Eşik Olasılığı: %{monte_carlo.prob_target_hurdle_pct:.1f} | "
        f"10x+ Turcorn Olasılığı: %{monte_carlo.prob_home_run_10x_pct:.1f} | "
        f"Anapara Kayıp Riski (<1x): %{monte_carlo.prob_loss_pct:.1f}."
    )

    return VcReturnAnalysisReport(
        assumptions=assumptions,
        cap_table=cap_table,
        scenarios=scenarios,
        breakeven_exit_valuation_usd=round(breakeven_exit_val, 0),
        max_fair_pre_money_usd=max_fair_pre_money,
        valuation_premium_pct=premium_pct,
        valuation_verdict=verdict,
        ic_deal_structuring_notes=notes,
        monte_carlo=monte_carlo,
    )
