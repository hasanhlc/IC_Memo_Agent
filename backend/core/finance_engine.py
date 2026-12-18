"""Deterministic unit economics and macro/FX stress-testing engine.

GOLDEN RULE: All financial calculations happen exclusively in pure Python here.
The LLM layer must never compute or alter financial ratios.
"""

from __future__ import annotations

from typing import List, Optional
from pydantic import BaseModel, Field


class StartupFinancialInput(BaseModel):
    """Validated financial and operational metrics for a deep-tech startup."""

    company_name: str = Field(..., min_length=1, description="Girişim adı")
    sector: str = Field(..., min_length=1, description="Teknoloji dikeyi")
    stage: str = Field(default="Seed", description="Yatırım aşaması (Pre-Seed, Seed, Series A)")
    location: str = Field(default="ODTÜ Teknokent, Ankara")
    technology_summary: str = Field(..., min_length=10, description="Çekirdek teknoloji özeti")
    academic_keywords: List[str] = Field(
        default_factory=list,
        description="OpenAlex literatür taraması için anahtar kelimeler",
    )
    founders_summary: str = Field(
        default="Kurucu ekip bilgisi girilmedi.",
        description="Kurucu ekip ve akademik/sektörel geçmiş",
    )
    founder_phd_count: int = Field(default=1, ge=0, le=20)
    patent_count: int = Field(default=1, ge=0, le=200)
    trl_claimed: int = Field(default=5, ge=1, le=9, description="Beyan edilen TRL seviyesi (1-9)")
    grants_received_usd: float = Field(
        default=150000.0, ge=0.0, description="TÜBİTAK / Horizon vb. hibe tutarı (USD)"
    )

    # Financial & Unit Economics inputs (USD normalized)
    cash_balance_usd: float = Field(..., ge=0.0, description="Mevcut nakit rezervi (USD)")
    monthly_revenue_usd: float = Field(..., ge=0.0, description="Aylık yinelenen gelir MRR (USD)")
    monthly_gross_burn_usd: float = Field(..., gt=0.0, description="Aylık brüt gider / yakım (USD)")
    monthly_growth_rate_pct: float = Field(
        default=8.0, ge=-50.0, le=200.0, description="Aylık gelir büyüme oranı (%)"
    )
    gross_margin_pct: float = Field(
        default=70.0, ge=0.0, le=100.0, description="Brüt kâr marjı (%)"
    )
    cac_usd: float = Field(..., gt=0.0, description="Müşteri edinme maliyeti CAC (USD)")
    arpu_monthly_usd: float = Field(..., gt=0.0, description="Müşteri başı aylık gelir ARPU (USD)")
    monthly_churn_pct: float = Field(
        default=2.5, ge=0.1, le=100.0, description="Aylık müşteri kayıp oranı (%)"
    )

    # Turkey Macro & Deal Parameters
    try_cost_ratio_pct: float = Field(
        default=65.0,
        ge=0.0,
        le=100.0,
        description="Giderlerin TL bazlı oranı (%)",
    )
    fx_revenue_ratio_pct: float = Field(
        default=75.0,
        ge=0.0,
        le=100.0,
        description="Gelirlerin döviz/ihracat bazlı oranı (%)",
    )
    ask_amount_usd: float = Field(..., gt=0.0, description="Talep edilen yatırım (USD)")
    pre_money_valuation_usd: float = Field(..., gt=0.0, description="Pre-money değerleme (USD)")

    # Stress Test Overrides
    tr_inflation_annual_pct: float = Field(
        default=42.0, ge=0.0, le=300.0, description="Yıllık TL enflasyon varsayımı (%)"
    )
    usd_try_depreciation_annual_pct: float = Field(
        default=28.0, ge=-20.0, le=300.0, description="Yıllık USD/TRY kur artış varsayımı (%)"
    )
    revenue_haircut_pct: float = Field(
        default=25.0, ge=0.0, le=90.0, description="Stres senaryosu gelir daralması (%)"
    )


class StressScenarioResult(BaseModel):
    """Computed financial output for a single stress scenario."""

    scenario_name: str
    description: str
    monthly_revenue_usd: float
    monthly_gross_burn_usd: float
    monthly_net_burn_usd: float
    runway_months: Optional[float]  # None means cash-flow positive (self-sustaining)
    post_investment_runway_months: Optional[float]
    ltv_usd: float
    ltv_cac_ratio: float
    cac_payback_months: Optional[float]
    survival_risk_level: str  # "Düşük", "Orta", "Yüksek", "Kritik"


class CashProjectionPoint(BaseModel):
    """Monthly projection point for charting base vs stressed cash trajectory."""

    month: int
    label: str
    base_cash_usd: float
    stressed_cash_usd: float
    post_invest_stressed_cash_usd: float
    base_mrr_usd: float
    stressed_mrr_usd: float


class DeterministicFinancialReport(BaseModel):
    """Complete deterministic financial evaluation returned by pure Python."""

    # Core Base Metrics
    arr_usd: float
    gross_burn_usd: float
    net_burn_usd: float
    is_cash_flow_positive: bool
    runway_months: Optional[float]
    post_investment_runway_months: Optional[float]
    cac_usd: float
    ltv_usd: float
    ltv_cac_ratio: float
    cac_payback_months: Optional[float]
    burn_multiple: Optional[float]
    annualized_growth_pct: float
    ebitda_margin_pct: Optional[float]
    rule_of_40_score: Optional[float]

    # Deal & Valuation Metrics
    post_money_valuation_usd: float
    dilution_pct: float
    implied_arr_multiple: Optional[float]
    non_dilutive_grant_ratio_pct: float

    # Macro Stress Metrics
    real_try_cost_multiplier: float
    macro_fx_pressure_pct: float
    stress_scenarios: List[StressScenarioResult]
    cash_projections: List[CashProjectionPoint]
    financial_health_flags: List[str]
    deterministic_score: float  # 0-100 deterministic quantitative sub-score


def _safe_round(value: Optional[float], digits: int = 2) -> Optional[float]:
    if value is None:
        return None
    return round(float(value), digits)


def _compute_runway(cash_usd: float, net_burn_usd: float) -> Optional[float]:
    """Return runway in months, or None when cash-flow positive."""
    if net_burn_usd <= 0:
        return None
    return round(cash_usd / net_burn_usd, 1)


def _classify_survival_risk(runway_months: Optional[float], ltv_cac: float) -> str:
    """Deterministic risk bucketing based on runway and unit economics."""
    if runway_months is None:
        return "Düşük" if ltv_cac >= 3.0 else "Orta"
    if runway_months < 6.0:
        return "Kritik"
    if runway_months < 12.0:
        return "Yüksek"
    if runway_months < 18.0 or ltv_cac < 2.5:
        return "Orta"
    return "Düşük"


def _compute_ltv(arpu_usd: float, gross_margin_pct: float, monthly_churn_pct: float) -> float:
    """Compute customer lifetime value using gross-margin-adjusted ARPU / churn."""
    effective_churn = max(monthly_churn_pct / 100.0, 0.005)
    gross_margin = gross_margin_pct / 100.0
    return (arpu_usd * gross_margin) / effective_churn


def _compute_payback(cac_usd: float, arpu_usd: float, gross_margin_pct: float) -> Optional[float]:
    """Compute CAC payback period in months."""
    monthly_gp_per_customer = arpu_usd * (gross_margin_pct / 100.0)
    if monthly_gp_per_customer <= 0:
        return None
    return round(cac_usd / monthly_gp_per_customer, 1)


def calculate_financial_metrics(data: StartupFinancialInput) -> DeterministicFinancialReport:
    """Execute deterministic financial & stress-test calculations.

    All outputs are reproducible and free of LLM inference.
    """
    arr_usd = data.monthly_revenue_usd * 12.0
    gross_burn_usd = data.monthly_gross_burn_usd
    net_burn_usd = gross_burn_usd - data.monthly_revenue_usd
    is_cf_positive = net_burn_usd <= 0.0

    runway_months = _compute_runway(data.cash_balance_usd, net_burn_usd)
    post_inv_cash = data.cash_balance_usd + data.ask_amount_usd
    post_inv_runway_months = _compute_runway(post_inv_cash, net_burn_usd)

    ltv_usd = _compute_ltv(data.arpu_monthly_usd, data.gross_margin_pct, data.monthly_churn_pct)
    ltv_cac_ratio = ltv_usd / data.cac_usd
    cac_payback = _compute_payback(data.cac_usd, data.arpu_monthly_usd, data.gross_margin_pct)

    # Burn Multiple = Net Burn / Net New MRR (equivalent to Annual Net Burn / Net New ARR)
    net_new_mrr = data.monthly_revenue_usd * (data.monthly_growth_rate_pct / 100.0)
    if is_cf_positive:
        burn_multiple = 0.0
    elif net_new_mrr > 100.0:
        burn_multiple = net_burn_usd / net_new_mrr
    else:
        burn_multiple = None

    # Compounded annualized growth rate from MoM growth
    mom = data.monthly_growth_rate_pct / 100.0
    annualized_growth_pct = ((1.0 + mom) ** 12 - 1.0) * 100.0 if mom > -0.99 else -100.0
    annualized_growth_pct = min(annualized_growth_pct, 1000.0)

    if data.monthly_revenue_usd > 0:
        ebitda_margin_pct = ((data.monthly_revenue_usd - gross_burn_usd) / data.monthly_revenue_usd) * 100.0
        rule_of_40 = annualized_growth_pct + ebitda_margin_pct
    else:
        ebitda_margin_pct = None
        rule_of_40 = None

    post_money_valuation = data.pre_money_valuation_usd + data.ask_amount_usd
    dilution_pct = (data.ask_amount_usd / post_money_valuation) * 100.0
    implied_arr_multiple = (data.pre_money_valuation_usd / arr_usd) if arr_usd > 0 else None
    non_dilutive_ratio = (data.grants_received_usd / data.ask_amount_usd) * 100.0

    # --- Macro / Inflation / FX Stress Test Modeling (Turkey Deep-Tech Context) ---
    # When local TRY inflation outpaces USD/TRY depreciation, TRY-denominated R&D payroll
    # rises in USD terms by (1 + inflation) / (1 + fx_depreciation).
    inf_factor = 1.0 + (data.tr_inflation_annual_pct / 100.0)
    fx_factor = max(0.5, 1.0 + (data.usd_try_depreciation_annual_pct / 100.0))
    real_try_cost_multiplier = inf_factor / fx_factor

    try_share = data.try_cost_ratio_pct / 100.0
    usd_cost_share = 1.0 - try_share
    # Apply real TRY cost pressure (if <1.0, assume sticky downward wages in USD -> floor at 1.0 for stress)
    stressed_try_multiplier = max(1.0, real_try_cost_multiplier)
    macro_cost_multiplier = (try_share * stressed_try_multiplier) + (usd_cost_share * 1.05)
    macro_fx_pressure_pct = (macro_cost_multiplier - 1.0) * 100.0

    # Local TRY revenue erosion if FX depreciates faster than price pass-through (assume 15% FX lag on TRY revenue)
    try_rev_share = 1.0 - (data.fx_revenue_ratio_pct / 100.0)
    fx_rev_erosion = try_rev_share * max(0.0, (data.usd_try_depreciation_annual_pct - 15.0) / 200.0)

    # Scenario 1: Base Case
    base_scenario = StressScenarioResult(
        scenario_name="Baz Senaryo",
        description="Mevcut nakit yakımı, MRR ve birim ekonomisi parametreleri.",
        monthly_revenue_usd=round(data.monthly_revenue_usd, 2),
        monthly_gross_burn_usd=round(gross_burn_usd, 2),
        monthly_net_burn_usd=round(net_burn_usd, 2),
        runway_months=runway_months,
        post_investment_runway_months=post_inv_runway_months,
        ltv_usd=round(ltv_usd, 2),
        ltv_cac_ratio=round(ltv_cac_ratio, 2),
        cac_payback_months=cac_payback,
        survival_risk_level=_classify_survival_risk(runway_months, ltv_cac_ratio),
    )

    # Scenario 2: Macro & Inflation Stress (TL Reel Değerlenme + Kur Şoku)
    macro_rev = data.monthly_revenue_usd * (1.0 - fx_rev_erosion)
    macro_burn = gross_burn_usd * macro_cost_multiplier
    macro_net_burn = macro_burn - macro_rev
    macro_runway = _compute_runway(data.cash_balance_usd, macro_net_burn)
    macro_post_runway = _compute_runway(post_inv_cash, macro_net_burn)
    macro_arpu = data.arpu_monthly_usd * (1.0 - fx_rev_erosion)
    macro_ltv = _compute_ltv(macro_arpu, max(0.0, data.gross_margin_pct - 3.0), data.monthly_churn_pct * 1.15)
    macro_ltv_cac = macro_ltv / data.cac_usd
    macro_payback = _compute_payback(data.cac_usd, macro_arpu, max(0.0, data.gross_margin_pct - 3.0))

    macro_scenario = StressScenarioResult(
        scenario_name="Enflasyon & Kur Stresi",
        description=(
            f"%{data.tr_inflation_annual_pct:.0f} TL enflasyon, %{data.usd_try_depreciation_annual_pct:.0f} kur artışı "
            f"ve %{data.try_cost_ratio_pct:.0f} TL maliyet ağırlığı altında reel maliyet baskısı."
        ),
        monthly_revenue_usd=round(macro_rev, 2),
        monthly_gross_burn_usd=round(macro_burn, 2),
        monthly_net_burn_usd=round(macro_net_burn, 2),
        runway_months=macro_runway,
        post_investment_runway_months=macro_post_runway,
        ltv_usd=round(macro_ltv, 2),
        ltv_cac_ratio=round(macro_ltv_cac, 2),
        cac_payback_months=macro_payback,
        survival_risk_level=_classify_survival_risk(macro_runway, macro_ltv_cac),
    )

    # Scenario 3: Severe Deep-Tech Winter (Gelir Şoku + R&D Gecikmesi + Churn Artışı)
    winter_rev = macro_rev * (1.0 - data.revenue_haircut_pct / 100.0)
    winter_burn = macro_burn * 1.15  # +15% R&D hardware/certification overrun
    winter_net_burn = winter_burn - winter_rev
    winter_runway = _compute_runway(data.cash_balance_usd, winter_net_burn)
    winter_post_runway = _compute_runway(post_inv_cash, winter_net_burn)
    winter_arpu = macro_arpu * (1.0 - data.revenue_haircut_pct / 100.0)
    winter_ltv = _compute_ltv(winter_arpu, max(0.0, data.gross_margin_pct - 6.0), min(100.0, data.monthly_churn_pct * 1.4))
    winter_ltv_cac = winter_ltv / (data.cac_usd * 1.15)
    winter_payback = _compute_payback(data.cac_usd * 1.15, winter_arpu, max(0.0, data.gross_margin_pct - 6.0))

    winter_scenario = StressScenarioResult(
        scenario_name="Ağır Kış / Gelir Şoku",
        description=(
            f"%{data.revenue_haircut_pct:.0f} gelir daralması, %15 Ar-Ge/sertifikasyon maliyet aşımı "
            "ve kurumsal satış döngüsü uzaması."
        ),
        monthly_revenue_usd=round(winter_rev, 2),
        monthly_gross_burn_usd=round(winter_burn, 2),
        monthly_net_burn_usd=round(winter_net_burn, 2),
        runway_months=winter_runway,
        post_investment_runway_months=winter_post_runway,
        ltv_usd=round(winter_ltv, 2),
        ltv_cac_ratio=round(winter_ltv_cac, 2),
        cac_payback_months=winter_payback,
        survival_risk_level=_classify_survival_risk(winter_runway, winter_ltv_cac),
    )

    # --- 18-Month Cash Trajectory Projection ---
    projections: List[CashProjectionPoint] = []
    base_cash = data.cash_balance_usd
    stress_cash = data.cash_balance_usd
    post_inv_stress_cash = post_inv_cash
    base_mrr = data.monthly_revenue_usd
    stress_mrr = macro_rev
    stressed_mom = mom * 0.6  # slower growth under macro stress

    for m in range(0, 19):
        projections.append(
            CashProjectionPoint(
                month=m,
                label=f"Ay {m}",
                base_cash_usd=round(max(0.0, base_cash), 0),
                stressed_cash_usd=round(max(0.0, stress_cash), 0),
                post_invest_stressed_cash_usd=round(max(0.0, post_inv_stress_cash), 0),
                base_mrr_usd=round(base_mrr, 0),
                stressed_mrr_usd=round(stress_mrr, 0),
            )
        )
        base_mrr_next = base_mrr * (1.0 + mom)
        stress_mrr_next = stress_mrr * (1.0 + stressed_mom)
        # Monthly incremental macro cost inflation (annual pressure spread over 12 months)
        monthly_cost_step = macro_burn * ((1.0 + max(0.0, macro_fx_pressure_pct) / 100.0) ** (m / 12.0))
        base_cash = base_cash - (gross_burn_usd - base_mrr)
        stress_cash = stress_cash - (monthly_cost_step - stress_mrr)
        post_inv_stress_cash = post_inv_stress_cash - (monthly_cost_step - stress_mrr)
        base_mrr = base_mrr_next
        stress_mrr = stress_mrr_next

    # --- Deterministic Financial Health Flags ---
    flags: List[str] = []
    if runway_months is not None and runway_months < 9.0:
        flags.append(f"KRİTİK NAKİT PİSTİ: Mevcut nakit ile yalnızca {runway_months:.1f} ay runway bulunuyor.")
    if macro_runway is not None and macro_runway < 12.0:
        flags.append(
            f"ENFLASYON STRES UYARISI: TL reel maliyet baskısı altında mevcut runway {macro_runway:.1f} aya düşüyor."
        )
    if post_inv_runway_months is not None and post_inv_runway_months < 18.0:
        flags.append(
            f"TUR YETERSİZLİĞİ RİSKİ: Yatırım sonrası runway ({post_inv_runway_months:.1f} ay) 18 ay hedefinin altında."
        )
    if ltv_cac_ratio < 3.0:
        flags.append(f"ZAYIF BİRİM EKONOMİSİ: LTV/CAC oranı ({ltv_cac_ratio:.2f}x) kurumsal eşik olan 3.0x altında.")
    else:
        flags.append(f"SAĞLIKLI BİRİM EKONOMİSİ: LTV/CAC oranı {ltv_cac_ratio:.2f}x ile güçlü ölçeklenme sinyali veriyor.")
    if cac_payback is not None and cac_payback > 18.0:
        flags.append(f"UZUN CAC GERİ DÖNÜŞÜ: CAC payback süresi {cac_payback:.1f} ay (hedef < 18 ay).")
    if burn_multiple is not None and burn_multiple > 2.5:
        flags.append(f"YÜKSEK YAKIM ÇARPANI: Burn Multiple {burn_multiple:.2f}x (sermaye verimliliği düşük).")
    if data.fx_revenue_ratio_pct >= 60.0:
        flags.append(f"DOĞAL KUR KORUMASI: Gelirlerin %{data.fx_revenue_ratio_pct:.0f}'i döviz/ihracat kaynaklı.")
    if non_dilutive_ratio >= 25.0:
        flags.append(
            f"GÜÇLÜ HİBE KALDIRACI: Talep edilen yatırımın %{non_dilutive_ratio:.1f}'i kadar seyreltmesiz (TÜBİTAK/AB) hibe alınmış."
        )
    if implied_arr_multiple is not None and implied_arr_multiple > 40.0:
        flags.append(
            f"YÜKSEK DEĞERLEME ÇARPANI: Pre-money değerleme mevcut ARR'nin {implied_arr_multiple:.1f}x katı seviyesinde."
        )

    # --- Deterministic Quantitative Sub-score (0-100) ---
    score = 50.0
    if ltv_cac_ratio >= 4.0:
        score += 18.0
    elif ltv_cac_ratio >= 3.0:
        score += 12.0
    elif ltv_cac_ratio >= 2.0:
        score += 4.0
    else:
        score -= 12.0

    if post_inv_runway_months is None or post_inv_runway_months >= 24.0:
        score += 15.0
    elif post_inv_runway_months >= 18.0:
        score += 10.0
    elif post_inv_runway_months >= 12.0:
        score += 2.0
    else:
        score -= 15.0

    if data.gross_margin_pct >= 70.0:
        score += 8.0
    elif data.gross_margin_pct < 45.0:
        score -= 8.0

    if burn_multiple is not None:
        if burn_multiple <= 1.2:
            score += 10.0
        elif burn_multiple <= 2.0:
            score += 5.0
        elif burn_multiple > 3.5:
            score -= 10.0

    if data.fx_revenue_ratio_pct >= 60.0:
        score += 5.0
    if macro_fx_pressure_pct > 12.0:
        score -= 5.0
    if implied_arr_multiple is not None and implied_arr_multiple > 45.0:
        score -= 6.0

    deterministic_score = round(max(5.0, min(98.0, score)), 1)

    return DeterministicFinancialReport(
        arr_usd=round(arr_usd, 2),
        gross_burn_usd=round(gross_burn_usd, 2),
        net_burn_usd=round(net_burn_usd, 2),
        is_cash_flow_positive=is_cf_positive,
        runway_months=runway_months,
        post_investment_runway_months=post_inv_runway_months,
        cac_usd=round(data.cac_usd, 2),
        ltv_usd=round(ltv_usd, 2),
        ltv_cac_ratio=round(ltv_cac_ratio, 2),
        cac_payback_months=cac_payback,
        burn_multiple=_safe_round(burn_multiple, 2),
        annualized_growth_pct=round(annualized_growth_pct, 1),
        ebitda_margin_pct=_safe_round(ebitda_margin_pct, 1),
        rule_of_40_score=_safe_round(rule_of_40, 1),
        post_money_valuation_usd=round(post_money_valuation, 2),
        dilution_pct=round(dilution_pct, 2),
        implied_arr_multiple=_safe_round(implied_arr_multiple, 2),
        non_dilutive_grant_ratio_pct=round(non_dilutive_ratio, 1),
        real_try_cost_multiplier=round(real_try_cost_multiplier, 3),
        macro_fx_pressure_pct=round(macro_fx_pressure_pct, 1),
        stress_scenarios=[base_scenario, macro_scenario, winter_scenario],
        cash_projections=projections,
        financial_health_flags=flags,
        deterministic_score=deterministic_score,
    )
