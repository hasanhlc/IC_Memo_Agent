"""Multi-agent orchestration pipeline for Deep-Tech Due Diligence & IC Memo synthesis.

Pipeline stages:
1. Deterministic Finance & Macro Stress Engine (pure Python - zero LLM math)
2. XGBoost Investability Scoring & SHAP Explainability
3. External Tool Calls: OpenAlex (Academic/TRL) + DuckDuckGo (Market/Red-Flags)
4. Financial DD Agent (interprets deterministic metrics only)
5. Technical DD / TRL Agent (corroborates TRL with OpenAlex + DuckDuckGo)
6. IC Memo Synthesis Agent (produces structured Investment Committee memo)
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
from typing import Any, Awaitable, Callable, Dict, List, Literal, Optional, Type, TypeVar

from pydantic import BaseModel, Field

logger = logging.getLogger("deeptech.agents")

from core.finance_engine import (
    DeterministicFinancialReport,
    StartupFinancialInput,
    calculate_financial_metrics,
)
from core.tools import (
    MarketRedFlagReport,
    OpenAlexReport,
    search_market_and_redflags,
    search_openalex_works,
)
from core.vc_returns_engine import VcReturnAnalysisReport, simulate_vc_returns
from ml.predictor import MlPredictionResult, predict_with_shap

T = TypeVar("T", bound=BaseModel)


class FinancialAgentOutput(BaseModel):
    """Structured output of the Financial Due Diligence Agent."""

    financial_verdict: str = Field(
        ..., description="Finansal değerlendirme özeti: Güçlü, Kabul Edilebilir, Dikkat Gerektiren veya Kritik"
    )
    unit_economics_commentary: str = Field(..., description="LTV, CAC, brüt marj ve geri dönüş analizi")
    macro_stress_commentary: str = Field(
        ..., description="Türkiye enflasyon/kur şoku ve nakit pisti dayanıklılık yorumu"
    )
    capital_efficiency_assessment: str = Field(..., description="Yakım çarpanı ve hibe kaldıracı değerlendirmesi")
    key_financial_risks: List[str] = Field(..., description="En kritik 3-4 finansal risk")


class TechnicalAgentOutput(BaseModel):
    """Structured output of the Technical DD & TRL Verification Agent."""

    validated_trl: int = Field(..., ge=1, le=9, description="Kanıta dayalı doğrulanmış TRL (1-9)")
    trl_gap_analysis: str = Field(..., description="Beyan edilen TRL ile akademik/ticari kanıtların karşılaştırması")
    ip_moat_strength: str = Field(..., description="Fikri mülkiyet ve savunma duvarı gücü: Yüksek, Orta veya Zayıf")
    academic_corroboration_summary: str = Field(..., description="OpenAlex yayın ve atıf kanıtları özeti")
    market_and_red_flags: List[str] = Field(..., description="Pazar dinamikleri ve tespit edilen risk sinyalleri")


class RiskMitigationItem(BaseModel):
    """Single risk and mitigation pair for the IC Memo."""

    risk: str
    severity: Literal["Yüksek", "Orta", "Düşük"]
    mitigation: str


class IcMemoSynthesis(BaseModel):
    """Final Investment Committee (IC) Memo structured report."""

    recommendation: Literal["YATIRIM (INVEST)", "KOŞULLU TAKİP (WATCHLIST)", "RET (PASS)"]
    overall_ic_score: float = Field(..., ge=0.0, le=100.0)
    executive_summary: str
    investment_thesis: List[str]
    bull_case: str
    bear_case: str
    key_risks_and_mitigations: List[RiskMitigationItem]
    ic_conditions_and_milestones: List[str]
    valuation_and_deal_notes: str


class FullDueDiligenceResponse(BaseModel):
    """Complete end-to-end payload returned by the backend API."""

    startup: StartupFinancialInput
    financial_report: DeterministicFinancialReport
    vc_returns: VcReturnAnalysisReport
    ml_prediction: MlPredictionResult
    openalex_report: OpenAlexReport
    market_report: MarketRedFlagReport
    financial_agent: FinancialAgentOutput
    technical_agent: TechnicalAgentOutput
    ic_memo: IcMemoSynthesis
    llm_mode: str  # "gemini (...)", "openai (...)", or "deterministic_fallback"
    llm_warning: Optional[str] = None


ProgressCallback = Callable[[str, str, str], Awaitable[None]]


async def _call_structured_llm(
    system_prompt: str,
    user_prompt: str,
    schema_cls: Type[T],
    preferred_provider: Optional[str] = None,
) -> tuple[Optional[T], Optional[str], Optional[str]]:
    """Invoke Gemini or OpenAI with structured output parsing; return (result, provider_used, error_msg)."""
    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
    openai_key = os.getenv("OPENAI_API_KEY", "").strip()

    order: List[str] = []
    if preferred_provider == "openai":
        order = ["openai", "gemini"]
    else:
        order = ["gemini", "openai"]

    errors: List[str] = []
    for provider in order:
        if provider == "gemini" and gemini_key:
            model_name = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip() or "gemini-3.5-flash-lite"
            try:
                from google import genai
                from google.genai import types

                async with genai.Client(api_key=gemini_key).aio as aclient:
                    resp = await aclient.models.generate_content(
                        model=model_name,
                        contents=user_prompt,
                        config=types.GenerateContentConfig(
                            system_instruction=system_prompt,
                            response_mime_type="application/json",
                            response_schema=schema_cls,
                            temperature=0.2,
                        ),
                    )
                raw_text = resp.text or ""
                parsed = schema_cls.model_validate_json(raw_text)
                return parsed, f"gemini ({model_name})", None
            except Exception as exc:
                msg = f"Gemini ({model_name}): {type(exc).__name__}: {str(exc)[:180]}"
                logger.warning("LLM call failed: %s", msg)
                errors.append(msg)
                continue

        if provider == "openai" and openai_key:
            model_name = os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip() or "gpt-4o-mini"
            try:
                from openai import AsyncOpenAI

                client = AsyncOpenAI(api_key=openai_key)
                completion = await client.beta.chat.completions.parse(
                    model=model_name,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    response_format=schema_cls,
                    temperature=0.2,
                )
                parsed_obj = completion.choices[0].message.parsed
                if parsed_obj is not None:
                    return parsed_obj, f"openai ({model_name})", None
            except Exception as exc:
                msg = f"OpenAI ({model_name}): {type(exc).__name__}: {str(exc)[:180]}"
                logger.warning("LLM call failed: %s", msg)
                errors.append(msg)
                continue

    return None, None, ("; ".join(errors) if errors else None)


def _fallback_financial_agent(
    startup: StartupFinancialInput,
    fin: DeterministicFinancialReport,
    ml: MlPredictionResult,
) -> FinancialAgentOutput:
    """Rule-based deterministic interpretation when external LLM keys are not configured."""
    macro = fin.stress_scenarios[1]
    winter = fin.stress_scenarios[2]

    if fin.deterministic_score >= 72 and fin.ltv_cac_ratio >= 3.0:
        verdict = "Güçlü"
    elif fin.deterministic_score >= 52:
        verdict = "Kabul Edilebilir"
    elif fin.deterministic_score >= 38:
        verdict = "Dikkat Gerektiren"
    else:
        verdict = "Kritik"

    payback_txt = f"{fin.cac_payback_months:.1f} ay" if fin.cac_payback_months is not None else "hesaplanamadı"
    unit_comment = (
        f"{startup.company_name}, ${fin.ltv_usd:,.0f} LTV ve ${fin.cac_usd:,.0f} CAC ile "
        f"{fin.ltv_cac_ratio:.2f}x LTV/CAC oranına ve %{startup.gross_margin_pct:.1f} brüt marja sahiptir. "
        f"Müşteri edinme maliyetinin geri dönüş süresi {payback_txt} seviyesindedir."
    )

    base_runway_txt = f"{fin.runway_months:.1f} ay" if fin.runway_months is not None else "nakit pozitif"
    macro_runway_txt = f"{macro.runway_months:.1f} ay" if macro.runway_months is not None else "nakit pozitif"
    post_inv_txt = (
        f"{fin.post_investment_runway_months:.1f} ay"
        if fin.post_investment_runway_months is not None
        else "nakit pozitif"
    )
    macro_comment = (
        f"Giderlerin %{startup.try_cost_ratio_pct:.0f}'inin TL bazlı olması nedeniyle %{startup.tr_inflation_annual_pct:.0f} "
        f"enflasyon ve %{startup.usd_try_depreciation_annual_pct:.0f} kur artışı varsayımında USD bazlı maliyet baskısı "
        f"+%{fin.macro_fx_pressure_pct:.1f} artmaktadır. Mevcut nakit pisti baz senaryoda {base_runway_txt} iken "
        f"makro stres altında {macro_runway_txt} seviyesine gerilemekte; talep edilen ${startup.ask_amount_usd:,.0f} yatırım "
        f"sonrası runway {post_inv_txt} olmaktadır. Ağır kış senaryosunda aylık net yakım ${winter.monthly_net_burn_usd:,.0f} düzeyine çıkmaktadır."
    )

    burn_txt = f"{fin.burn_multiple:.2f}x" if fin.burn_multiple is not None else "yüksek/negatif büyüme"
    cap_comment = (
        f"Aylık net yakım ${fin.net_burn_usd:,.0f} (Burn Multiple: {burn_txt}) düzeyindedir. "
        f"Girişimin aldığı ${startup.grants_received_usd:,.0f} tutarındaki seyreltmesiz hibe desteği, "
        f"talep edilen yatırımın %{fin.non_dilutive_grant_ratio_pct:.1f}'ine denk gelerek sermaye verimliliğini desteklemektedir. "
        f"XGBoost modeli finansal ve teknik sinyallerle %{ml.investability_score_pct:.1f} yatırılabilirlik skoru üretmiştir."
    )

    risks = list(fin.financial_health_flags[:3]) if fin.financial_health_flags else [
        "Makroekonomik dalgalanmalara karşı nakit yönetimi izlenmelidir."
    ]
    return FinancialAgentOutput(
        financial_verdict=verdict,
        unit_economics_commentary=unit_comment,
        macro_stress_commentary=macro_comment,
        capital_efficiency_assessment=cap_comment,
        key_financial_risks=risks,
    )


def _fallback_technical_agent(
    startup: StartupFinancialInput,
    oa: OpenAlexReport,
    mkt: MarketRedFlagReport,
) -> TechnicalAgentOutput:
    """Evidence-grounded fallback for Technical DD & TRL verification."""
    # Calibrate validated TRL conservatively if revenue/patents do not match high claimed TRL
    validated_trl = startup.trl_claimed
    gap_notes: List[str] = []
    if startup.trl_claimed >= 7 and startup.monthly_revenue_usd < 15000:
        validated_trl = max(5, startup.trl_claimed - 1)
        gap_notes.append(
            f"Beyan edilen TRL {startup.trl_claimed} ticari olgunluk gerektirir; ancak mevcut MRR (${startup.monthly_revenue_usd:,.0f}) "
            "pilot/erken ticarileşme aşamasına (TRL " + str(validated_trl) + ") işaret etmektedir."
        )
    elif startup.trl_claimed >= 5 and startup.patent_count == 0:
        gap_notes.append("TRL 5+ seviyesinde henüz tescilli/başvurulu patent bulunmaması IP korumasını zayıflatmaktadır.")
    else:
        gap_notes.append(
            f"Beyan edilen TRL {startup.trl_claimed}, mevcut ${startup.monthly_revenue_usd:,.0f} MRR, "
            f"{startup.patent_count} patent ve {startup.founder_phd_count} doktoralı kurucu profili ile tutarlıdır."
        )

    if startup.patent_count >= 3 and startup.founder_phd_count >= 2:
        ip_strength = "Yüksek"
    elif startup.patent_count >= 1 or startup.founder_phd_count >= 1:
        ip_strength = "Orta"
    else:
        ip_strength = "Zayıf"

    if oa.status == "live" and oa.total_works_found > 0:
        top_titles = "; ".join(
            f"{p.title} ({p.publication_year or 'N/A'}, {p.cited_by_count} atıf)"
            for p in oa.top_papers[:2]
        )
        academic_summary = (
            f"OpenAlex taramasında '{oa.query}' sorgusuyla toplam {oa.total_works_found:,} akademik çalışma "
            f"(2022 sonrası {oa.recent_works_2022_plus:,} yayın) tespit edilmiştir. Öne çıkan referanslar: {top_titles}."
        )
    else:
        academic_summary = (
            f"OpenAlex canlı akademik doğrulama sorgusu ('{oa.query}') tamamlanamadı ({oa.error_detail or 'ağ erişimi yok'}). "
            f"Değerlendirme kurucu akademik profili ({startup.founder_phd_count} PhD) ve {startup.patent_count} patent üzerinden yapılmıştır."
        )

    red_flags: List[str] = []
    if mkt.status == "live" and (mkt.market_snippets or mkt.red_flag_snippets):
        for s in mkt.market_snippets[:2]:
            red_flags.append(f"Pazar Sinyali ({s.title}): {s.body[:180]}")
        for s in mkt.red_flag_snippets[:2]:
            red_flags.append(f"Risk/Regülasyon Taraması ({s.title}): {s.body[:180]}")
    else:
        red_flags.append(
            f"Canlı web araması yürütülemedi ({mkt.error_detail or 'çevrimdışı mod'}); "
            f"{startup.sector} dikeyinde küresel regülasyon ve tedarik zinciri bağımlılıkları manuel teyit edilmelidir."
        )

    if startup.fx_revenue_ratio_pct < 50.0:
        red_flags.append(
            f"Gelirlerin yalnızca %{startup.fx_revenue_ratio_pct:.0f}'i ihracat/döviz bazlı; küresel ölçekleme hızı doğrulanmalıdır."
        )

    return TechnicalAgentOutput(
        validated_trl=validated_trl,
        trl_gap_analysis=" ".join(gap_notes),
        ip_moat_strength=ip_strength,
        academic_corroboration_summary=academic_summary,
        market_and_red_flags=red_flags,
    )


def _fallback_ic_memo(
    startup: StartupFinancialInput,
    fin: DeterministicFinancialReport,
    vc_ret: VcReturnAnalysisReport,
    ml: MlPredictionResult,
    fin_agent: FinancialAgentOutput,
    tech_agent: TechnicalAgentOutput,
) -> IcMemoSynthesis:
    """Synthesize structured IC Memo from deterministic + VC exit/Monte Carlo + ML + DD outputs."""
    trl_bonus = (tech_agent.validated_trl - 4) * 2.5
    base_scen = vc_ret.scenarios[1]
    bull_scen = vc_ret.scenarios[2]
    mc = vc_ret.monte_carlo
    return_adj = 3.0 if base_scen.moic >= 3.0 else (-4.0 if base_scen.moic < 1.8 else 0.0)
    overall_score = round(
        max(10.0, min(96.0, 0.45 * fin.deterministic_score + 0.45 * ml.investability_score_pct + trl_bonus + return_adj)),
        1,
    )

    if overall_score >= 66.0 and fin.ltv_cac_ratio >= 2.8:
        recommendation: Literal["YATIRIM (INVEST)", "KOŞULLU TAKİP (WATCHLIST)", "RET (PASS)"] = "YATIRIM (INVEST)"
    elif overall_score >= 45.0:
        recommendation = "KOŞULLU TAKİP (WATCHLIST)"
    else:
        recommendation = "RET (PASS)"

    arr_mult_txt = f"{fin.implied_arr_multiple:.1f}x ARR" if fin.implied_arr_multiple is not None else "Pre-revenue / Erken ARR"
    exec_summary = (
        f"{startup.company_name} ({startup.location}, {startup.stage}), {startup.sector} alanında TRL {tech_agent.validated_trl} "
        f"seviyesinde derin teknoloji geliştirmektedir. Yatırım Komitesi kantitatif skoru {overall_score:.1f}/100 "
        f"(XGBoost olasılığı: %{ml.investability_score_pct:.1f}, Deterministik Finans Skoru: {fin.deterministic_score:.1f}/100) "
        f"olarak hesaplanmıştır. {recommendation} önerisi; {fin.ltv_cac_ratio:.2f}x LTV/CAC, %{startup.fx_revenue_ratio_pct:.0f} "
        f"döviz gelir payı ve {tech_agent.ip_moat_strength.lower()} IP savunma duvarı dengesine dayanmaktadır."
    )

    thesis = [
        f"Derin Teknoloji & IP Bariyeri: {startup.founder_phd_count} PhD kurucu ve {startup.patent_count} patent ile {tech_agent.ip_moat_strength} teknoloji hendeği.",
        f"Birim Ekonomisi & Büyüme: ${fin.arr_usd:,.0f} ARR, %{fin.annualized_growth_pct:.1f} yıllıklandırılmış büyüme ve {fin.ltv_cac_ratio:.2f}x LTV/CAC.",
        f"Sermaye Verimliliği: ${startup.grants_received_usd:,.0f} seyreltmesiz hibe desteği ile ODTÜ Teknokent Ar-Ge avantajı.",
    ]

    bull_case = (
        f"Teknolojinin TRL {tech_agent.validated_trl}'den tam ticarileşmeye geçmesi ve %{startup.fx_revenue_ratio_pct:.0f} döviz gelir "
        f"yapısının korunması halinde, %{startup.gross_margin_pct:.0f} brüt marj ile yüksek ihracat çarpanlı çıkış (exit) potansiyeli."
    )
    bear_case = (
        f"TL enflasyonunun kur artışını aşması durumunda (+%{fin.macro_fx_pressure_pct:.1f} maliyet baskısı) mevcut nakit pistinin "
        f"kısalması ve kurumsal/derin teknoloji satış döngülerinin uzamasıyla köprü tur (bridge round) ihtiyacı doğması."
    )

    risks = [
        RiskMitigationItem(
            risk=f"Enflasyon & Kur Maliyet Baskısı (+%{fin.macro_fx_pressure_pct:.1f} USD maliyet artışı)",
            severity="Yüksek" if fin.macro_fx_pressure_pct > 10.0 else "Orta",
            mitigation="Yatırımın en az %50'sinin döviz cinsi hazine enstrümanlarında tutulması ve ihracat fiyatlamasının USD/EUR endeksli yapılması.",
        ),
        RiskMitigationItem(
            risk=f"TRL {tech_agent.validated_trl} Ticarileşme ve Sertifikasyon Gecikmesi",
            severity="Yüksek" if tech_agent.validated_trl <= 4 else "Orta",
            mitigation="Yatırımın 2 dilimli (tranche) yapılandırılması; ikinci dilimin müşteri PoC/sertifikasyon kilidine bağlanması.",
        ),
        RiskMitigationItem(
            risk=f"Birim Ekonomisi ve Nakit Verimliliği (LTV/CAC: {fin.ltv_cac_ratio:.2f}x)",
            severity="Yüksek" if fin.ltv_cac_ratio < 3.0 else "Düşük",
            mitigation="Kurumsal satış hunisinde CAC geri dönüş süresinin 15 ay altına çekilmesi ve çeyreklik yakım limiti uygulanması.",
        ),
    ]

    conditions = [
        f"Post-money ${fin.post_money_valuation_usd:,.0f} değerleme (%{fin.dilution_pct:.1f} seyrelme) üzerinde anti-dilution ve pro-rata hakları.",
        "İlk 12 ay içinde en az 2 yeni uluslararası B2B/OEM pilot sözleşmesinin imzalanması.",
        "IP haklarının ve ODTÜ Teknokent geliştirme fikri mülkiyet devirlerinin şirket tüzel kişiliği üzerine tam tescili.",
    ]

    fair_pm_txt = (
        f"${vc_ret.max_fair_pre_money_usd:,.0f}"
        if vc_ret.max_fair_pre_money_usd > 0
        else "mevcut büyüme hızıyla 3.0x eşiği altı"
    )
    valuation_notes = (
        f"Talep edilen ${startup.ask_amount_usd:,.0f} yatırım, ${startup.pre_money_valuation_usd:,.0f} pre-money "
        f"(${fin.post_money_valuation_usd:,.0f} post-money, %{fin.dilution_pct:.2f} giriş payı, çıkışta beklenen "
        f"%{vc_ret.cap_table.exit_ownership_pct:.2f} pay, {arr_mult_txt}) değerlemeye tekabül etmektedir. "
        f"{vc_ret.assumptions.exit_horizon_years} yıllık baz çıkışta {base_scen.moic:.2f}x MOIC (%{base_scen.irr_pct:.1f} IRR; "
        f"Boğa: {bull_scen.moic:.2f}x) ve 2.000 senaryolu Monte Carlo simülasyonunda >=3.0x ulaşma olasılığı "
        f"%{mc.prob_target_hurdle_pct:.1f} hesaplanmıştır ({vc_ret.valuation_verdict}; 3.0x hedef tavan Pre-Money: {fair_pm_txt}). "
        f"{fin_agent.financial_verdict} finansal profil çerçevesinde kilometre taşı bazlı dilimli (tranche) yatırım yapısı önerilir."
    )

    return IcMemoSynthesis(
        recommendation=recommendation,
        overall_ic_score=overall_score,
        executive_summary=exec_summary,
        investment_thesis=thesis,
        bull_case=bull_case,
        bear_case=bear_case,
        key_risks_and_mitigations=risks,
        ic_conditions_and_milestones=conditions,
        valuation_and_deal_notes=valuation_notes,
    )


async def run_due_diligence_pipeline(
    startup: StartupFinancialInput,
    preferred_provider: Optional[str] = None,
    on_progress: Optional[ProgressCallback] = None,
) -> FullDueDiligenceResponse:
    """Execute the full deterministic + ML + multi-agent Due Diligence pipeline."""

    async def notify(step_id: str, status: str, detail: str) -> None:
        if on_progress is not None:
            await on_progress(step_id, status, detail)

    # Stage 1: Deterministic Finance, Macro Stress & VC Exit / Monte Carlo Engine
    await notify("finance", "in_progress", "Birim ekonomisi, stres testleri ve Monte Carlo çıkış getirileri hesaplanıyor...")
    financial_report = calculate_financial_metrics(startup)
    vc_returns = simulate_vc_returns(startup, financial_report)
    base_exit = vc_returns.scenarios[1]
    await notify(
        "finance",
        "done",
        f"LTV/CAC: {financial_report.ltv_cac_ratio:.2f}x | Baz MOIC: {base_exit.moic:.2f}x (IRR: %{base_exit.irr_pct:.1f})",
    )

    # Stage 2: XGBoost + SHAP Scoring
    await notify("ml_shap", "in_progress", "XGBoost modeli ve SHAP özellik katkıları hesaplanıyor...")
    ml_prediction = predict_with_shap(startup, financial_report)
    await notify(
        "ml_shap",
        "done",
        f"Yatırılabilirlik Skoru: %{ml_prediction.investability_score_pct:.1f} ({ml_prediction.risk_band})",
    )

    # Stage 3: External Tools (OpenAlex & DuckDuckGo) in parallel
    await notify("tools", "in_progress", "OpenAlex akademik yayınları ve DuckDuckGo pazar/risk sinyalleri taranıyor...")
    openalex_report, market_report = await asyncio.gather(
        search_openalex_works(startup.academic_keywords, startup.technology_summary, startup.sector),
        search_market_and_redflags(startup.company_name, startup.sector, startup.academic_keywords),
    )
    await notify(
        "tools",
        "done",
        f"OpenAlex: {openalex_report.total_works_found:,} yayın ({openalex_report.status}) | Web: {len(market_report.market_snippets) + len(market_report.red_flag_snippets)} sonuç ({market_report.status})",
    )

    # Stage 4 & Stage 5: Run Financial DD Agent and Technical DD / TRL Agent concurrently
    async def _execute_financial_agent() -> tuple[FinancialAgentOutput, Optional[str], Optional[str]]:
        await notify("fin_agent", "in_progress", "Finansal DD Ajanı deterministik metrikleri yorumluyor...")
        fin_sys_prompt = (
            "Sen ODTÜ Teknokent & Arz Portföy Yatırım Komitesi için çalışan Kıdemli Kantitatif Finans DD Ajanısın. "
            "ALTIN KURAL: Asla kendi başına matematiksel hesaplama yapma veya yeni oran uydurma. "
            "Yalnızca sana verilen deterministik JSON içindeki kesin sayıları kullan ve Türkçe, kurumsal VC dilinde yorumla."
        )
        fin_user_prompt = (
            f"Girişim Profili:\n{startup.model_dump_json(indent=2)}\n\n"
            f"Deterministik Finans Raporu (KESİN SAYILAR):\n{financial_report.model_dump_json(indent=2)}\n\n"
            f"Deterministik VC Çıkış, Cap Table & Monte Carlo Raporu:\n{vc_returns.model_dump_json(indent=2)}\n\n"
            f"XGBoost & SHAP Özeti:\n{ml_prediction.model_dump_json(indent=2)}"
        )
        res, prov, err = await _call_structured_llm(
            fin_sys_prompt, fin_user_prompt, FinancialAgentOutput, preferred_provider
        )
        if res is None:
            res = _fallback_financial_agent(startup, financial_report, ml_prediction)
        await notify("fin_agent", "done", f"Finansal Değerlendirme: {res.financial_verdict}")
        return res, prov, err

    async def _execute_technical_agent() -> tuple[TechnicalAgentOutput, Optional[str], Optional[str]]:
        await notify("tech_agent", "in_progress", "Teknik DD & TRL Ajanı teknoloji olgunluğunu ve IP bariyerini doğruluyor...")
        tech_sys_prompt = (
            "Sen Derin Teknoloji Teknik Due Diligence ve TRL Doğrulama Ajanısın. "
            "Girişimin beyan ettiği TRL seviyesini OpenAlex akademik yayın verileri, patent sayısı, doktoralı kurucu profili "
            "ve DuckDuckGo pazar/risk sinyalleri ile çapraz doğrula. Çıktıyı tamamen Türkçe ve kanıta dayalı üret."
        )
        tech_user_prompt = (
            f"Girişim Teknik Profili:\n"
            f"- Şirket: {startup.company_name}\n- Sektör: {startup.sector}\n"
            f"- Teknoloji: {startup.technology_summary}\n- Kurucular: {startup.founders_summary}\n"
            f"- Beyan TRL: {startup.trl_claimed}, Patent: {startup.patent_count}, PhD Kurucu: {startup.founder_phd_count}, "
            f"MRR: ${startup.monthly_revenue_usd:,.0f}\n\n"
            f"OpenAlex Akademik Tarama:\n{openalex_report.model_dump_json(indent=2)}\n\n"
            f"DuckDuckGo Pazar & Risk Taraması:\n{market_report.model_dump_json(indent=2)}"
        )
        res, prov, err = await _call_structured_llm(
            tech_sys_prompt, tech_user_prompt, TechnicalAgentOutput, preferred_provider
        )
        if res is None:
            res = _fallback_technical_agent(startup, openalex_report, market_report)
        await notify(
            "tech_agent",
            "done",
            f"Doğrulanmış TRL: {res.validated_trl}/9 | IP Gücü: {res.ip_moat_strength}",
        )
        return res, prov, err

    (fin_agent_res, fin_provider, fin_err), (tech_agent_res, tech_provider, tech_err) = await asyncio.gather(
        _execute_financial_agent(),
        _execute_technical_agent(),
    )

    # Stage 6: IC Memo Synthesis Agent
    await notify("ic_agent", "in_progress", "IC Memo Sentez Ajanı Yatırım Komitesi raporunu derliyor...")
    ic_sys_prompt = (
        "Sen ODTÜ Teknokent & Arz Portföy Yatırım Komitesi (IC) Baş Analistisin. "
        "Finansal DD Ajanı, Teknik DD Ajanı, deterministik finans motoru, VC çıkış/Monte Carlo motoru ve XGBoost/SHAP bulgularını "
        "keskin, karar odaklı, gerçekçi bir IC Memo raporuna dönüştür. "
        "Sayılarda asla halüsinasyon yapma; yalnızca verilen kesin metrikleri referans al. Çıktı Türkçe olmalıdır."
    )
    mc = vc_returns.monte_carlo
    ic_user_prompt = (
        f"Girişim: {startup.company_name} ({startup.stage}, {startup.sector})\n"
        f"Ask: ${startup.ask_amount_usd:,.0f} @ ${startup.pre_money_valuation_usd:,.0f} Pre-Money\n\n"
        f"Deterministik Finans Skoru: {financial_report.deterministic_score}/100 | "
        f"LTV/CAC: {financial_report.ltv_cac_ratio}x | Baz Runway: {financial_report.runway_months} ay | "
        f"Enflasyon Stres Baskısı: +%{financial_report.macro_fx_pressure_pct}\n"
        f"VC Çıkış & Monte Carlo (KESİN SAYILAR): Baz MOIC {base_exit.moic}x (IRR %{base_exit.irr_pct}) | "
        f"Çıkış Fon Payı %{vc_returns.cap_table.exit_ownership_pct} | "
        f"3.0x Hedef Tavan Pre-Money: ${vc_returns.max_fair_pre_money_usd:,.0f} ({vc_returns.valuation_verdict}) | "
        f"Monte Carlo >=3x Olasılığı: %{mc.prob_target_hurdle_pct}, Kayıp Riski (<1x): %{mc.prob_loss_pct}\n"
        f"XGBoost Olasılık: %{ml_prediction.investability_score_pct} ({ml_prediction.risk_band})\n\n"
        f"Finansal DD Ajanı:\n{fin_agent_res.model_dump_json(indent=2)}\n\n"
        f"Teknik DD Ajanı:\n{tech_agent_res.model_dump_json(indent=2)}"
    )
    ic_memo_res, ic_provider, ic_err = await _call_structured_llm(
        ic_sys_prompt, ic_user_prompt, IcMemoSynthesis, preferred_provider
    )
    if ic_memo_res is None:
        ic_memo_res = _fallback_ic_memo(
            startup, financial_report, vc_returns, ml_prediction, fin_agent_res, tech_agent_res
        )

    llm_mode = ic_provider or fin_provider or tech_provider or "deterministic_fallback"
    llm_warning = next((err for err in [ic_err, fin_err, tech_err] if err), None)
    await notify("ic_agent", "done", f"Karar: {ic_memo_res.recommendation} (Skor: {ic_memo_res.overall_ic_score:.1f}/100)")

    return FullDueDiligenceResponse(
        startup=startup,
        financial_report=financial_report,
        vc_returns=vc_returns,
        ml_prediction=ml_prediction,
        openalex_report=openalex_report,
        market_report=market_report,
        financial_agent=fin_agent_res,
        technical_agent=tech_agent_res,
        ic_memo=ic_memo_res,
        llm_mode=llm_mode,
        llm_warning=llm_warning,
    )
