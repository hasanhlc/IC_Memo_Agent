"""XGBoost + SHAP inference module trained on real Crunchbase + SBIR + CORDIS data."""

from __future__ import annotations

import json
import logging
import re
from functools import lru_cache
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd
from pydantic import BaseModel

from core.finance_engine import DeterministicFinancialReport, StartupFinancialInput
from ml.train_model import ARTIFACTS_DIR, DEEP_TECH_PATTERN, train_and_save_artifacts

logger = logging.getLogger("deeptech.ml")


class ShapFeatureContribution(BaseModel):
    """Single feature's SHAP attribution for a startup evaluation."""

    feature: str
    label: str
    feature_value: float
    shap_value: float
    direction: str  # "positive" or "negative"


class MlPredictionResult(BaseModel):
    """XGBoost investability score and SHAP feature breakdown."""

    investability_probability: float
    investability_score_pct: float
    risk_band: str
    model_roc_auc: float
    base_value: float
    dataset_source: str
    training_rows: int
    shap_contributions: List[ShapFeatureContribution]


@lru_cache(maxsize=1)
def _load_artifacts() -> Dict[str, Any]:
    """Load persisted model artifacts, self-healing from real training CSV if missing or version-mismatched."""
    model_path = ARTIFACTS_DIR / "xgb_model.joblib"
    explainer_path = ARTIFACTS_DIR / "explainer.joblib"
    meta_path = ARTIFACTS_DIR / "feature_names.json"

    if not (model_path.exists() and explainer_path.exists() and meta_path.exists()):
        train_and_save_artifacts(force_rebuild=False)

    try:
        model = joblib.load(model_path)
        explainer = joblib.load(explainer_path)
        with open(meta_path, "r", encoding="utf-8") as f:
            metadata = json.load(f)
    except Exception as exc:
        logger.warning(
            "ML artifact deserialization failed (%s: %s); rebuilding artifacts from real training table.",
            type(exc).__name__,
            exc,
        )
        train_and_save_artifacts(force_rebuild=False)
        model = joblib.load(model_path)
        explainer = joblib.load(explainer_path)
        with open(meta_path, "r", encoding="utf-8") as f:
            metadata = json.load(f)

    return {
        "model": model,
        "explainer": explainer,
        "feature_names": metadata["feature_names"],
        "feature_labels": metadata["feature_labels"],
        "metrics": metadata.get("metrics", {}),
        "dataset_info": metadata.get("dataset_info", {}),
    }


def _build_feature_row(
    startup: StartupFinancialInput,
    fin: DeterministicFinancialReport,
    feature_names: List[str],
) -> pd.DataFrame:
    """Map startup & financial report inputs to the real-data Crunchbase+SBIR+CORDIS schema."""
    stage_norm = startup.stage.strip().lower()
    if "series a" in stage_norm or "series b" in stage_norm:
        base_rounds = 3.0
        venture_share = 78.0
        seed_angel_share = 12.0
        has_series_a = 1.0
        span_months = 28.0
    elif "seed" in stage_norm and "pre" not in stage_norm:
        base_rounds = 2.0
        venture_share = 45.0
        seed_angel_share = 45.0
        has_series_a = 0.0
        span_months = 14.0
    else:
        base_rounds = 1.0
        venture_share = 10.0
        seed_angel_share = 75.0
        has_series_a = 0.0
        span_months = 0.0

    has_grant = 1.0 if startup.grants_received_usd > 0 else 0.0
    rounds_total = base_rounds + has_grant

    # Capital base combining existing cash, non-dilutive grants, and round ask
    total_capital_usd = (
        startup.cash_balance_usd + startup.grants_received_usd + startup.ask_amount_usd
    )
    grant_share_pct = min(100.0, (startup.grants_received_usd / max(total_capital_usd, 1.0)) * 100.0)

    tech_blob = f"{startup.sector} {startup.technology_summary} {' '.join(startup.academic_keywords)}".lower()
    is_deep_tech = 1.0 if re.search(DEEP_TECH_PATTERN, tech_blob) else 0.0

    # Technology & R&D maturity proxy aligned to Crunchbase company age distribution
    company_age_years = round(max(1.0, (startup.trl_claimed - 1) * 0.8 + startup.founder_phd_count * 0.4), 1)

    row = {
        "log_total_capital_usd": round(float(np.log1p(total_capital_usd)), 4),
        "funding_rounds": rounds_total,
        "log_grant_usd": round(float(np.log1p(startup.grants_received_usd)), 4),
        "grant_share_pct": round(grant_share_pct, 2),
        "venture_share_pct": venture_share,
        "seed_angel_share_pct": seed_angel_share,
        "has_series_a_plus": has_series_a,
        "has_public_rd_grant": has_grant,
        "is_deep_tech_sector": is_deep_tech,
        "funding_span_months": span_months,
        "company_age_years": company_age_years,
        "log_capital_per_round": round(float(np.log1p(total_capital_usd / rounds_total)), 4),
    }
    ordered = {name: [row[name]] for name in feature_names}
    return pd.DataFrame(ordered)


def predict_with_shap(
    startup: StartupFinancialInput,
    fin: DeterministicFinancialReport,
) -> MlPredictionResult:
    """Score startup historical VC exit similarity with XGBoost and explain via SHAP."""
    bundle = _load_artifacts()
    model = bundle["model"]
    explainer = bundle["explainer"]
    feature_names: List[str] = bundle["feature_names"]
    feature_labels: Dict[str, str] = bundle["feature_labels"]
    metrics = bundle.get("metrics", {})
    dataset_info = bundle.get("dataset_info", {})
    roc_auc = float(metrics.get("roc_auc", 0.0))
    total_rows = int(dataset_info.get("crunchbase_labeled_rows", 0))

    X_df = _build_feature_row(startup, fin, feature_names)
    prob = float(model.predict_proba(X_df)[0, 1])
    score_pct = round(prob * 100.0, 1)

    raw_shap = explainer.shap_values(X_df)
    if isinstance(raw_shap, list):
        shap_vals = np.asarray(raw_shap[-1])[0]
    else:
        shap_vals = np.asarray(raw_shap)[0]

    expected = explainer.expected_value
    if isinstance(expected, (list, np.ndarray)):
        base_val = float(np.asarray(expected).flatten()[-1])
    else:
        base_val = float(expected)

    contributions: List[ShapFeatureContribution] = []
    for idx, fname in enumerate(feature_names):
        sv = float(shap_vals[idx])
        contributions.append(
            ShapFeatureContribution(
                feature=fname,
                label=feature_labels.get(fname, fname),
                feature_value=round(float(X_df.iloc[0, idx]), 2),
                shap_value=round(sv, 4),
                direction="positive" if sv >= 0 else "negative",
            )
        )

    contributions.sort(key=lambda item: abs(item.shap_value), reverse=True)

    if score_pct >= 62.0:
        risk_band = "Yüksek Uygunluk (Invest)"
    elif score_pct >= 42.0:
        risk_band = "Koşullu Değerlendirme (Watchlist)"
    else:
        risk_band = "Yüksek Risk (Pass / Red)"

    return MlPredictionResult(
        investability_probability=round(prob, 4),
        investability_score_pct=score_pct,
        risk_band=risk_band,
        model_roc_auc=roc_auc,
        base_value=round(base_val, 4),
        dataset_source="Crunchbase + US SBIR/STTR + EU CORDIS Horizon Europe (Gerçek Veri)",
        training_rows=total_rows,
        shap_contributions=contributions,
    )
