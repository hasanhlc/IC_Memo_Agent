"""Real-data Deep-Tech VC model trainer and SHAP artifact builder.

Trains exclusively on real historical startup outcomes and R&D grant records:
- Crunchbase Startup Investments (backend/data/investments_VC.csv): acquired vs closed outcomes
- US SBA SBIR/STTR Grants (backend/data/external/sbir_awards_clean.csv)
- EU CORDIS Horizon Europe Organizations (backend/data/external/cordis_horizon/organization.csv)

Zero synthetic data is generated or used.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
DATA_PATH = DATA_DIR / "deeptech_vc_training.csv"
CRUNCHBASE_PATH = DATA_DIR / "investments_VC.csv"
SBIR_PATH = DATA_DIR / "external" / "sbir_awards_clean.csv"
CORDIS_ORG_PATH = DATA_DIR / "external" / "cordis_horizon" / "organization.csv"
PROVENANCE_PATH = DATA_DIR / "dataset_provenance.json"
ARTIFACTS_DIR = BASE_DIR / "ml" / "model_artifacts"

DEEP_TECH_PATTERN = (
    r"biotech|semiconductor|hardware|clean|robot|artificial intelligence|machine learning|"
    r"energy|aero|medical|nano|photon|quantum|material|security|manufacturing|sensor|"
    r"battery|software|analytics|enterprise|health|life science|defense|optics"
)

FEATURE_SPECS: List[Dict[str, str]] = [
    {"name": "log_total_capital_usd", "label": "Toplam Sermaye & Hibe (log USD)"},
    {"name": "funding_rounds", "label": "Yatırım / Hibe Turu Sayısı"},
    {"name": "log_grant_usd", "label": "Seyreltmesiz Ar-Ge Hibesi (log USD)"},
    {"name": "grant_share_pct", "label": "Hibe / Toplam Sermaye Oranı (%)"},
    {"name": "venture_share_pct", "label": "Kurumsal VC Payı (%)"},
    {"name": "seed_angel_share_pct", "label": "Seed & Melek Yatırım Payı (%)"},
    {"name": "has_series_a_plus", "label": "Series A+ Doğrulaması (0/1)"},
    {"name": "has_public_rd_grant", "label": "Kamu/AB Ar-Ge Hibesi (SBIR/CORDIS)"},
    {"name": "is_deep_tech_sector", "label": "Derin Teknoloji Dikey Eşleşmesi"},
    {"name": "funding_span_months", "label": "Fonlama Sürekliliği (Ay)"},
    {"name": "company_age_years", "label": "Şirket / Teknoloji Olgunluk Yaşı (Yıl)"},
    {"name": "log_capital_per_round", "label": "Tur Başına Ortalama Sermaye (log USD)"},
]
FEATURE_NAMES = [spec["name"] for spec in FEATURE_SPECS]
FEATURE_LABELS = {spec["name"]: spec["label"] for spec in FEATURE_SPECS}


def normalize_company_name(name: Any) -> str:
    """Normalize company names for cross-dataset matching across Crunchbase, SBIR, and CORDIS."""
    if pd.isna(name):
        return ""
    cleaned = str(name).lower().strip()
    cleaned = re.sub(
        r"\b(inc|llc|ltd|corp|co|gmbh|sa|as|a\.s\.|technologies|technology|labs|lab)\b\.?",
        "",
        cleaned,
    )
    return re.sub(r"[^a-z0-9]+", "", cleaned)


def _parse_usd(raw: Any) -> float:
    if pd.isna(raw):
        return 0.0
    s = str(raw).strip().replace(",", "").replace(" ", "")
    if s in ("", "-", "nan", "None"):
        return 0.0
    try:
        return max(0.0, float(s))
    except ValueError:
        return 0.0


def build_real_vc_dataset() -> tuple[pd.DataFrame, Dict[str, Any]]:
    """Build real-world training dataset by joining Crunchbase outcomes with SBIR & CORDIS grants."""
    if not CRUNCHBASE_PATH.exists():
        raise FileNotFoundError(
            f"Real Crunchbase dataset not found at {CRUNCHBASE_PATH}. "
            "Place investments_VC.csv in backend/data/."
        )

    cb = pd.read_csv(CRUNCHBASE_PATH, encoding="latin1", low_memory=False)
    cb.columns = [c.strip() for c in cb.columns]

    # Use strictly verified terminal VC outcomes: acquired (1) vs closed (0)
    labeled = cb[cb["status"].isin(["acquired", "closed"])].copy()
    labeled["norm_name"] = labeled["name"].apply(normalize_company_name)

    # 1. Enrich with real US SBIR/STTR deep-tech grant records if imported
    sbir_matched_rows = 0
    if SBIR_PATH.exists():
        sbir = pd.read_csv(SBIR_PATH, low_memory=False)
        sbir["norm_name"] = sbir["Company"].apply(normalize_company_name)
        sbir["award_usd"] = sbir["Award Amount"].apply(_parse_usd)
        sbir_agg = (
            sbir[sbir["norm_name"] != ""]
            .groupby("norm_name")
            .agg(sbir_grant_usd=("award_usd", "sum"), sbir_awards=("award_usd", "count"))
            .reset_index()
        )
        labeled = labeled.merge(sbir_agg, on="norm_name", how="left")
    else:
        labeled["sbir_grant_usd"] = 0.0
        labeled["sbir_awards"] = 0.0

    # 2. Enrich with real EU CORDIS Horizon Europe SME/research grant records if imported
    if CORDIS_ORG_PATH.exists():
        org = pd.read_csv(CORDIS_ORG_PATH, sep=";", on_bad_lines="skip", low_memory=False)
        org["norm_name"] = org["name"].apply(normalize_company_name)
        org["ec_eur"] = pd.to_numeric(
            org["ecContribution"].astype(str).str.replace(",", "."), errors="coerce"
        ).fillna(0.0)
        org_agg = (
            org[org["norm_name"] != ""]
            .groupby("norm_name")
            .agg(cordis_grant_eur=("ec_eur", "sum"), cordis_projects=("ec_eur", "count"))
            .reset_index()
        )
        labeled = labeled.merge(org_agg, on="norm_name", how="left")
    else:
        labeled["cordis_grant_eur"] = 0.0
        labeled["cordis_projects"] = 0.0

    for col in ["sbir_grant_usd", "sbir_awards", "cordis_grant_eur", "cordis_projects"]:
        labeled[col] = labeled[col].fillna(0.0)

    sbir_matched_rows = int((labeled["sbir_awards"] > 0).sum())
    cordis_matched_rows = int((labeled["cordis_projects"] > 0).sum())

    num_cols = [
        "funding_rounds",
        "seed",
        "venture",
        "angel",
        "grant",
        "round_A",
        "round_B",
        "round_C",
        "round_D",
        "founded_year",
    ]
    for c in num_cols:
        labeled[c] = pd.to_numeric(labeled[c], errors="coerce").fillna(0.0)

    cb_funding = labeled["funding_total_usd"].apply(_parse_usd)
    # Convert EUR CORDIS contribution using conservative 1.08 EUR/USD historical average
    cordis_usd = labeled["cordis_grant_eur"] * 1.08
    total_grant_usd = labeled["grant"] + labeled["sbir_grant_usd"] + cordis_usd
    total_capital_usd = cb_funding + labeled["sbir_grant_usd"] + cordis_usd
    rounds_total = np.maximum(
        1.0,
        labeled["funding_rounds"]
        + (labeled["sbir_awards"] > 0).astype(float)
        + (labeled["cordis_projects"] > 0).astype(float),
    )

    first_dt = pd.to_datetime(labeled["first_funding_at"], errors="coerce")
    last_dt = pd.to_datetime(labeled["last_funding_at"], errors="coerce")
    span_months = ((last_dt - first_dt).dt.days / 30.4).fillna(0.0).clip(0.0, 240.0)

    last_yr = last_dt.dt.year.fillna(2014.0)
    raw_age = np.where(
        labeled["founded_year"] > 1970,
        (last_yr - labeled["founded_year"]).clip(0.0, 40.0),
        np.nan,
    )
    age_series = pd.Series(raw_age)
    median_age = float(age_series.median()) if not np.isnan(age_series.median()) else 4.0
    company_age_years = age_series.fillna(median_age).values

    cat_text = (labeled["category_list"].fillna("") + " " + labeled["market"].fillna("")).str.lower()
    is_deep_tech = (
        cat_text.str.contains(DEEP_TECH_PATTERN, regex=True)
        | (labeled["sbir_awards"] > 0)
        | (labeled["cordis_projects"] > 0)
    ).astype(float)

    has_public_grant = (
        (labeled["grant"] > 0) | (labeled["sbir_awards"] > 0) | (labeled["cordis_projects"] > 0)
    ).astype(float)

    has_series_a_plus = (
        (labeled["round_A"] + labeled["round_B"] + labeled["round_C"] + labeled["round_D"]) > 0
    ).astype(float)

    df_out = pd.DataFrame(
        {
            "log_total_capital_usd": np.round(np.log1p(total_capital_usd), 4),
            "funding_rounds": rounds_total,
            "log_grant_usd": np.round(np.log1p(total_grant_usd), 4),
            "grant_share_pct": np.round(
                (total_grant_usd / np.maximum(total_capital_usd, 1.0) * 100.0).clip(0.0, 100.0), 2
            ),
            "venture_share_pct": np.round(
                (labeled["venture"] / np.maximum(cb_funding, 1.0) * 100.0).clip(0.0, 100.0), 2
            ),
            "seed_angel_share_pct": np.round(
                ((labeled["seed"] + labeled["angel"]) / np.maximum(cb_funding, 1.0) * 100.0).clip(
                    0.0, 100.0
                ),
                2,
            ),
            "has_series_a_plus": has_series_a_plus,
            "has_public_rd_grant": has_public_grant,
            "is_deep_tech_sector": is_deep_tech,
            "funding_span_months": np.round(span_months, 1),
            "company_age_years": np.round(company_age_years, 1),
            "log_capital_per_round": np.round(np.log1p(total_capital_usd / rounds_total), 4),
            "investable": (labeled["status"] == "acquired").astype(int),
        }
    )

    dataset_info = {
        "source": "real_world_merged",
        "is_synthetic": False,
        "crunchbase_labeled_rows": int(len(df_out)),
        "sbir_matched_companies": sbir_matched_rows,
        "cordis_matched_companies": cordis_matched_rows,
        "median_age_years_imputed": round(median_age, 2),
        "acquired_count": int((df_out["investable"] == 1).sum()),
        "closed_count": int((df_out["investable"] == 0).sum()),
    }
    return df_out, dataset_info


def train_and_save_artifacts(force_rebuild: bool = False) -> Dict[str, Any]:
    """Build real-data training table, train XGBoost classifier, fit SHAP explainer, and save."""
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    dataset_info: Dict[str, Any] = {}
    if force_rebuild or not DATA_PATH.exists():
        df, dataset_info = build_real_vc_dataset()
        df.to_csv(DATA_PATH, index=False)
    else:
        df = pd.read_csv(DATA_PATH)
        if not set(FEATURE_NAMES).issubset(df.columns):
            df, dataset_info = build_real_vc_dataset()
            df.to_csv(DATA_PATH, index=False)
        else:
            prior_info: Dict[str, Any] = {}
            meta_file = ARTIFACTS_DIR / "feature_names.json"
            if meta_file.exists():
                try:
                    with open(meta_file, "r", encoding="utf-8") as mf:
                        prior_info = json.load(mf).get("dataset_info", {}) or {}
                except Exception:
                    prior_info = {}
            dataset_info = {
                **prior_info,
                "source": "real_world_merged",
                "is_synthetic": False,
                "crunchbase_labeled_rows": int(len(df)),
                "acquired_count": int((df["investable"] == 1).sum()),
                "closed_count": int((df["investable"] == 0).sum()),
            }

    X = df[FEATURE_NAMES]
    y = df["investable"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = XGBClassifier(
        n_estimators=220,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.85,
        colsample_bytree=0.85,
        base_score=0.5,
        eval_metric="logloss",
        random_state=42,
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    metrics = {
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "f1": round(float(f1_score(y_test, y_pred)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "positive_rate": round(float(y.mean()), 4),
    }

    explainer = shap.TreeExplainer(model)
    sample_shap = explainer.shap_values(X_test.iloc[:1])
    if isinstance(sample_shap, list):
        sample_shap = sample_shap[-1]
    assert sample_shap.shape == (1, len(FEATURE_NAMES)), f"Unexpected SHAP shape: {sample_shap.shape}"

    joblib.dump(model, ARTIFACTS_DIR / "xgb_model.joblib")
    joblib.dump(explainer, ARTIFACTS_DIR / "explainer.joblib")

    metadata = {
        "feature_names": FEATURE_NAMES,
        "feature_labels": FEATURE_LABELS,
        "metrics": metrics,
        "dataset_info": dataset_info,
    }
    with open(ARTIFACTS_DIR / "feature_names.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    return metadata


if __name__ == "__main__":
    info = train_and_save_artifacts(force_rebuild=True)
    print("Real-data training completed:")
    print(json.dumps(info, ensure_ascii=False, indent=2))
