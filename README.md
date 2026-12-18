# ODTÜ Teknokent & Arz Portföy — Derin Teknoloji Girişimleri İçin Otonom Due Diligence ve IC Memo Ajanı

Yatırım Komitesi (IC) kararlarını **deterministik kantitatif finans**, **gerçek veriyle eğitilmiş XGBoost + SHAP açıklanabilir makine öğrenmesi**, **canlı akademik/web doğrulama araçları (OpenAlex / Crossref & DuckDuckGo)** ve **çoklu ajan (multi-agent) sentezi** ile otomatikleştiren uçtan uca web uygulaması.

## Mimari & Altın Kural (Halüsinasyon Önleme)
- **Saf Python Finans Motoru (`backend/core/finance_engine.py`):** Burn Rate, Runway, LTV, CAC, LTV/CAC, CAC Payback, Burn Multiple, Post-Money değerleme, seyrelme ve Türkiye makro enflasyon/kur stres testleri yalnızca deterministik Python fonksiyonları ile hesaplanır. LLM hiçbir matematiksel hesaplama yapmaz.
- **Kantitatif VC Çıkış, Cap Table & Monte Carlo Simülatörü (`backend/core/vc_returns_engine.py`):** Girişten çıkışa çok turlu hisse seyrelmesi (ESOP + Pro-Rata takip yatırımı), `Non-Participating Liquidation Preference` tasfiye şelalesi, Ayı/Baz/Boğa `MOIC` ve `IRR` hesabı, `3.0x` hedef getiri için maksimum makul Pre-Money değerleme tavanı ve **2.000 senaryolu vektörize Monte Carlo** çıkış dağılımı deterministik olarak hesaplanır (`POST /api/simulate-deal` ile canlı Term Sheet pazarlığı).
- **Gerçek Veri ML & SHAP (`backend/ml/train_model.py`, `predictor.py`, `import_datasets.py`):** **6.295 gerçek girişim** (`Crunchbase acquired vs closed` + ABD `SBIR/STTR` + AB `CORDIS Horizon Europe` eşleştirmeleri) üzerinde eğitilen XGBoost sınıflandırıcı (`ROC-AUC: 0.759`) ve SHAP `TreeExplainer` ile yatırım uygunluk skoru ve özellik bazlı açıklamalar üretilir.
- **Gerçek Vaka Önayarları (`backend/data/presets.json`):** Türkiye (ODTÜ Teknokent / EU CORDIS) ve Y Combinator çıkışlı 5 gerçek girişim (*Büyütech*, *Upstash*, *Qubitrium*, *CY Vision*, *AdBioInk*).
- **Dış Araçlar (`backend/core/tools.py`):** OpenAlex API (önbellekleme, 429 tekrar deneme ve otomatik Crossref yedeğiyle) üzerinden akademik literatür/TRL doğrulaması; `ddgs` (DuckDuckGo) ile pazar ve risk/regülasyon sinyalleri taranır.
- **Çoklu Ajan Orkestrasyonu (`backend/core/agent_pipeline.py`):** Finansal DD Ajanı, Teknik DD/TRL Ajanı ve IC Memo Sentez Ajanı `GEMINI_API_KEY` (`gemini-3.5-flash-lite`) veya `OPENAI_API_KEY` ile Structured Output (JSON Schema) modunda çalışır; anahtar tanımlı değilse deterministik sentezleyici devreye girer.

## Kurulum ve Çalıştırma

### 1. Ortam Kurulumu
```bash
# Backend
cd backend
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env  # GEMINI_API_KEY (veya OPENAI_API_KEY) ekleyin

# Frontend
cd ../frontend
npm install
```

### 2. Tek Komutla Başlatma
```bash
# macOS / Linux
./start.sh

# Windows (PowerShell)
.\start.ps1
```
- **Frontend:** `http://127.0.0.1:5173`
- **Backend API:** `http://127.0.0.1:8000` (`/api/health`, `/api/presets`, `/api/analyze`, `/api/analyze/stream`, `/api/simulate-deal`)

### 3. (İsteğe Bağlı) Ham Dış Veri Setlerini Yeniden İndirme & Eğitim
Önceden eğitilmiş gerçek veri modeli (`backend/ml/model_artifacts/`) ve işlenmiş eğitim tablosu (`backend/data/deeptech_vc_training.csv`) depoda hazırdır. Sıfırdan yeniden indirmek için Crunchbase `investments_VC.csv` dosyasını `backend/data/` altına koyup:
```bash
cd backend
.venv/bin/python ml/import_datasets.py
.venv/bin/python ml/train_model.py
```

### 4. Testler
```bash
cd backend && .venv/bin/pytest tests/ -v
```
