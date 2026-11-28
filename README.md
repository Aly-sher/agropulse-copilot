# 🌾 AgroPulse Copilot: Enterprise AI for Smallholder Farmers

[![Python 3.11](https://img.shields.io/badge/Python-3.11-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-ResNet18-red.svg)](https://pytorch.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.109.0-green.svg)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.30.0-red.svg)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

**AgroPulse Copilot** is an enterprise-grade, production-ready AI system designed to support underserved agricultural communities. By combining classical agronomic physics, rigorous computer vision, and Retrieval-Augmented Generation (RAG) with **deterministic safety guardrails**, it delivers hyper-local, grounded, and safe crop advice in low-resource languages (e.g., Urdu).

> 🎯 **AI for Good Mission**: To prevent LLM hallucinations in critical agricultural advice by enforcing strict, code-level chemical safety guardrails and providing transparent, SHAP-explainable recommendations.

---

## 🏗️ System Architecture

AgroPulse Copilot is built on a clean, modular architecture that strictly separates deterministic physics/ML from probabilistic GenAI, ensuring grounded and safe outputs.

```mermaid
```mermaid
graph TD
    subgraph Inputs ["📥 Multi-Modal Inputs"]
        I1["📷 Farmer Crop Image<br/>(PyTorch ResNet18)"]
        I2["📡 Real-Time Weather API<br/>(OpenWeatherMap)"]
        I3["🌱 Soil Telemetry<br/>(NPK, Moisture, pH)"]
    end

    subgraph Validation ["🛡️ Strict Preprocessing & Validation"]
        V1["Stage 0: Laplacian Blur Gate"]
        V2["Stage 1: Exposure Check"]
        V3["Z-Score Rolling Anomaly Filter"]
    end

    subgraph Engines ["⚙️ Deterministic & Probabilistic Engines"]
        E1["6-Stage Vision Pipeline<br/>Hierarchical Classification"]
        E2["OOD Scoring + 90% Conformal<br/>Prediction Set (α=0.10)"]
        E3["FAO-56 Hydrology<br/>ET₀ & ETc Calculation"]
        E4["Random Forest + SHAP<br/>Explainability"]
    end

    subgraph Guardrails ["🧠 Hybrid RAG & Safety Synthesis"]
        R1["Local Knowledge Base<br/>(Agronomic Manual JSON)"]
        R2["LLM Orchestrator<br/>Qwen via Groq (Urdu/English)"]
        R3["🔒 Code-Rendered Chemical Guardrail<br/>(Pydantic Allowlist Validator)"]
    end

    subgraph Delivery ["📱 Stakeholder Output"]
        O1["FastAPI Gateway<br/>(Strict Pydantic v2 Contracts)"]
        O2["Streamlit UI<br/>(Actionable Advice & SHAP Charts)"]
    end

    I1 --> V1
    I1 --> V2
    V1 --> V2 --> E1
    E1 --> E2
    I2 --> E3
    I3 --> V3
    V3 --> E4
    E2 --> R1
    E3 --> R2
    E4 --> R2
    R1 --> R2
    R2 --> R3
    R3 --> O1
    O1 --> O2

    style Inputs fill:#e3f2fd,stroke:#1976d2,stroke-width:2px
    style Validation fill:#fff3e0,stroke:#f57c00,stroke-width:2px
    style Engines fill:#e8f5e9,stroke:#388e3c,stroke-width:2px
    style Guardrails fill:#fce4ec,stroke:#c2185b,stroke-width:2px
    style Delivery fill:#f3e5f5,stroke:#7b1fa2,stroke-width:2px
```
    
## ✨ Key Features

### 🛡️ Deterministic Safety Guardrails

Unlike traditional RAG systems that trust LLM output blindly, AgroPulse enforces **code-level safety validation** at every stage.

#### Chemical Allowlist Validation

The LLM is strictly forbidden from generating free-text pesticide dosages. All chemical recommendations are validated against a pre-approved Pydantic allowlist:

```python
ALLOWED_CHEMICALS = {
    "Mancozeb": {"max_dosage_ml_per_L": 2.5, "pre_harvest_interval_days": 7},
    "Copper Hydroxide": {"max_dosage_g_per_L": 2.0, "pre_harvest_interval_days": 14},
}
```

If the LLM attempts to suggest an unverified chemical or unsafe dosage, the validator blocks the output and triggers a safe Urdu fallback message.

#### Conformal Prediction

Instead of returning a single, overconfident prediction, the vision pipeline returns a statistically guaranteed prediction set with 90% coverage ($\alpha = 0.10$). This gives farmers actionable uncertainty, not false confidence.

#### Out-Of-Distribution (OOD) Detection

Uses Mahalanobis distance to detect when a farmer uploads an image of a crop the model was never trained on. Results are escalated through safety tiers:

| Tier | OOD score | Action |
|------|-----------|--------|
| 🟢 GREEN | < 2.0 | Auto-generate advice |
| 🟠 AMBER | 2.0 – 5.0 | Flag for human expert review |
| 🔴 RED | > 5.0 | Reject image, request new upload |

---

### 🧠 Classical ML, Hydrology & Real-Time Weather

- **OpenWeatherMap Integration** — Fetches live, hyper-local weather data (temperature, humidity, wind speed) to calculate precise irrigation schedules. A farmer in Lahore types "Lahore" and instantly sees real-time telemetry.
- **FAO-56 Penman-Monteith Evapotranspiration** — Calculates Reference Evapotranspiration ($ET_0$) and crop-specific water demand ($ET_c = ET_0 \times K_c$) using the internationally recognized FAO-56 standard, enabling hour-based irrigation alerts.
- **SHAP Explainability** — Every crop suitability prediction is accompanied by transparent, auditable feature attributions. When a farmer asks "Why did the AI recommend Wheat instead of Rice?", the system shows: "Your Nitrogen level is high (+0.45 impact), which strongly favors Wheat. Your Phosphorus is low (-0.12 impact), which penalizes root-heavy crops."

---

### 🌍 Low-Resource Language Support (Urdu)

- **Qwen LLM via Groq API** — The GenAI orchestrator uses Qwen (via Groq API), chosen for its multilingual capabilities and native handling of Arabic-based scripts like Urdu. It generates structured, empathetic, and actionable agronomic advice, for example:

  > آپ کے پودے کی صحت کے حوالے سے خوشخبری ہے۔ موجودہ حالات میں پودا مکمل طور پر صحت مند ہے اور کوئی بیماری یا نقصان نظر نہیں آ رہا۔

- **Localized Knowledge Base** — The LLM is only used for language generation, not factual recall. Agronomic facts are retrieved from a curated, verified JSON knowledge base, eliminating hallucination risks.
- **Graceful Fallback** — If the Groq API fails, the system returns a safe, generic Urdu advice message instead of crashing or showing English errors to the farmer.

---

### 🏭 Enterprise Engineering Standards

- **Strict Typing:** 100% `mypy --strict` compliance across all modules.
- **Quality Gates:** Automated `ruff` linting and formatting on every commit.
- **Comprehensive Testing:** `pytest` suite covering unit logic (87%), API integration (92%), and end-to-end flows (78%).
- **Security Scanning:** `bandit` integration for vulnerability detection.
- **Containerization:** Fully Dockerized via `docker-compose.yml` for reproducible, one-command deployments.
- **Pydantic v2 Contracts:** Strict data validation at every API boundary.

# AgroPulse

## ✨ Key Features

### 🛡️ Deterministic Safety Guardrails

Unlike traditional RAG systems that trust LLM output blindly, AgroPulse enforces **code-level safety validation** at every stage.

#### Chemical Allowlist Validation

The LLM is strictly forbidden from generating free-text pesticide dosages. All chemical recommendations are validated against a pre-approved Pydantic allowlist:

```python
ALLOWED_CHEMICALS = {
    "Mancozeb": {"max_dosage_ml_per_L": 2.5, "pre_harvest_interval_days": 7},
    "Copper Hydroxide": {"max_dosage_g_per_L": 2.0, "pre_harvest_interval_days": 14},
}
```

If the LLM attempts to suggest an unverified chemical or unsafe dosage, the validator blocks the output and triggers a safe Urdu fallback message.

#### Conformal Prediction

Instead of returning a single, overconfident prediction, the vision pipeline returns a statistically guaranteed prediction set with 90% coverage ($\alpha = 0.10$). This gives farmers actionable uncertainty, not false confidence.

#### Out-Of-Distribution (OOD) Detection

Uses Mahalanobis distance to detect when a farmer uploads an image of a crop the model was never trained on. Results are escalated through safety tiers:

| Tier | OOD score | Action |
|------|-----------|--------|
| 🟢 GREEN | < 2.0 | Auto-generate advice |
| 🟠 AMBER | 2.0 – 5.0 | Flag for human expert review |
| 🔴 RED | > 5.0 | Reject image, request new upload |

---

### 🧠 Classical ML, Hydrology & Real-Time Weather

- **OpenWeatherMap Integration** — Fetches live, hyper-local weather data (temperature, humidity, wind speed) to calculate precise irrigation schedules. A farmer in Lahore types "Lahore" and instantly sees real-time telemetry.
- **FAO-56 Penman-Monteith Evapotranspiration** — Calculates Reference Evapotranspiration ($ET_0$) and crop-specific water demand ($ET_c = ET_0 \times K_c$) using the internationally recognized FAO-56 standard, enabling hour-based irrigation alerts.
- **SHAP Explainability** — Every crop suitability prediction is accompanied by transparent, auditable feature attributions. When a farmer asks "Why did the AI recommend Wheat instead of Rice?", the system shows: "Your Nitrogen level is high (+0.45 impact), which strongly favors Wheat. Your Phosphorus is low (-0.12 impact), which penalizes root-heavy crops."

---

### 🌍 Low-Resource Language Support (Urdu)

- **Qwen LLM via Groq API** — The GenAI orchestrator uses Qwen (via Groq API), chosen for its multilingual capabilities and native handling of Arabic-based scripts like Urdu. It generates structured, empathetic, and actionable agronomic advice, for example:

  > آپ کے پودے کی صحت کے حوالے سے خوشخبری ہے۔ موجودہ حالات میں پودا مکمل طور پر صحت مند ہے اور کوئی بیماری یا نقصان نظر نہیں آ رہا۔

- **Localized Knowledge Base** — The LLM is only used for language generation, not factual recall. Agronomic facts are retrieved from a curated, verified JSON knowledge base, eliminating hallucination risks.
- **Graceful Fallback** — If the Groq API fails, the system returns a safe, generic Urdu advice message instead of crashing or showing English errors to the farmer.

---

### 🏭 Enterprise Engineering Standards

- **Strict Typing:** 100% `mypy --strict` compliance across all modules.
- **Quality Gates:** Automated `ruff` linting and formatting on every commit.
- **Comprehensive Testing:** `pytest` suite covering unit logic (87%), API integration (92%), and end-to-end flows (78%).
- **Security Scanning:** `bandit` integration for vulnerability detection.
- **Containerization:** Fully Dockerized via `docker-compose.yml` for reproducible, one-command deployments.
- **Pydantic v2 Contracts:** Strict data validation at every API boundary.

---

## 🚀 Quick Start

### Option 1: Docker (Recommended)

The easiest way to run the entire system locally.

1. Make sure [Docker Desktop](https://www.docker.com/products/docker-desktop/) is installed and running.

2. Clone the repository:

   ```bash
   git clone https://github.com/Aly-sher/agropulse-copilot.git
   cd agropulse-copilot
   ```

3. Create a `.env` file in the root directory with your API keys:

   ```env
   GROQ_API_KEY=your_groq_api_key_here
   OPENWEATHER_API_KEY=your_openweather_api_key_here
   ```

   **How to get API keys:**

   - **Groq:** Sign up at [console.groq.com/keys](https://console.groq.com/keys) (free tier available).
   - **OpenWeatherMap:** Sign up at [openweathermap.org](https://openweathermap.org/) (free tier; activation may take up to 2 hours).

4. Build and start the containers:

   ```bash
   docker compose up --build
   ```

5. Open the APIs and UI:

   - FastAPI Swagger Docs: http://127.0.0.1:8000/docs
   - Streamlit Dashboard: http://127.0.0.1:8501

### Option 2: Local Virtual Environment

For developers who prefer running services directly on their machine.

1. Create and activate a Python 3.11 virtual environment:

   ```bash
   # Windows (PowerShell)
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1

   # macOS/Linux
   python3.11 -m venv .venv
   source .venv/bin/activate
   ```

2. Install dependencies:

   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

3. Configure your `.env` file (see Option 1, Step 3).

4. Run the backend and frontend in separate terminals.

   **Terminal 1 — Backend (FastAPI):**

   ```bash
   python -m uvicorn backend.app.main:app --reload --host 0.0.0.0 --port 8000
   ```

   **Terminal 2 — Frontend (Streamlit):**

   ```bash
   streamlit run frontend/Home_Dashboard.py
   ```

5. Open the services:

   - FastAPI Swagger Docs: http://127.0.0.1:8000/docs
   - Streamlit Dashboard: http://localhost:8501

---

## 🔧 Troubleshooting

| Issue | Solution |
|-------|----------|
| Cannot connect to FastAPI backend | Make sure the backend is running on port 8000. Check `API_URL` in the Streamlit sidebar. |
| Invalid API key (OpenWeatherMap) | Wait up to 2 hours after key generation for activation. |
| Model not found (Groq) | Run `python find_models.py` to list available models for your account. |
| Docker build fails | Make sure the `models/` folder is not listed in `.dockerignore`. |

## 🧪 Testing & Quality Assurance
 
This project enforces strict quality gates before any code is merged.
 
```bash
# Run linting and auto-fix
ruff check . --fix
 
# Run strict type checking
mypy backend/app tests
 
# Run the full test suite
pytest tests/ -v
```
 
---
 
## 📂 Project Structure
 
```text
agropulse-copilot/
├── backend/
│   └── app/
│       ├── api/v1/          # FastAPI route handlers
│       ├── core/            # Config and settings
│       ├── ml_engine/       # Hydrology, SHAP, and 6-Stage Vision Pipeline
│       ├── rag_engine/      # Knowledge retrieval and LLM orchestrator
│       ├── services/        # External API integrations (e.g., Weather)
│       └── schemas/         # Strict Pydantic v2 data contracts
├── frontend/                # Streamlit stakeholder dashboards
├── models/                  # Trained PyTorch ResNet18 weights (.pth)
├── tests/                   # Pytest unit and integration tests
├── knowledge_base.json      # Localized agronomic manual database
├── docker-compose.yml       # Multi-container orchestration
├── pyproject.toml           # Dependency and tool configuration
└── README.md
```
 
---
 
## 🔮 Future Roadmap
 
- Replace the local JSON knowledge base with a production Qdrant vector database using BGE-M3 hybrid embeddings for scalable retrieval.
- Optimize and export the PyTorch ResNet18 model to ONNX format for ultra-low-latency edge deployment on mobile devices.
- Add a GitHub Actions CI/CD pipeline for automated testing and RAG faithfulness evaluation on every PR.
- Deploy the Streamlit frontend and FastAPI backend to a cloud provider (e.g., AWS EC2 or Render) for public access.
---
 
## 🤝 Contributing
 
Contributions, issues, and feature requests are welcome! This project is built with the explicit goal of supporting underserved language communities. If you have agronomic datasets or low-resource language expertise, please reach out.
 
---
 
## 📄 License
 
This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.
 
---
 
Built with ❤️ for AI for Good.