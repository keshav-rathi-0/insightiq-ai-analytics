# 🧠 AI Analytics Dashboard

A production-ready AI-powered data analytics web application built with **Python**, **Streamlit**, **Plotly**, **scikit-learn**, and **OpenAI**.

---

## 🚀 Getting Started

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure your API key

Edit the `.env` file and replace the placeholder with your actual OpenAI key:

```
OPENAI_API_KEY=sk-...
```

> **Note:** The app works fully **without an API key** using heuristic fallback mode. Only the AI Insights and Chat features require OpenAI.

### 3. Run the app

```bash
streamlit run app.py
```

---

## 📁 Project Structure

```
Ai Analytics/
├── app.py                # Main Streamlit application
├── data_processing.py    # CSV ingestion, type detection, preprocessing
├── model.py              # ML training, evaluation, forecasting
├── ai_module.py          # OpenAI insights + chat with data
├── requirements.txt      # Python dependencies
├── .env                  # API key (not committed to git)
└── .env.example          # Template
```

---

## ✨ Features

| Page | What it does |
|------|-------------|
| **Upload Data** | Upload CSV, auto-detect types, preview, schema, statistics |
| **Dashboard** | KPI cards, time-series trends, category charts, heatmap, scatter plot |
| **ML Predictions** | Auto model selection (Regression / Classification), feature importance, predictions, forecast |
| **AI Insights** | GPT-powered business insights + natural language chat with your data |

---

## 🔧 Tech Stack

- **Streamlit** – Web UI
- **Pandas / NumPy** – Data processing
- **Plotly** – Interactive charts
- **scikit-learn** – Machine learning (RandomForest, LinearRegression)
- **OpenAI GPT-3.5** – Natural language insights and chat
- **python-dotenv** – Environment variable management
