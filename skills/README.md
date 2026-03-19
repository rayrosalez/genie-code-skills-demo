# First American Title — Genie Code Skills Demo

Three production-ready Genie Code skill definitions demonstrating how Databricks AI/BI agents can serve ML Engineers, Data Engineers, and Business Analysts in the title insurance domain.

## Architecture Overview

```
first_american (Unity Catalog)
├── raw
│   └── title_ocr              ← OCR JSON ingestion (Bronze)
├── silver
│   ├── mortgage_rates          ← Freddie Mac 30yr fixed, quarterly
│   ├── title_documents         ← DLT-managed, PII-masked (Silver)
│   └── title_documents_quarantine
├── gold
│   ├── hpi_historical          ← FHFA Home Price Index by MSA
│   ├── title_history           ← All FA-issued title policies
│   ├── competitor_records      ← Competitor transaction filings
│   ├── loss_leads              ← Materialized loss-lead analysis (Liquid Clustered)
│   ├── vw_loss_leads_by_county ← Analytical view
│   └── vw_competitor_capture_share
└── genie_skills
    ├── forecast_hpi_by_msa()           ← Skill 1
    ├── process_title_documents()       ← Skill 2
    └── analyze_loss_leads()            ← Skill 3
```

## Skills Summary

| # | Skill | Persona | Language | Key Capabilities |
|---|-------|---------|----------|------------------|
| 1 | `forecast_hpi_by_msa` | ML/AI Engineer | Python | Prophet forecasting, mortgage rate regressor, MLflow logging |
| 2 | `process_title_documents` | Data Engineer | Python (DLT) | JSON flattening, entity extraction, PII masking, quarantine routing |
| 3 | `analyze_loss_leads` | Business Analyst | SQL | Competitive churn, MERGE incremental, Liquid Clustering, parameterized UC function |

## File Inventory

| File | Description |
|------|-------------|
| `00_seed_demo_data.py` | **Run first.** Creates catalog/schemas and populates all source tables with synthetic data |
| `01_market_forecaster_skill.py` | Prophet-based HPI forecasting with MLflow integration |
| `02_title_document_etl_skill.py` | DLT pipeline for OCR title document processing |
| `03_loss_lead_analysis_skill.sql` | SQL-native loss lead identification and competitive analysis |

## Deploying to a Workspace

### Prerequisites
- Unity Catalog enabled workspace with `first_american` catalog created
- Schemas: `raw`, `silver`, `gold`, `genie_skills`
- Cluster with `prophet`, `mlflow` libraries (Skill 1)
- DLT pipeline configured for Skill 2

### Step 1: Import all notebooks

Import the four files (`00_` through `03_`) into your Databricks workspace via Repos or the UI.

### Step 2: Run `00_seed_demo_data`

This creates the catalog, schemas, and populates all five source tables with synthetic data (~750 total rows). Takes about 30 seconds.

### Step 3: Register Genie Code skills

Each notebook contains its own UC function registration SQL at the bottom. Run those cells to register the functions in `first_american.genie_skills`.

### Step 4: Configure Genie Room

In the AI/BI Genie interface:
1. Create a new Genie Room
2. Add the `first_american` catalog tables as data sources
3. Under **Skills**, add each UC function from `first_american.genie_skills`
4. Add the contextual metadata from each notebook's header as **Instructions**

## Example Genie Prompts

Once skills are registered, end users can ask natural language questions:

- *"Forecast the Home Price Index for the San Francisco metro area over the next 2 years"*
- *"Process the latest batch of title documents from OCR"*
- *"Show me all loss leads in Los Angeles County where we lost business to Old Republic in 2024"*
- *"Which competitor is capturing the most transactions in Texas?"*
- *"What's the average time before we lose a property to a competitor in Florida?"*
