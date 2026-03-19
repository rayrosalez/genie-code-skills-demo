# Databricks notebook source
# MAGIC %md
# MAGIC # Genie Code Skill: Market Forecaster (HPI by MSA)
# MAGIC
# MAGIC **Persona:** ML/AI Engineer
# MAGIC **Skill Name:** `forecast_hpi_by_msa`
# MAGIC **Catalog Registration:** `first_american.genie_skills.forecast_hpi_by_msa`
# MAGIC
# MAGIC ## Skill Description
# MAGIC > Forecasts the FHFA Home Price Index (HPI) for a given Metropolitan Statistical Area (MSA)
# MAGIC > over a user-specified horizon. Joins historical HPI data with prevailing mortgage rate
# MAGIC > trends as an exogenous regressor, fits a Prophet model, and logs the run to MLflow.
# MAGIC
# MAGIC ## Contextual Metadata
# MAGIC
# MAGIC | Key | Value |
# MAGIC |-----|-------|
# MAGIC | **Source Tables** | `first_american.gold.hpi_historical`, `first_american.silver.mortgage_rates` |
# MAGIC | **Join Key** | `year_quarter` (derived: `CONCAT(year, '-Q', quarter)`) |
# MAGIC | **Target Column** | `hpi_value` (seasonally-adjusted FHFA index, base=100 in 1991-Q1) |
# MAGIC | **Exogenous Regressor** | `avg_30yr_rate` from `silver.mortgage_rates` |
# MAGIC | **MLflow Experiment** | `/Shared/FirstAm_Market_Trends` |
# MAGIC | **Output** | Pandas DataFrame with columns `ds`, `yhat`, `yhat_lower`, `yhat_upper` |
# MAGIC | **MSA Code Format** | 5-digit CBSA code (e.g., `"41860"` = San Francisco-Oakland-Berkeley) |

# COMMAND ----------

# MAGIC %md
# MAGIC ## Skill Definition

# COMMAND ----------

import mlflow
import pandas as pd
from prophet import Prophet
from pyspark.sql import functions as F

mlflow.set_experiment("/Shared/FirstAm_Market_Trends")

SKILL_METADATA = {
    "name": "forecast_hpi_by_msa",
    "description": (
        "Forecasts the FHFA Home Price Index for a specified Metropolitan Statistical Area "
        "using Facebook Prophet with 30-year fixed mortgage rates as an exogenous regressor. "
        "Returns a forecast DataFrame and logs the model artifact to MLflow."
    ),
    "parameters": {
        "msa_code": {
            "type": "string",
            "description": "5-digit CBSA/MSA code (e.g. '41860' for SF-Oakland-Berkeley)",
        },
        "horizon_quarters": {
            "type": "integer",
            "description": "Number of quarters to forecast into the future (default: 8)",
            "default": 8,
        },
    },
    "source_tables": [
        "first_american.gold.hpi_historical",
        "first_american.silver.mortgage_rates",
    ],
    "output": "pandas.DataFrame with ds, yhat, yhat_lower, yhat_upper",
}

# COMMAND ----------

# MAGIC %md
# MAGIC ## Tool Implementation

# COMMAND ----------

def forecast_hpi_by_msa(msa_code: str, horizon_quarters: int = 8) -> pd.DataFrame:
    """
    Forecast the Home Price Index for a given MSA using Prophet.

    Parameters
    ----------
    msa_code : str
        5-digit CBSA code identifying the Metropolitan Statistical Area.
    horizon_quarters : int
        Number of future quarters to forecast (default 8 = 2 years).

    Returns
    -------
    pd.DataFrame
        Forecast with columns: ds, yhat, yhat_lower, yhat_upper.
    """

    # ── 1. Load & join source tables ────────────────────────────────────
    hpi_df = (
        spark.table("first_american.gold.hpi_historical")
        .filter(F.col("msa_code") == msa_code)
        .withColumn("year_quarter", F.concat_ws("-Q", F.col("year"), F.col("quarter")))
    )

    mortgage_df = (
        spark.table("first_american.silver.mortgage_rates")
        .withColumn("year_quarter", F.concat_ws("-Q", F.col("year"), F.col("quarter")))
        .select("year_quarter", "avg_30yr_rate")
    )

    joined = (
        hpi_df.join(mortgage_df, on="year_quarter", how="inner")
        .select("year_quarter", "hpi_value", "avg_30yr_rate")
        .orderBy("year_quarter")
    )

    pdf = joined.toPandas()

    if pdf.empty:
        raise ValueError(
            f"No HPI data found for MSA '{msa_code}'. "
            "Verify the code exists in gold.hpi_historical."
        )

    # ── 2. Prepare Prophet inputs ───────────────────────────────────────
    # Convert year_quarter to a proper date (first day of the quarter)
    pdf["ds"] = pd.PeriodIndex(pdf["year_quarter"], freq="Q").to_timestamp()
    pdf["y"] = pdf["hpi_value"].astype(float)
    pdf["avg_30yr_rate"] = pdf["avg_30yr_rate"].astype(float)

    # ── 3. Fit Prophet model with mortgage rate as regressor ────────────
    model = Prophet(
        yearly_seasonality=True,
        weekly_seasonality=False,
        daily_seasonality=False,
        seasonality_mode="multiplicative",
    )
    model.add_regressor("avg_30yr_rate")
    model.fit(pdf[["ds", "y", "avg_30yr_rate"]])

    # ── 4. Build future dataframe ───────────────────────────────────────
    future = model.make_future_dataframe(periods=horizon_quarters, freq="QS")

    # Forward-fill the last known mortgage rate for future periods
    last_known_rate = pdf["avg_30yr_rate"].iloc[-1]
    future = future.merge(
        pdf[["ds", "avg_30yr_rate"]], on="ds", how="left"
    )
    future["avg_30yr_rate"] = future["avg_30yr_rate"].fillna(last_known_rate)

    # ── 5. Generate forecast ────────────────────────────────────────────
    forecast = model.predict(future)
    forecast_out = forecast[["ds", "yhat", "yhat_lower", "yhat_upper"]].copy()
    forecast_out["msa_code"] = msa_code

    # ── 6. Log to MLflow ────────────────────────────────────────────────
    with mlflow.start_run(run_name=f"hpi_forecast_{msa_code}") as run:
        mlflow.log_param("msa_code", msa_code)
        mlflow.log_param("horizon_quarters", horizon_quarters)
        mlflow.log_param("training_rows", len(pdf))
        mlflow.log_param("last_mortgage_rate", last_known_rate)
        mlflow.log_metric("forecast_mean", forecast_out["yhat"].iloc[-1])
        mlflow.prophet.log_model(model, artifact_path="prophet_model")

    return forecast_out

# COMMAND ----------

# MAGIC %md
# MAGIC ## Example Invocation
# MAGIC ```python
# MAGIC # "Forecast the San Francisco HPI for the next 2 years"
# MAGIC result = forecast_hpi_by_msa(msa_code="41860", horizon_quarters=8)
# MAGIC display(result)
# MAGIC ```

# COMMAND ----------

# MAGIC %md
# MAGIC ## Unity Catalog Function Registration (SQL)
# MAGIC ```sql
# MAGIC CREATE OR REPLACE FUNCTION first_american.genie_skills.forecast_hpi_by_msa(
# MAGIC   msa_code STRING COMMENT '5-digit CBSA/MSA code',
# MAGIC   horizon_quarters INT DEFAULT 8 COMMENT 'Quarters to forecast'
# MAGIC )
# MAGIC RETURNS TABLE (
# MAGIC   ds TIMESTAMP,
# MAGIC   yhat DOUBLE,
# MAGIC   yhat_lower DOUBLE,
# MAGIC   yhat_upper DOUBLE,
# MAGIC   msa_code STRING
# MAGIC )
# MAGIC LANGUAGE PYTHON
# MAGIC COMMENT 'Forecasts FHFA Home Price Index by MSA using Prophet with mortgage rate regressor. Logs to /Shared/FirstAm_Market_Trends.'
# MAGIC AS $$
# MAGIC   -- Reference the notebook-backed function above
# MAGIC $$;
# MAGIC ```
