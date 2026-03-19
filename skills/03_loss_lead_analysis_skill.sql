-- Databricks notebook source

-- MAGIC %md
-- MAGIC # Genie Code Skill: Loss Lead Analysis (Competitive Churn)
-- MAGIC
-- MAGIC **Persona:** Business Analyst
-- MAGIC **Skill Name:** `analyze_loss_leads`
-- MAGIC **Catalog Registration:** `first_american.genie_skills.analyze_loss_leads`
-- MAGIC
-- MAGIC ## Skill Description
-- MAGIC > Identifies "Loss Lead" properties — transactions where First American previously held
-- MAGIC > the title policy but a competitor captured the new mortgage/refinance. Surfaces
-- MAGIC > competitive churn patterns by geography (FIPS), time period, and competitor to drive
-- MAGIC > retention strategy and win-back campaigns.
-- MAGIC
-- MAGIC ## Contextual Metadata
-- MAGIC
-- MAGIC | Key | Value |
-- MAGIC |-----|-------|
-- MAGIC | **Source Tables** | `first_american.gold.title_history`, `first_american.gold.competitor_records` |
-- MAGIC | **Join Keys** | `property_id`, `fips_code` |
-- MAGIC | **Loss Lead Definition** | A property where First American held the most recent prior title policy (`title_history.issuer = 'FIRST_AMERICAN'`) AND a competitor issued the subsequent transaction (`competitor_records.issuer != 'FIRST_AMERICAN'`) |
-- MAGIC | **Temporal Logic** | The competitor transaction `recording_date` must be AFTER the First American policy `effective_date` |
-- MAGIC | **Optimization** | Target table uses **Liquid Clustering** on `(fips_code, transaction_date)` |
-- MAGIC | **Key Metrics** | `loss_count`, `loss_rate`, `avg_days_to_loss`, `competitor_market_share` |
-- MAGIC | **Filters** | `fips_code` (county), `date_range`, `competitor_name`, `document_type` |

-- COMMAND ----------

-- MAGIC %md
-- MAGIC ## Table Setup with Liquid Clustering

-- COMMAND ----------

CREATE TABLE IF NOT EXISTS first_american.gold.loss_leads
(
  property_id           STRING    COMMENT 'Unique property identifier (APN or parcel ID)',
  fips_code             STRING    COMMENT '5-digit FIPS county code',
  county_name           STRING    COMMENT 'County display name',
  state_code            STRING    COMMENT '2-letter state abbreviation',

  -- First American prior policy
  fa_policy_id          STRING    COMMENT 'First American title policy ID',
  fa_effective_date     DATE      COMMENT 'Date FA policy was issued',
  fa_document_type      STRING    COMMENT 'Original document type (e.g. WARRANTY_DEED, TRUST_DEED)',

  -- Competitor capture
  competitor_name       STRING    COMMENT 'Name of the competitor who captured the transaction',
  competitor_policy_id  STRING    COMMENT 'Competitor policy or transaction reference',
  competitor_txn_date   DATE      COMMENT 'Date the competitor transaction was recorded',
  competitor_doc_type   STRING    COMMENT 'Competitor document type',

  -- Derived metrics
  days_to_loss          INT       COMMENT 'Calendar days between FA policy and competitor capture',
  transaction_date      DATE      COMMENT 'Competitor recording date (clustering key)',
  loss_quarter          STRING    COMMENT 'Quarter of loss (e.g. 2024-Q3)'
)
USING DELTA
COMMENT 'Loss Lead analysis: properties where First American lost the next transaction to a competitor.'
CLUSTER BY (fips_code, transaction_date);

-- COMMAND ----------

-- MAGIC %md
-- MAGIC ## Core Skill Query: Identify Loss Leads

-- COMMAND ----------

-- The materialization query that populates gold.loss_leads.
-- Designed for scheduled execution or on-demand refresh via Genie.

MERGE INTO first_american.gold.loss_leads AS target
USING (
  WITH fa_latest_policy AS (
    -- Most recent First American policy per property
    SELECT
      property_id,
      fips_code,
      county_name,
      state_code,
      policy_id         AS fa_policy_id,
      effective_date     AS fa_effective_date,
      document_type      AS fa_document_type,
      ROW_NUMBER() OVER (
        PARTITION BY property_id
        ORDER BY effective_date DESC
      ) AS rn
    FROM first_american.gold.title_history
    WHERE issuer = 'FIRST_AMERICAN'
  ),

  competitor_next_txn AS (
    -- Competitor transactions that occurred AFTER an FA policy on the same property
    SELECT
      cr.property_id,
      cr.fips_code,
      cr.issuer           AS competitor_name,
      cr.policy_id        AS competitor_policy_id,
      cr.recording_date   AS competitor_txn_date,
      cr.document_type    AS competitor_doc_type,
      ROW_NUMBER() OVER (
        PARTITION BY cr.property_id
        ORDER BY cr.recording_date ASC
      ) AS rn
    FROM first_american.gold.competitor_records AS cr
    INNER JOIN fa_latest_policy AS fa
      ON  cr.property_id = fa.property_id
      AND cr.fips_code   = fa.fips_code
      AND fa.rn = 1
    WHERE cr.issuer != 'FIRST_AMERICAN'
      AND cr.recording_date > fa.fa_effective_date
  )

  SELECT
    fa.property_id,
    fa.fips_code,
    fa.county_name,
    fa.state_code,
    fa.fa_policy_id,
    fa.fa_effective_date,
    fa.fa_document_type,
    comp.competitor_name,
    comp.competitor_policy_id,
    comp.competitor_txn_date,
    comp.competitor_doc_type,
    DATEDIFF(comp.competitor_txn_date, fa.fa_effective_date) AS days_to_loss,
    comp.competitor_txn_date AS transaction_date,
    CONCAT(YEAR(comp.competitor_txn_date), '-Q', QUARTER(comp.competitor_txn_date)) AS loss_quarter
  FROM fa_latest_policy AS fa
  INNER JOIN competitor_next_txn AS comp
    ON  fa.property_id = comp.property_id
    AND comp.rn = 1
  WHERE fa.rn = 1

) AS source
ON target.property_id = source.property_id
   AND target.competitor_txn_date = source.competitor_txn_date
WHEN MATCHED THEN UPDATE SET *
WHEN NOT MATCHED THEN INSERT *;

-- COMMAND ----------

-- MAGIC %md
-- MAGIC ## Analytical Views for Genie

-- COMMAND ----------

-- View 1: Loss Lead Summary by County and Quarter
CREATE OR REPLACE VIEW first_american.gold.vw_loss_leads_by_county AS
SELECT
  fips_code,
  county_name,
  state_code,
  loss_quarter,
  COUNT(*)                                    AS loss_count,
  COUNT(DISTINCT competitor_name)             AS unique_competitors,
  ROUND(AVG(days_to_loss), 0)                 AS avg_days_to_loss,
  MIN(days_to_loss)                           AS min_days_to_loss,
  MAX(days_to_loss)                           AS max_days_to_loss,
  MODE(competitor_name)                       AS top_competitor
FROM first_american.gold.loss_leads
GROUP BY fips_code, county_name, state_code, loss_quarter;

-- COMMAND ----------

-- View 2: Competitor Market Share in Lost Transactions
CREATE OR REPLACE VIEW first_american.gold.vw_competitor_capture_share AS
SELECT
  competitor_name,
  state_code,
  COUNT(*)                                                          AS captures,
  ROUND(COUNT(*) * 100.0 / SUM(COUNT(*)) OVER (PARTITION BY state_code), 2) AS capture_pct,
  ROUND(AVG(days_to_loss), 0)                                       AS avg_days_to_loss,
  MIN(competitor_txn_date)                                           AS first_capture,
  MAX(competitor_txn_date)                                           AS latest_capture
FROM first_american.gold.loss_leads
GROUP BY competitor_name, state_code
ORDER BY captures DESC;

-- COMMAND ----------

-- MAGIC %md
-- MAGIC ## UC Function Registration (Parameterized Skill)

-- COMMAND ----------

CREATE OR REPLACE FUNCTION first_american.genie_skills.analyze_loss_leads(
  target_fips_code   STRING    DEFAULT NULL  COMMENT 'Optional: filter to a specific FIPS county code',
  start_date         DATE      DEFAULT NULL  COMMENT 'Optional: start of analysis window',
  end_date           DATE      DEFAULT NULL  COMMENT 'Optional: end of analysis window',
  competitor_filter  STRING    DEFAULT NULL  COMMENT 'Optional: filter to a specific competitor name'
)
RETURNS TABLE (
  fips_code           STRING,
  county_name         STRING,
  state_code          STRING,
  loss_quarter        STRING,
  loss_count          BIGINT,
  avg_days_to_loss    BIGINT,
  top_competitor      STRING,
  capture_pct         DOUBLE
)
COMMENT 'Analyzes Loss Leads: properties where First American held the prior title but a competitor captured the next transaction. A Loss Lead is defined as a property where FA was the most recent issuer and a non-FA issuer recorded a subsequent transaction. Optimized with Liquid Clustering on (fips_code, transaction_date).'
RETURN
  SELECT
    ll.fips_code,
    ll.county_name,
    ll.state_code,
    ll.loss_quarter,
    COUNT(*)                                    AS loss_count,
    ROUND(AVG(ll.days_to_loss), 0)              AS avg_days_to_loss,
    MODE(ll.competitor_name)                     AS top_competitor,
    ROUND(
      COUNT(*) * 100.0 / NULLIF(SUM(COUNT(*)) OVER (PARTITION BY ll.state_code), 0),
      2
    )                                           AS capture_pct
  FROM first_american.gold.loss_leads AS ll
  WHERE (target_fips_code IS NULL OR ll.fips_code = target_fips_code)
    AND (start_date IS NULL OR ll.transaction_date >= start_date)
    AND (end_date IS NULL OR ll.transaction_date <= end_date)
    AND (competitor_filter IS NULL OR ll.competitor_name = competitor_filter)
  GROUP BY ll.fips_code, ll.county_name, ll.state_code, ll.loss_quarter
  ORDER BY loss_count DESC;

-- COMMAND ----------

-- MAGIC %md
-- MAGIC ## Example Invocations
-- MAGIC
-- MAGIC ```sql
-- MAGIC -- "Show me all loss leads in Los Angeles County for 2024"
-- MAGIC SELECT * FROM first_american.genie_skills.analyze_loss_leads(
-- MAGIC   target_fips_code := '06037',
-- MAGIC   start_date := '2024-01-01',
-- MAGIC   end_date := '2024-12-31'
-- MAGIC );
-- MAGIC
-- MAGIC -- "Which competitor is taking the most business in Texas?"
-- MAGIC SELECT * FROM first_american.genie_skills.analyze_loss_leads(
-- MAGIC   competitor_filter := NULL  -- all competitors
-- MAGIC )
-- MAGIC WHERE state_code = 'TX'
-- MAGIC ORDER BY loss_count DESC;
-- MAGIC
-- MAGIC -- "How fast are we losing properties to Old Republic?"
-- MAGIC SELECT * FROM first_american.genie_skills.analyze_loss_leads(
-- MAGIC   competitor_filter := 'OLD_REPUBLIC'
-- MAGIC );
-- MAGIC ```
