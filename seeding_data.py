# Databricks notebook source
# MAGIC %md
# MAGIC # Seed Synthetic Demo Data
# MAGIC **Run this notebook first.** It creates the catalog, schemas, and populates all
# MAGIC source tables needed by the three Genie Code skills.
# MAGIC
# MAGIC | Table | Skill | Rows |
# MAGIC |-------|-------|------|
# MAGIC | `gold.hpi_historical` | 1 — Market Forecaster | ~300 (3 MSAs x 25 yrs) |
# MAGIC | `silver.mortgage_rates` | 1 — Market Forecaster | ~100 (25 yrs quarterly) |
# MAGIC | `raw.title_ocr` | 2 — Title Doc ETL | 50 OCR documents |
# MAGIC | `gold.title_history` | 3 — Loss Lead | 200 FA policies |
# MAGIC | `gold.competitor_records` | 3 — Loss Lead | 120 competitor txns |

# COMMAND ----------

# MAGIC %md
# MAGIC ## 0. Catalog & Schema Setup

# COMMAND ----------

# MAGIC %sql
# MAGIC CREATE CATALOG IF NOT EXISTS first_american;
# MAGIC
# MAGIC CREATE SCHEMA IF NOT EXISTS first_american.raw;
# MAGIC CREATE SCHEMA IF NOT EXISTS first_american.silver;
# MAGIC CREATE SCHEMA IF NOT EXISTS first_american.gold;
# MAGIC CREATE SCHEMA IF NOT EXISTS first_american.genie_skills;

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. `silver.mortgage_rates` — Freddie Mac 30-Year Fixed (Quarterly)

# COMMAND ----------

import json
import random
import uuid
from datetime import date, timedelta
from itertools import product

import pyspark.sql.functions as F
from pyspark.sql.types import *

random.seed(42)

YEARS = range(2000, 2026)
QUARTERS = [1, 2, 3, 4]

# Roughly tracks the real 30yr fixed rate trajectory
RATE_ANCHORS = {
    2000: 8.05, 2001: 6.97, 2002: 6.54, 2003: 5.83, 2004: 5.84,
    2005: 5.87, 2006: 6.41, 2007: 6.34, 2008: 6.03, 2009: 5.04,
    2010: 4.69, 2011: 4.45, 2012: 3.66, 2013: 3.98, 2014: 4.17,
    2015: 3.85, 2016: 3.65, 2017: 3.99, 2018: 4.54, 2019: 3.94,
    2020: 3.11, 2021: 2.96, 2022: 5.34, 2023: 6.81, 2024: 6.72,
    2025: 6.65,
}

mortgage_rows = []
for yr in YEARS:
    base = RATE_ANCHORS[yr]
    for q in QUARTERS:
        if yr == 2025 and q > 1:
            break
        jitter = random.uniform(-0.15, 0.15)
        mortgage_rows.append((int(yr), int(q), round(base + jitter, 2)))

mortgage_schema = StructType([
    StructField("year", IntegerType()),
    StructField("quarter", IntegerType()),
    StructField("avg_30yr_rate", DoubleType()),
])

df_mortgage = spark.createDataFrame(mortgage_rows, schema=mortgage_schema)
df_mortgage.write.mode("overwrite").saveAsTable("first_american.silver.mortgage_rates")
print(f"✓ silver.mortgage_rates: {df_mortgage.count()} rows")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. `gold.hpi_historical` — FHFA Home Price Index by MSA

# COMMAND ----------

MSAS = {
    "41860": {"name": "San Francisco-Oakland-Berkeley, CA", "base_hpi": 100.0, "annual_growth": 0.065},
    "31080": {"name": "Los Angeles-Long Beach-Anaheim, CA",  "base_hpi": 100.0, "annual_growth": 0.058},
    "19100": {"name": "Dallas-Fort Worth-Arlington, TX",     "base_hpi": 100.0, "annual_growth": 0.048},
}

hpi_rows = []
for msa_code, meta in MSAS.items():
    hpi = meta["base_hpi"]
    quarterly_growth = meta["annual_growth"] / 4
    for yr in YEARS:
        for q in QUARTERS:
            if yr == 2025 and q > 1:
                break
            noise = random.uniform(-0.8, 0.8)
            hpi *= (1 + quarterly_growth + random.uniform(-0.005, 0.005))
            hpi_rows.append((
                msa_code,
                meta["name"],
                int(yr),
                int(q),
                round(hpi + noise, 2),
            ))

hpi_schema = StructType([
    StructField("msa_code", StringType()),
    StructField("msa_name", StringType()),
    StructField("year", IntegerType()),
    StructField("quarter", IntegerType()),
    StructField("hpi_value", DoubleType()),
])

df_hpi = spark.createDataFrame(hpi_rows, schema=hpi_schema)
df_hpi.write.mode("overwrite").saveAsTable("first_american.gold.hpi_historical")
print(f"✓ gold.hpi_historical: {df_hpi.count()} rows")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. `raw.title_ocr` — OCR JSON Documents (Bronze)

# COMMAND ----------

FIRST_NAMES = ["James", "Mary", "Robert", "Patricia", "Michael", "Jennifer", "David", "Linda",
               "William", "Elizabeth", "John", "Barbara", "Richard", "Susan", "Thomas", "Karen"]
LAST_NAMES  = ["Smith", "Johnson", "Williams", "Brown", "Jones", "Garcia", "Miller", "Davis",
               "Rodriguez", "Martinez", "Hernandez", "Lopez", "Gonzalez", "Wilson", "Anderson", "Taylor"]
STREETS     = ["Oak", "Maple", "Cedar", "Elm", "Pine", "Birch", "Walnut", "Willow", "Cypress", "Magnolia"]
SUFFIXES    = ["St", "Ave", "Blvd", "Ln", "Dr", "Ct", "Way", "Pl"]
CITIES_ZIP  = [
    ("Santa Ana", "CA", "92701"), ("Los Angeles", "CA", "90012"), ("Dallas", "TX", "75201"),
    ("Fort Worth", "TX", "76102"), ("San Francisco", "CA", "94105"), ("Austin", "TX", "78701"),
    ("Phoenix", "AZ", "85001"), ("Denver", "CO", "80202"), ("Seattle", "WA", "98101"),
    ("Portland", "OR", "97201"),
]
DOC_TYPES = ["WARRANTY_DEED", "TRUST_DEED", "QUITCLAIM_DEED", "GRANT_DEED", "RECONVEYANCE"]


def random_name():
    return f"{random.choice(FIRST_NAMES)} {random.choice('ABCDEFGHIJKLM')}. {random.choice(LAST_NAMES)}"


def random_address():
    num = random.randint(100, 9999)
    street = f"{random.choice(STREETS)} {random.choice(SUFFIXES)}"
    city, state, zip_code = random.choice(CITIES_ZIP)
    return f"{num} {street}, {city}, {state} {zip_code}"


def random_date_str(start_year=2022, end_year=2025):
    start = date(start_year, 1, 1)
    delta = (date(end_year, 3, 1) - start).days
    d = start + timedelta(days=random.randint(0, delta))
    return d.isoformat()


ocr_rows = []
for i in range(50):
    doc_id = f"DOC-{uuid.uuid4().hex[:8].upper()}"
    confidence = round(random.uniform(0.82, 0.99), 2)
    entities = [
        {"label": "GRANTOR", "value": random_name()},
        {"label": "GRANTEE", "value": random_name()},
        {"label": "PROPERTY_ADDRESS", "value": random_address()},
        {"label": "RECORDING_DATE", "value": random_date_str()},
        {"label": "DOC_TYPE", "value": random.choice(DOC_TYPES)},
    ]
    payload = json.dumps({"confidence": confidence, "entities": entities})

    # Sprinkle in a few intentionally bad rows for quarantine demo
    if i in (7, 23):
        doc_id = None  # will trigger valid_document_id expectation failure
    if i == 15:
        entities[0]["value"] = None  # null grantor
        payload = json.dumps({"confidence": confidence, "entities": entities})
    if i == 38:
        entities[3]["value"] = "not-a-date"  # unparseable recording_date
        payload = json.dumps({"confidence": confidence, "entities": entities})

    ts = f"2025-03-{random.randint(1,19):02d}T{random.randint(8,17):02d}:{random.randint(0,59):02d}:00.000Z"
    src_path = f"/mnt/landing/title_ocr/batch_{random.randint(100,200)}/{doc_id or 'UNKNOWN'}.json"

    ocr_rows.append((doc_id, payload, ts, src_path))

ocr_schema = StructType([
    StructField("document_id", StringType()),
    StructField("ocr_payload", StringType()),
    StructField("ingestion_timestamp", StringType()),
    StructField("source_file_path", StringType()),
])

df_ocr = spark.createDataFrame(ocr_rows, schema=ocr_schema)
df_ocr = df_ocr.withColumn("ingestion_timestamp", F.to_timestamp("ingestion_timestamp"))
df_ocr.write.mode("overwrite").saveAsTable("first_american.raw.title_ocr")
print(f"✓ raw.title_ocr: {df_ocr.count()} rows ({sum(1 for r in ocr_rows if r[0] is None)} null doc_ids for quarantine)")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. `gold.title_history` — First American Policies

# COMMAND ----------

COUNTIES = [
    ("06059", "Orange",      "CA"),
    ("06037", "Los Angeles",  "CA"),
    ("48113", "Dallas",       "TX"),
    ("48439", "Tarrant",      "TX"),
    ("06075", "San Francisco","CA"),
    ("04013", "Maricopa",     "AZ"),
]

ISSUERS = ["FIRST_AMERICAN", "FIRST_AMERICAN", "FIRST_AMERICAN",  # weighted toward FA
           "OLD_REPUBLIC", "CHICAGO_TITLE", "STEWART_TITLE", "FIDELITY_NATIONAL"]

property_ids = [f"APN-{uuid.uuid4().hex[:10].upper()}" for _ in range(200)]

title_rows = []
for pid in property_ids:
    fips, county, state = random.choice(COUNTIES)
    eff_date = date(2018, 1, 1) + timedelta(days=random.randint(0, 2000))
    doc_type = random.choice(DOC_TYPES[:4])
    policy_id = f"FA-{uuid.uuid4().hex[:8].upper()}"

    title_rows.append((pid, fips, county, state, policy_id, eff_date.isoformat(),
                        doc_type, "FIRST_AMERICAN"))

    # ~30% of properties also have an older non-FA record to add realism
    if random.random() < 0.3:
        older_date = eff_date - timedelta(days=random.randint(365, 2000))
        title_rows.append((pid, fips, county, state,
                           f"OTH-{uuid.uuid4().hex[:8].upper()}",
                           older_date.isoformat(), doc_type,
                           random.choice(ISSUERS[3:])))

title_schema = StructType([
    StructField("property_id", StringType()),
    StructField("fips_code", StringType()),
    StructField("county_name", StringType()),
    StructField("state_code", StringType()),
    StructField("policy_id", StringType()),
    StructField("effective_date", StringType()),
    StructField("document_type", StringType()),
    StructField("issuer", StringType()),
])

df_title = spark.createDataFrame(title_rows, schema=title_schema)
df_title = df_title.withColumn("effective_date", F.to_date("effective_date"))
df_title.write.mode("overwrite").saveAsTable("first_american.gold.title_history")
print(f"✓ gold.title_history: {df_title.count()} rows")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. `gold.competitor_records` — Competitor Transactions

# COMMAND ----------

COMPETITORS = ["OLD_REPUBLIC", "CHICAGO_TITLE", "STEWART_TITLE", "FIDELITY_NATIONAL", "WESTCOR_LAND_TITLE"]

# Pick ~60% of properties to have a competitor follow-on (these become loss leads)
loss_candidates = random.sample(property_ids, k=int(len(property_ids) * 0.6))

comp_rows = []
for pid in loss_candidates:
    matching = [r for r in title_rows if r[0] == pid and r[7] == "FIRST_AMERICAN"]
    if not matching:
        continue

    fa_record = matching[0]
    fips = fa_record[1]
    fa_eff = date.fromisoformat(fa_record[5]) if isinstance(fa_record[5], str) else fa_record[5]

    days_later = random.randint(90, 900)
    rec_date = fa_eff + timedelta(days=days_later)
    if rec_date > date(2025, 3, 19):
        rec_date = date(2025, 3, 19) - timedelta(days=random.randint(1, 30))

    comp_rows.append((
        pid,
        fips,
        f"COMP-{uuid.uuid4().hex[:8].upper()}",
        rec_date.isoformat(),
        random.choice(DOC_TYPES[:4]),
        random.choice(COMPETITORS),
    ))

comp_schema = StructType([
    StructField("property_id", StringType()),
    StructField("fips_code", StringType()),
    StructField("policy_id", StringType()),
    StructField("recording_date", StringType()),
    StructField("document_type", StringType()),
    StructField("issuer", StringType()),
])

df_comp = spark.createDataFrame(comp_rows, schema=comp_schema)
df_comp = df_comp.withColumn("recording_date", F.to_date("recording_date"))
df_comp.write.mode("overwrite").saveAsTable("first_american.gold.competitor_records")
print(f"✓ gold.competitor_records: {df_comp.count()} rows")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Verification

# COMMAND ----------

tables = [
    "first_american.silver.mortgage_rates",
    "first_american.gold.hpi_historical",
    "first_american.raw.title_ocr",
    "first_american.gold.title_history",
    "first_american.gold.competitor_records",
]

print("=" * 60)
print("DEMO DATA SUMMARY")
print("=" * 60)
for t in tables:
    cnt = spark.table(t).count()
    print(f"  {t:<50s} {cnt:>6,} rows")
print("=" * 60)
print("\n✓ All tables seeded. You can now run the skill notebooks.")
