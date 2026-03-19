# Databricks notebook source
# MAGIC %md
# MAGIC # Genie Code Skill: Title Document ETL (Bronze → Silver)
# MAGIC
# MAGIC **Persona:** Data Engineer
# MAGIC **Skill Name:** `process_title_documents`
# MAGIC **Catalog Registration:** `first_american.genie_skills.process_title_documents`
# MAGIC
# MAGIC ## Skill Description
# MAGIC > Automates Bronze-to-Silver processing of Title Documents ingested via OCR.
# MAGIC > Flattens nested OCR JSON payloads, extracts Grantor/Grantee entities,
# MAGIC > applies PII masking to property addresses, and materializes the output
# MAGIC > as a Delta Live Table for downstream consumption.
# MAGIC
# MAGIC ## Contextual Metadata
# MAGIC
# MAGIC | Key | Value |
# MAGIC |-----|-------|
# MAGIC | **Source Table** | `first_american.raw.title_ocr` |
# MAGIC | **Target Table** | `first_american.silver.title_documents` (DLT-managed) |
# MAGIC | **Source Format** | Nested JSON from OCR pipeline (`document_id`, `ocr_payload` STRUCT) |
# MAGIC | **Key Extractions** | `grantor_name`, `grantee_name`, `property_address`, `recording_date`, `document_type` |
# MAGIC | **PII Masking** | `mask_pii()` applied to `property_address` → `property_address_masked` |
# MAGIC | **JSON Schema** | `ocr_payload.entities[].label` ∈ {GRANTOR, GRANTEE, PROPERTY_ADDRESS, RECORDING_DATE, DOC_TYPE} |
# MAGIC | **Expectations** | `document_id IS NOT NULL`, `grantor_name IS NOT NULL`, `recording_date` parseable |
# MAGIC | **Quarantine** | Rows failing expectations route to `silver.title_documents_quarantine` |

# COMMAND ----------

# MAGIC %md
# MAGIC ## Skill Definition

# COMMAND ----------

SKILL_METADATA = {
    "name": "process_title_documents",
    "description": (
        "Bronze-to-Silver ETL for Title Documents. Flattens OCR JSON, extracts "
        "Grantor/Grantee names, masks PII on property addresses, and writes a "
        "quality-enforced Delta Live Table with quarantine routing."
    ),
    "parameters": {},
    "source_tables": ["first_american.raw.title_ocr"],
    "target_tables": [
        "first_american.silver.title_documents",
        "first_american.silver.title_documents_quarantine",
    ],
    "output": "Delta Live Table (streaming or batch)",
}

# COMMAND ----------

# MAGIC %md
# MAGIC ## PII Masking Utility

# COMMAND ----------

import re


def mask_pii(address: str) -> str:
    """
    Mask a property address for PII compliance.

    Replaces the street number and street name with redacted tokens while
    preserving city, state, and ZIP for analytical grouping.

    Example:
        "1234 Oak Lane, Austin, TX 78701" → "XXXX *** ***, Austin, TX 78701"
    """
    if address is None:
        return None

    pattern = r"^(\d+)\s+(.+?),\s*(.+?,\s*[A-Z]{2}\s+\d{5}(?:-\d{4})?)$"
    match = re.match(pattern, address.strip())
    if match:
        city_state_zip = match.group(3)
        return f"XXXX *** ***, {city_state_zip}"

    # Fallback: mask the first half of the string
    midpoint = len(address) // 2
    return "X" * midpoint + address[midpoint:]

# COMMAND ----------

# MAGIC %md
# MAGIC ## Register `mask_pii` as a SQL UDF

# COMMAND ----------

# MAGIC %sql
# MAGIC CREATE OR REPLACE FUNCTION first_american.silver.mask_pii(address STRING)
# MAGIC RETURNS STRING
# MAGIC LANGUAGE PYTHON
# MAGIC COMMENT 'Masks street-level PII in property addresses. Preserves city/state/ZIP for analytics.'
# MAGIC AS $$
# MAGIC   import re
# MAGIC   if address is None:
# MAGIC       return None
# MAGIC   pattern = r"^(\d+)\s+(.+?),\s*(.+?,\s*[A-Z]{2}\s+\d{5}(?:-\d{4})?)$"
# MAGIC   match = re.match(pattern, address.strip())
# MAGIC   if match:
# MAGIC       return f"XXXX *** ***, {match.group(3)}"
# MAGIC   midpoint = len(address) // 2
# MAGIC   return "X" * midpoint + address[midpoint:]
# MAGIC $$;

# COMMAND ----------

# MAGIC %md
# MAGIC ## Delta Live Tables Pipeline Definition

# COMMAND ----------

import dlt
from pyspark.sql import functions as F
from pyspark.sql.types import StringType


mask_pii_udf = F.udf(mask_pii, StringType())


@dlt.table(
    name="title_documents",
    comment="Silver-layer title documents with extracted entities and masked PII.",
    table_properties={
        "quality": "silver",
        "pipelines.autoOptimize.zOrderCols": "document_id",
    },
)
@dlt.expect_or_quarantine("valid_document_id", "document_id IS NOT NULL")
@dlt.expect_or_quarantine("valid_grantor", "grantor_name IS NOT NULL")
@dlt.expect_or_quarantine(
    "valid_recording_date",
    "recording_date IS NOT NULL AND TRY_CAST(recording_date AS DATE) IS NOT NULL",
)
def title_documents():
    """
    Flatten OCR JSON from raw.title_ocr, extract key entities, and apply PII masking.

    Source schema (raw.title_ocr):
        - document_id: STRING
        - ocr_payload: STRING (JSON blob)
        - ingestion_timestamp: TIMESTAMP
        - source_file_path: STRING

    OCR JSON structure:
        {
          "confidence": 0.94,
          "entities": [
            {"label": "GRANTOR", "value": "John A. Smith"},
            {"label": "GRANTEE", "value": "Jane B. Doe"},
            {"label": "PROPERTY_ADDRESS", "value": "1234 Oak Ln, Austin, TX 78701"},
            {"label": "RECORDING_DATE", "value": "2024-03-15"},
            {"label": "DOC_TYPE", "value": "WARRANTY_DEED"}
          ]
        }
    """
    raw = dlt.read("first_american.raw.title_ocr")

    parsed = raw.withColumn("payload", F.from_json(F.col("ocr_payload"), OCR_SCHEMA))

    entities = parsed.withColumn("entity", F.explode(F.col("payload.entities")))

    pivoted = (
        entities.groupBy("document_id", "ingestion_timestamp", "source_file_path")
        .pivot("entity.label", ["GRANTOR", "GRANTEE", "PROPERTY_ADDRESS", "RECORDING_DATE", "DOC_TYPE"])
        .agg(F.first("entity.value"))
    )

    result = (
        pivoted.withColumnRenamed("GRANTOR", "grantor_name")
        .withColumnRenamed("GRANTEE", "grantee_name")
        .withColumnRenamed("PROPERTY_ADDRESS", "property_address")
        .withColumnRenamed("RECORDING_DATE", "recording_date")
        .withColumnRenamed("DOC_TYPE", "document_type")
        .withColumn("property_address_masked", mask_pii_udf(F.col("property_address")))
        .withColumn("recording_date", F.to_date(F.col("recording_date"), "yyyy-MM-dd"))
        .withColumn("ocr_confidence", F.col("payload.confidence"))
        .withColumn("processing_timestamp", F.current_timestamp())
        .select(
            "document_id",
            "grantor_name",
            "grantee_name",
            "property_address_masked",
            "recording_date",
            "document_type",
            "ocr_confidence",
            "ingestion_timestamp",
            "processing_timestamp",
            "source_file_path",
        )
    )

    return result


# ── JSON schema for the OCR payload ─────────────────────────────────────
from pyspark.sql.types import (
    ArrayType,
    DoubleType,
    StringType,
    StructField,
    StructType,
)

OCR_SCHEMA = StructType([
    StructField("confidence", DoubleType()),
    StructField("entities", ArrayType(
        StructType([
            StructField("label", StringType()),
            StructField("value", StringType()),
        ])
    )),
])

# COMMAND ----------

# MAGIC %md
# MAGIC ## Example: Verify the Silver Table
# MAGIC ```sql
# MAGIC SELECT
# MAGIC   document_id,
# MAGIC   grantor_name,
# MAGIC   grantee_name,
# MAGIC   property_address_masked,
# MAGIC   recording_date,
# MAGIC   document_type,
# MAGIC   ocr_confidence
# MAGIC FROM first_american.silver.title_documents
# MAGIC WHERE recording_date >= '2024-01-01'
# MAGIC ORDER BY recording_date DESC
# MAGIC LIMIT 20;
# MAGIC ```

# COMMAND ----------

# MAGIC %md
# MAGIC ## Example: Check Quarantine
# MAGIC ```sql
# MAGIC SELECT *
# MAGIC FROM first_american.silver.title_documents_quarantine
# MAGIC ORDER BY ingestion_timestamp DESC
# MAGIC LIMIT 10;
# MAGIC ```
