# Big Data ETL, Star-Schema Warehouse & AI Analytics Pipeline

An end-to-end **Python 3** Data Engineering and Machine Learning pipeline that ingests raw noisy transaction feeds, enforces data-quality rules, loads a **Star-Schema SQLite Data Warehouse**, executes parallel **MapReduce** aggregations, trains from-scratch **ML/Numerical models**, and generates a standalone **HTML Analytics Dashboard**.

> **Author:** Thananchai Pantharach (นายธนันชัย พันธราช) — Computer Science Year 3, Khon Kaen University  
> **Courses Applied:** Big Data Analytics (`CP353112`), Basics of Data Engineering (`CP352108`), Artificial Intelligence (`CP353003`), Numerical Methods (`SC403602`), Probability & Statistics (`SC602005`), Linear Algebra (`SC402101`)

## Pipeline Architecture

```mermaid
flowchart LR
  Raw[Raw Noisy CSV Feed] --> ETL[Validate, Deduplicate & Audit]
  ETL --> DW[(SQLite Star-Schema Warehouse)]
  ETL --> MR[Parallel MapReduce KPIs]
  ETL --> RFM[RFM Feature Engineering]
  RFM --> ML[Gradient Descent Linear/Logistic & K-Means]
  MR --> Report[HTML + SVG Analytics Dashboard]
  ML --> Report
```

## Quick Start

```bash
# Run the full automated unit & integration test suite
python -m unittest discover -s tests -v

# Execute the end-to-end pipeline (generates warehouse.sqlite & analytics_dashboard.html)
python run_pipeline.py --rows 3000 --output-dir output
```
