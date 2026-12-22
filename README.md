# Predicting Hard Drive Failures at Scale

Distributed predictive maintenance using Backblaze Drive Stats, Apache Spark, Hadoop MapReduce, and Google Cloud Platform.

**Course:** BIA 678-A, Big Data Technologies, Stevens Institute of Technology (Fall 2026)  
**Team B:** Meetkumar Gajera, Jay Gajjar, Shea Griffin, and Matthew Muller

## Project overview

Hard drive failures can lead to data loss, unplanned maintenance, and service interruptions. This project investigates whether historical drive health measurements can identify drives at risk of failure within a 30-day window. It also examines how distributed data processing and model training scale as the number of workers and volume of training data increase.

The team compared Logistic Regression, Random Forest, and XGBoost, evaluated runtime and compute requirements across cluster configurations, and developed a ranked drive-risk report for maintenance planning.

## Data

The project used the publicly available [Backblaze Drive Stats dataset](https://www.backblaze.com/cloud-storage/resources/hard-drive-test-data) from June 2024 through June 2026.

| Dataset characteristic | Value |
|---|---:|
| Raw drive-day observations | 242.7 million |
| Individual drives | Approximately 384,000 |
| Labeled drive-day observations after processing | Approximately 211 million |
| Base model features | 43 |
| Positive-class prevalence (30-day failure label) | Approximately 0.12% |

A drive-day observation represents the readings of one drive on one calendar day. The target equals 1 when a failure occurs on the observation date or within the following 30 calendar days, and 0 otherwise. Thus, the task includes same-day failures rather than exclusively forecasting future failures.

## Technologies

- Python, PySpark, Spark MLlib, XGBoost
- Apache Hadoop MapReduce and Hadoop Streaming
- Google Cloud Storage, Google Cloud Dataproc, Google Cloud CLI
- Apache Parquet
- Google Colab / Jupyter, pandas, NumPy, Matplotlib

## Data pipeline

```mermaid
flowchart LR
    A[Backblaze daily CSV files] --> B[Bronze: raw files in GCS]
    B --> C[Silver: schema-aligned Parquet]
    C --> D[Gold: engineered features and labels]
    D --> E[Logistic Regression]
    D --> F[Random Forest]
    D --> G[XGBoost]
    E --> H[Evaluation and scaling analysis]
    F --> H
    G --> H
    G --> I[Drive risk report]
```

Raw SMART (Self-Monitoring, Analysis and Reporting Technology) readings were transformed into model inputs, including:

- Reallocated, pending, and uncorrectable sector counts
- Changes in error counters over 7- and 30-day windows
- Number of days with increasing critical errors
- Time since the first critical error, drive age, and usage information
- Temperature statistics, drive capacity, manufacturer, and model indicators

The notebooks contain aligned feature-engineering workflows. Logistic Regression uses its own feature-table variant and model-specific preprocessing; the models are not claimed to read the exact same physical table.

## Experimental design

| Split | Period | Approximate drive-day rows |
|---|---|---:|
| Training | June 2024 – August 2025 | 139.2M |
| Validation | October – December 2025 | 30.9M |
| Test | February – May 2026 | 41.4M |

September 2025 and January 2026 were excluded to separate the label windows between splits. June 2026 was excluded from the labeled evaluation because a complete future observation window was unavailable.

To address class imbalance, the final training configurations retained positive examples and approximately 5% of healthy observations; validation and test sets retained their original prevalence. Hyperparameters and decision thresholds were selected using validation data. PR-AUC was the primary model-quality metric because failures are rare; precision, recall, and F1 were also recorded.

The scaling study used nine combinations of 2, 4, and 5 worker nodes and nested samples of 25%, 50%, and 100% of training drives. Standard workers had 2 vCPUs and 8 GB RAM. Validation and test sizes remained fixed. One full-data XGBoost run required high-memory workers because the standard configuration ran out of memory.

## Results

### Model performance

Reported test PR-AUC at each training fraction (averaged across worker configurations where available):

| Training drives | Logistic Regression | Random Forest | XGBoost |
|---|---:|---:|---:|
| 25% | 0.0499 | 0.138 | 0.145 |
| 50% | 0.0512 | 0.146 | 0.146 |
| 100% | 0.0506 | 0.153 | 0.153 |

At 100% of training drives, Random Forest achieved approximately 21.8% precision, 31.5% recall, and 0.258 F1; Logistic Regression achieved 12.26% precision, 17.83% recall, and 0.145 F1 (averages across worker configurations). XGBoost achieved a best reported test PR-AUC of 0.1534 and best reported precision of 26.1%.

### Distributed scaling

Full-workload end-to-end runtime, in minutes:

| Workload | 2 workers | 4 workers | 5 workers | Speedup (2 to 5) |
|---|---:|---:|---:|---:|
| MapReduce | 40.22 | 30.08 | 15.18 | 2.65x |
| Logistic Regression | 24.4 | 14.0 | 12.3 | 1.99x |
| Random Forest | 82.8 | 43.3 | 35.5 | 2.33x |
| XGBoost | 15.22* | 8.39 | 7.27 | 2.09x* |

*XGBoost's two-worker, full-data run required n2-highmem-2 workers after an out-of-memory failure on n2-standard-2. Its speedup is therefore not a strictly matched-hardware comparison. Reported runtimes are rounded.*

Random Forest and XGBoost achieved comparable PR-AUC, while XGBoost completed the full-data five-worker experiment in about 7.3 minutes compared with 35.5 minutes for Random Forest. Logistic Regression offered an interpretable baseline, but additional training data produced limited predictive improvement.

Rising critical error counts, pending sectors (SMART 197), and uncorrectable errors (SMART 187) were important predictors. Distributed evaluation consumed a substantial share of runtime because all validation and test observations were scored in every run.

## Individual contributions

| Contributor | Responsibility |
|---|---|
| Matthew Muller | Logistic Regression model development, feature preprocessing, hyperparameter tuning, nine scaling experiments, evaluation, and standardized coefficient analysis |
| Jay Gajjar | Random Forest development, tuning, scaling experiments, and performance/feature-importance analysis |
| Shea Griffin | XGBoost development, hyperparameter tuning, scaling experiments, and drive-risk report |
| Meetkumar Gajera | Hadoop MapReduce analyses (MR1–MR4) and scaling experiments |

The project and its aggregate results are the work of Team B. The individual notebook links below identify their respective contributors.

## Repository contents

| Notebook | Description |
|---|---|
| [logistic_regression.ipynb](notebooks/logistic_regression.ipynb) | Median imputation, regularized Logistic Regression, tuning, distributed scaling, and coefficient analysis |
| [random_forest.ipynb](notebooks/random_forest.ipynb) | CSV-to-Parquet conversion examples, baseline and tuned Random Forest, scaling, and feature importance |
| [xgboost.ipynb](notebooks/xgboost.ipynb) | Data audit, feature engineering, XGBoost tuning, distributed training, and risk-report predictions |
| [mapreduce_smart_failure.ipynb](notebooks/mapreduce_smart_failure.ipynb) | MR4: Hadoop Streaming analysis of SMART attributes by drive model and recorded failure status |

The supplied notebook set includes MR4, but not the standalone MR1–MR3 or MapReduce scaling notebooks. Their aggregate results are summarized from the team presentation.

## Running the notebooks

These are research notebooks created for Google Colab and a Google Cloud Dataproc environment, not a one-click local application.

1. Download quarterly CSV archives from Backblaze for the study period and organize the daily files in your own GCS bucket.
2. Create a Google Cloud project with billing, Cloud Storage, and Dataproc configured. Authenticate using your own account and install the Google Cloud CLI if needed.
3. Replace every occurrence of `YOUR_GCP_PROJECT_ID` and `YOUR_GCS_BUCKET` in the notebooks with your own configuration before execution. Adapt cluster names, region, file layouts, and paths to your environment.
4. Prepare the schema-aligned monthly Parquet files (the notebooks expect paths such as `parquet-v2/year=YYYY/month=MM/`). Conversion examples appear in the Random Forest notebook; ensure its output schema and location match the downstream jobs.
5. Generate the appropriate feature tables using the XGBoost and Logistic Regression feature-engineering jobs. For MR4, provide the Hadoop Streaming JAR and required raw data layout.
6. Review the tuning and worker-configuration cells, then execute the relevant model notebook in order. Review any job-submission, cluster-resizing, and deletion commands before running them. Cloud resources may incur charges.

The public copies have their saved cell outputs and original cloud project/bucket identifiers removed. Historical results above come from the supplied final presentation, not from a new execution. The full dataset, generated feature tables, trained models, and cloud resources are not included; the public copies have not been independently rerun.

## Limitations

- Severe class imbalance and modest precision limit the usefulness of alerts without further operational validation.
- The 30-day target includes the failure day; performance for a strictly future-only target may differ.
- Timed experiments were performed once per configuration, so runtime variability was not fully quantified.
- Google Cloud CPU quota limited the study to five workers.
- The XGBoost two-worker memory exception limits strict hardware comparability.
- Further work could test shorter forecasting windows, improve evaluation efficiency, repeat timed trials, and recalibrate risk estimates on recent data.

## Data attribution

Backblaze Drive Stats is the source of the underlying data. Download and review the dataset's terms at the [official Backblaze Drive Stats page](https://www.backblaze.com/cloud-storage/resources/hard-drive-test-data).
