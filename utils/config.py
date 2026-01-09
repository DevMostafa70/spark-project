import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
UPLOAD_DIR = DATA_DIR / "uploads"
RESULTS_DIR = DATA_DIR / "results"

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# ✅ added parquet
ALLOWED_EXTENSIONS = {"csv", "json", "txt", "pdf", "xlsx", "xls", "parquet"}

# ✅ Upload limit (Streamlit uploader still has its own limit too)
MAX_FILE_SIZE = 1 * 1024 * 1024 * 1024  # 1GB

# ✅ Cloud storage path prefixes that Spark can read (IF connectors are configured)
CLOUD_PREFIXES = (
    "file://",
    "s3a://",   # ✅ Spark standard for S3
    "s3://",    # (optional) can auto-convert to s3a:// in DataValidator
    "gs://",
    "dbfs:/",
    "/Volumes/",
)

SPARK_CONFIG = {
    "app_name": "SalesDataProcessing",
    "executor_memory": "2g",
    "driver_memory": "2g",
    "worker_configs": [1, 2, 4, 8],

    # ===== S3A connector packages =====
    "spark_jars_packages": ",".join([
        "org.apache.hadoop:hadoop-aws:3.3.4",
        "com.amazonaws:aws-java-sdk-bundle:1.12.262",
    ]),
    "spark_hadoop_fs_s3a_impl": "org.apache.hadoop.fs.s3a.S3AFileSystem",

    # ✅ Correct provider class (THIS must be used in app.py & perf_runner.py)
    "spark_hadoop_fs_s3a_aws_credentials_provider": "org.apache.hadoop.fs.s3a.AnonymousAWSCredentialsProvider",

    # ===== SAFE timeouts (avoid NumberFormatException like '24h') =====
    # Spark expects broadcastTimeout as NUMBER OF SECONDS (int), not "24h"
    "spark_sql_broadcast_timeout_sec": "1200",  # 20 minutes

    # These accept duration strings in Spark (e.g., 300s)
    "spark_network_timeout": "300s",
    "spark_executor_heartbeat_interval": "60s",
}

PERFORMANCE_CONFIGS = [
    {"name": "1 worker", "workers": 1, "driver_memory": "2g"},
    {"name": "2 workers", "workers": 2, "driver_memory": "2g"},
    {"name": "4 workers", "workers": 4, "driver_memory": "2g"},
    {"name": "8 workers", "workers": 8, "driver_memory": "2g"},
]

ML_PARAMS = {
    "test_size": 0.2,
    "random_state": 42,
    "kmeans_k": 5,
    "regression_max_iter": 100,
}

UI_CONFIG = {
    "page_title": "Sales Data Processing System",
    "page_icon": "📊",
    "layout": "wide",
    "theme": "light",
}
