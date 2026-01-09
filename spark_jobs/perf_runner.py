import argparse
import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from pyspark.sql import SparkSession
from utils.data_validator import DataValidator
from spark_jobs.ml_models import MLModels
from utils.config import SPARK_CONFIG


def _get_spark_packages() -> str:
    """
    Same behavior as app.py:
    - Use S3 packages from SPARK_CONFIG
    - Keep optional GCS connector
    """
    base = (SPARK_CONFIG.get("spark_jars_packages", "") or "").strip()
    gcs_pkg = "com.google.cloud.bigdataoss:gcs-connector:hadoop3-2.2.16"

    if base and gcs_pkg not in base:
        return base + "," + gcs_pkg
    if not base:
        return gcs_pkg
    return base


def _get_local_jars() -> str:
    """
    If you downloaded jars into ./jars, Spark can load them without Maven.

    IMPORTANT:
    - hadoop-aws jar can be < 1MB and that's OK.
    - aws-java-sdk-bundle must be large (>10MB) to be valid.
    - gcs-connector is optional; skip broken tiny downloads.
    """
    candidates = [
        ("jars/hadoop-aws-3.3.4.jar", 200 * 1024),                # > 200KB ✅
        ("jars/aws-java-sdk-bundle-1.12.262.jar", 10 * 1024**2),  # > 10MB ✅
        ("jars/gcs-connector-hadoop3-2.2.16.jar", 100 * 1024),    # > 100KB ✅ optional
    ]

    jars_ok = []
    for jar_path, min_size in candidates:
        p = Path(jar_path)
        if p.exists():
            try:
                if p.stat().st_size >= min_size:
                    jars_ok.append(str(p))
            except Exception:
                pass

    return ",".join(jars_ok)


def _print_connector_status(spark: SparkSession):
    try:
        jvm = spark.sparkContext._jvm

        def has_class(name: str) -> bool:
            try:
                jvm.java.lang.Thread.currentThread().getContextClassLoader().loadClass(name)
                return True
            except Exception:
                try:
                    jvm.java.lang.Class.forName(name)
                    return True
                except Exception:
                    return False

        s3a_ok = has_class("org.apache.hadoop.fs.s3a.S3AFileSystem")
        gcs_ok = has_class("com.google.cloud.hadoop.fs.gcs.GoogleHadoopFileSystem")

        conf = spark.sparkContext.getConf()
        jars_conf = conf.get("spark.jars", "")
        pkgs_conf = conf.get("spark.jars.packages", "")

        print(f"[DEBUG] spark.jars: {jars_conf or '(empty)'}", file=sys.stderr)
        print(f"[DEBUG] spark.jars.packages: {pkgs_conf or '(empty)'}", file=sys.stderr)
        print(f"[DEBUG] S3A connector loaded: {'YES' if s3a_ok else 'NO'}", file=sys.stderr)
        print(f"[DEBUG] GCS connector loaded: {'YES' if gcs_ok else 'NO'}", file=sys.stderr)

    except Exception as e:
        print(f"[DEBUG] Could not check connector status: {e}", file=sys.stderr)


def build_spark(master: str) -> SparkSession:
    packages = _get_spark_packages()
    local_jars = _get_local_jars()

    # ✅ Safe timeouts (avoid "24h" NumberFormatException)
    # - spark.sql.broadcastTimeout expects seconds as INT string
    broadcast_timeout_sec = SPARK_CONFIG.get("spark_sql_broadcast_timeout_sec", "1200")
    # - spark.network.timeout accepts "300s" in Spark; safest format
    network_timeout = SPARK_CONFIG.get("spark_network_timeout", "300s")
    heartbeat_interval = SPARK_CONFIG.get("spark_executor_heartbeat_interval", "60s")

    builder = (
        SparkSession.builder
        .appName("PerfRunner")
        .master(master)
        .config("spark.sql.warehouse.dir", "/tmp/spark-warehouse")
        .config("spark.sql.broadcastTimeout", str(broadcast_timeout_sec))
        .config("spark.network.timeout", str(network_timeout))
        .config("spark.executor.heartbeatInterval", str(heartbeat_interval))
    )

    # ✅ Prefer local jars if available (works even if Maven is blocked)
    if local_jars:
        builder = builder.config("spark.jars", local_jars)

    # ✅ Keep Maven packages (works if Maven is reachable)
    if packages:
        builder = builder.config("spark.jars.packages", packages)

    # ✅ S3A
    builder = builder.config(
        "spark.hadoop.fs.s3a.impl",
        SPARK_CONFIG.get("spark_hadoop_fs_s3a_impl", "org.apache.hadoop.fs.s3a.S3AFileSystem")
    )

    # ✅ CRITICAL: credentials provider class (must be *Provider*)
    builder = builder.config(
        "spark.hadoop.fs.s3a.aws.credentials.provider",
        SPARK_CONFIG.get(
            "spark_hadoop_fs_s3a_aws_credentials_provider",
            "org.apache.hadoop.fs.s3a.AnonymousAWSCredentialsProvider"
        )
    )

    # ✅ S3A durations in pure milliseconds digits (avoid weird env parsers)
    builder = builder.config("spark.hadoop.fs.s3a.connection.establish.timeout", "30000")  # 30s
    builder = builder.config("spark.hadoop.fs.s3a.connection.timeout", "200000")          # 200s
    builder = builder.config("spark.hadoop.fs.s3a.threads.keepalivetime", "60000")        # 60s
    builder = builder.config("spark.hadoop.fs.s3a.retry.interval", "500")                 # 500ms
    builder = builder.config("spark.hadoop.fs.s3a.retry.throttle.interval", "100")        # 100ms
    builder = builder.config("spark.hadoop.fs.s3a.connection.ttl", "0")
    builder = builder.config("spark.hadoop.fs.s3a.connection.idle.time", "60000")
    builder = builder.config("spark.hadoop.fs.s3a.connection.keepalive", "60000")
    builder = builder.config("spark.hadoop.fs.s3a.attempts.maximum", "20")
    builder = builder.config("spark.hadoop.fs.s3a.retry.limit", "20")

    # ✅ GCS
    builder = builder.config("spark.hadoop.fs.gs.impl", "com.google.cloud.hadoop.fs.gcs.GoogleHadoopFileSystem")
    builder = builder.config("spark.hadoop.google.cloud.auth.type", "APPLICATION_DEFAULT")

    try:
        spark = builder.getOrCreate()
    except Exception as e:
        # fallback: run Spark without external packages (local files still work)
        print("[WARN] Spark failed with cloud connectors; falling back to local-only Spark.", file=sys.stderr)
        print(f"[WARN] {str(e)[:250]}...", file=sys.stderr)

        spark = (
            SparkSession.builder
            .appName("PerfRunner")
            .master(master)
            .config("spark.sql.warehouse.dir", "/tmp/spark-warehouse")
            .config("spark.sql.broadcastTimeout", str(broadcast_timeout_sec))
            .config("spark.network.timeout", str(network_timeout))
            .config("spark.executor.heartbeatInterval", str(heartbeat_interval))
            .getOrCreate()
        )

    spark.sparkContext.setLogLevel("ERROR")
    _print_connector_status(spark)
    return spark


def parse_cores(master: str):
    try:
        if "local[" in master and "]" in master:
            return int(master.split("[", 1)[1].split("]", 1)[0])
    except Exception:
        pass
    return None


def fail_payload(master: str, job: str, message: str):
    payload = {
        "cores": parse_cores(master),
        "master": master,
        "job": job,
        "time_sec": None,
        "result_summary": {},
        "error": message,
    }
    print(json.dumps(payload))
    sys.exit(0)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--master", required=True)
    parser.add_argument("--file", required=True)
    parser.add_argument("--job", required=True)

    parser.add_argument("--label", default=None)
    parser.add_argument("--features", default=None)
    parser.add_argument("--k", default="4")

    parser.add_argument("--transaction_col", default=None)
    parser.add_argument("--min_support", default="0.01")
    parser.add_argument("--min_confidence", default="0.3")

    args = parser.parse_args()

    master = args.master.strip()
    job = args.job.strip()

    spark = build_spark(master)

    try:
        df = DataValidator.load_spark_df(spark, args.file)
        ml = MLModels(spark)

        features = [x.strip() for x in (args.features or "").split(",") if x.strip()]

        if job in ["Linear Regression", "Random Forest Regression", "Logistic Regression"]:
            if not args.label:
                fail_payload(master, job, "Missing --label")
            if not features:
                fail_payload(master, job, "Missing --features (select at least 1)")

        if job == "K-Means Clustering" and not features:
            fail_payload(master, job, "Missing --features (select at least 1)")

        if job == "FP-Growth (Association Rules)" and not args.transaction_col:
            fail_payload(master, job, "Missing --transaction_col")

        start = time.time()

        if job == "Linear Regression":
            res = ml.linear_regression_model(df, features, args.label)
        elif job == "Random Forest Regression":
            res = ml.random_forest_regression(df, features, args.label)
        elif job == "K-Means Clustering":
            res = ml.kmeans_clustering(df, features, int(args.k))
        elif job == "FP-Growth (Association Rules)":
            res = ml.association_rules(
                df,
                transaction_col=args.transaction_col,
                min_support=float(args.min_support),
                min_confidence=float(args.min_confidence),
            )
        elif job == "Logistic Regression":
            res = ml.logistic_regression_model(df, features, args.label)
        else:
            fail_payload(master, job, f"Unknown job: {job}")

        elapsed = time.time() - start

        payload = {
            "cores": parse_cores(master),
            "master": master,
            "job": job,
            "time_sec": round(float(elapsed), 4),
            "result_summary": (res or {}).get("metrics", {}),
            "error": None,
        }

        print(json.dumps(payload))

    except Exception as e:
        fail_payload(master, job, str(e))

    finally:
        try:
            spark.stop()
        except Exception:
            pass


if __name__ == "__main__":
    main()
