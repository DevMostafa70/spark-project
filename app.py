import os
import streamlit as st
import pandas as pd
from pyspark.sql import SparkSession
import json
from pathlib import Path
import subprocess
import sys

from utils.config import UI_CONFIG, SPARK_CONFIG, ALLOWED_EXTENSIONS
from utils.data_validator import DataValidator
from utils.file_handler import FileHandler
from spark_jobs.statistics import DataStatistics
from spark_jobs.ml_models import MLModels


# ---------------- Page Config ----------------
st.set_page_config(
    page_title=UI_CONFIG["page_title"],
    page_icon=UI_CONFIG["page_icon"],
    layout=UI_CONFIG["layout"],
)

st.markdown(
    """
<style>
.main-header {font-size: 2.5rem; color: #1f77b4; text-align: center; margin-bottom: 1rem;}
.section-header {font-size: 1.8rem; color: #2c3e50; margin-top: 1.2rem; margin-bottom: 0.7rem;
                 border-bottom: 2px solid #1f77b4; padding-bottom: 0.4rem;}
.small-note {color:#666; font-size:0.9rem;}

/* Sidebar Spark status badge */
.spark-status {
  display:flex;
  align-items:center;
  gap:8px;
  margin-top: 8px;
  margin-bottom: 10px;
}
.spark-badge-ok {
  display:inline-flex;
  align-items:center;
  justify-content:center;
  width:20px;
  height:20px;
  border-radius:50%;
  background:#22c55e;  /* green */
  color:#ffffff;
  font-weight:700;
  font-size:14px;
  line-height:1;
}
.spark-label {
  font-size: 0.95rem;
  font-weight: 600;
}
</style>
""",
    unsafe_allow_html=True,
)


# ---------------- Spark Init ----------------
def _get_spark_packages() -> str:
    base = (SPARK_CONFIG.get("spark_jars_packages", "") or "").strip()
    gcs_pkg = "com.google.cloud.bigdataoss:gcs-connector:hadoop3-2.2.16"

    if base and gcs_pkg not in base:
        return base + "," + gcs_pkg
    if not base:
        return gcs_pkg
    return base


def _get_local_jars() -> str:
    candidates = [
        ("jars/hadoop-aws-3.3.4.jar", 200 * 1024),
        ("jars/aws-java-sdk-bundle-1.12.262.jar", 10 * 1024**2),
        ("jars/gcs-connector-hadoop3-2.2.16.jar", 100 * 1024),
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


@st.cache_resource
def init_spark(num_workers: int = 1):
    packages = _get_spark_packages()
    local_jars = _get_local_jars()

    builder = (
        SparkSession.builder
        .appName(SPARK_CONFIG["app_name"])
        .master(f"local[{num_workers}]")
        .config("spark.executor.memory", SPARK_CONFIG["executor_memory"])
        .config("spark.driver.memory", SPARK_CONFIG["driver_memory"])
        .config("spark.sql.warehouse.dir", "/tmp/spark-warehouse")
    )

    if local_jars:
        builder = builder.config("spark.jars", local_jars)

    if packages:
        builder = builder.config("spark.jars.packages", packages)

    builder = builder.config(
        "spark.hadoop.fs.s3a.impl",
        SPARK_CONFIG.get("spark_hadoop_fs_s3a_impl", "org.apache.hadoop.fs.s3a.S3AFileSystem")
    )

    builder = builder.config(
        "spark.hadoop.fs.s3a.aws.credentials.provider",
        SPARK_CONFIG.get(
            "spark_hadoop_fs_s3a_aws_credentials_provider",
            "org.apache.hadoop.fs.s3a.AnonymousAWSCredentialsProvider"
        )
    )

    builder = builder.config("spark.hadoop.fs.s3a.multipart.purge.age", "86400000")

    builder = builder.config("spark.sql.broadcastTimeout", SPARK_CONFIG.get("spark_sql_broadcast_timeout_sec", "1200"))
    builder = builder.config("spark.network.timeout", SPARK_CONFIG.get("spark_network_timeout", "300s"))
    builder = builder.config("spark.executor.heartbeatInterval", SPARK_CONFIG.get("spark_executor_heartbeat_interval", "60s"))

    builder = builder.config("spark.hadoop.fs.s3a.connection.establish.timeout", "30000")
    builder = builder.config("spark.hadoop.fs.s3a.connection.timeout", "200000")
    builder = builder.config("spark.hadoop.fs.s3a.threads.keepalivetime", "60000")
    builder = builder.config("spark.hadoop.fs.s3a.retry.interval", "500")
    builder = builder.config("spark.hadoop.fs.s3a.retry.throttle.interval", "100")
    builder = builder.config("spark.hadoop.fs.s3a.connection.ttl", "0")
    builder = builder.config("spark.hadoop.fs.s3a.connection.idle.time", "60000")
    builder = builder.config("spark.hadoop.fs.s3a.connection.keepalive", "60000")
    builder = builder.config("spark.hadoop.fs.s3a.attempts.maximum", "20")
    builder = builder.config("spark.hadoop.fs.s3a.retry.limit", "20")

    builder = builder.config("spark.hadoop.fs.gs.impl", "com.google.cloud.hadoop.fs.gcs.GoogleHadoopFileSystem")
    builder = builder.config("spark.hadoop.google.cloud.auth.type", "APPLICATION_DEFAULT")

    try:
        spark = builder.getOrCreate()
    except Exception as e:
        st.warning("⚠️ Spark failed to initialize. Falling back to local-only Spark.")
        st.caption(str(e)[:250] + "...")

        spark = (
            SparkSession.builder
            .appName(SPARK_CONFIG["app_name"])
            .master(f"local[{num_workers}]")
            .config("spark.executor.memory", SPARK_CONFIG["executor_memory"])
            .config("spark.driver.memory", SPARK_CONFIG["driver_memory"])
            .config("spark.sql.warehouse.dir", "/tmp/spark-warehouse")
            .config("spark.sql.broadcastTimeout", SPARK_CONFIG.get("spark_sql_broadcast_timeout_sec", "1200"))
            .config("spark.network.timeout", SPARK_CONFIG.get("spark_network_timeout", "300s"))
            .config("spark.executor.heartbeatInterval", SPARK_CONFIG.get("spark_executor_heartbeat_interval", "60s"))
            .config("spark.hadoop.fs.s3a.multipart.purge.age", "86400000")
            .getOrCreate()
        )

    spark.sparkContext.setLogLevel("ERROR")
    return spark


def _display_name(path: str) -> str:
    p = (path or "").strip()
    if not p:
        return ""

    if DataValidator.is_http_path(p):
        return Path(p.split("?")[0]).name or p

    if DataValidator.is_cloud_path(p):
        return os.path.basename(p) or p

    return Path(p).name


# ---------------- Main ----------------
def main():
    st.markdown('<h1 class="main-header">📊 Sales Data Processing System</h1>', unsafe_allow_html=True)
    st.markdown("### Cloud-Based Distributed Data Processing with Apache Spark")

    # ✅ Sidebar Navigation
    st.sidebar.title("📊 Sales Data Processing ")
    page = st.sidebar.radio(
        "Chosse",
        [
            "🏠 Home",
            "📤 Upload Data",
            "📊 Statistics",
            "🤖 Machine Learning",
            "⚡ Performance Testing",
            "📁 Results History",
        ],
    )

    # ✅ Spark (keep local[1] internally, but DO NOT show it in sidebar)
    num_workers = 1
    spark = init_spark(num_workers)

    # ✅ Sidebar: Spark Session Active + green check
    st.sidebar.markdown(
        """
<div class="spark-status">
  <span class="spark-label">Spark Session Active</span>
  <span class="spark-badge-ok">✓</span>
</div>
""",
        unsafe_allow_html=True,
    )
    st.sidebar.divider()

    if page == "🏠 Home":
        show_home_page()
    elif page == "📤 Upload Data":
        show_upload_page()
    elif page == "📊 Statistics":
        show_statistics_page(spark)
    elif page == "🤖 Machine Learning":
        show_ml_page(spark)
    elif page == "⚡ Performance Testing":
        show_performance_page(spark)
    elif page == "📁 Results History":
        show_results_page()


# ---------------- Pages ----------------
def show_home_page():
    col1, col2 = st.columns([2, 1])

    with col1:
        st.markdown('<h2 class="section-header">Welcome</h2>', unsafe_allow_html=True)
        st.markdown(
            """
- Statistical analysis with Spark  
- Machine learning models (LR / RF / KMeans / FP-Growth)  
- Performance testing  
- Supports Upload (small) + Cloud Path (big data) + HTTP(S) direct links
"""
        )

    with col2:
        st.metric("Uploaded Files", len(FileHandler.get_uploaded_files()))
        st.metric("Results (local history)", len(FileHandler.get_result_files()))


def show_upload_page():
    st.markdown('<h2 class="section-header">📤 Upload Dataset</h2>', unsafe_allow_html=True)

    mode = st.radio(
        "Choose input method:",
        ["Upload (Small files)", "Cloud Path (Big files)"],
        horizontal=True,
    )

    if mode == "Upload (Small files)":
        uploaded_file = st.file_uploader(
            "Choose a file",
            type=["csv", "json", "xlsx", "xls", "txt", "pdf", "parquet"],
        )

        if not uploaded_file:
            return

        if not DataValidator.validate_file_extension(uploaded_file.name):
            st.error("❌ Invalid file type")
            return

        if not DataValidator.validate_file_size(uploaded_file):
            st.error("❌ File too large (upload limit is 1GB)")
            return

        saved_path = FileHandler.save_uploaded_file(uploaded_file)
        st.success("✅ File saved")

        df_pd, error = DataValidator.load_data(saved_path)
        if error:
            st.error(error)
            return

        valid, msg = DataValidator.validate_data(df_pd)
        if not valid:
            st.error(msg)
            return

        info = DataValidator.get_data_info(df_pd)
        c1, c2, c3 = st.columns(3)
        c1.metric("Rows", info["num_rows"])
        c2.metric("Columns", info["num_columns"])
        c3.metric("Memory (MB)", f"{info['memory_usage']:.2f}")

        st.dataframe(df_pd.head(10), use_container_width=True)

        st.session_state["current_file"] = saved_path
        st.success("✅ Dataset ready")
        return

    st.info("💡 Paste a Cloud Storage path OR a direct HTTPS link that Spark can read (downloads locally).")
    st.caption("Examples: https://.../file.parquet | https://.../file.csv | s3a://bucket/file.parquet | gs://bucket/file.csv | dbfs:/Volumes/... | /Volumes/...")

    cloud_path = st.text_input("Cloud Path", placeholder="e.g. https://.../yellow_tripdata_2023-01.parquet")
    if not cloud_path:
        return

    cloud_path = cloud_path.strip()

    if cloud_path.startswith("s3://"):
        cloud_path = "s3a://" + cloud_path[len("s3://"):]

    if not (DataValidator.is_cloud_path(cloud_path) or DataValidator.is_http_path(cloud_path)):
        st.error("❌ This doesn't look like a supported path. Use s3a://, gs://, http(s)://, dbfs:/, /Volumes/, ...")
        return

    ext = Path(cloud_path.split("?")[0]).suffix.lower()
    if ext:
        ext_clean = ext.replace(".", "")
        if ext_clean not in ALLOWED_EXTENSIONS:
            st.error(f"❌ Unsupported extension: {ext}")
            return

    if DataValidator.is_http_path(cloud_path):
        try:
            local_downloaded = DataValidator.download_http_file(cloud_path)
            st.success(f"✅ Downloaded locally: {local_downloaded}")
        except Exception as e:
            st.error(f"❌ Failed to download from URL: {e}")
            return

    st.session_state["current_file"] = cloud_path
    st.success("✅ Path saved. Go to Statistics/ML/Performance to run Spark jobs.")
    st.info(f"📁 Selected: {_display_name(cloud_path)}")


def show_statistics_page(spark):
    st.markdown('<h2 class="section-header">📊 Statistics</h2>', unsafe_allow_html=True)

    if "current_file" not in st.session_state:
        st.warning("Upload dataset first")
        return

    file_path = st.session_state["current_file"]
    st.info(f"📁 File: {_display_name(file_path)}")

    if st.button("🚀 Compute Statistics", type="primary"):
        df = DataValidator.load_spark_df(spark, file_path)
        stats = DataStatistics(spark)

        results = stats.generate_full_report(df)

        FileHandler.save_results(
            results,
            Path(_display_name(file_path)).stem + "_statistics",
            dataset_path=file_path,
        )

        st.session_state["last_stats"] = results
        display_statistics_results(results)

    elif "last_stats" in st.session_state:
        display_statistics_results(st.session_state["last_stats"])


def display_statistics_results(results):
    basic = results.get("basic_statistics", {})

    size = basic.get("dataset_size", {})
    st.markdown("### 📏 Dataset Size")
    c1, c2, c3 = st.columns(3)
    c1.metric("Rows", f"{size.get('num_rows', 0):,}")
    c2.metric("Columns", f"{size.get('num_columns', 0):,}")
    c3.metric("Total Cells", f"{size.get('total_cells', 0):,}")

    st.markdown("### 🔤 Data Types")
    dtypes = basic.get("data_types", {})
    if dtypes:
        st.dataframe(pd.DataFrame(list(dtypes.items()), columns=["Type", "Count"]), use_container_width=True)
    else:
        st.info("No data types info available.")

    st.markdown("### ❓ Missing Values")
    missing = basic.get("missing_values", {})
    if missing:
        missing_rows = []
        for col_name, info in missing.items():
            missing_rows.append(
                {
                    "Column": col_name,
                    "Missing Count": info.get("null_count", 0),
                    "Missing %": info.get("null_percentage", 0),
                }
            )
        missing_df = pd.DataFrame(missing_rows).sort_values("Missing %", ascending=False)
        missing_only = missing_df[missing_df["Missing %"] > 0]
        if not missing_only.empty:
            st.dataframe(missing_only, use_container_width=True)
        else:
            st.success("✅ No missing values!")
    else:
        st.info("No missing-values report found.")

    st.markdown("### 🔢 Numeric Statistics")
    num_stats = basic.get("numeric_statistics", {})
    if num_stats:
        rows = []
        for col_name, info in num_stats.items():
            rows.append(
                {
                    "Column": col_name,
                    "Min": info.get("min"),
                    "Max": info.get("max"),
                    "Mean": info.get("mean"),
                    "Std": info.get("std"),
                }
            )
        st.dataframe(pd.DataFrame(rows), use_container_width=True)
    else:
        st.info("No numeric statistics available (maybe no numeric columns).")

    exec_time = basic.get("execution_time_seconds", None)
    if exec_time is not None:
        st.info(f"⏱️ Execution Time: {float(exec_time):.2f}s")


def show_ml_page(spark):
    st.markdown('<h2 class="section-header">🤖 Machine Learning</h2>', unsafe_allow_html=True)

    if "current_file" not in st.session_state:
        st.warning("⚠️ Upload dataset first!")
        return

    file_path = st.session_state["current_file"]
    st.info(f"📁 File: {_display_name(file_path)}")

    try:
        df = DataValidator.load_spark_df(spark, file_path)
    except Exception as e:
        st.error(f"❌ Failed to load dataset into Spark: {e}")
        return

    numeric_cols = [c for c, t in df.dtypes if t in ["int", "bigint", "double", "float"]]
    string_cols = [c for c, t in df.dtypes if t == "string"]

    ml = MLModels(spark)

    job = st.selectbox(
        "Choose ML Job:",
        [
            "Linear Regression",
            "Random Forest Regression",
            "K-Means Clustering",
            "FP-Growth (Association Rules)",
        ],
    )

    st.divider()

    if job == "Linear Regression":
        if len(numeric_cols) < 2:
            st.warning("Need at least 2 numeric columns (1 label + 1 feature).")
            return

        label = st.selectbox("Target (Y)", numeric_cols)
        features = st.multiselect("Features (X)", [c for c in numeric_cols if c != label])

        if st.button("🚀 Train Linear Regression", type="primary"):
            if not features:
                st.error("Select at least 1 feature.")
                return
            with st.spinner("Training..."):
                res = ml.linear_regression_model(df, features, label)

            st.success("✅ Done!")
            st.subheader("Metrics")
            st.dataframe(pd.DataFrame([res["metrics"]]), use_container_width=True)

            FileHandler.save_results(res, f"ml_linear_regression_{Path(_display_name(file_path)).stem}", dataset_path=file_path)

    elif job == "Random Forest Regression":
        if len(numeric_cols) < 2:
            st.warning("Need at least 2 numeric columns (1 label + 1 feature).")
            return

        label = st.selectbox("Target (Y)", numeric_cols)
        features = st.multiselect("Features (X)", [c for c in numeric_cols if c != label])

        if st.button("🚀 Train Random Forest", type="primary"):
            if not features:
                st.error("Select at least 1 feature.")
                return
            with st.spinner("Training..."):
                res = ml.random_forest_regression(df, features, label)

            st.success("✅ Done!")
            st.subheader("Metrics")
            st.dataframe(pd.DataFrame([res["metrics"]]), use_container_width=True)

            FileHandler.save_results(res, f"ml_random_forest_{Path(_display_name(file_path)).stem}", dataset_path=file_path)

    elif job == "K-Means Clustering":
        if not numeric_cols:
            st.warning("KMeans needs numeric feature columns.")
            return

        features = st.multiselect("Features", numeric_cols, default=numeric_cols[: min(3, len(numeric_cols))])
        k = st.slider("Clusters (k)", 2, 10, 4)

        if st.button("🚀 Run K-Means", type="primary"):
            if not features:
                st.error("Select at least 1 feature.")
                return
            with st.spinner("Clustering..."):
                res = ml.kmeans_clustering(df, features, k)

            st.success("✅ Done!")
            st.subheader("Metrics")
            st.dataframe(pd.DataFrame([res["metrics"]]), use_container_width=True)

            st.subheader("Cluster Distribution")
            dist_df = pd.DataFrame(
                [{"Cluster": c, "Count": n} for c, n in res["cluster_distribution"].items()]
            ).sort_values("Cluster")
            st.dataframe(dist_df, use_container_width=True)

            st.subheader("Cluster Centers (preview)")
            st.dataframe(pd.DataFrame(res["cluster_centers"]), use_container_width=True)

            FileHandler.save_results(res, f"ml_kmeans_{Path(_display_name(file_path)).stem}", dataset_path=file_path)

    else:
        if not string_cols:
            st.warning("FP-Growth needs a string column like: 'milk,bread,eggs'")
            return

        transaction_col = st.selectbox("Transactions Column", string_cols)
        min_support = st.slider("minSupport", 0.001, 0.5, 0.01)
        min_confidence = st.slider("minConfidence", 0.01, 0.9, 0.3)

        if st.button("🚀 Run FP-Growth", type="primary"):
            with st.spinner("Running FP-Growth..."):
                res = ml.association_rules(
                    df,
                    transaction_col=transaction_col,
                    min_support=float(min_support),
                    min_confidence=float(min_confidence),
                )

            st.success("✅ Done!")
            st.subheader("Top Frequent Itemsets")
            st.dataframe(pd.DataFrame(res["top_frequent_itemsets"]), use_container_width=True)

            st.subheader("Top Association Rules")
            st.dataframe(pd.DataFrame(res["top_association_rules"]), use_container_width=True)

            FileHandler.save_results(res, f"ml_fpgrowth_{Path(_display_name(file_path)).stem}", dataset_path=file_path)


def show_performance_page(spark):
    st.markdown('<h2 class="section-header">⚡ Performance Testing</h2>', unsafe_allow_html=True)

    if "current_file" not in st.session_state:
        st.warning("⚠️ Upload dataset first")
        return

    file_path = st.session_state["current_file"]
    st.info(f"📁 File: {_display_name(file_path)}")

    # ✅ ONLY Benchmark mode (remove Run Single)
    st.markdown("### Mode")
    st.write("Benchmark 1/2/4/8 ")

    try:
        base_df = DataValidator.load_spark_df(spark, file_path)
    except Exception as e:
        st.error(f"❌ Failed to load dataset: {e}")
        return

    numeric_cols = [c for c, t in base_df.dtypes if t in ["int", "bigint", "double", "float"]]
    string_cols = [c for c, t in base_df.dtypes if t == "string"]

    if not numeric_cols and not string_cols:
        st.warning("No usable columns found.")
        return

    job = st.selectbox(
        "Choose Job",
        [
            "Linear Regression",
            "Random Forest Regression",
            "K-Means Clustering",
            "FP-Growth (Association Rules)",
            "Logistic Regression",
        ],
    )

    label = None
    features = []
    k = 4
    transaction_col = None
    min_support = 0.01
    min_confidence = 0.3

    if job in ["Linear Regression", "Random Forest Regression", "Logistic Regression"]:
        if len(numeric_cols) < 2:
            st.warning("Need at least 2 numeric columns (label + feature).")
            return
        label = st.selectbox("Target (Y)", numeric_cols)
        features = st.multiselect("Features (X)", [c for c in numeric_cols if c != label])

    elif job == "K-Means Clustering":
        if not numeric_cols:
            st.warning("KMeans needs numeric columns.")
            return
        features = st.multiselect("Features", numeric_cols, default=numeric_cols[: min(3, len(numeric_cols))])
        k = st.slider("Clusters (k)", 2, 10, 4)

    else:
        if not string_cols:
            st.warning("FP-Growth needs a string transactions column like: 'milk,bread,eggs'")
            return
        transaction_col = st.selectbox("Transactions Column", string_cols)
        min_support = st.slider("minSupport", 0.001, 0.5, 0.01)
        min_confidence = st.slider("minConfidence", 0.01, 0.9, 0.3)

    if st.button("🚀 Start Performance Test", type="primary"):
        if job in ["Linear Regression", "Random Forest Regression", "K-Means Clustering", "Logistic Regression"] and not features:
            st.error("Select at least 1 feature.")
            return

        runner_path = Path(__file__).parent / "spark_jobs" / "perf_runner.py"
        if not runner_path.exists():
            st.error("❌ Missing: spark_jobs/perf_runner.py")
            return

        # ✅ always benchmark
        cores_list = [1, 2, 4, 8]

        results = []
        progress = st.progress(0)

        for idx, cores in enumerate(cores_list):
            progress.progress(idx / len(cores_list))
            st.write(f"Running **{job}** on **local[{cores}]** ...")

            cmd = [
                sys.executable,
                str(runner_path),
                "--master", f"local[{cores}]",
                "--file", str(file_path),
                "--job", job,
            ]

            if job in ["Linear Regression", "Random Forest Regression", "Logistic Regression"]:
                cmd += ["--label", label, "--features", ",".join(features)]
            elif job == "K-Means Clustering":
                cmd += ["--features", ",".join(features), "--k", str(k)]
            else:
                cmd += [
                    "--transaction_col", transaction_col,
                    "--min_support", str(min_support),
                    "--min_confidence", str(min_confidence),
                ]

            try:
                out = subprocess.run(cmd, capture_output=True, text=True, check=True)
                lines = [ln.strip() for ln in out.stdout.splitlines() if ln.strip()]
                payload = json.loads(lines[-1])
                results.append(payload)

            except subprocess.CalledProcessError as e:
                st.error("❌ Runner failed")
                st.code(e.stderr)
                st.code(e.stdout)
                return
            except Exception as e:
                st.error(f"❌ Error parsing runner output: {e}")
                st.code(out.stdout if "out" in locals() else "")
                return

        progress.progress(1.0)
        st.success("✅ Performance test completed!")

        perf_df = pd.DataFrame(results).sort_values("cores").reset_index(drop=True)
        perf_df = perf_df.dropna(subset=["time_sec"]).reset_index(drop=True)

        if perf_df.empty:
            st.error("All runs failed (no valid timing results).")
            return

        baseline = float(perf_df.loc[0, "time_sec"])
        perf_df["speedup"] = baseline / perf_df["time_sec"]
        perf_df["efficiency_%"] = (perf_df["speedup"] / perf_df["cores"]) * 100

        table_df = perf_df[["cores", "time_sec", "speedup", "efficiency_%"]].copy()
        table_df.columns = ["Cores", "Time (s)", "Speedup", "Efficiency (%)"]
        table_df["Time (s)"] = table_df["Time (s)"].map(lambda x: f"{float(x):.4f}")
        table_df["Speedup"] = table_df["Speedup"].map(lambda x: f"{float(x):.2f}")
        table_df["Efficiency (%)"] = table_df["Efficiency (%)"].map(lambda x: f"{float(x):.1f}")

        st.subheader("📊 Results Table (Doctor Format)")
        st.dataframe(table_df, use_container_width=True)

        FileHandler.save_results(
            {
                "job": job,
                "file": _display_name(file_path),
                "results_raw": perf_df.to_dict(orient="records"),
            },
            f"performance_{job.lower().replace(' ', '_')}_{Path(_display_name(file_path)).stem}",
            dataset_path=file_path,
        )


def show_results_page():
    st.markdown('<h2 class="section-header">📁 Results History</h2>', unsafe_allow_html=True)

    files = FileHandler.get_result_files()
    if not files:
        st.info("No results yet (local history).")
        st.caption("If you used Cloud Path, results may be saved beside the dataset in cloud storage (Volumes/DBFS).")
        return

    for f in files:
        with st.expander(f["name"]):
            with open(f["path"], encoding="utf-8") as fp:
                st.json(json.load(fp))


main()
