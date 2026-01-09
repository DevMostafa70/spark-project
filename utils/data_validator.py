import os
import re
import hashlib
from pathlib import Path
from typing import Optional, Tuple
from urllib.parse import urlparse

import pandas as pd
import requests
from pyspark.sql import DataFrame, SparkSession

from utils.config import ALLOWED_EXTENSIONS, MAX_FILE_SIZE, CLOUD_PREFIXES


class DataValidator:
    """Validates uploaded files and data + provides robust loaders for pandas & Spark."""

    # ---------------- File validation (Upload only) ----------------
    @staticmethod
    def validate_file_extension(filename: str) -> bool:
        return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS

    @staticmethod
    def validate_file_size(file) -> bool:
        file.seek(0, os.SEEK_END)
        size = file.tell()
        file.seek(0)
        return size <= MAX_FILE_SIZE

    # ---------------- Helpers ----------------
    @staticmethod
    def is_http_path(path: str) -> bool:
        p = (path or "").strip().lower()
        return p.startswith("http://") or p.startswith("https://")

    @staticmethod
    def is_cloud_path(path: str) -> bool:
        p = (path or "").strip()
        if not p:
            return False
        return any(p.startswith(prefix) for prefix in CLOUD_PREFIXES)

    @staticmethod
    def _normalize_cloud_path(path: str) -> str:
        p = (path or "").strip()
        if p.startswith("s3://"):
            p = "s3a://" + p[len("s3://"):]
        return p

    @staticmethod
    def _safe_filename_from_url(url: str) -> str:
        u = url.split("?")[0]
        name = Path(u).name or "downloaded_file"
        name = re.sub(r"[^a-zA-Z0-9._-]", "_", name)
        return name

    @staticmethod
    def download_http_file(url: str, out_dir: str = "data/http_cache", max_mb: int = 1024) -> str:
        """
        Download HTTP/HTTPS file locally and return local path.
        - Cached by hash of URL (so repeated reads won't re-download).
        - max_mb default 1024MB (1GB) to match your upload limit style.
        """
        url = (url or "").strip()
        if not DataValidator.is_http_path(url):
            raise ValueError("Not an http(s) URL")

        Path(out_dir).mkdir(parents=True, exist_ok=True)

        # Cache filename = <hash>__<originalname>
        h = hashlib.sha1(url.encode("utf-8")).hexdigest()[:16]
        base = DataValidator._safe_filename_from_url(url)
        cached_path = Path(out_dir) / f"{h}__{base}"

        if cached_path.exists() and cached_path.stat().st_size > 0:
            return str(cached_path)

        # Stream download
        with requests.get(url, stream=True, timeout=60) as r:
            r.raise_for_status()

            # size guard (if header exists)
            cl = r.headers.get("content-length")
            if cl:
                size_bytes = int(cl)
                if size_bytes > max_mb * 1024 * 1024:
                    raise ValueError(f"Remote file too large: {size_bytes/(1024*1024):.1f}MB (limit {max_mb}MB)")

            total = 0
            with open(cached_path, "wb") as f:
                for chunk in r.iter_content(chunk_size=1024 * 1024):
                    if not chunk:
                        continue
                    total += len(chunk)
                    if total > max_mb * 1024 * 1024:
                        try:
                            cached_path.unlink(missing_ok=True)
                        except Exception:
                            pass
                        raise ValueError(f"Remote file exceeded limit {max_mb}MB أثناء التحميل")
                    f.write(chunk)

        if not cached_path.exists() or cached_path.stat().st_size == 0:
            raise ValueError("Downloaded file is empty")

        return str(cached_path)

    @staticmethod
    def _jvm_has_class(spark: SparkSession, class_name: str) -> bool:
        """
        ✅ Correct check:
        Spark loads user jars on the Spark/Context ClassLoader (not always System ClassLoader).
        So we must try ContextClassLoader first.
        """
        try:
            jvm = spark.sparkContext._jvm

            # 1) ContextClassLoader (most correct for Spark user jars)
            try:
                jvm.java.lang.Thread.currentThread().getContextClassLoader().loadClass(class_name)
                return True
            except Exception:
                pass

            # 2) Fallback: Class.forName (system / app classloader)
            try:
                jvm.java.lang.Class.forName(class_name)
                return True
            except Exception:
                return False

        except Exception:
            return False

    @staticmethod
    def cloud_supported(spark: SparkSession, path: str) -> bool:
        """
        ✅ Reliable runtime indicator:
        - Checks required filesystem class exists in Spark JVM classpath (ContextClassLoader).
        - Works for spark.jars.packages and spark.jars (local jars).
        - Does NOT require bucket access.
        """
        p = (path or "").strip()
        if not p:
            return False

        # Local-ish schemes always supported
        if p.startswith(("file://", "dbfs:/", "/Volumes/")):
            return True

        # S3 / S3A
        if p.startswith(("s3a://", "s3://", "s3n://")):
            return DataValidator._jvm_has_class(spark, "org.apache.hadoop.fs.s3a.S3AFileSystem")

        # GCS
        if p.startswith("gs://"):
            return DataValidator._jvm_has_class(spark, "com.google.cloud.hadoop.fs.gcs.GoogleHadoopFileSystem")

        return False

    # ---------------- S3A Duration Fix (24h/60s/500ms -> ms digits) ----------------
    @staticmethod
    def _duration_to_ms_digits(v: str) -> Optional[str]:
        """
        Convert '24h', '60s', '500ms', '10m', '1d' -> milliseconds (digits only).
        Return None if not matched.
        """
        if v is None:
            return None

        s = str(v).strip().lower()
        m = re.match(r"^(\d+)\s*(ms|s|m|h|d)$", s)
        if not m:
            return None

        num = int(m.group(1))
        unit = m.group(2)

        mult = {
            "ms": 1,
            "s": 1000,
            "m": 60 * 1000,
            "h": 60 * 60 * 1000,
            "d": 24 * 60 * 60 * 1000,
        }[unit]

        return str(num * mult)

    @staticmethod
    def _patch_s3a_hadoop_durations(spark: SparkSession) -> None:
        """
        Fix any fs.s3a.* Hadoop conf values that look like '24h'/'60s'/'500ms' etc.
        Some Hadoop/S3A builds parse certain keys as numbers only (digits),
        so '24h' can cause NumberFormatException.
        """
        try:
            hconf = spark.sparkContext._jsc.hadoopConfiguration()
            it = hconf.iterator()

            while it.hasNext():
                e = it.next()
                k = e.getKey()
                v = e.getValue()

                if not k:
                    continue

                k_str = str(k)
                if not k_str.startswith("fs.s3a."):
                    continue

                ms = DataValidator._duration_to_ms_digits(v)
                if ms is not None:
                    hconf.set(k_str, ms)

        except Exception:
            # Don't crash if patching fails
            pass

    @staticmethod
    def fallback_path(original_path: str) -> str:
        p = (original_path or "").strip()
        name = Path(p).name

        local_candidate = Path("data") / "uploads" / name
        if local_candidate.exists():
            return str(local_candidate)

        volumes_candidate = Path("/Volumes") / "data" / "uploads" / name
        if volumes_candidate.exists():
            return str(volumes_candidate)

        raise ValueError(
            "Cloud path detected BUT Spark does not have the required cloud filesystem connector loaded.\n"
            "This usually means: hadoop-aws (for s3a://) or gcs-connector (for gs://) is not on Spark classpath.\n\n"
            "Fallback file not found locally. Expected one of:\n"
            f"- {local_candidate}\n"
            f"- {volumes_candidate}\n\n"
            "Download the dataset and place it in one of these locations (same filename)."
        )

    @staticmethod
    def infer_ext_from_path(path: str) -> str:
        try:
            # handle http(s) url too
            if DataValidator.is_http_path(path):
                return Path(path.split("?")[0]).suffix.lower()
            return Path(path).suffix.lower()
        except Exception:
            return ""

    # ---------------- Pandas loader (preview) ----------------
    @staticmethod
    def load_data(file_path: str) -> Tuple[Optional[pd.DataFrame], Optional[str]]:
        try:
            if DataValidator.is_cloud_path(file_path) or DataValidator.is_http_path(file_path):
                return None, "Preview with pandas is available for local uploads only. Use Spark pages for cloud/URL paths."

            ext = DataValidator.infer_ext_from_path(file_path)

            if ext == ".csv":
                return pd.read_csv(file_path), None
            if ext == ".json":
                return pd.read_json(file_path), None
            if ext in [".xlsx", ".xls"]:
                return pd.read_excel(file_path), None
            if ext == ".parquet":
                return pd.read_parquet(file_path), None

            if ext == ".txt":
                try:
                    df = pd.read_csv(file_path, sep="\t")
                    if df.shape[1] >= 2:
                        return df, None
                except Exception:
                    pass

                try:
                    df = pd.read_csv(file_path)
                    if df.shape[1] >= 2:
                        return df, None
                except Exception:
                    pass

                with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                    lines = [ln.strip() for ln in f.readlines() if ln.strip()]
                return pd.DataFrame({"text": lines}), None

            if ext == ".pdf":
                try:
                    from pypdf import PdfReader
                except Exception:
                    return None, "PDF support requires package: pypdf (pip install pypdf)"

                reader = PdfReader(file_path)
                text_chunks = []
                for page in reader.pages:
                    t = (page.extract_text() or "").strip()
                    if t:
                        text_chunks.append(t)

                if not text_chunks:
                    return None, "Could not extract text from PDF (empty or scanned image PDF)."

                lines = []
                for chunk in text_chunks:
                    for ln in chunk.splitlines():
                        ln = ln.strip()
                        if ln:
                            lines.append(ln)

                return pd.DataFrame({"text": lines}), None

            return None, f"Unsupported file format: {ext}"

        except Exception as e:
            return None, f"Error loading file: {str(e)}"

    # ---------------- Data validation (Pandas preview) ----------------
    @staticmethod
    def validate_data(df: pd.DataFrame) -> Tuple[bool, Optional[str]]:
        if df is None or df.empty:
            return False, "Dataset is empty"
        if len(df.columns) < 1:
            return False, "Dataset must have at least 1 column"
        return True, None

    @staticmethod
    def get_data_info(df: pd.DataFrame) -> dict:
        return {
            "num_rows": len(df),
            "num_columns": len(df.columns),
            "column_names": df.columns.tolist(),
            "dtypes": df.dtypes.astype(str).to_dict(),
            "memory_usage": df.memory_usage(deep=True).sum() / (1024 * 1024),
            "has_nulls": df.isnull().any().any(),
        }

    # ---------------- Column normalization (Spark) ----------------
    @staticmethod
    def normalize_columns(df: DataFrame) -> DataFrame:
        for col_name in df.columns:
            clean = re.sub(r"[^a-zA-Z0-9_]", "_", col_name.strip().lower())
            clean = re.sub(r"_+", "_", clean).strip("_")
            if clean and clean != col_name:
                df = df.withColumnRenamed(col_name, clean)
        return df

    # ---------------- Spark loader (processing/ML) ----------------
    @staticmethod
    def load_spark_df(spark: SparkSession, file_path: str) -> DataFrame:
        path = (file_path or "").strip()
        if not path:
            raise ValueError("Empty file path")

        # ✅ HTTP/HTTPS: download locally first
        if DataValidator.is_http_path(path):
            path = DataValidator.download_http_file(path)

        path = DataValidator._normalize_cloud_path(path)
        is_cloud = DataValidator.is_cloud_path(path)

        # ✅ If cloud but connector not available -> fallback to local
        if is_cloud and not DataValidator.cloud_supported(spark, path):
            path = DataValidator.fallback_path(path)
            is_cloud = False

        # ✅ PATCH before any S3A reads (fix '24h'/'60s' durations)
        if path.startswith(("s3a://", "s3://", "s3n://")):
            DataValidator._patch_s3a_hadoop_durations(spark)

        ext = DataValidator.infer_ext_from_path(path)

        if ext == ".parquet":
            df = spark.read.parquet(path)
            return DataValidator.normalize_columns(df)

        if ext == ".csv":
            try:
                df = spark.read.option("header", True).option("inferSchema", True).csv(path)
            except Exception:
                df = spark.read.option("header", True).csv(path)
            return DataValidator.normalize_columns(df)

        if ext == ".json":
            df = spark.read.json(path)
            return DataValidator.normalize_columns(df)

        if ext == ".txt":
            try:
                df = spark.read.option("header", True).option("sep", "\t").csv(path)
                if len(df.columns) >= 2:
                    return DataValidator.normalize_columns(df)
            except Exception:
                pass

            try:
                df = spark.read.option("header", True).csv(path)
                if len(df.columns) >= 2:
                    return DataValidator.normalize_columns(df)
            except Exception:
                pass

            return spark.read.text(path)

        if ext == ".pdf":
            if is_cloud:
                raise ValueError("PDF on cloud path is not supported. Upload the PDF locally or use CSV/Parquet.")

            try:
                from pypdf import PdfReader
            except Exception:
                raise ValueError("PDF support requires package: pypdf (pip install pypdf)")

            reader = PdfReader(path)
            out_txt = str(Path(path).with_suffix(".extracted.txt"))

            parts = []
            for page in reader.pages:
                t = (page.extract_text() or "").strip()
                if t:
                    parts.append(t)

            if not parts:
                raise ValueError("Could not extract text from PDF (empty or scanned image PDF).")

            with open(out_txt, "w", encoding="utf-8") as f:
                f.write("\n".join(parts))

            return spark.read.text(out_txt)

        # -------- no/unknown extension --------
        try:
            df = spark.read.parquet(path)
            return DataValidator.normalize_columns(df)
        except Exception:
            pass

        try:
            df = spark.read.option("header", True).option("inferSchema", True).csv(path)
            if len(df.columns) >= 2:
                return DataValidator.normalize_columns(df)
        except Exception:
            pass

        try:
            df = spark.read.json(path)
            return DataValidator.normalize_columns(df)
        except Exception:
            pass

        try:
            return spark.read.text(path)
        except Exception as e:
            raise ValueError(f"Unsupported Spark format or unreadable path: {path}. Error: {e}")
