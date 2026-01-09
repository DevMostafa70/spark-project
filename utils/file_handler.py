import os
import json
from pathlib import Path
from datetime import datetime

from utils.config import UPLOAD_DIR, RESULTS_DIR
from utils.data_validator import DataValidator


class FileHandler:
    """Handles file operations for uploads and results"""

    # -------- helpers --------
    @staticmethod
    def _timestamp() -> str:
        return datetime.now().strftime("%Y%m%d_%H%M%S")

    @staticmethod
    def _safe_stem(name: str) -> str:
        # تنظيف بسيط للاسم عشان ما يسبب مشاكل بالمسارات
        name = (name or "result").strip()
        return "".join(ch if ch.isalnum() or ch in ("_", "-", ".") else "_" for ch in name)

    @staticmethod
    def _cloud_results_dir(dataset_path: str) -> str:
        """
        Determine results directory for cloud dataset paths.
        Strategy:
        - /Volumes/.../file.parquet -> /Volumes/.../results/
        - dbfs:/Volumes/.../file.parquet -> dbfs:/Volumes/.../results/
        - s3://bucket/path/file.csv -> s3://bucket/path/results/
        - gs://bucket/path/file.csv -> gs://bucket/path/results/
        """
        p = (dataset_path or "").strip()

        # Databricks Volumes (POSIX)
        if p.startswith("/Volumes/"):
            parent = str(Path(p).parent)
            return str(Path(parent) / "results")

        # DBFS paths
        if p.startswith("dbfs:/"):
            # keep scheme, just append /results at parent "folder"
            # dbfs:/a/b/c.csv -> dbfs:/a/b/results
            parent = p.rsplit("/", 1)[0]
            return parent + "/results"

        # Generic cloud URIs (s3/gs/azure)
        # s3://bucket/a/b/file -> s3://bucket/a/b/results
        if "://" in p:
            parent = p.rsplit("/", 1)[0]
            return parent + "/results"

        # not cloud
        return ""

    @staticmethod
    def _write_json_to_target(target_path: str, payload: dict) -> None:
        """
        Write JSON to:
        - local filesystem paths
        - or dbfs:/ paths (Databricks)
        For dbfs:/ we map to /dbfs/ for actual write if available.
        """
        if target_path.startswith("dbfs:/"):
            # Databricks usually exposes DBFS mount at /dbfs/...
            local_dbfs = "/dbfs/" + target_path.replace("dbfs:/", "", 1).lstrip("/")
            Path(local_dbfs).parent.mkdir(parents=True, exist_ok=True)
            with open(local_dbfs, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=4, default=str)
            return

        # local path (including /Volumes on databricks)
        path_obj = Path(target_path)
        path_obj.parent.mkdir(parents=True, exist_ok=True)
        with open(path_obj, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=4, default=str)

    # -------- upload --------
    @staticmethod
    def save_uploaded_file(uploaded_file) -> str:
        """
        Save uploaded file to upload directory
        Returns: path to saved file
        """
        timestamp = FileHandler._timestamp()
        filename = f"{timestamp}_{uploaded_file.name}"
        file_path = UPLOAD_DIR / filename

        with open(file_path, "wb") as f:
            f.write(uploaded_file.getbuffer())

        return str(file_path)

    # -------- results --------
    @staticmethod
    def save_results(results: dict, base_filename: str, dataset_path: str | None = None) -> str:
        """
        Save processing results.
        - If dataset_path is cloud path -> try save alongside dataset in cloud results folder
        - Else -> save locally in data/results (current behavior)
        Returns: path to saved results
        """
        timestamp = FileHandler._timestamp()
        base_filename = FileHandler._safe_stem(base_filename)
        result_filename = f"{timestamp}_{base_filename}_results.json"

        # Decide target:
        cloud_target_dir = ""
        if dataset_path and DataValidator.is_cloud_path(dataset_path):
            cloud_target_dir = FileHandler._cloud_results_dir(dataset_path)

        # 1) Try cloud target if available
        if cloud_target_dir:
            cloud_result_path = cloud_target_dir.rstrip("/") + "/" + result_filename
            try:
                FileHandler._write_json_to_target(cloud_result_path, results)
                return cloud_result_path
            except Exception:
                # fallback to local results
                pass

        # 2) Local fallback (original behavior)
        result_path = RESULTS_DIR / result_filename
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        with open(result_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=4, default=str)
        return str(result_path)

    @staticmethod
    def get_uploaded_files() -> list:
        """Get list of all uploaded files (local only)"""
        if not UPLOAD_DIR.exists():
            return []

        files = []
        for file_path in UPLOAD_DIR.iterdir():
            if file_path.is_file():
                files.append(
                    {
                        "name": file_path.name,
                        "path": str(file_path),
                        "size": file_path.stat().st_size,
                        "modified": datetime.fromtimestamp(file_path.stat().st_mtime),
                    }
                )

        return sorted(files, key=lambda x: x["modified"], reverse=True)

    @staticmethod
    def get_result_files() -> list:
        """Get list of all result files (local only)"""
        if not RESULTS_DIR.exists():
            return []

        files = []
        for file_path in RESULTS_DIR.iterdir():
            if file_path.is_file() and file_path.suffix == ".json":
                files.append(
                    {
                        "name": file_path.name,
                        "path": str(file_path),
                        "size": file_path.stat().st_size,
                        "modified": datetime.fromtimestamp(file_path.stat().st_mtime),
                    }
                )

        return sorted(files, key=lambda x: x["modified"], reverse=True)

    @staticmethod
    def cleanup_old_files(days: int = 7):
        """Remove files older than specified days (local only)"""
        cutoff = datetime.now().timestamp() - (days * 24 * 60 * 60)

        for directory in [UPLOAD_DIR, RESULTS_DIR]:
            if directory.exists():
                for file_path in directory.iterdir():
                    if file_path.is_file() and file_path.stat().st_mtime < cutoff:
                        file_path.unlink()

    @staticmethod
    def get_file_size_str(size_bytes: int) -> str:
        """Convert bytes to human-readable format"""
        for unit in ["B", "KB", "MB", "GB"]:
            if size_bytes < 1024.0:
                return f"{size_bytes:.2f} {unit}"
            size_bytes /= 1024.0
        return f"{size_bytes:.2f} TB"
