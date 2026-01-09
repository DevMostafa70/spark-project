from pyspark.sql import SparkSession, DataFrame
from pyspark.sql.functions import col, mean, stddev, min as spark_min, max as spark_max
from typing import Dict, List, Optional
import time


class DataStatistics:
    """Compute descriptive statistics using Spark"""

    def __init__(self, spark: SparkSession):
        self.spark = spark

    def compute_basic_stats(
        self,
        df: DataFrame,
        unique_max_cols: int = 10,
        unique_max_distinct: int = 2000,
    ) -> Dict:
        """
        Compute basic statistics (>= 4 items):
        1) Dataset size (rows, columns, cells)
        2) Data types distribution
        3) Missing values percentage
        4) Numeric column statistics (min, max, mean, std)
        5) Unique value counts (limited to avoid long processing)
        """
        start_time = time.time()

        results: Dict = {}

        # 1) Dataset Size
        num_rows = df.count()
        num_columns = len(df.columns)
        results["dataset_size"] = {
            "num_rows": num_rows,
            "num_columns": num_columns,
            "total_cells": num_rows * num_columns,
        }

        # 2) Data Types Distribution
        dtype_counts: Dict[str, int] = {}
        for c_name, dtype in df.dtypes:
            dtype_counts[dtype] = dtype_counts.get(dtype, 0) + 1
        results["data_types"] = dtype_counts

        # 3) Missing Values Analysis (Null count + %)
        missing_stats: Dict = {}
        if num_rows == 0:
            for c_name in df.columns:
                missing_stats[c_name] = {"null_count": 0, "null_percentage": 0.0}
        else:
            for c_name in df.columns:
                null_count = df.filter(col(c_name).isNull()).count()
                missing_pct = (null_count / num_rows) * 100
                missing_stats[c_name] = {
                    "null_count": int(null_count),
                    "null_percentage": round(missing_pct, 2),
                }
        results["missing_values"] = missing_stats

        # 4) Numeric Columns Statistics
        numeric_cols = [
            c_name
            for c_name, dtype in df.dtypes
            if dtype in ["int", "bigint", "double", "float"]
        ]

        numeric_stats: Dict = {}
        for c_name in numeric_cols:
            row = (
                df.select(
                    spark_min(col(c_name)).alias("min"),
                    spark_max(col(c_name)).alias("max"),
                    mean(col(c_name)).alias("mean"),
                    stddev(col(c_name)).alias("std"),
                )
                .collect()[0]
            )
            numeric_stats[c_name] = {
                "min": float(row["min"]) if row["min"] is not None else None,
                "max": float(row["max"]) if row["max"] is not None else None,
                "mean": float(row["mean"]) if row["mean"] is not None else None,
                "std": float(row["std"]) if row["std"] is not None else None,
            }
        results["numeric_statistics"] = numeric_stats

        # 5) Unique Counts (inside basic_statistics as required by UI)
        # limit number of columns + skip columns with huge distinct (for performance)
        unique_counts: Dict = {}
        cols_to_check = df.columns[:unique_max_cols]

        for c_name in cols_to_check:
            # quick protection: if column has too many distinct values, skip
            distinct_count = df.select(c_name).distinct().count()
            if distinct_count > unique_max_distinct:
                unique_counts[c_name] = {
                    "unique_values": int(distinct_count),
                    "uniqueness_ratio": round(distinct_count / num_rows, 4) if num_rows else 0.0,
                    "skipped": True,
                    "reason": f"distinct>{unique_max_distinct}",
                }
            else:
                unique_counts[c_name] = {
                    "unique_values": int(distinct_count),
                    "uniqueness_ratio": round(distinct_count / num_rows, 4) if num_rows else 0.0,
                    "skipped": False,
                }

        results["unique_counts"] = unique_counts

        # Execution time
        results["execution_time_seconds"] = round(time.time() - start_time, 3)
        return results

    def compute_column_distributions(
        self,
        df: DataFrame,
        categorical_cols: Optional[List[str]] = None,
        top_n: int = 10,
        limit_cols: int = 5,
    ) -> Dict:
        """
        Compute top-N value distributions for categorical columns
        """
        if categorical_cols is None:
            categorical_cols = [c_name for c_name, dtype in df.dtypes if dtype == "string"]
            categorical_cols = categorical_cols[:limit_cols]

        distributions: Dict = {}
        for c_name in categorical_cols:
            rows = (
                df.groupBy(c_name)
                .count()
                .orderBy(col("count").desc())
                .limit(top_n)
                .collect()
            )
            distributions[c_name] = [
                {"value": r[c_name], "count": int(r["count"])} for r in rows
            ]

        return {"distributions": distributions}

    def compute_correlations(
        self,
        df: DataFrame,
        numeric_cols: Optional[List[str]] = None,
        limit_cols: int = 5,
    ) -> Dict:
        """
        Compute correlation matrix for numeric columns
        """
        if numeric_cols is None:
            numeric_cols = [
                c_name
                for c_name, dtype in df.dtypes
                if dtype in ["int", "bigint", "double", "float"]
            ]

        if len(numeric_cols) < 2:
            return {"correlations": {}, "message": "Need at least 2 numeric columns"}

        numeric_cols = numeric_cols[:limit_cols]

        correlations: Dict = {}
        for i, c1 in enumerate(numeric_cols):
            for c2 in numeric_cols[i + 1 :]:
                corr_value = df.stat.corr(c1, c2)
                correlations[f"{c1}_vs_{c2}"] = round(corr_value, 4) if corr_value is not None else None

        return {"correlations": correlations}

    def generate_full_report(self, df: DataFrame) -> Dict:
        """
        Generate complete statistical report
        """
        print("Computing statistics...")

        report = {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "basic_statistics": self.compute_basic_stats(df),
            "correlations": self.compute_correlations(df),
            "distributions": self.compute_column_distributions(df),
        }

        return report
