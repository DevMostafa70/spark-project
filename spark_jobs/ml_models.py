from pyspark.sql import SparkSession, DataFrame
from pyspark.ml.feature import VectorAssembler, StandardScaler, StringIndexer
from pyspark.ml.regression import LinearRegression, RandomForestRegressor
from pyspark.ml.clustering import KMeans
from pyspark.ml.fpm import FPGrowth
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.evaluation import (
    RegressionEvaluator,
    ClusteringEvaluator,
    MulticlassClassificationEvaluator,
)
from pyspark.sql.functions import col
from typing import Dict, List, Tuple, Optional
import time


class MLModels:
    """Machine Learning models using Spark MLlib"""

    def __init__(self, spark: SparkSession):
        self.spark = spark

    def prepare_features(
        self,
        df: DataFrame,
        feature_cols: List[str],
        label_col: Optional[str] = None,
    ) -> Tuple[DataFrame, VectorAssembler]:
        """
        Prepare features for ML models:
        - Drop null rows in required columns (doctor requirement)
        - Index string columns in features
        - Assemble into vector "features"
        """

        # 1) drop rows that have nulls in any needed columns
        needed = list(feature_cols)
        if label_col:
            needed.append(label_col)
        df = df.na.drop(subset=needed)

        # 2) index string features (skip invalid to avoid errors)
        string_cols = [c for c, t in df.dtypes if t == "string" and c in feature_cols]

        for c in string_cols:
            indexer = StringIndexer(
                inputCol=c,
                outputCol=f"{c}_indexed",
                handleInvalid="skip",   # ✅ بدل keep
            )
            df = indexer.fit(df).transform(df)
            feature_cols = [f"{c}_indexed" if x == c else x for x in feature_cols]

        # 3) assemble (after null-drop, no VectorAssembler null error)
        assembler = VectorAssembler(
            inputCols=feature_cols,
            outputCol="features",
            handleInvalid="error",   # ✅ الدكتور بده ما يكون فيه nulls، فخليه error
        )
        df = assembler.transform(df)
        return df, assembler

    # ---------------- ML Job 1 ----------------
    def linear_regression_model(self, df: DataFrame, feature_cols: List[str], label_col: str) -> Dict:
        start_time = time.time()

        df_prepared, _ = self.prepare_features(df, feature_cols, label_col)
        train_data, test_data = df_prepared.randomSplit([0.8, 0.2], seed=42)

        lr = LinearRegression(featuresCol="features", labelCol=label_col, maxIter=100)
        model = lr.fit(train_data)

        predictions = model.transform(test_data)

        evaluator = RegressionEvaluator(labelCol=label_col, predictionCol="prediction")
        rmse = evaluator.evaluate(predictions, {evaluator.metricName: "rmse"})
        r2 = evaluator.evaluate(predictions, {evaluator.metricName: "r2"})
        mae = evaluator.evaluate(predictions, {evaluator.metricName: "mae"})

        return {
            "model_type": "Linear Regression",
            "feature_columns": feature_cols,
            "label_column": label_col,
            "metrics": {"rmse": float(rmse), "r2": float(r2), "mae": float(mae)},
            "coefficients": model.coefficients.toArray().tolist(),
            "intercept": float(model.intercept),
            "training_samples": int(train_data.count()),
            "test_samples": int(test_data.count()),
            "execution_time_seconds": round(time.time() - start_time, 3),
        }

    # ---------------- ML Job 2 ----------------
    def random_forest_regression(self, df: DataFrame, feature_cols: List[str], label_col: str) -> Dict:
        start_time = time.time()

        df_prepared, _ = self.prepare_features(df, feature_cols, label_col)
        train_data, test_data = df_prepared.randomSplit([0.8, 0.2], seed=42)

        rf = RandomForestRegressor(featuresCol="features", labelCol=label_col, numTrees=20, maxDepth=5)
        model = rf.fit(train_data)

        predictions = model.transform(test_data)

        evaluator = RegressionEvaluator(labelCol=label_col, predictionCol="prediction")
        rmse = evaluator.evaluate(predictions, {evaluator.metricName: "rmse"})
        r2 = evaluator.evaluate(predictions, {evaluator.metricName: "r2"})

        return {
            "model_type": "Random Forest Regression",
            "feature_columns": feature_cols,
            "label_column": label_col,
            "metrics": {"rmse": float(rmse), "r2": float(r2)},
            "num_trees": 20,
            "feature_importances": model.featureImportances.toArray().tolist(),
            "training_samples": int(train_data.count()),
            "test_samples": int(test_data.count()),
            "execution_time_seconds": round(time.time() - start_time, 3),
        }

    # ---------------- ML Job 3 ----------------
    def kmeans_clustering(self, df: DataFrame, feature_cols: List[str], k: int = 5) -> Dict:
        start_time = time.time()

        df_prepared, _ = self.prepare_features(df, feature_cols)

        scaler = StandardScaler(inputCol="features", outputCol="scaled_features")
        scaler_model = scaler.fit(df_prepared)
        df_scaled = scaler_model.transform(df_prepared)

        kmeans = KMeans(featuresCol="scaled_features", predictionCol="cluster", k=k, seed=42)
        model = kmeans.fit(df_scaled)
        predictions = model.transform(df_scaled)

        from pyspark.ml.evaluation import ClusteringEvaluator
        evaluator = ClusteringEvaluator(featuresCol="scaled_features", predictionCol="cluster")
        silhouette = evaluator.evaluate(predictions)

        cluster_sizes = predictions.groupBy("cluster").count().collect()
        cluster_distribution = {int(r["cluster"]): int(r["count"]) for r in cluster_sizes}
        centers = [center.tolist() for center in model.clusterCenters()]

        return {
            "model_type": "K-Means Clustering",
            "feature_columns": feature_cols,
            "num_clusters": int(k),
            "metrics": {"silhouette_score": float(silhouette)},
            "cluster_centers": centers,
            "cluster_distribution": cluster_distribution,
            "total_samples": int(predictions.count()),
            "execution_time_seconds": round(time.time() - start_time, 3),
        }

    # ---------------- ML Job 4 ----------------
    def association_rules(
        self,
        df: DataFrame,
        transaction_col: str,
        min_support: float = 0.01,
        min_confidence: float = 0.3,
    ) -> Dict:
        start_time = time.time()
        from pyspark.sql.functions import split

        # drop null transactions (doctor requirement)
        df = df.na.drop(subset=[transaction_col])

        if dict(df.dtypes).get(transaction_col) == "string":
            df_prepared = df.withColumn("items", split(col(transaction_col), ","))
        else:
            df_prepared = df.withColumnRenamed(transaction_col, "items")

        fp = FPGrowth(itemsCol="items", minSupport=float(min_support), minConfidence=float(min_confidence))
        model = fp.fit(df_prepared)

        frequent_itemsets = model.freqItemsets.collect()
        rules = model.associationRules.collect()

        freq_items_list = [{"items": r["items"], "freq": int(r["freq"])} for r in frequent_itemsets[:20]]
        rules_list = [
            {
                "antecedent": r["antecedent"],
                "consequent": r["consequent"],
                "confidence": float(r["confidence"]),
                "lift": float(r["lift"]),
            }
            for r in rules[:20]
        ]

        return {
            "model_type": "FP-Growth Association Rules",
            "min_support": float(min_support),
            "min_confidence": float(min_confidence),
            "num_frequent_itemsets": int(len(frequent_itemsets)),
            "num_association_rules": int(len(rules)),
            "top_frequent_itemsets": freq_items_list,
            "top_association_rules": rules_list,
            "total_transactions": int(df_prepared.count()),
            "execution_time_seconds": round(time.time() - start_time, 3),
        }

    def logistic_regression_model(self, df: DataFrame, feature_cols: List[str], label_col: str) -> Dict:
        start_time = time.time()

        # drop nulls first
        df = df.na.drop(subset=feature_cols + [label_col])

        if dict(df.dtypes).get(label_col) == "string":
            idx = StringIndexer(inputCol=label_col, outputCol=f"{label_col}_indexed", handleInvalid="skip")
            df = idx.fit(df).transform(df)
            label_used = f"{label_col}_indexed"
        else:
            label_used = label_col

        df_prepared, _ = self.prepare_features(df, feature_cols, label_used)
        train_data, test_data = df_prepared.randomSplit([0.8, 0.2], seed=42)

        lr = LogisticRegression(featuresCol="features", labelCol=label_used, maxIter=100)
        model = lr.fit(train_data)
        predictions = model.transform(test_data)

        acc_eval = MulticlassClassificationEvaluator(labelCol=label_used, predictionCol="prediction", metricName="accuracy")
        f1_eval = MulticlassClassificationEvaluator(labelCol=label_used, predictionCol="prediction", metricName="f1")

        return {
            "model_type": "Logistic Regression (Classification)",
            "feature_columns": feature_cols,
            "label_column": label_col,
            "label_used_in_model": label_used,
            "metrics": {"accuracy": float(acc_eval.evaluate(predictions)), "f1": float(f1_eval.evaluate(predictions))},
            "training_samples": int(train_data.count()),
            "test_samples": int(test_data.count()),
            "execution_time_seconds": round(time.time() - start_time, 3),
        }
