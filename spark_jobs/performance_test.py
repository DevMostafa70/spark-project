from pyspark.sql import SparkSession
from spark_jobs.ml_models import MLModels
from utils.config import PERFORMANCE_CONFIGS
import time
from typing import Dict, List, Any
from utils.validator import DataValidator

class PerformanceTester:
    """Test ML models with different cluster configurations"""

    def __init__(self):
        self.results: List[Dict[str, Any]] = []

    def create_spark_session(self, config: Dict[str, Any]) -> SparkSession:
        # Local mode: number of threads = executors (or workers) fallback to 1
        workers = int(config.get("workers") or config.get("executors") or 1)

        # Memory key: prefer 'memory' (as printed), fallback to 'driver_memory'
        driver_memory = config.get("memory") or config.get("driver_memory") or "2g"

        spark = (
            SparkSession.builder
            .appName(f"PerformanceTest_{config.get('name', 'Unknown')}")
            .master(f"local[{workers}]")
            .config("spark.driver.memory", driver_memory)
            .config("spark.sql.shuffle.partitions", str(workers * 2))
            .config("spark.sql.warehouse.dir", "/tmp/spark-warehouse")
            .getOrCreate()
        )

        spark.sparkContext.setLogLevel("ERROR")
        return spark

    def run_performance_test(
        self,
        data_path: str,
        ml_function,
        ml_params: Dict[str, Any]
    ) -> List[Dict[str, Any]]:
        """
        Run the same ML job with different configurations and measure performance
        """
        performance_results: List[Dict[str, Any]] = []

        for config in PERFORMANCE_CONFIGS:
            print(f"\n{'='*60}")
            print(f"Testing with configuration: {config.get('name', 'Unknown')}")
            print(
                f"Executors: {config.get('executors')}, "
                f"Cores: {config.get('cores')}, "
                f"Memory: {config.get('memory')}"
            )
            print(f"{'='*60}\n")

            spark = self.create_spark_session(config)

            try:
                # Load data
                start_load = time.time()
                df = DataValidator.load_spark_df(spark, data_path)
                load_time = time.time() - start_load

                # Run ML model
                ml_models = MLModels(spark)
                start_ml = time.time()
                result = ml_function(ml_models, df, **ml_params)
                ml_time = time.time() - start_ml

                # Store results
                performance_results.append({
                    "configuration": config.get("name", "Unknown"),
                    "num_executors": int(config.get("executors") or config.get("workers") or 1),
                    "num_cores": int(config.get("cores") or 1),
                    "memory": config.get("memory") or config.get("driver_memory") or "2g",
                    "data_load_time": round(load_time, 3),
                    "ml_execution_time": round(ml_time, 3),
                    "total_time": round(load_time + ml_time, 3),
                    "model_result": result,
                })

            except Exception as e:
                print(f"Error with config {config.get('name', 'Unknown')}: {str(e)}")
                performance_results.append({
                    "configuration": config.get("name", "Unknown"),
                    "error": str(e),
                })

            finally:
                spark.stop()
                time.sleep(2)  # Wait before starting next session

        return performance_results

    def calculate_metrics(self, results: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Calculate speedup and efficiency metrics
        """
        if not results or "error" in results[0]:
            return {"error": "No valid results to calculate metrics"}

        baseline_time = results[0]["total_time"]

        metrics: List[Dict[str, Any]] = []
        for result in results:
            if "error" in result:
                continue

            speedup = baseline_time / result["total_time"]

            # Efficiency = Speedup / Number of processors
            num_processors = int(result["num_executors"]) * int(result["num_cores"])
            efficiency = speedup / num_processors if num_processors > 0 else 0

            metrics.append({
                "configuration": result["configuration"],
                "num_machines": result["num_executors"],
                "execution_time": result["total_time"],
                "speedup": round(speedup, 3),
                "efficiency": round(efficiency * 100, 2),  # percentage
            })

        return {
            "baseline_time": baseline_time,
            "performance_metrics": metrics,
        }

    def generate_performance_report(self, results: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Generate comprehensive performance report
        """
        metrics = self.calculate_metrics(results)

        report = {
            "test_timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "configurations_tested": len(results),
            "raw_results": results,
            "performance_metrics": metrics,
            "summary": self._generate_summary(metrics),
        }
        return report

    def _generate_summary(self, metrics: Dict[str, Any]) -> Dict[str, Any]:
        """
        Generate summary of performance results
        """
        if "error" in metrics:
            return {"error": metrics["error"]}

        perf_metrics = metrics.get("performance_metrics", [])
        if not perf_metrics:
            return {"error": "No performance metrics available"}

        best_speedup = max(perf_metrics, key=lambda x: x["speedup"])
        best_efficiency = max(perf_metrics, key=lambda x: x["efficiency"])

        speedups = [m["speedup"] for m in perf_metrics]
        avg_speedup = sum(speedups) / len(speedups)

        summary = {
            "baseline_time_seconds": metrics["baseline_time"],
            "best_speedup_config": best_speedup["configuration"],
            "best_speedup_value": best_speedup["speedup"],
            "best_efficiency_config": best_efficiency["configuration"],
            "best_efficiency_value": best_efficiency["efficiency"],
            "average_speedup": round(avg_speedup, 3),
            "scalability_assessment": self._assess_scalability(perf_metrics),
        }
        return summary

    def _assess_scalability(self, metrics: List[Dict[str, Any]]) -> str:
        """
        Assess how well the system scales
        """
        if len(metrics) < 2:
            return "Insufficient data for scalability assessment"

        speedups = [m["speedup"] for m in metrics]

        if all(speedups[i] <= speedups[i + 1] for i in range(len(speedups) - 1)):
            ratio = speedups[-1] / speedups[0] if speedups[0] != 0 else 0
            if ratio > 3:
                return "Excellent scalability - near linear speedup"
            elif ratio > 2:
                return "Good scalability - significant performance improvement"
            else:
                return "Moderate scalability - some performance improvement"
        else:
            return "Poor scalability - diminishing returns with more resources"

    def print_performance_table(self, metrics: Dict[str, Any]) -> None:
        """
        Print performance results in table format
        """
        if "error" in metrics:
            print(f"Error: {metrics['error']}")
            return

        print("\n" + "=" * 80)
        print("PERFORMANCE TEST RESULTS")
        print("=" * 80)

        print(f"\n{'Configuration':<20} {'Machines':<10} {'Time (s)':<12} {'Speedup':<10} {'Efficiency':<12}")
        print("-" * 80)

        for m in metrics["performance_metrics"]:
            print(
                f"{m['configuration']:<20} {m['num_machines']:<10} "
                f"{m['execution_time']:<12.3f} {m['speedup']:<10.3f} "
                f"{m['efficiency']:<12.2f}%"
            )

        print("-" * 80)
        print(f"\nBaseline time: {metrics['baseline_time']:.3f} seconds")
        print("=" * 80)
