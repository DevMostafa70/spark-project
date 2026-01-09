
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
UPLOAD_DIR = DATA_DIR / "uploads"
RESULTS_DIR = DATA_DIR / "results"

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

ALLOWED_EXTENSIONS = {'csv', 'json', 'txt', 'pdf', 'xlsx', 'xls'}
MAX_FILE_SIZE = 500 * 1024 * 1024

SPARK_CONFIG = {
    'app_name': 'SalesDataProcessing',
    'master': 'local[*]',
    'executor_memory': '4g',
    'driver_memory': '4g',
    'executor_cores': 2
}

PERFORMANCE_CONFIGS = [
    {'name': '1_machine', 'executors': 1, 'cores': 1, 'memory': '2g'},
    {'name': '2_machines', 'executors': 2, 'cores': 2, 'memory': '2g'},
    {'name': '4_machines', 'executors': 4, 'cores': 2, 'memory': '2g'},
    {'name': '8_machines', 'executors': 8, 'cores': 2, 'memory': '2g'}
]

ML_PARAMS = {
    'test_size': 0.2,
    'random_state': 42,
    'kmeans_k': 5,
    'regression_max_iter': 100
}

UI_CONFIG = {
    'page_title': 'Sales Data Processing System',
    'page_icon': '📊',
    'layout': 'wide',
    'theme': 'light'
}