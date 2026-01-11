# spark-project
Project Overview

This project is a cloud-based Python application built using Apache Spark / PySpark and Streamlit.
The system allows users to upload datasets and process them through multiple stages, including data validation, descriptive statistics, machine learning analytics, and performance evaluation using parallel and distributed processing.

The main goal of the project is to evaluate the impact of parallel execution by running the same workload on different numbers of workers (1, 2, 4, and 8) and measuring execution time, speedup, and efficiency.
The application is deployed and executed in a cloud-based virtual environment using GitHub Codespaces.

```ّّ
spark-project/
│
├── app.py                 # Main Streamlit application (UI)
├── requirements.txt       # Project dependencies
├── README.md              # Project description
│
├── utils/
│   ├── config.py          # Global configuration
│   ├── data_validator.py  # Data and URL validation
│   └── file_handler.py    # File upload and storage handling
│
├── spark_jobs/
│   ├── statistics.py      # Descriptive statistics jobs
│   ├── ml_models.py       # Machine learning jobs
│   ├── perf_runner.py     # Performance execution controller
│   └── performance_test.py# Speedup and efficiency calculation
│
└── .gitignore
```

# Sales Data Processing System

This project is a Cloud-Based Distributed Data Processing System built using
Apache Spark and Streamlit.

## Project Structure

- app.py  
  Main Streamlit application.

- utils/  
  Helper modules for configuration, validation, and file handling.

- spark_jobs/  
  Spark jobs for statistics, machine learning, and performance testing.

- requirements.txt

*Project Links:-

 Application Running Link (Cloud – GitHub Codespaces):
https://shiny-adventure-pjp6w6ggrvgx3rv49-8501.app.github.dev/

 GitHub Repository:
https://github.com/DevMostafa70/spark-project

Note:
The application runs on GitHub Codespaces. In some cases, the server must be actively running for the link to work. If the application does not open immediately, the server can be started from the Codespaces environment and the public port link shared.
---------------------------------------------------------------------------------------
How to Run the Project
Option 1: Run via Public Link

Open the application link.

Access the Streamlit web interface directly.

Start uploading datasets or providing HTTPS links.

Option 2: Run from GitHub Repository

Open the GitHub repository.

Click Open with Codespaces.

Install the required dependencies:pip install -r requirements.txt
Run the application:streamlit run app.py

Open the exposed port (8501) from Codespaces.
----------------------------------------------------------------------------------------------------------
*How to Use the Application:-

A welcome page explains the system functionality.

Upload a dataset:

Direct file upload for small datasets.

HTTPS link for large datasets.

Run descriptive statistics on the stored dataset.

Select and execute a machine learning or analytics job.

Run performance experiments using 1, 2, 4, and 8 workers.

View and store the results automatically.
  Python dependencies.
