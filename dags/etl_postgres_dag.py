import sys
sys.path.append("/app/src")  

from airflow import DAG
from airflow.operators.python import PythonOperator
from datetime import datetime, timedelta
from etl import run_etl 

default_args = {
    "owner": "airflow",
    "retries": 1,
    "retry_delay": timedelta(minutes=5)
}

with DAG(
    dag_id="etl_postgres_dag",
    default_args=default_args,
    schedule_interval="@daily",
    start_date=datetime(2024, 1, 1),
    catchup=False,
    tags=["ETL"]
) as dag:

    run_etl_task = PythonOperator(
        task_id="run_etl_task",
        python_callable=run_etl
    )
