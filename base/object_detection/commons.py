import os
from datetime import datetime


def get_current_timestamp() -> str:
    now = datetime.now()
    return f"{now.date()}-{now.hour}-{now.minute}-{now.second}"


TIMESTAMP = get_current_timestamp()


def create_results_folder(name: str = TIMESTAMP) -> str:
    results_base_dir = "./results"
    if not os.path.exists(results_base_dir):
        os.makedirs(results_base_dir)
    results_dir = os.path.join(results_base_dir, name)
    os.makedirs(results_dir)
    return results_dir
