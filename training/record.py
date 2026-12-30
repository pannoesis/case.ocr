"""What every run leaves behind: runs/NAME/log.txt, settings.json and scores.jsonl. With MLFLOW_TRACKING_URI set, MLflow gets the figures too."""

import json
import os
import re

from training.config import RUNS


class Run:
    def __init__(self, name, settings):
        self.dir = f"{RUNS}/{name}"
        os.makedirs(self.dir, exist_ok=True)
        with open(f"{self.dir}/settings.json", "w") as f:
            json.dump(settings, f, indent=1, default=str)
        self.mlflow = None
        if os.environ.get("MLFLOW_TRACKING_URI"):
            import mlflow

            self.mlflow = mlflow
            mlflow.set_experiment("case-ocr")
            mlflow.start_run(run_name=name)
            mlflow.log_params({k: str(v)[:500] for k, v in settings.items()})

    def say(self, *what):
        line = " ".join(map(str, what))
        print(line, flush=True)
        with open(f"{self.dir}/log.txt", "a") as f:
            f.write(line + "\n")

    def figures(self, step, figures):
        with open(f"{self.dir}/scores.jsonl", "a") as f:
            f.write(json.dumps({"step": step, **figures}) + "\n")
        if self.mlflow:
            clean = {re.sub(r"[^\w ./-]", "_", k): float(v) for k, v in figures.items() if v is not None}
            self.mlflow.log_metrics(clean, step=step)

    def finish(self):
        if self.mlflow:
            self.mlflow.end_run()
