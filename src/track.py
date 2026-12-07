"""MLflow (./mlruns) + TensorBoard (./tb) tracking helpers."""
import os
from pathlib import Path

from .common import ROOT

MLRUNS = ROOT / "mlruns"
TB = ROOT / "tb"


def _mlflow(experiment):
    import mlflow
    mlflow.set_tracking_uri(f"file:{MLRUNS}")
    mlflow.set_experiment(experiment)
    return mlflow


def log_eval(name, cfg, summary, run_dir, tags=None, experiment="q2r-eval"):
    mlflow = _mlflow(experiment)
    with mlflow.start_run(run_name=name):
        mlflow.set_tags({"run_dir": str(run_dir), **(tags or {})})
        mlflow.log_params({k: str(v)[:250] for k, v in cfg.items()})
        mlflow.log_metrics({k.replace("@", "_at_"): v for k, v in summary.items()
                            if isinstance(v, (int, float)) and v == v})
        for f in ("metrics.json", "gen_config.json", "records.csv"):
            p = Path(run_dir) / f
            if p.exists():
                mlflow.log_artifact(str(p))


class TrainLogger:
    """Logs scalars to both TensorBoard and MLflow."""

    def __init__(self, name, params, experiment="q2r-train"):
        from torch.utils.tensorboard import SummaryWriter
        self.tb = SummaryWriter(str(TB / name))
        self.mlflow = _mlflow(experiment)
        self.run = self.mlflow.start_run(run_name=name)
        self.mlflow.log_params({k: str(v)[:250] for k, v in params.items()})

    def log(self, metrics, step):
        for k, v in metrics.items():
            if v is None or v != v:
                continue
            self.tb.add_scalar(k, v, step)
        self.mlflow.log_metrics({k.replace("@", "_at_"): float(v) for k, v in metrics.items()
                                 if v is not None and v == v}, step=step)

    def close(self):
        self.tb.close()
        self.mlflow.end_run()
