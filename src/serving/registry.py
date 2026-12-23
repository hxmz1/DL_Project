"""MLflow packaging: a pyfunc model in the registry, loaded back through its alias."""

from __future__ import annotations

from pathlib import Path

import mlflow

from src.serving.predictor import Predictor

MODEL_NAME = "cv-fusion"
ALIAS = "champion"


class CvFusion(mlflow.pyfunc.PythonModel):
    def load_context(self, context):
        self.predictor = Predictor(context.artifacts["bundle"])
        self.bundle = context.artifacts["bundle"]

    def predict(self, context, model_input, params=None):
        results = []
        for row in model_input.to_dict("records"):
            text = row.get("resume_text")
            result = self.predictor.predict(text if isinstance(text, str) else None,
                                            row.get("structured_features") or None)
            results.append({k: v for k, v in result.items() if not k.startswith("_")})
        return results


def register(bundle: Path, tags: dict[str, str], metrics: dict[str, float], alias: str | None = ALIAS) -> int:
    """Log the bundle as a new version of the registered model; returns the version number."""
    mlflow.set_experiment("task6_packaging")
    with mlflow.start_run(run_name="package"):
        mlflow.set_tags(tags)
        mlflow.log_metrics(metrics)
        info = mlflow.pyfunc.log_model("model", python_model=CvFusion(), artifacts={"bundle": str(bundle)},
                                       code_paths=None, registered_model_name=MODEL_NAME,
                                       pip_requirements=["torch==2.5.1", "transformers==4.45.0",
                                                         "scikit-learn==1.5.1", "pandas==2.3.3"])
    client = mlflow.MlflowClient()
    version = max(int(v.version) for v in client.search_model_versions(f"name='{MODEL_NAME}'")
                  if v.run_id == info.run_id)
    for key, value in {**tags, **{k: f"{v:.4f}" for k, v in metrics.items()}}.items():
        client.set_model_version_tag(MODEL_NAME, str(version), key, str(value))
    if alias:
        client.set_registered_model_alias(MODEL_NAME, alias, str(version))
    return version


def load(alias: str = ALIAS) -> tuple[CvFusion, dict]:
    """The model behind an alias, with what the registry knows about that version."""
    version = mlflow.MlflowClient().get_model_version_by_alias(MODEL_NAME, alias)
    model = mlflow.pyfunc.load_model(f"models:/{MODEL_NAME}@{alias}").unwrap_python_model()
    return model, {"name": MODEL_NAME, "version": int(version.version), "tags": dict(version.tags)}
