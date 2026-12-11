"""Build the real cascade from trained artifacts.

Reads the baseline joblib (ml/train_baseline.py), the kNN index npz
(ml/build_index.py), the class list and optional cost metadata, then wires
SklearnStage1, the MiniLM encoder and the LlmClient into a Cascade. Missing
artifacts raise a clear error at startup: the worker must not run half-built.

Cost accounting: the LLM transport does not report per-token prices here; the
cost_usd recorded per prediction comes from the Stage3Result (currently 0.0
unless a transport sets it) and the durable budget ledger. Real token pricing
is measured in the eval job, never invented in code.
"""

import json
from pathlib import Path
from typing import Any

from ml.baseline import load_baseline
from ml.cache_budget import Budget, BudgetSettings
from ml.cascade import Cascade, SklearnStage1
from ml.embeddings import MiniLMEncoder, load_index
from ml.llm import LlmClient, LlmSettings


def build_cascade(
    model_dir: str | Path,
    classes_path: str | Path,
    llm_settings: LlmSettings | None = None,
    budget_settings: BudgetSettings | None = None,
    tau1: float = 0.9,
    tau2: float = 0.8,
    k: int = 10,
    cache_store: Any | None = None,
) -> tuple[Cascade, str]:
    """Load artifacts and return (cascade, baseline model_version).

    ``cache_store`` is the worker's Postgres-backed store; None disables the
    cache (used by the eval ablation).
    """
    model_dir = Path(model_dir)
    classes: list[str] = json.loads(Path(classes_path).read_text())
    if not classes:
        raise ValueError(f"empty class list in {classes_path}")

    artifacts = sorted(model_dir.glob("baseline-*.joblib"))
    if not artifacts:
        raise FileNotFoundError(f"no baseline artifact in {model_dir}")
    pipeline, metadata = load_baseline(artifacts[-1])
    model_version = str(metadata["model_version"])

    knn_paths = sorted(model_dir.glob("knn-*.npz"))
    if not knn_paths:
        raise FileNotFoundError(f"no kNN index in {model_dir}")
    knn, _knn_meta = load_index(knn_paths[-1])

    stage1 = SklearnStage1(pipeline, classes)
    encoder = MiniLMEncoder()
    llm = LlmClient(settings=llm_settings or LlmSettings(), classes=classes)
    budget = Budget(settings=budget_settings or BudgetSettings())

    cascade = Cascade(
        stage1=stage1,
        knn=knn,
        encoder=encoder,
        llm=llm,
        budget=budget,
        cache_store=cache_store,
        tau1=tau1,
        tau2=tau2,
        k=k,
    )
    return cascade, model_version
