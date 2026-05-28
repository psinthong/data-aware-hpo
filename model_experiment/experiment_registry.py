import importlib.util
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Type


@dataclass(frozen=True)
class ExperimentSpec:
    file_path: str
    class_name: str
    config_dir: str


MODEL_REGISTRY = {
    "tide": ExperimentSpec(
        "models/tide_experiment.py",
        "TiDEExperiment",
        "configs/tide_experiment",
    ),
    "tide_gluonts": ExperimentSpec(
        "models/tide_gluonts_experiment.py",
        "TiDEGluontsExperiment",
        "configs/tide_gluonts_experiment",
    ),
    "dlinear": ExperimentSpec(
        "models/dlinear_experiment.py",
        "DLinearExperiment",
        "configs/dlinear_experiment",
    ),
    "dlinear_gluonts": ExperimentSpec(
        "models/dlinear_gluonts_experiment.py",
        "DLinearGluontsExperiment",
        "configs/dlinear_gluonts_experiment",
    ),
    "patchtst": ExperimentSpec(
        "models/patchtst_experiment.py",
        "PatchTSTExperiment",
        "configs/patchtst_experiment",
    ),
    "patchtst_gluonts": ExperimentSpec(
        "models/patchtst_gluonts_experiment.py",
        "PatchTSTGluontsExperiment",
        "configs/patchtst_gluonts_experiment",
    ),
    "timesfm": ExperimentSpec(
        "models/timesfm_experiment.py",
        "TimesFMExperiment",
        "configs/timesfm_experiment",
    ),
    "chronos2": ExperimentSpec(
        "models/chronos2_experiment.py",
        "Chronos2Experiment",
        "configs/chronos2_experiment",
    ),
}


def _find_model_experiment_dir(file_path: Path) -> Path:
    for directory in [file_path.parent, *file_path.parents]:
        if (directory / "class_experiment.py").exists():
            return directory
    raise ImportError(
        f"Unable to locate model_experiment package root for {file_path}"
    )


def load_experiment_class(file_path: str, class_name: str) -> Type:
    module_path = Path(file_path).resolve()
    experiment_dir = _find_model_experiment_dir(module_path)
    if str(experiment_dir) not in sys.path:
        sys.path.insert(0, str(experiment_dir))

    spec = importlib.util.spec_from_file_location("experiment_module", module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load experiment module from {file_path}")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return getattr(module, class_name)
