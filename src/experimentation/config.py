from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

from configs.conformal import (
    ResidualConformalPredictorConfig,
    TransportBasedConformalPredictorConfig,
)
from configs.datasets import real as real_dataset_configs
from configs.datasets import synthetic as dataset_configs
from configs.predictors import RandomForestPredictorConfig
from configs.predictors import rearranged_transport as rearrangement_configs
from configs.predictors import transport as predictor_configs

DatasetConfig = Annotated[
    real_dataset_configs.ATP1dDatasetConfig
    | real_dataset_configs.ATP7dDatasetConfig
    | real_dataset_configs.BioDatasetConfig
    | real_dataset_configs.BlogDatasetConfig
    | real_dataset_configs.OnlineNewsPopularityDatasetConfig
    | real_dataset_configs.QM9DatasetConfig
    | real_dataset_configs.RF1DatasetConfig
    | real_dataset_configs.RF2DatasetConfig
    | real_dataset_configs.SCM1dDatasetConfig
    | real_dataset_configs.SCM20dDatasetConfig
    | real_dataset_configs.SGEMMDatasetConfig
    | dataset_configs.BananaDatasetConfig
    | dataset_configs.BimodalGaussianDatasetConfig
    | dataset_configs.EllipticalGaussianDatasetConfig
    | dataset_configs.ExponentialGaussianConvolutionDatasetConfig
    | dataset_configs.GaussianDatasetConfig
    | dataset_configs.SinusoidalTransportDatasetConfig
    | dataset_configs.StarShapedGaussianDatasetConfig
    | dataset_configs.StudentTDatasetConfig,
    Field(discriminator="type"),
]

PredictorConfig = Annotated[
    RandomForestPredictorConfig
    | predictor_configs.ConvexPotentialFlowPredictorConfig
    | predictor_configs.FlowMatchingPredictorConfig
    | predictor_configs.NeuralOptimalTransportPredictorConfig
    | predictor_configs.NeuralSplineFlowPredictorConfig
    | predictor_configs.NormalizingFlowPredictorConfig,
    Field(discriminator="type"),
]

ConformalConfig = Annotated[
    ResidualConformalPredictorConfig
    | TransportBasedConformalPredictorConfig,
    Field(discriminator="type"),
]

RearrangementConfig = Annotated[
    rearrangement_configs.RearrangedTransportPredictorConfig
    | rearrangement_configs.AmortizedRearrangedTransportPredictorConfig,
    Field(discriminator="type"),
]


class WandbConfig(BaseModel):
    """Optional Weights & Biases experiment tracking configuration."""

    model_config = ConfigDict(extra="forbid")

    mode: Literal["disabled", "offline", "online"] = "disabled"
    project: str = Field(
        default="minimal-volume-conformal-prediction",
        min_length=1,
    )
    entity: str | None = None
    group: str | None = None
    name: str | None = None
    tags: list[str] = Field(default_factory=list)
    notes: str | None = None
    job_type: str | None = None
    log_every_n_steps: int = Field(default=20, gt=0)
    log_solver_diagnostics: bool = True


class ExperimentConfig(BaseModel):
    """Configuration for one experimental training and evaluation pipeline."""

    name: str
    seed: int = 0
    save_directory: Path = Path("experiments")

    dataset_config: DatasetConfig

    predictor_config: PredictorConfig
    trainer_config: Any = None
    predictor_checkpoint: Path | None = None

    rearrangement_config: RearrangementConfig | None = None
    rearrangement_trainer_config: Any = None
    rearrangement_checkpoint: Path | None = None
    supervised_rearrangement: bool = False

    conformal_config: ConformalConfig
    conformal_checkpoint: Path | None = None

    train_batch_size: int = Field(default=256, gt=0)
    rearrangement_train_batch_size: int | None = Field(default=None, gt=0)
    calibration_batch_size: int = Field(default=512, gt=0)
    test_batch_size: int = Field(default=512, gt=0)
    compute_volume: bool = False
    metrics_verbose: bool = True
    wandb: WandbConfig = Field(default_factory=WandbConfig)

    @property
    def run_directory(self) -> Path:
        return self.save_directory / self.name


def load_experiment_config(path: str | Path) -> ExperimentConfig:
    path = Path(path)
    with path.open("r", encoding="utf-8") as file:
        if path.suffix.lower() == ".json":
            data = json.load(file)
        elif path.suffix.lower() in {".yaml", ".yml"}:
            data = yaml.safe_load(file)
        else:
            raise ValueError("Experiment config must be JSON or YAML.")

    return ExperimentConfig.model_validate(data)
