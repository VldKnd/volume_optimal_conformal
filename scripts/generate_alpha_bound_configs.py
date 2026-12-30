"""Generate neural OT rearrangements trained on a band of coverage masses.

Each suite ``alpha_bound_{low}_{high}`` retrains the non-amortized
rearrangement of the ``10_seeds`` neural OT bases with the coverage mass of
every covariate drawn uniformly from ``[low, high]`` instead of the whole
unit interval. Everything else (base predictor, vector field, solver,
optimiser, calibration at 0.9) repeats the ``neural_ot_rearranged_l2`` runs
collected in ``benchmark/results/all_cp_benchmark``, which loaded their bases
from ``benchmark/results/10_seeds`` as well.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import yaml

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
CONFIGURATION_ROOT = REPOSITORY_ROOT / "benchmark/configurations"

BASE_SUITE = "10_seeds"
BASE_METHOD = "neural_ot_l2"
METHOD = "neural_ot_rearranged_l2"
SEEDS = range(10)

COVERAGE_MASS_RANGES: tuple[tuple[float, float], ...] = (
    (0.85, 0.95),
    (0.75, 0.95),
    (0.5, 0.95),
)

DATASETS: dict[str, dict[str, Any]] = {
    "bio": {
        "file_path": "data/bio/CASP.csv",
        "x_dim": 8,
        "y_dim": 2,
        "train_batch_size": 4_096,
        "rearrangement_train_batch_size": 512,
    },
    "blog": {
        "file_path": "data/blog/blogData_train.csv",
        "x_dim": 279,
        "y_dim": 2,
        "train_batch_size": 4_096,
        "rearrangement_train_batch_size": 512,
    },
    "onp": {
        "file_path": "data/onp/OnlineNewsPopularity.csv",
        "x_dim": 29,
        "y_dim": 8,
        "train_batch_size": 4_096,
        "rearrangement_train_batch_size": 512,
    },
    "qm9": {
        "file_path": "data/qm9/qm9_mbtr_100.npz",
        "raw_root": "data/qm9/pyg",
        "x_dim": 100,
        "y_dim": 4,
        "train_batch_size": 4_096,
        "rearrangement_train_batch_size": 512,
    },
    "scm20d": {
        "file_path": "data/scm20d/file1730492b4408.arff",
        "x_dim": 61,
        "y_dim": 16,
        "train_batch_size": 256,
        "rearrangement_train_batch_size": 256,
    },
}

YAML_BLOCKS = (
    ("name", "seed", "save_directory"),
    ("dataset_config", ),
    ("predictor_config", "predictor_checkpoint"),
    ("trainer_config", ),
    ("rearrangement_config", ),
    ("rearrangement_trainer_config", ),
    ("supervised_rearrangement", ),
    ("conformal_config", ),
    (
        "train_batch_size",
        "rearrangement_train_batch_size",
        "calibration_batch_size",
        "test_batch_size",
        "compute_volume",
        "metrics_verbose",
    ),
    ("wandb", ),
)


class IndentedSafeDumper(yaml.SafeDumper):
    """Indent sequence items beneath their mapping key."""

    def increase_indent(self, flow: bool = False, indentless: bool = False):
        return super().increase_indent(flow, False)


def dump_config(config: dict[str, Any]) -> str:
    """Render top-level configuration sections as separated YAML blocks."""
    blocks = []
    written_keys: set[str] = set()
    for keys in YAML_BLOCKS:
        block = {key: config[key] for key in keys if key in config}
        if block:
            blocks.append(
                yaml.dump(
                    block,
                    Dumper=IndentedSafeDumper,
                    sort_keys=False,
                    default_flow_style=False,
                ).rstrip()
            )
            written_keys.update(block)

    unexpected_keys = set(config) - written_keys
    if unexpected_keys:
        raise ValueError(
            "Configuration keys are missing from YAML_BLOCKS: "
            f"{sorted(unexpected_keys)}"
        )
    return "\n\n".join(blocks) + "\n"


def suite_name(coverage_mass_range: tuple[float, float]) -> str:
    """Folder, results and W&B prefix of one coverage mass band."""
    low, high = coverage_mass_range
    return f"alpha_bound_{low:g}_{high:g}"


def make_config(
    *,
    dataset: str,
    coverage_mass_range: tuple[float, float],
    seed: int,
) -> dict[str, Any]:
    """Build one band-trained neural OT rearrangement configuration."""
    if dataset not in DATASETS:
        raise ValueError(f"Unsupported dataset: {dataset!r}.")
    if coverage_mass_range not in COVERAGE_MASS_RANGES:
        raise ValueError(
            f"Unsupported coverage mass range: {coverage_mass_range!r}."
        )
    if seed not in SEEDS:
        raise ValueError(f"Seed must be between 0 and 9, got {seed}.")

    spec = DATASETS[dataset]
    suite = suite_name(coverage_mass_range)
    low, high = coverage_mass_range
    return {
        "name": f"seed_{seed:02d}",
        "seed": seed,
        "save_directory": f"benchmark/results/{suite}/{dataset}/{METHOD}",
        "dataset_config": {
            "type": dataset,
            "file_path": spec["file_path"],
            **({
                "raw_root": spec["raw_root"]
            } if "raw_root" in spec else {}),
            "x_dim": spec["x_dim"],
            "y_dim": spec["y_dim"],
            "train_fraction": 0.6,
            "calibration_fraction": 0.2,
            "test_fraction": 0.2,
            "seed": seed,
            "device": "cuda",
            "dtype": "float32",
        },
        "predictor_config": {
            "type": "neural_optimal_transport",
            "x_dim": spec["x_dim"],
            "y_dim": spec["y_dim"],
            "hidden_dim": 64,
            "num_hidden_layers": 8,
            "potential_type": "u",
            "c_transform_lr": 1.0,
            "c_transform_max_iter": 1_000,
            "seed": seed,
            "device": "cuda",
            "dtype": "float32",
        },
        "predictor_checkpoint": (
            f"benchmark/results/{BASE_SUITE}/{dataset}/{BASE_METHOD}/"
            f"seed_{seed:02d}/base/predictor.pt"
        ),
        "trainer_config": {
            "epochs": 250,
            "learning_rate": 0.001,
            "weight_decay": 0.0001,
            "grad_clip_norm": 20.0 if spec["y_dim"] == 16 else 10.0,
            "use_cosine_scheduler": True,
            "verbose": True,
            "warmup_iterations": 50,
        },
        "rearrangement_config": {
            "type": "rearranged_transport",
            "x_dim": spec["x_dim"],
            "y_dim": spec["y_dim"],
            "hidden_dimension": 256,
            "number_of_hidden_layers": 1,
            "time_dependent": True,
            "vector_field_implementation": "sparse",
            "activation": "silu",
            "use_adjoint": False,
            "method": "dopri5",
            "rtol": 1.0e-5,
            "atol": 1.0e-6,
            "number_of_steps": None,
            "seed": seed,
            "device": "cuda",
            "dtype": "float32",
        },
        "rearrangement_trainer_config": {
            "epochs": 100,
            "mc_samples_per_x": 32,
            "train_transport_map": False,
            "coverage_mass_range": [low, high],
            "learning_rate": 0.001,
            "weight_decay": 0.0001,
            "grad_clip_norm": 1.0,
            "use_cosine_scheduler": True,
            "verbose": True,
        },
        "supervised_rearrangement": False,
        "conformal_config": {
            "type": "transport_based",
            "coverage_mass": 0.9,
            "calibrator": {
                "type": "norm",
                "p": 2.0
            },
            "volume_mc_samples": 1_000,
            "volume_batch_size": 1_024,
            "volume_n_neighbors": 100,
            "volume_seed": seed,
        },
        "train_batch_size": spec["train_batch_size"],
        "rearrangement_train_batch_size": spec["rearrangement_train_batch_size"],
        "calibration_batch_size": 512,
        "test_batch_size": 512,
        "compute_volume": True,
        "metrics_verbose": True,
        "wandb": {
            "mode": "online",
            "project": "minimal-volume-conformal-prediction",
            "entity": None,
            "group": f"{suite}/{dataset}/{METHOD}",
            "name": f"{METHOD}_seed_{seed:02d}",
            "tags": [
                dataset,
                suite,
                "alpha-bound",
                "transport",
                "neural-ot",
                "l2",
                "rearranged",
                "non-amortized",
                "sparse",
                "dopri5",
            ],
            "job_type": METHOD,
            "log_every_n_steps": 20,
            "log_solver_diagnostics": True,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=DATASETS)
    arguments = parser.parse_args()
    datasets = (
        (arguments.dataset, ) if arguments.dataset is not None else tuple(DATASETS)
    )

    count = 0
    for coverage_mass_range in COVERAGE_MASS_RANGES:
        suite = suite_name(coverage_mass_range)
        for dataset in datasets:
            directory = CONFIGURATION_ROOT / suite / dataset / METHOD
            directory.mkdir(parents=True, exist_ok=True)
            for seed in SEEDS:
                path = directory / f"seed_{seed:02d}.yaml"
                path.write_text(
                    dump_config(
                        make_config(
                            dataset=dataset,
                            coverage_mass_range=coverage_mass_range,
                            seed=seed,
                        )
                    ),
                    encoding="utf-8",
                )
                count += 1

    print(f"Generated {count} alpha_bound configurations.")


if __name__ == "__main__":
    main()
