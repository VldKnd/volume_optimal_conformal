# src/configs/datasets/synthetic/exponential_gaussian_convolution.py

from typing import Literal

from pydantic import BaseModel, Field


class ExponentialGaussianConvolutionDatasetConfig(BaseModel):
    """Configuration for unit exponentials convolved with Gaussian noise."""

    type: Literal["exponential_gaussian_convolution"
                  ] = "exponential_gaussian_convolution"

    n_train: int = Field(default=10_000, gt=0)
    n_calibration: int = Field(default=2_000, ge=0)
    n_test: int = Field(default=2_000, ge=0)

    # A single zero-valued dummy condition preserves the conditional pipeline API.
    x_dim: Literal[1] = 1
    y_dim: int = Field(default=2, gt=0)

    noise_std: float = Field(
        default=0.0,
        ge=0.0,
        allow_inf_nan=False,
        description=(
            "Standard deviation of the Gaussian noise added to every "
            "coordinate; zero gives the pure exponential law."
        ),
    )

    seed: int = 0
    device: str = "cpu"
    dtype: str = "float32"
