"""GP with an additive RBF + linear kernel, used as the surrogate model in SAL."""

from collections.abc import Sequence
from math import log, sqrt
from typing import Optional

import torch
from botorch.models import SingleTaskGP
from botorch.models.transforms import Normalize, Standardize
from gpytorch.constraints.constraints import GreaterThan
from gpytorch.kernels import LinearKernel, MaternKernel, RBFKernel
from gpytorch.means import ConstantMean
from gpytorch.priors.torch_priors import LogNormalPrior

SQRT2 = sqrt(2)
SQRT3 = sqrt(3)

# Copied from BoTorch (botorch/models/utils/gpytorch_modules.py):
# https://github.com/pytorch/botorch/blob/main/botorch/models/utils/gpytorch_modules.py
# Copyright (c) Meta Platforms, Inc. and affiliates. Licensed under the MIT License.
def get_covar_module_with_dim_scaled_prior(
    ard_num_dims: int,
    batch_shape: torch.Size | None = None,
    use_rbf_kernel: bool = True,
    active_dims: Sequence[int] | None = None,
) -> MaternKernel | RBFKernel:
    """Returns an RBF or Matern kernel with priors
    from  [Hvarfner2024vanilla]_.

    Args:
        ard_num_dims: Number of feature dimensions for ARD.
        batch_shape: Batch shape for the covariance module.
        use_rbf_kernel: Whether to use an RBF kernel. If False, uses a Matern kernel.
        active_dims: The set of input dimensions to compute the covariances on.
            By default, the covariance is computed using the full input tensor.
            Set this if you'd like to ignore certain dimensions.

    Returns:
        A Kernel constructed according to the given arguments. The prior is constrained
        to have lengthscales larger than 0.025 for numerical stability.
    """
    base_class = RBFKernel if use_rbf_kernel else MaternKernel
    lengthscale_prior = LogNormalPrior(loc=SQRT2 + log(ard_num_dims) * 0.5, scale=SQRT3)
    base_kernel = base_class(
        ard_num_dims=ard_num_dims,
        batch_shape=batch_shape,
        lengthscale_prior=lengthscale_prior,
        lengthscale_constraint=GreaterThan(
            2.5e-2, transform=None, initial_value=lengthscale_prior.mode
        ),
        active_dims=active_dims,
    )
    return base_kernel

class CustomGP(SingleTaskGP):
    """SingleTaskGP with covariance RBF (dimension-scaled priors) + Linear, and a constant mean."""

    def __init__(
        self,
        train_X: torch.Tensor,
        train_Y: torch.Tensor,
        train_Yvar: Optional[torch.Tensor] = None,
        input_transform: Optional[Normalize] = None,
        outcome_transform: Optional[Standardize] = None,
    ):
        rbf_kernel = get_covar_module_with_dim_scaled_prior(
            ard_num_dims=train_X.shape[-1],
            batch_shape=train_X.shape[:-2],
            use_rbf_kernel=True,
        )
        linear_kernel = LinearKernel(ard_num_dims=train_X.shape[-1])
        covar_module = rbf_kernel + linear_kernel
        mean_module = ConstantMean(batch_shape=train_X.shape[:-2])

        super().__init__(
            train_X=train_X,
            train_Y=train_Y,
            train_Yvar=train_Yvar,
            covar_module=covar_module,
            mean_module=mean_module,
            input_transform=input_transform,
            outcome_transform=outcome_transform,
        )

