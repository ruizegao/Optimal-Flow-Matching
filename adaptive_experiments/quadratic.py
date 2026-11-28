"""CPU float64 quadratic potentials and their numerical analytical references."""

import math

import torch

from ofmsrc.icnn import GradNNGeneric


class QuadraticPotential(GradNNGeneric):
    def __init__(self, matrix):
        super().__init__()
        self.register_buffer("matrix", matrix)
        # The inherited freeze context requires a parameter to inspect.
        self.constant = torch.nn.Parameter(matrix.new_zeros(()), requires_grad=False)
        self.eval()

    def forward(self, z):
        return 0.5 * ((z @ self.matrix) * z).sum(dim=-1, keepdim=True) + self.constant


def make_problem(dimension, seed, potential_condition, min_curvature, rotated=True):
    """Generate a prescribed potential spectrum and a shared unit-norm right-hand side."""
    if dimension < 2 or not math.isfinite(potential_condition) or potential_condition < 1:
        raise ValueError("Require dimension >= 2 and a finite condition number >= 1")
    if not math.isfinite(min_curvature) or min_curvature <= 0:
        raise ValueError("Minimum curvature must be finite and positive")
    generator = torch.Generator(device="cpu").manual_seed(seed)
    rhs = torch.randn(dimension, generator=generator, dtype=torch.float64)
    rhs /= rhs.norm()
    spectrum = min_curvature * torch.logspace(
        0, math.log10(potential_condition), dimension, dtype=torch.float64
    )
    matrix = torch.diag(spectrum)
    if rotated and potential_condition != 1:
        basis, _ = torch.linalg.qr(torch.randn(
            (dimension, dimension), generator=generator, dtype=torch.float64
        ))
        matrix = (basis * spectrum) @ basis.T
        matrix = (matrix + matrix.T) / 2
    return QuadraticPotential(matrix), rhs


def inner_hessian(matrix, time):
    if not 0 <= time < 1:
        raise ValueError("Time must be in [0, 1) for the guaranteed positive curvature bound")
    return (1 - time) * torch.eye(len(matrix), dtype=matrix.dtype, device=matrix.device) + time * matrix


def objective(hessian, rhs, z):
    return 0.5 * (z @ hessian @ z) - rhs @ z


def reference_solution(hessian, rhs, time):
    return rhs.clone() if time == 0 else torch.linalg.solve(hessian, rhs)
