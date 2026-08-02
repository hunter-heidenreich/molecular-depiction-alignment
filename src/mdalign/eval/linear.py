"""Closed-form ridge regression, the shared primitive under the linear baselines.

A linear read-out fit in closed form is the right tool three times here: the
trivial-image-statistics floor, the linear probe from an embedding to a property, and the ridge
ceiling quoted for the alignment head. One implementation, so those numbers are produced the same
way.

Ridge rather than plain least squares because the feature matrices here are wide and often collinear
(frozen features, or three hand-built image statistics), and an unregularized solve is then
ill-conditioned. The penalty also makes the solution unique, which a bare `lstsq` on rank-deficient
input does not guarantee.
"""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class RidgeModel:
    """A fitted ridge map `x -> x @ weight + bias`."""

    weight: torch.Tensor
    bias: torch.Tensor

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the map to a `(n, in_dim)` input, returning `(n, out_dim)`."""
        return x @ self.weight + self.bias


def ridge_fit(x: torch.Tensor, y: torch.Tensor, alpha: float) -> RidgeModel:
    """Fit ridge regression in closed form, with an unpenalized intercept.

    Solves `min_W ||Xc W - Yc||^2 + alpha ||W||^2` on column-centered inputs, so the intercept is
    not shrunk toward zero. The penalty is on the weights only, which is the standard ridge
    convention and the one the quoted ceilings use.

    Args:
        x: A `(n, in_dim)` feature matrix.
        y: A `(n, out_dim)` target matrix.
        alpha: Ridge penalty. Must be positive for the solve to be well posed on
            collinear features.

    Raises:
        ValueError: If `x` and `y` disagree on `n`, or `x` has no rows.
    """
    if x.shape[0] != y.shape[0]:
        raise ValueError(f"x has {x.shape[0]} rows, y has {y.shape[0]}")
    if x.shape[0] == 0:
        raise ValueError("cannot fit ridge on an empty design matrix")

    x = x.double()
    y = y.double()
    x_mean = x.mean(0)
    y_mean = y.mean(0)
    xc = x - x_mean
    yc = y - y_mean

    gram = xc.T @ xc + alpha * torch.eye(xc.shape[1], dtype=xc.dtype)
    weight = torch.linalg.solve(gram, xc.T @ yc)
    bias = y_mean - x_mean @ weight
    return RidgeModel(weight=weight.float(), bias=bias.float())
