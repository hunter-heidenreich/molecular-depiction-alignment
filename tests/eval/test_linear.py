"""Closed-form ridge: it must recover a known linear map and stay well posed."""

import pytest
import torch

from mdalign.eval.linear import ridge_fit


class TestRidgeFit:
    def test_recovers_a_known_affine_map_at_small_alpha(self) -> None:
        generator = torch.Generator().manual_seed(0)
        x = torch.randn(500, 4, generator=generator)
        weight = torch.randn(4, 3, generator=generator)
        bias = torch.tensor([1.0, -2.0, 0.5])
        y = x @ weight + bias

        model = ridge_fit(x, y, alpha=1e-6)

        assert torch.allclose(model.predict(x), y, atol=1e-3)

    def test_intercept_is_not_shrunk(self) -> None:
        x = torch.zeros(10, 2)
        y = torch.full((10, 1), 5.0)

        model = ridge_fit(x, y, alpha=10.0)

        assert model.predict(torch.zeros(1, 2)).item() == pytest.approx(5.0)

    def test_raises_on_row_mismatch(self) -> None:
        with pytest.raises(ValueError, match=r"rows"):
            ridge_fit(torch.zeros(3, 2), torch.zeros(4, 1), alpha=1.0)

    def test_raises_on_empty_design(self) -> None:
        with pytest.raises(ValueError, match=r"empty"):
            ridge_fit(torch.zeros(0, 2), torch.zeros(0, 1), alpha=1.0)
