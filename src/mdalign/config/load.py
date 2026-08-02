"""Loading tracks and profiles from YAML, and the invariant-7 comparability check.

No hydra, no omegaconf. `yaml.safe_load` into a Pydantic model, and the model is the schema.
"""

from pathlib import Path
from typing import Any

import torch
import yaml
from pydantic import TypeAdapter, ValidationError

from mdalign.config.models import ProfileConfig, TrackConfig

_TRACK_ADAPTER: TypeAdapter[TrackConfig] = TypeAdapter(TrackConfig)

# Fields that describe the experiment rather than the objective. Invariant 7 says the arms may
# differ in `objective` and `loss` and nothing else, so this is the complement of those two plus
# `name`, which tells the arms apart in reports.
COMPARABLE_FIELDS = ("text_tower", "vision_tower", "projection", "optim", "eval", "seed")


def _read_yaml(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle)
    if not isinstance(loaded, dict):
        # ValueError, not the TypeError ruff suggests: this is a malformed config file, not a caller
        # passing the wrong type, and every other config failure surfaces as ValueError.
        raise ValueError(f"{path} does not contain a YAML mapping")  # noqa: TRY004
    return loaded


def load_track(path: Path) -> TrackConfig:
    """Load and validate a track config.

    Args:
        path: Path to a track YAML under `configs/tracks/`.

    Returns:
        A `SiglipTrack` or `PredictiveTrack`, selected by the `objective` key.

    Raises:
        ValueError: If the file is not a mapping, or fails validation.
    """
    try:
        return _TRACK_ADAPTER.validate_python(_read_yaml(path))
    except ValidationError as exc:
        raise ValueError(f"{path} is not a valid track:\n{exc}") from exc


def load_profile(path: Path) -> ProfileConfig:
    """Load and validate a hardware profile.

    Args:
        path: Path to a profile YAML under `configs/profiles/`.

    Raises:
        ValueError: If the file is not a mapping, or fails validation.
    """
    try:
        return ProfileConfig.model_validate(_read_yaml(path))
    except ValidationError as exc:
        raise ValueError(f"{path} is not a valid profile:\n{exc}") from exc


def assert_comparable(first: TrackConfig, second: TrackConfig) -> None:
    """Check that two tracks differ only in their objective (invariant 7).

    The A/B comparison is the deliverable, so a learning-rate or seed difference between the arms
    does not make one arm better, it makes the comparison meaningless. Cheap enough to run at the
    top of every comparison.

    Raises:
        ValueError: If the tracks differ in any field other than `name`,
            `objective`, and `loss`.
    """
    differences = [
        f"{field}: {getattr(first, field)!r} != {getattr(second, field)!r}"
        for field in COMPARABLE_FIELDS
        if getattr(first, field) != getattr(second, field)
    ]
    if differences:
        joined = "\n  ".join(differences)
        raise ValueError(
            f"tracks {first.name!r} and {second.name!r} differ outside the objective, "
            f"which makes the arm comparison invalid (invariant 7):\n  {joined}"
        )


def resolve_device(profile: ProfileConfig) -> torch.device:
    """Return the profile's device, failing loudly if it is unavailable.

    Deliberately does not fall back: a silent CPU fallback is how a run gets reported as "trained on
    the A100 profile" with plausible-looking numbers.

    Raises:
        RuntimeError: If the requested accelerator is not available.
    """
    if profile.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"profile {profile.name!r} requests cuda, which is not available on this machine")
    if profile.device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError(f"profile {profile.name!r} requests mps, which is not available on this machine")
    return torch.device(profile.device)


def resolve_dtype(profile: ProfileConfig) -> torch.dtype:
    """Map the profile's dtype name to a torch dtype."""
    return {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}[profile.dtype]
