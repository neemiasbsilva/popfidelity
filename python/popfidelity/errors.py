from __future__ import annotations

from ._core import FidelityError

__all__ = ["FidelityError", "SpecError"]


class SpecError(ValueError):
    """A questions, facets or elicitation specification that cannot be used as written."""
