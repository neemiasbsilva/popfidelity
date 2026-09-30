from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Literal, cast

from . import _core

Dispersion = Literal["median", "mean"]

Adaptability = Literal["symmetric", "one_sided"]

Structure = Literal["spearman", "pearson", "kendall"]

Aggregate = Literal["geometric", "arithmetic"]

VariantSpec = tuple[str, str, str, str, bool, str, bool, int | None]


@dataclass(frozen=True, slots=True)
class Variant:
    """One specification of the score; the default is the Population Fidelity Score of da Silva et
    al. (2026).
    """

    name: str = "default"
    dispersion: Dispersion = "median"
    adaptability: Adaptability = "symmetric"
    structure: Structure = "spearman"
    clipped: bool = True
    aggregate: Aggregate = "geometric"
    weighted: bool = False
    round_pairs: int | None = None

    def spec(self) -> VariantSpec:
        """The variant as the compiled core reads it."""
        return (
            self.name,
            self.dispersion,
            self.adaptability,
            self.structure,
            self.clipped,
            self.aggregate,
            self.weighted,
            self.round_pairs,
        )

    def with_name(self, name: str) -> Variant:
        """The same specification under another name."""
        return replace(self, name=name)


def _from_spec(spec: VariantSpec) -> Variant:
    name, dispersion, adaptability, structure, clipped, aggregate, weighted, round_pairs = spec
    return Variant(
        name=name,
        dispersion=cast(Dispersion, dispersion),
        adaptability=cast(Adaptability, adaptability),
        structure=cast(Structure, structure),
        clipped=clipped,
        aggregate=cast(Aggregate, aggregate),
        weighted=weighted,
        round_pairs=round_pairs,
    )


DEFAULT = Variant()

VARIANTS: tuple[Variant, ...] = tuple(_from_spec(spec) for spec in _core.variant_catalogue())

BY_NAME: dict[str, Variant] = {variant.name: variant for variant in VARIANTS}


def variant(name: str) -> Variant:
    """A named specification of the paper's sensitivity analysis, such as `mean_dispersion`."""
    try:
        return BY_NAME[name]
    except KeyError:
        known = ", ".join(BY_NAME)
        raise ValueError(f"unknown variant {name!r}; known variants: {known}") from None
