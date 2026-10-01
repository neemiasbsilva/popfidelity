from __future__ import annotations

from . import (
    _core,
    aggregate,
    alignment,
    baselines,
    dispersion,
    io,
    metrics,
    reliability,
    structure,
    uncertainty,
)
from .cells import Cells, align, cells_by_question, common_labels
from .errors import FidelityError, SpecError
from .facets import (
    FacetFamily,
    Facets,
    FacetSpec,
    facets_from_frame,
    facets_from_respondents,
    read_facets,
)
from .pfs import (
    across_questions,
    across_replicates,
    binding_component,
    compare,
    score,
    score_cells,
    score_groups,
)
from .questions import AnswerOption, Question, read_questions
from .variants import DEFAULT, VARIANTS, Variant, variant

__version__: str = _core.version()

__all__ = [
    "DEFAULT",
    "VARIANTS",
    "AnswerOption",
    "Cells",
    "FacetFamily",
    "FacetSpec",
    "Facets",
    "FidelityError",
    "Question",
    "SpecError",
    "Variant",
    "__version__",
    "across_questions",
    "across_replicates",
    "aggregate",
    "align",
    "alignment",
    "baselines",
    "binding_component",
    "cells_by_question",
    "common_labels",
    "compare",
    "dispersion",
    "facets_from_frame",
    "facets_from_respondents",
    "io",
    "metrics",
    "read_facets",
    "read_questions",
    "reliability",
    "score",
    "score_cells",
    "score_groups",
    "structure",
    "uncertainty",
    "variant",
]
