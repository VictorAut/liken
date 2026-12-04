"""Shared `.synthesize` machinery: strategy resolution and value-selection rules.

The public `strategy` argument is resolved here into a per-column rule map
shared by every backend wrapper. Backends then apply the rules with their own
native machinery; the semantics — not the mechanism — are uniform.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from liken.constants import INVALID_SYNTHESIZE_COLUMN_MSG
from liken.exceptions import InvalidArgumentValueError


if TYPE_CHECKING:
    from collections.abc import Mapping

    from liken.types import SynthesizeRule
    from liken.types import SynthesizeStrategy


def resolve_synthesize_rules(
    strategy: SynthesizeStrategy,
    columns: list[str],
    canonical_id: str,
) -> dict[str, SynthesizeRule]:
    """Expand a validated `strategy` into a per-column rule map.

    A bare directive string applies to every column; a mapping names the
    deviating columns while unnamed columns keep the default `first` rule.
    The canonical id column is the grouping key and is never a target.

    Args:
        strategy: the validated `strategy` argument (never `None`; callers
            bypass resolution to keep the default path untouched).
        columns: the dataframe's column labels.
        canonical_id: the canonical id label.

    Returns:
        A rule for every data column, in column order.

    Raises:
        InvalidArgumentValueError: if a mapping key is not a column of the
            dataframe, or is the canonical id column.
    """
    rules: dict[str, SynthesizeRule] = {}

    if isinstance(strategy, str):
        return {column: strategy for column in columns if column != canonical_id}

    named: Mapping[str, SynthesizeRule] = strategy
    for label, _rule in named.items():
        if label == canonical_id or label not in columns:
            raise InvalidArgumentValueError(INVALID_SYNTHESIZE_COLUMN_MSG.format(label))

    for column in columns:
        if column == canonical_id:
            continue
        rules[column] = named.get(column, "first")

    return rules
