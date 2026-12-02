"""Define custom dedupers"""

from collections import Counter
from collections.abc import Callable
from collections.abc import Iterable
from collections.abc import Iterator
from functools import wraps
from typing import Any
from typing import TypeAlias
from typing import TypeVar
from typing import final

import pyarrow as pa
from typing_extensions import override

from liken.constants import INVALID_EMPTY_COLUMNS_MSG
from liken.core.deduper import ThresholdDeduper
from liken.core.registries import dedupers_registry
from liken.exceptions import InvalidArgumentTypeError
from liken.exceptions import InvalidArgumentValueError
from liken.types import SimilarPairIndices as SimilarPairIndices
from liken.validations import require_type


__all__ = [
    "T",
    "PairGenerator",
    "CustomRecords",
    "SimilarPairIndices",
    "register",
]


# TYPES:


T = TypeVar("T")

PairGenerator: TypeAlias = Callable[[T], Iterable[SimilarPairIndices]]
"""A custom fn: input is the records of the declared column(s) (single:
a flat list of scalars; compound: a `CustomRecords` list), return is an
iterable of similar-pair indices. The TypeVar is inferred per call
site, so a fn annotated with a narrower input type (e.g. `list[str]`,
`CustomRecords`) type-checks when passed to `register` without a
suppression comment.
"""
CustomRecords: TypeAlias = list[dict[str, Any]]
"""Records handed to a custom deduper over a compound column.

One dict per DataFrame row, in row order. Keys are the declared column
labels; their order follows the declared tuple order.
"""

SimilarPairIndices: TypeAlias = SimilarPairIndices
"""One pair of similar record indices, as yielded by a custom fn.

Re-exported from `liken.types`: the custom-fn contract's two annotation
ends (`CustomRecords` received, `SimilarPairIndices` yielded) share one
public module, and the definition keeps a single source.
"""


# CUSTOM:


@final
class _Custom(ThresholdDeduper):
    """
    Inherits from Threshold Dedupers for a generalised approach.

    Overrides _gen_similarity_pairs to accept a custom callable, which albeit
    this class being derived from the ThresholdDeduper class, can nevertheless
    be implemented such that it produces predicate results.
    """

    def __init__(
        self,
        pair_fn: PairGenerator,
        /,
        *args,
        **kwargs,
    ):
        super().__init__(
            *args,
            pair_fn=pair_fn,
            **kwargs,
        )
        self._pair_fn = pair_fn
        self._args = args
        self._kwargs = kwargs

    @override
    def validate(self, columns) -> None:
        """Validate the column specification for single or compound use.

        A custom deduper accepts a single column label or a tuple of
        column labels of any arity of 1 or more. Every member of a
        tuple must be a column label string, and labels cannot repeat.

        Args:
            columns: the declared column label(s).

        Raises:
            InvalidArgumentTypeError: if `columns` is neither a `str`
                nor a tuple whose members are all `str`.
            InvalidArgumentValueError: if `columns` is an empty tuple
                or a tuple with repeated labels.
        """
        require_type("columns", columns, (str, tuple))
        if isinstance(columns, tuple):
            if not columns:
                raise InvalidArgumentValueError(INVALID_EMPTY_COLUMNS_MSG)
            for label in columns:
                if not isinstance(label, str):
                    raise InvalidArgumentTypeError(
                        f"`columns` members must be of type 'str', got '{type(label).__name__}'"
                    )
            for label, count in Counter(columns).items():
                if count > 1:
                    raise InvalidArgumentValueError(f"columns labels cannot be repeated. Repeated labels: '{label}'")

    @override
    def _gen_similarity_pairs(self, array: pa.Array | pa.Table) -> Iterator[SimilarPairIndices]:
        """Materialise the declared column(s) and delegate to the custom fn.

        A compound column arrives as a `pa.Table`; `to_pylist()` yields
        the record contract: one dict per row, keyed by the declared
        column labels. A single column arrives as a `pa.Array` and
        yields a flat list of scalars.
        """
        values: list = array.to_pylist()
        yield from self._pair_fn(values, *self._args, **self._kwargs)

    def __str__(self):
        return self.__repr__()


def register(f: PairGenerator[T]) -> Callable[..., _Custom]:
    """Register a custom function as a deduper.

    Custom functions can be registered for use as dedupers recognised by the
    ``Dedupe`` class. Use ``register`` as a decorator around the custom callable.

    The custom callable must accept one positional argument, ``array``, the
    records of the declared column(s), in DataFrame row order:

    - a single column declares ``array`` as a flat ``list`` of scalars;
    - a compound column declares ``array`` as a ``CustomRecords`` list:
      one ``dict`` per row, keys equal to the declared column labels,
      in declared tuple order.

    The concrete column(s) backing the array are resolved only when the
    deduper is applied. Columns are declared through the Dict API or the
    Pipeline API (``lk.col(...)``).

    The expected function signature is:

        function(array, **kwargs)

    Args:
        f: A custom callable that returns integer pairs of indices identifying
            similar pairs in an array. Accepted callables are functions or
            generators, where generators are preferred.

    Returns:
        Callable

    Raises:
        InvalidArgumentTypeError: if the registered object is not callable or
            has no inspectable signature, or if the declared ``columns``
            specification is malformed at apply time.
        TypeError: If any positional arguments are used when calling the
            registered deduper.

    Example:
        Registering a custom deduper

            import liken as lk

            @lk.custom.register
            def custom_deduper(array, **kwargs):
                # your code here
                yield ...

            df = (
                lk.dedupe(df)
                .apply({"address": custom_deduper(**kwargs)})
                .drop_duplicates()
            )

        E.g. the following Custom exact string-length deduplication deduper:

            @lk.custom.register
            def eq_str_len(array):
                n = len(array)
                for i in range(n):
                    for j in range(i + 1, n):
                        if len(array[i]) == len(array[j]):
                            yield i, j

        Applying the deduper:

            df = (
                lk.dedupe(df)
                .apply(lk.pipeline().step(lk.col("address").eq_str_len())) # array arg implicitly passed
                .drop_duplicates()
            )

        Before:

            +------+-----------+
            | id   | address   |
            +------+-----------+
            |  1   | london    |
            |  2   | paris     |
            |  3   | tokyo     |
            +------+-----------+

        "tokyo" and "paris" have the same length, so reduced:

            +------+-----------+
            | id   | address   |
            +------+-----------+
            |  1   | london    |
            |  2   | paris     |
            +------+-----------+

        Keyword-only enforcement:

            Deduper(df).apply(my_func(is_upper_caps=True))  # OK
            Deduper(df).apply(my_func(True))                # Raises TypeError
    """

    if not callable(f):
        raise InvalidArgumentTypeError(f"`f` must be callable, got '{type(f).__name__}'")

    f_name = getattr(f, "__name__", type(f).__name__)

    @wraps(f)
    def wrapper(*args: Any, **kwargs: Any) -> _Custom:
        if args:
            raise TypeError(f"{f_name} must be called with keyword arguments only")
        return _Custom(f, **kwargs)

    # Add to registry
    dedupers_registry.register(f"{f.__name__}", func=wrapper)

    return wrapper
