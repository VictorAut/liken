"""Base DataFrame wrapper defining the uniform wrapper interface across backends."""

from __future__ import annotations

from typing import TYPE_CHECKING
from typing import Any
from typing import Generic
from typing import Protocol
from typing import TypeVar


if TYPE_CHECKING:
    import pyarrow as pa

    from liken.types import Columns
    from liken.types import SynthesizeStrategy


# TYPES


D = TypeVar("D")  # dataframe


# BASE


class DF(Generic[D]):
    """Base class defining a dataframe wrapper

    Defines inheritable methods as well as some of the interface.
    """

    # Whether the wrapped dataframe lives under a distributed executor.
    # Local backends keep the base default; distributed wrappers override
    # it, so cost-heavy work can default to single-threaded there.
    distributed: bool = False

    # Label of the canonical-id column. Assigned by every subclass
    # constructor from its own parameter; the base class only declares it.
    _canonical_id: str

    def __init__(self, df: D):
        self._df: D = df

    def unwrap(self) -> D:
        return self._df

    def __getattr__(self, name: str) -> Any:
        """Delegation: use ._df without using property explicitly.

        So, the use of Self even with no attribute returns ._df attribute.
        Therefore calling Self == call Self._df. This is useful as it makes the
        API more concise in other modules.

        For example, as the Dedupe class attribute ._df is an instance of this
        class, it avoids having to do Dedupe()._df._df to access the actual
        dataframe.
        """
        return getattr(self._df, name)

    def _get_col(self, column: str) -> pa.Array:
        del column
        raise NotImplementedError

    def _get_cols(self, columns: tuple[str, ...]) -> pa.Table:
        del columns
        raise NotImplementedError

    def get_array(self, columns: Columns) -> pa.Array | pa.Table:
        """Generalise the getting of a df's column, or columns, to an array."""
        if isinstance(columns, str):
            return self._get_col(columns)
        return self._get_cols(columns)

    def get_canonical(self) -> pa.Array:
        """Convenience method"""
        return self.get_array(self._canonical_id)

    def synthesize_record(self, strategy: SynthesizeStrategy | None = None) -> D:
        raise NotImplementedError


# CANONICAL ID


class AddsCanonical(Protocol[D]):
    """Mixin protocol"""

    def _df_as_is(self, df: D) -> D: ...
    def _df_copy_id(self, df: D, source_id: str, canonical_id: str) -> D: ...
    def _df_autoincrement_id(self, df: D, canonical_id: str) -> D: ...
    def _column_labels_list(self, df: D) -> list[str]: ...


class CanonicalIdMixin(AddsCanonical):
    """Defines creation of canonical id upon wrapping a dataframe

    By default a canonical ID is an auto-incrementing numeric field, starting
    from zero.

    However, the canonical ID field can also be:
        - already present in the dataframe under the chosen label
        - copied from another "source_id" field

    In those other instances the resultant canonical id field can therefore
    also be a string field.
    """

    def _add_canonical_id(self, df, source_id: str | None, canonical_id: str):

        has_canonical: bool = canonical_id in self._column_labels_list(df)

        if has_canonical:
            return self._df_as_is(df)
        if source_id:
            # write new with source_id
            return self._df_copy_id(df, source_id, canonical_id)
        # write new auto-incrementing
        return self._df_autoincrement_id(df, canonical_id)
