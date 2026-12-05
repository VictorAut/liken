---
title: Representative Records
---

A *representative* record is a synthesized from all records belonging to a cluster of records, after canonicalization with `.canonicalize`. There are various available mechanisms to create such a representative record.

## Synthesizing Representative Records

A canonical record can be linked to several child records. Use `.synthesize` to create a new record per canonical cluster, coalescing the values of the cluster's child records:

```python
import liken as lk

result = (
    lk.dedupe(df)
    .apply(lk.fuzzy(threshold=0.85))
    .canonicalize(
        "email",
        keep="first",
        source_id="uid",
    )
)

synthetic_records = result.synthesize()
```

`synthesize` returns a new DataFrame with *exactly one record per canonical cluster*. For each column, the synthetic value is the *first non-missing* value among the cluster's records, in row order.

!!! note
    The canonicalized DataFrame itself keeps all child records, unchanged, and can still be retrieved with [`.collect()`](../reference/liken.md#liken.Dedupe.collect).


Take the following example, `df`, that can be canonicalized on the email attribute (identical emails `x@y.io`). *First non-missing* means the first *non-missing* value after canonicalizing *and* synthesizing a representative record:

<!-- vale Vale.Spelling = NO -->

  uid   |  address  |  email
--------|-----------|----------
  b001  |   None    |  x@y.io
  b002  |   oslo    |  x@y.io

/// caption
///

<!-- vale Vale.Spelling = YES -->

```python
import liken as lk

result = (
    lk.dedupe(df)
    .apply(lk.exact())
    .canonicalize("email", source_id="uid")
)

result.synthesize()
print(result)
```

<!-- vale Vale.Spelling = NO -->

 canonical_id  |  uid   |  address  |  email
---------------|--------|-----------|----------
      b001     |  b001  |   oslo    |  x@y.io

/// caption
`result` data frame: b001's address is missing, so the synthetic record takes `b002`'s.
///

<!-- vale Vale.Spelling = YES -->

## Choosing From Each Attribute's Value

By default every attribute takes the first non-missing value. The
`strategy` argument can be augmented to pick differently, using directives:

```python
result.synthesize(strategy="consensus")
```

Or, provide a mapping of column labels to directives (with unnamed in the mapping keeping the default `first`):

```python
result.synthesize(strategy={"price": "max", "name": "consensus"})
```

!!! note
    **All** directives skip missing values implicitly. As such, the `first` value is actually the *first* non-missing value.

| directive    | value chosen                                                                                        |
| ------------ | --------------------------------------------------------------------------------------------------- |
| `first`      | the first non-missing value in row order (default operation)                                        |
| `last`       | the last non-missing value in row order                                                             |
| `min`  | the smallest non-missing value; numeric and temporal columns only |
| ``max`  | the smallest non-missing value; numeric and temporal columns only |
| `consensus`  | the value agreed by the most records; a tie breaks to the earliest occurrence among the most frequent. For numeric values this is the *mode*. |
| `unanimous`  | the value only when all non-missing values agree, else missing                                       |
| a callable   | whatever the callable returns for the column's non-missing values                                    |

Worked examples. This frame has one cluster of three records (`a@x.io`),
one of two (`b@y.io`) and a singleton:

```python
import pandas as pd
import liken as lk

df = pd.DataFrame({
    "uid": ["a", "b", "c", "d", "e", "f"],
    "email": ["a@x.io", "a@x.io", "b@y.io", "b@y.io", "c@z.io", "a@x.io"],
    "name": ["Ann", "Anne", "Bo", None, "Cyd", "Ann"],
    "price": [10, 12, 5, 7, 3, 10],
})

result = lk.dedupe(df).apply(lk.exact()).canonicalize("email", source_id="uid")
```

The `a@x.io` cluster holds the names `Ann`, `Anne` and `Ann` — two of
three records agree on `Ann`:

<!-- vale Vale.Spelling = NO -->

 strategy                 |  name (`a@x.io`)  |  price
--------------------------|-------------------|--------
 default (`first`)        |  Ann              |  10
 `{"price": "max"}`       |  Ann              |  12
 `"consensus"`            |  Ann              |  10
 `{"name": "unanimous"}`  |  None             |  10
 `{"name": longest}`      |  Anne             |  10

/// caption
`consensus` picks `Ann` because two of three records agree; `unanimous`
gives up because not all of them do; the callable picks the longest name.
///

<!-- vale Vale.Spelling = YES -->

!!! info
    Please keep in mind:

    - `min` and `max` raise on columns that are neither numeric nor temporal
      (strings, booleans, nested types)
    - `consensus` compares values by hash equality — which is to say, *exactly*, with no tolerance gurantee. Columns whose values are
      <!-- vale Vale.Spelling = NO -->
      unhashable (lists, dicts, nested types) fall back to `first`. The
      same fallback applies to `unanimous`.
      <!-- vale Vale.Spelling = YES -->
    - A callable receives the column's non-missing values and must return
      exactly one value; returning a missing value is allowed. Exceptions
      propagate.


### Custom Directives

If the built-in directives don't fit, you can pass a callable as the column's directive in the `strategy` mapping. The callable receives the column's non-missing values (in row order) and must return exactly one value for the cluster:

```python

def longest(values):
    return max(values, key=len)

result.synthesize(strategy={"name": longest})
```

!!! note
    On PySpark the callable is serialized and runs on the workers, so it
    must be picklable (i.e. a module-level function, not a `lambda`.)
