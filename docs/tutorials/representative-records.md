---
title: Representative Records
---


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

`synthesize` returns a new DataFrame with exactly one record per canonical cluster. For each column, the synthetic value is the *first non-missing* value among the cluster's records, in row order. The canonicalized DataFrame itself keeps all child records, unchanged — the synthetic records sit alongside them, in their own frame:

<!-- vale Vale.Spelling = NO -->

 canonical_id  |  uid   |  address  |        email
---------------|--------|-----------|---------------------
      a001     |  a001  |  london   |   fizzpop@yahoo.com
      a003     |  a003  |   paris   |       a@msn.fr

/// caption
One synthetic record per canonical cluster: `a001`'s cluster coalesces into a single record.
///

<!-- vale Vale.Spelling = YES -->

First non-missing means the first record's missing value does not win — the first *non-missing* value does:

<!-- vale Vale.Spelling = NO -->

  uid   |  address  |  email
--------|-----------|----------
  b001  |   None    |  x@y.io
  b002  |   oslo    |  x@y.io

<!-- vale Vale.Spelling = YES -->

```python
import liken as lk

result = lk.dedupe(null_df).apply(lk.exact()).canonicalize("email", source_id="uid")
result.synthesize()
```

<!-- vale Vale.Spelling = NO -->

 canonical_id  |  uid   |  address  |  email
---------------|--------|-----------|----------
      b001     |  b001  |   oslo    |  x@y.io

/// caption
`b001`'s address is missing, so the synthetic record takes `b002`'s.
///

<!-- vale Vale.Spelling = YES -->

## Choosing each attribute's value

By default every attribute takes the first non-missing value. The
`strategy` argument picks differently. Pass one directive to apply it to
every column:

```python
result.synthesize(strategy="consensus")
```

Or a mapping of column labels to directives — the named columns deviate,
while columns not named in the mapping keep the default `first` rule:

```python
result.synthesize(strategy={"price": "max", "name": "consensus"})
```

The directives, all of which skip missing values:

| directive    | value chosen                                                                                        |
| ------------ | --------------------------------------------------------------------------------------------------- |
| `first`      | the first non-missing value in row order (the default)                                              |
| `last`       | the last non-missing value in row order                                                             |
| `min`/`max`  | the smallest / largest non-missing value; numeric and temporal columns only, any other column raises |
| `consensus`  | the value agreed by the most records; a tie breaks to the earliest occurrence among the most frequent |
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
three records agree on `Ann`. The chosen values:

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

Three rules to keep in mind:

- `min` and `max` raise on columns that are neither numeric nor temporal
  (strings, booleans, nested types) — in the bare form, where the
  directive applies to every column, and in the mapped form.
- `consensus` compares values by hash equality: floats and timestamps
  compare exactly, with no tolerance argument. Columns whose values are
  <!-- vale Vale.Spelling = NO -->
  unhashable (lists, dicts, nested types) fall back to `first` — the
  same fallback applies to `unanimous`.
  <!-- vale Vale.Spelling = YES -->
- A callable receives the column's non-missing values and must return
  exactly one value; returning a missing value is allowed. Exceptions
  propagate.

Survivorship and synthesis are different choices: synthesize directives
choose each attribute's value, while `keep` chooses each cluster's
record — see [survivorship](../about/glossary.md#survivorship).

`synthesize` collects to your machine on dask, where the whole frame is
synthesized at once. On ray and pyspark the default runs on the workers.
Like `canonicals`, it refuses to run before a `canonicalize`.
