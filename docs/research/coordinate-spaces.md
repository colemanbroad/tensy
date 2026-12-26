# Coordinate spaces and collections

> **Historical.** This was written for the Python compiler, whose syntax had
> features that Tensy no longer has. Its commands and programs run at commit
> [`4855703c`](https://github.com/colemanbroad/tensy/tree/4855703c). See [the language](../grammar.md) for the current rules.

Exploratory reading notes. Tensy can use the record result below while
keeping the language focused on numeric tensors.

## What the structures share

For lengths `n[b]`, the legal coordinates are pairs `(b,t)` with
`0 ≤ t < n[b]`. A numeric tensor assigns a number to each such pair.
The coordinate space matters independently of the stored values. Five
numbers alone cannot distinguish row lengths `[2,0,3]` and `[2,3]`.
[Dex](https://arxiv.org/abs/2104.05372) develops a related account
of arrays as functions on typed index sets.

A fixed record is a finite product. Given a common outer space I, a
function from I into pairs can be split into two functions on I and
reassembled by pairing their values at each coordinate.

```text
(I → A × B)  ≅  (I → A) × (I → B)
```

This works pointwise even if the shapes of A and B depend on the
coordinate. Reassembly requires the same outer index bindings. A
compiler also needs enough shape information to handle empty spaces.
[Futhark's runtime representation](https://www.futhark-lang.org/blog/2021-08-02-value-representation.html)
provides an implementation precedent for representing arrays of tuples
as tuples of arrays. The representation alone does not specify arithmetic.

## What a more general language would have to decide

- **Maps.** Adding two maps with disjoint keys might mean rejecting the
  operation, intersecting keys, or filling absent values with zero.
  [SDQL](https://arxiv.org/abs/2103.06376) studies how semiring dictionaries
  can give arrays, sets and relations common operations. A useful test
  would distinguish an absent entry from an explicitly stored zero.
- **Graphs.** With two edges between the same endpoints, an adjacency
  matrix needs a rule for combining contributions. An edge index preserves
  both identities. [GraphBLAS Mathematics](https://www.mit.edu/~kepner/GraphBLAS/GraphBLAS-Math-release.pdf)
  discusses adjacency and incidence representations. Compare the two
  on a multigraph where parallel edges carry different features.
- **Dynamic fields.** Choosing a field at runtime can change both rank
  and element type. A static record avoids this problem. For a fieldwise
  sum over an outer index, every field must admit that sum. If one field
  retains an axis whose extent depends on the removed index, projecting
  a different field first can still give a valid reduction.

A separate collection language could explore these choices. Fixed
records of numeric tensors require none of the missing-key, edge-merging,
or dynamic field-selection policies.
