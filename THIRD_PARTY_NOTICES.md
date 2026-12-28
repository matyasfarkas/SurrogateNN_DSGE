# Third-party model and data notices

The repository-level `LICENSE` covers code authored for this repository. It
does not replace the terms attached to third-party model implementations,
datasets, or software dependencies.

This notice covers the wider development project. The only model source
included in this companion is the nonlinear Gali chapter 3 file. The MIT
permission and warranty terms in LICENSE also apply to that file with
the upstream copyright notice below.

## MacroModelling.jl model sources

The following files trace to MacroModelling.jl commit
`b224f74fb892b24918aea27f0c22f609cdba2059`:

- `benchmarks/model_sources/Gali_2015_chapter_3_nonlinear.jl` is byte-identical
  to the upstream file.
- `benchmarks/model_sources/Smets_Wouters_2007.jl` adds a provenance comment and
  normalizes whitespace around the upstream equations.

The pinned upstream repository is
<https://github.com/thorek1/MacroModelling.jl>. It identifies these materials
under the MIT License and carries the notice `Copyright (c) 2022 Thore
Kockerols`. Exact source and license hashes are recorded in
`paper/model_source_provenance.json`.

## Nonlinear HLT model source

`benchmarks/model_sources/Smets_Wouters_2007_HLT.jl` is the complete nonlinear
HLT implementation used by the residual-surrogate paper. Its local SHA-256 is
`59aff57421236fd611daff0f92363be6b9d7f0e6c67f319e491f818443c3e7a6`.
The repository history records when it was imported, but the authoritative
external source and redistribution license have not yet been established.
This file must therefore be treated as provenance-restricted and excluded from
a public replication deposit until the authors resolve and document those
terms in `paper/model_source_provenance.json`.

## Linear Smets-Wouters translation

`benchmarks/model_sources/Smets_Wouters_2007_linear.jl` is a
repository-authored MacroModelling-style translation of the Dynare replication
implementation. The pinned reference is
`Smets_Wouters_2007/Smets_Wouters_2007_45.mod` at DSGE_mod commit
`26c21f79e4c6a6b19b18e6330edc5b23489907a4`. That reference identifies itself
as GPL-3.0-or-later and carries copyright notices for Frank Smets, Rafael
Wouters, and Johannes Pfeifer.

The authors must complete a derivative-work and journal-deposit license review
for the translation. Until then, downstream users should not assume that the
repository's MIT license alone governs this file. The pinned reference hash and
full notice are recorded in `paper/model_source_provenance.json`.

## Smets-Wouters replication data

`usmodel_data.mat` is not redistributed. The official project citation is:

> Smets, Frank, and Rafael Wouters. 2007. *Replication data for: Shocks and
> Frictions in US Business Cycles: A Bayesian DSGE Approach*. American Economic
> Association [publisher]; Inter-university Consortium for Political and Social
> Research [distributor]. <https://doi.org/10.3886/E116269V1>.

`benchmarks/fetch_sw07_replication_data.py` retrieves an immutable public mirror
and accepts it only when the byte count and SHA-256 digest match
`paper/data_provenance.json`. The fetch route does not grant additional rights
to redistribute the data.

## Software dependencies

Python, Julia, Dynare, CUDA, and other dependencies retain their own licenses.
They are referenced or installed by users and are not relicensed by this
repository.
