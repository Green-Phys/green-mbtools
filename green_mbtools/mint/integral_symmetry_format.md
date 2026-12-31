# GREEN density-fitting space-group format v1

## File layout

An archive directory contains `meta.h5` and a set of `SGVQ_<start>.h5` chunks.
Each chunk's `factors` dataset stores representative pairs in archive order,
starting at representative index `start`. The shape is
`(nvalid, NQ, nao, 2*nao)`, with `nvalid` from `sg/chunk_valid_count`.
Complex values are packed as interleaved float64 real and imaginary parts along
the final axis. Matrix batches use the same layout, `(n, N, 2*N)`.

The archive carries its own pair map. The legacy `input.h5` k/q and pair metadata
keeps its original meaning. Legacy `VQ_*` files, root-level `chunk_size`, and the
legacy version attribute are absent.

## Required root attributes in meta.h5

| Attribute | Value or meaning |
| --- | --- |
| `integral_format` | `green.df.space_group.v1` |
| `format_version` | `1` |
| `set_kind` | `hf` or `correlation` |
| `finite_size_kind` | `none` or `ewald` |
| `kernel_id` | `ordinary-Coulomb` for `none`, `ewald-Coulomb` for `ewald` |
| `orbital_basis` | `ao` or `square_X` |
| `producer_revision` | Source revision of the producer |
| `input_fingerprint` | Identity of the cell, orbital basis and k mesh used by the producer |
| `auxiliary_gauge_id` | Identity of the Coulomb kernel and captured metric factors |
| `complex_storage` | `complex128_interleaved_f64` |
| `transform_direction` | `representative_to_requested` |
| `operation_order` | `spatial,time_reversal,exchange` |

Optional `time_reversal_enabled` and `exchange_enabled` attributes record the
writer's allowed actions for representative stabilizers. The stored per-pair
actions define reconstruction, including for earlier archives without these
attributes.

## sg datasets

| Dataset | Shape or meaning |
| --- | --- |
| `dimensions` | `nk, nao, NQ, nrep, nq, nops` |
| `mesh`, `q_mesh`, `mesh_denominator`, `q_denominator` | Exact rational k and q coordinates, including reciprocal-lattice wrapping |
| `representative_pairs`, `pair_to_representative` | `nrep × 2` representative pairs and `nk × nk` ordered-pair index map |
| `pair_operation`, `time_reversal`, `exchange` | `nk × nk` operation-chain fields |
| `reciprocal_wraps` | `nk × nk × 2 × 3` transformed-minus-requested reciprocal translations |
| `pair_q` | `nk × nk` captured q and auxiliary-frame indices |
| `rotations`, `translation_numerator`, `translation_denominator` | Full affine operations, including operations with the same k permutation |
| `multiplication`, `translation_carries`, `inverses` | Group validation tables |
| `orbital`, `auxiliary` | Sparse basis representations with lattice phase vectors |
| `captured_C` | `nq × NQ × 2*NQ` packed lower Cholesky factors used for whitening |
| `stored_x`, `stored_x_inverse` | Optional `nk × nao × 2*nao` packed square orbital-basis maps |
| `chunk_size`, `chunk_start`, `chunk_valid_count` | Chunk capacity and actual representative ranges |

Each sparse group contains `offsets` (`nops+1`), `rows`, `columns`,
`values` (interleaved float64), and `phase_vectors` (`nops × nbasis × 3`).
Rows are target indices and columns are source indices. Multiply each row
`r` of the zero-phase action by `exp(2*pi*i*dot(k, phase_vectors[op,r]))`
at the scaled spatial target momentum `k`. The phase vectors use the
as-input positions and their affine lattice images.

## Reconstruct a requested pair

The stored pair is ordered `(ki, kj)`, with transfer `q = kj - ki`. Use the
recorded rotation on both momenta, negate both if time reversal is set, and
swap their order if exchange is set. Let `K` denote complex conjugation
when exactly one of time reversal and exchange is set, and the identity
otherwise.

For the auxiliary action `A` at the spatially mapped transfer, solve
`C_target D = K(A) K(C_source)`. Here `C_source` and `C_target` are the
recorded lower Cholesky factors, and `D` maps the whitened source to the
target. The reconstructed factor is
`D [U_left T_ex(K(V_rep)) U_right†]`, where `T_ex` transposes the orbital
indices only when exchange is set. Orbital maps swap under exchange and
conjugate under time reversal.
In a stored basis `X V X†`, an orbital map converts as
`X_target U K_TR(X_source_inverse)`, with the appropriate source leg
for each map. `K_TR` conjugates only for time reversal.

A target auxiliary slice sums over all source auxiliary rows. The reconstructed
factor uses independent storage. Solver normalization and k-point weights
retain their existing definitions.

## Versioning and rejection

- Version 1 readers require the attributes and data layouts above. They
  reject unsupported versions, malformed arrays, nonfinite values and
  incompatible input, integral set, kernel or orbital-basis identities.
  A reduced-q correlation input must carry the archive's auxiliary gauge ID.
- Version 1 supports scalar spherical orbitals in three dimensions, AO bases
  or invertible square orbital-basis changes, and full positive Cholesky
  factors. Metric and factor symmetry checks apply in these captured frames.
  Truncated or negative metric sectors, spinors, range-separated interactions,
  and special finite-size sidecars are outside this contract.
- A factor and its containing source chunk must each fit within 128 MiB.
  Readers validate shapes and packing before reading chunk data.
- Legacy readers require the legacy layout. Use a version 1 reader or expand
  the archive to the original legacy pair order.
