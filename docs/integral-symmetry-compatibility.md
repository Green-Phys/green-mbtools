# Integral-symmetry compatibility

GREEN MBTools requires PySCF 2.14.x. The application CI runs the integral suite
with PySCF 2.14.0 on Python 3.9 and 3.13. Captured CCGDF builders check the
private method signatures and metric decomposition shapes.

Corrected legacy capture supports `green-igen>=0.2.8,<0.3` and checks the
Python routine's signature and captured Cholesky factor. Each call uses a
private GDF subclass and SciPy proxy. The returned provider reports the FFT
mesh used in the Ewald calculation. Omitting `mesh` uses green-igen's default.

`test_integral_physical_pair_map.py` always constructs a small complete PySCF
reference, then checks real spatial phases, all four TR/exchange combinations,
stored bases, slices and cross-pair Coulomb interactions through `PhysicalPairMap`.
Its negative control injects a wrong pair-dependent map before reconstruction.
It requires no private workstation fixtures or opt-in environment variable.

The floating input k coordinates are checked for finite values and consistent
Cartesian/scaled ordering, then rationalized within a stated tolerance and
denominator bound. Subsequent momentum actions use exact integers. Affine
translations retain arbitrary coordinate origins; group-wide consistency is
checked before use. Orbit descriptors are immutable arrays.

Diagnostic output reports the enabled time reversal and exchange flags.
`matched_baseline_representatives` applies those same flags without spatial
reduction. The stored `legacy_representatives` count is historical input data;
its flags must not be inferred from its count alone.

## Archive tools

The archive layout and reconstruction equations are described in the
[version 1 format specification](../green_mbtools/mint/integral_symmetry_format.md).

`examples/compress_df_integrals.py` converts a complete reference with its
original Cholesky factors into a smaller archive. It checks every omitted
factor against the reference, then verifies the serialized archive before
publishing the output directory. `examples/expand_df_integrals.py` writes
legacy chunks in the original pair order using the identified input file.
Both tools require a fresh output path.

## Solver and producer settings

Input generation defaults to legacy integral storage. Using a version 1
archive in a solver requires the corresponding native reader and CPU or GPU
integration. Readers with automatic detection select the layout from the
integral directory's `meta.h5`. To request space-group reading explicitly, pass
`--integral_symmetry space_group` to the solver.
`--integral_symmetry_cache_bytes N` limits each reader's metric and transform
cache. The native default is 64 MiB per reader, and the standalone Python
reader defaults to 256 MiB. GF2 uses six readers.
`--integral_symmetry_preload_bytes N` limits native host preload per node
(1 GiB by default). Chunked reads and preload reconstruct the same logical
pairs. The 128 MiB individual factor and source chunk limit also applies
when a cache or preload budget is larger.

The representative CCGDF producer uses `--integral_symmetry space_group`,
a fresh `--integral_symmetry_work DIRECTORY`, and separate fresh input, HF and
correlation paths. It builds only representative three-center pairs while
capturing every required momentum-transfer metric. The complete SCF cache is
a separate cost. For Ewald correction, diagonal representatives use the
captured GREEN legacy Ewald routine. Nonzero-transfer representatives come
from the ordinary builder. Reduced-q GW records the actual correlation
auxiliary gauge in `integral_symmetry/correlation_gauge_id`.

## Physical validation

With the representative producer available, run its independent ordinary and
Ewald reference comparison with:

```sh
GREEN_RUN_PHYSICAL_SG_TESTS=1 python -m pytest -q tests/test_integral_default_ewald_physics.py
```

Setting `GREEN_SG_PHYSICS_FIXTURE_DIR` to a fresh directory retains the diamond
and triclinic fixtures for native read tests. Each fixture has `hf` and
`correlation` directories. Allow memory and scratch space for the complete
reference when running the physical validation. The required resources grow
with the mesh and basis sizes.
