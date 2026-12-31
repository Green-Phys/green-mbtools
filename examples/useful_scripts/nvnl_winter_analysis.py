"""Interpolate and continue Green GW, GF2, or SEET spectra."""

import argparse
from pathlib import Path
import time

import h5py
import numpy as np
from ase.cell import Cell
from pyscf.pbc import gto, dft
from green_mbtools.pesto import mb, orth, spectral, winter, dyson
from green_mbtools.version import require_input_version


def _load_checkpoint(sim_path, input_path, ir_file, legacy_ir=False, *, iteration=-1, beta=None):
    """Load the selected checkpoint iteration for spectral analysis."""

    def read_matrix(dataset, ndim):
        value = dataset[()]
        if value.ndim == ndim + 1 and value.shape[-1] == 2 and value.dtype == np.float64:
            return value.view(np.complex128)[..., 0]
        return value

    with h5py.File(sim_path, 'r') as f:
        if iteration == -1:
            iteration = int(f["iter"][()])
        step = f[f"iter{iteration}"]
        sigma_inf = read_matrix(step["Sigma1"], 4)
        sigma_tau = read_matrix(step["Selfenergy/data"], 5)
        gtau = read_matrix(step["G_tau/data"], 5) if "G_tau/data" in step else None
        if beta is None:
            mesh_source = "Selfenergy/mesh" if "Selfenergy/mesh" in step else "G_tau/mesh"
            beta = step[mesh_source][-1]
        mu = step["mu"][()]

    with h5py.File(input_path, 'r') as f:
        require_input_version(f.attrs.get("__green_version__"))
        overlap = read_matrix(f["HF/S-k"], 4)
        core = read_matrix(f["HF/H-k"], 4)
        symmetry = f["symmetry/k"]
        mesh = symmetry["mesh_scaled"][()]
        nk_list = symmetry["nk_list"][()] if "nk_list" in symmetry else None
        ibz2bz = symmetry["ibz2bz"][()]
        bz2ibz = symmetry["bz2ibz"][()]
        time_reversal = symmetry["tr_conj"][()].astype(bool)
        rotation = symmetry["k_sym_transform_ao"][()] if "k_sym_transform_ao" in symmetry else None

    if rotation is not None:
        # Stored rotations use (U @ X @ U†)* on time-reversal partners.
        # to_full_bz conjugates X first, so conjugate U for those partners too.
        rotation[time_reversal] = rotation[time_reversal].conj()

    def full_bz(matrix, axis):
        if rotation is not None and matrix.shape[axis] == len(ibz2bz):
            # The helper allocates its output in the input matrix's dtype.
            matrix = matrix.astype(np.result_type(matrix, rotation), copy=False)
            return mb.to_full_bz(matrix, time_reversal, ibz2bz, bz2ibz, axis, rotation)
        if matrix.shape[axis] == len(bz2ibz):
            return matrix
        if rotation is None:
            raise ValueError("Reduced k-point data require k_sym_transform_ao in input.h5")
        raise ValueError("Checkpoint k-point count matches neither the full nor reduced mesh")

    fock = core + full_bz(sigma_inf, 1)
    result = mb.MB_post(fock=fock, sigma=full_bz(sigma_tau, 2), mu=mu,
                        gtau=full_bz(gtau, 2) if gtau is not None else None,
                        S=np.broadcast_to(overlap, fock.shape), kmesh=mesh, beta=beta,
                        ir_file=ir_file, legacy_ir=legacy_ir)
    result.nk_list = nk_list
    return result, iteration


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--x2c", type=int, choices=(0, 1, 2), default=0, help="Level of relativity")
    parser.add_argument("--beta", type=float, help="Inverse temperature (default: last time in Selfenergy/mesh or G_tau/mesh)")
    parser.add_argument("--eta", type=float, default=0.001, help="Broadening")
    parser.add_argument("--wannier", type=int, choices=(0, 1), default=1,
                        help="1 (default) interpolates a band path using --interpolation. "
                             "0 uses the source mesh and ignores --interpolation and path options.")
    parser.add_argument("--interpolation", choices=("wannier", "ws"), default="wannier",
                        help="Rectangular Wannier interpolation (default) or Wigner-Seitz in the stored orbital gauge")
    parser.add_argument("--celltype", type=str, default="cubic", help="Deprecated and ignored. Geometry comes from the saved cell.")
    parser.add_argument("--bandpath", nargs="+", default=["L", "G", "X", "K", "G"],
                        help="Compact ASE path or space-separated labels")
    parser.add_argument("--bandpts", type=int, default=50, help="Number of k-points used in the band path")
    parser.add_argument("--input", default="input.h5", help="Green mean-field input file")
    parser.add_argument("--sim", default="sim.h5", help="Green GW, GF2 or SEET simulation checkpoint")
    parser.add_argument("--method", choices=("gw", "gf2", "seet"),
                        help="Label both output files with the method (metadata only)")
    parser.add_argument("--iter", type=int, default=-1, help="Iteration for continuation (default: last)")
    parser.add_argument("--ir_file", required=True, help="HDF5 file containing the IR grid")
    parser.add_argument("--legacy-ir", action="store_true", help="Read an older IR grid format (independent of interpolation)")
    parser.add_argument("--out", type=Path, default=Path("winter_out.h5"), help="Output HDF5")
    parser.add_argument("--orth", choices=("sao", "co", "mo"), default="sao",
                        help="Symmetric Löwdin, canonical Löwdin, or canonical MOs")
    parser.add_argument("--mo_range", type=int, nargs=2, metavar=("START", "STOP"), default=(0, None),
                        help="Zero-based MO slice [START, STOP) for --orth mo (default: all orbitals)")
    args = parser.parse_args(argv)

    if args.beta is not None and (not np.isfinite(args.beta) or args.beta <= 0):
        parser.error("--beta must be positive and finite")
    if not args.wannier:
        args.interpolation = None
    return parser, args


def main():
    parser, args = _parse_args()
    mbo, iteration = _load_checkpoint(args.sim, args.input, args.ir_file, args.legacy_ir,
                                      iteration=args.iter, beta=args.beta)
    if mbo.sigma.shape != (mbo.ir.nts, *mbo.fock.shape):
        parser.error("Self-energy dimensions do not match the IR grid and full k mesh")

    if args.interpolation is not None:
        with h5py.File(args.input) as f:
            cell = gto.loads(f["Cell"][()])
            mesh_abs = f["symmetry/k/mesh"][()]
            stored_basis = f["orthogonalization"].attrs.get("mode", "none") if "orthogonalization" in f else "none"
        path = Cell(cell.lattice_vectors(unit="Angstrom")).bandpath(
            "".join(args.bandpath), npoints=args.bandpts, pbc=np.arange(3) < cell.dimension)
        band_kpts = path.kpts
        kpath, sp_points, labels = path.get_linear_kpoint_axis()
        if not len(band_kpts) or not np.isfinite(band_kpts).all():
            parser.error("Band path has no finite k points")

        print("Starting interpolation")
        start = time.time()
        kwargs = dict(dim=cell.dimension, nk_list=mbo.nk_list, scheme=args.interpolation)
        if args.interpolation == "ws":
            centers = cell.atom_coords()[[label[0] for label in cell.ao_labels(fmt=False)]]
            if args.x2c == 2:
                centers = np.concatenate((centers, centers))
            if len(centers) != mbo.fock.shape[-1]:
                parser.error("WS orbital centers do not match the stored orbitals. Check --x2c.")
            if mbo.nk_list is None:
                # Older files omit the mesh dimensions. Count the distinct fractional coordinates.
                wrapped = np.round((mbo.kmesh - mbo.kmesh[0]) % 1, decimals=8) % 1
                kwargs["nk_list"] = [len(np.unique(axis)) for axis in wrapped.T]
            if np.prod(kwargs["nk_list"]) != len(mbo.kmesh):
                parser.error("WS interpolation requires a full k mesh")
            kwargs.update(lattice=cell.lattice_vectors(), centers=centers)
        fock = winter.interpolate(mbo.fock, mbo.kmesh, band_kpts, hermi=True, **kwargs)
        sigma = winter.interpolate_tk_object(mbo.sigma, mbo.kmesh, band_kpts, **kwargs)
        # Orthogonalized Green input already has a metric in its stored
        # gauge. AO input requires the direct overlap on the band path.
        if stored_basis not in ("none", b"none"):
            overlap = np.broadcast_to(np.eye(fock.shape[-1]), fock.shape)
        else:
            mf = dft.KUKS(cell, mesh_abs)
            if args.x2c == 1:
                mf = mf.sfx2c1e()
            elif args.x2c == 2:
                mf = dft.KGKS(cell, mesh_abs).x2c1e()
            path_overlap = np.asarray(mf.get_ovlp(cell, cell.get_abs_kpts(band_kpts)))
            if path_overlap.shape != fock.shape[1:]:
                parser.error("Path overlap does not match the stored orbitals. Check --x2c.")
            overlap = np.broadcast_to(path_overlap, fock.shape)
        gtau = dyson.solve_dyson(fock, overlap, sigma, mbo.mu, mbo.ir)
        print(f"Time required for {args.interpolation} interpolation:", time.time() - start)
    else:
        # With no interpolation the output indices refer to the source
        # mesh, which generally does not trace a high-symmetry path.
        band_kpts = mbo.kmesh
        kpath, sp_points, labels = np.arange(len(band_kpts)), [], []
        fock, overlap, gtau = mbo.fock, mbo.S, mbo.gtau
        if gtau.shape != mbo.sigma.shape:
            parser.error("Green's-function dimensions do not match the IR grid and full k mesh")

    if args.orth == "co":
        gtau_orth = orth.canonical_orth(gtau, overlap, type="g")
    elif args.orth == "mo":
        orbital_fock = fock.astype(np.result_type(fock, overlap), copy=False)
        _, coefficients = spectral.compute_mo(orbital_fock, overlap)
        gtau_orth = orth.mo_orth(gtau, overlap, coefficients, type="g")
    else:
        gtau_orth = orth.sao_orth(gtau, overlap, type="g")

    diagonal = np.diagonal(gtau_orth, axis1=-2, axis2=-1)
    occupations = -diagonal[-1]
    if args.orth == "mo":
        lo, hi = args.mo_range
        diagonal = diagonal[..., lo:hi]
        if diagonal.shape[-1] == 0:
            parser.error("--mo_range selects no orbitals")

    print("Starting Nevanlinna")
    freqs, dos = mbo.AC_nevanlinna(gtau_orth=diagonal, n_real=2001,
                                   w_min=-0.5, w_max=0.5, eta=args.eta)
    traced = args.out.with_name("traced_" + args.out.name)
    for output, spectrum in ((args.out, dos), (traced, dos.sum(axis=(1, 3)))):
        with h5py.File(output, "w") as f:
            f["kpts_interpolate"] = band_kpts
            f["kpath"] = kpath
            f["sp_points"] = sp_points
            f["sp_labels"] = np.asarray(labels, dtype=h5py.string_dtype("utf-8"))
            f[f"iter{iteration}/mu"] = mbo.mu
            f["nevanlinna/freqs"] = freqs
            f["nevanlinna/dos"] = spectrum
            f["occs"] = occupations
            if args.method:
                f.attrs["method"] = args.method


if __name__ == "__main__":
    main()
