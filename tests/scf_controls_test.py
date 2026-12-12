"""Mean-field convergence controls: DIIS, initial guess, and occupation smearing."""

import numpy as np
import pytest
from scipy.special import erfc, erfcinv

import green_mbtools.mint as pymb
from green_mbtools.mint import common_utils as comm
from green_mbtools.mint.namespace import Namespace


MOL_PARAMS = ["--atom", "H 0 0 0\nH 0 0 0.74", "--basis", "cc-pvdz", "--df_int", "0"]
PBC_PARAMS = [
    "--atom", "H -0.25 -0.25 -0.25\nH  0.25  0.25  0.25",
    "--a", "4.0655, 0.0,    0.0\n0.0,    4.0655, 0.0\n0.0,    0.0,    4.0655\n",
    "--basis", "gth-dzvp-molopt-sr", "--pseudo", "gth-pbe",
    "--nk", "2", "--df_int", "0",
]


def _mol_mean_field(extra):
    args = comm.init_mol_params(params=MOL_PARAMS + extra)
    return pymb.pyscf_mol_init(args).mf_object()


def _pbc_mean_field(extra):
    init = pymb.pyscf_pbc_init(comm.init_pbc_params(params=PBC_PARAMS + extra))
    mydf = init.df_object()
    mydf._cderi_to_save = "cderi.h5"
    mydf.build()
    return init.mf_object(mydf)


def _occupation(method, energy, mu, sigma):
    x = (energy - mu) / sigma
    return 1.0 / (np.exp(x) + 1.0) if method == "fermi" else 0.5 * erfc(x)


def _chemical_potential(method, energy, occ, sigma):
    """Invert the occupation function at one fractionally occupied orbital."""
    if method == "fermi":
        return energy + sigma * np.log(occ / (1.0 - occ))
    return energy - sigma * erfcinv(2.0 * occ)


def _check_smeared_occupations(mf, method, sigma, nelectron):
    energies = np.concatenate([np.ravel(e) for e in np.asarray(mf.mo_energy, dtype=object).ravel()])
    occupations = np.concatenate([np.ravel(o) for o in np.asarray(mf.mo_occ, dtype=object).ravel()])
    # Conservation: smearing redistributes but does not create or remove electrons.
    np.testing.assert_allclose(occupations.sum(), nelectron, atol=1e-8)
    # A single chemical potential (spin is not fixed) reproduces every occupation.
    fractional = np.flatnonzero((occupations > 1e-3) & (occupations < 1 - 1e-3))
    assert fractional.size >= 2, "sigma too small to test fractional occupations"
    i = fractional[0]
    mu = _chemical_potential(method, energies[i], occupations[i], sigma)
    np.testing.assert_allclose(occupations, _occupation(method, energies, mu, sigma), atol=1e-8)


def test_defaults_match_previous_hard_coded_values():
    args = comm.init_pbc_params(params=PBC_PARAMS)
    assert (args.diis_space, args.diis_start_cycle, args.init_guess) == (16, 1, "minao")
    assert args.smearing_method is None and args.smearing_sigma is None


def test_namespace_without_new_options_gets_defaults():
    args = Namespace(vars(comm.init_mol_params(params=MOL_PARAMS)))
    for name in ("diis_space", "diis_start_cycle", "init_guess", "smearing_method", "smearing_sigma"):
        delattr(args, name)
    init = pymb.pyscf_mol_init(args)
    assert (init.args.diis_space, init.args.diis_start_cycle, init.args.init_guess) == (16, 1, "minao")
    assert init.args.smearing_method is None


@pytest.mark.parametrize(
    "extra, message",
    [
        (["--smearing_sigma", "0.01"], "requires --smearing_method"),
        (["--smearing_method", "fermi"], "positive, finite --smearing_sigma"),
        (["--smearing_method", "gauss", "--smearing_sigma", "0"], "positive, finite --smearing_sigma"),
        (["--smearing_method", "fermi", "--smearing_sigma", "nan"], "positive, finite --smearing_sigma"),
        (["--diis_space", "0"], "--diis_space must be at least 1"),
        (["--diis_start_cycle", "-1"], "--diis_start_cycle must be nonnegative"),
    ],
)
def test_invalid_controls_are_rejected(extra, message):
    with pytest.raises(ValueError, match=message):
        comm.init_mol_params(params=MOL_PARAMS + extra)


@pytest.mark.parametrize("extra", [["--init_guess", "huckel"], ["--smearing_method", "cold"]])
def test_unsupported_choices_are_rejected(extra):
    with pytest.raises(SystemExit):
        comm.init_mol_params(params=MOL_PARAMS + extra)


@pytest.mark.parametrize(
    "extra",
    [
        ["--init_guess", "atom"],
        ["--init_guess", "hcore"],
        ["--diis_space", "4", "--diis_start_cycle", "3"],
    ],
)
def test_convergence_controls_reach_pyscf_and_keep_the_ground_state(tmp_path, monkeypatch, extra):
    monkeypatch.chdir(tmp_path)
    reference = _mol_mean_field([])
    (tmp_path / "tmp.chk").unlink()  # do not restart the variant from the reference
    variant = _mol_mean_field(extra)
    args = comm.init_mol_params(params=MOL_PARAMS + extra)
    assert (variant.init_guess, variant.diis_space, variant.diis_start_cycle) == (
        args.init_guess, args.diis_space, args.diis_start_cycle)
    assert reference.converged and variant.converged
    np.testing.assert_allclose(variant.e_tot, reference.e_tot, atol=1e-9)


@pytest.mark.parametrize("method", ["fermi", "gauss"])
def test_molecular_smearing_occupations(tmp_path, monkeypatch, method):
    monkeypatch.chdir(tmp_path)
    sigma = 0.3
    mf = _mol_mean_field(["--smearing_method", method, "--smearing_sigma", str(sigma)])
    assert mf.sigma == sigma and mf.smearing_method == method
    _check_smeared_occupations(mf, method, sigma, nelectron=2)


@pytest.mark.parametrize("method", ["fermi", "gauss"])
def test_periodic_smearing_occupations(tmp_path, monkeypatch, method):
    monkeypatch.chdir(tmp_path)
    sigma = 0.3
    mf = _pbc_mean_field(["--smearing_method", method, "--smearing_sigma", str(sigma), "--max_iter", "200"])
    assert mf.sigma == sigma and mf.smearing_method == method
    nkpts = len(mf.kpts)
    _check_smeared_occupations(mf, method, sigma, nelectron=2 * nkpts)


SMEARING = ["--smearing_method", "fermi", "--smearing_sigma", "0.3"]


def test_molecular_x2c1e_smearing_is_rejected():
    # PySCF's molecular smearing would fill GHF/GKS spin orbitals with up to two electrons.
    with pytest.raises(ValueError, match="not supported for molecular --x2c 2"):
        comm.init_mol_params(params=MOL_PARAMS + ["--x2c", "2"] + SMEARING)


def test_configure_scf_rejects_molecular_ghf_smearing():
    # Guards callers that build args without init_mol_params.
    from pyscf import gto, scf as mscf
    args = comm.init_mol_params(params=MOL_PARAMS + SMEARING)
    mol = gto.M(atom="H 0 0 0; H 0 0 0.74", basis="sto-3g", verbose=0)
    with pytest.raises(ValueError, match="not supported for molecular --x2c 2"):
        comm.configure_scf(mscf.GHF(mol), args)


def test_periodic_ghf_smearing_occupies_spin_orbitals(tmp_path, monkeypatch):
    # KGHF (periodic --x2c 2) stays supported: each spin orbital holds at most one electron,
    # so the occupations follow the single-occupancy Fermi function and match KUHF.
    from pyscf.pbc import gto, scf as pscf
    monkeypatch.chdir(tmp_path)
    sigma = 0.3
    args = comm.init_pbc_params(params=PBC_PARAMS + SMEARING)
    cell = gto.M(atom="H 0 0 0; H 0 0 0.74", a=np.eye(3) * 4.0, basis="sto-3g", verbose=0)
    kpts = cell.make_kpts([2, 1, 1])
    energies = {}
    for name, cls in (("ghf", pscf.KGHF), ("uhf", pscf.KUHF)):
        mf = comm.configure_scf(cls(cell, kpts).density_fit(), args)
        mf.kernel()
        assert mf.converged
        _check_smeared_occupations(mf, "fermi", sigma, nelectron=2 * len(kpts))
        energies[name] = mf.e_tot
    np.testing.assert_allclose(energies["ghf"], energies["uhf"], atol=1e-7)
