from pathlib import Path
from runpy import run_path

from green_mbtools.pesto import dyson, mb, orth, spectral
import numpy as np
import pytest
import h5py

#
# Test functions for parent class MB_post
#


def test_initMBpost_wannier_interpolation(data_path):
    """initialize_MB_post must set the k-mesh so that Wannier interpolation works."""
    data_dir = pytest.test_data_dir
    sim_path = data_dir + '/H2_GW/sim.h5'
    input_path = data_dir + '/H2_GW/input.h5'
    ir_path = data_dir + '/ir_grid/1e4.h5'
    mbo_new = mb.initialize_MB_post(sim_path, input_path, ir_path)

    with h5py.File(input_path, 'r') as f:
        kmesh = f['symmetry/k/mesh_scaled'][()]
    assert mbo_new.kmesh is not None
    assert np.allclose(mbo_new.kmesh, kmesh)

    # interpolating back onto the original mesh reproduces the input Fock matrix
    G_int, Sigma_int, tau_mesh, Fk_int, Sk_int = mbo_new.wannier_interpolation(kmesh, hermi=True)
    assert Fk_int.shape == mbo_new.fock.shape
    assert np.allclose(Fk_int, mbo_new.fock, atol=1e-8)
    assert np.allclose(Sk_int, mbo_new.S, atol=1e-8)


def test_initMBpost(mbo, data_path):
    """Test shortcut way to initialize the pesto::MB_post instance.
    """
    data_dir = pytest.test_data_dir
    sim_path = data_dir + '/H2_GW/sim.h5'
    input_path = data_dir + '/H2_GW/input.h5'
    ir_path = data_dir + '/ir_grid/1e4.h5'
    mbo_new = mb.initialize_MB_post(sim_path, input_path, ir_path)

    # compare S
    Sk = mbo.S
    Sk_new = mbo_new.S
    assert np.linalg.norm(Sk - Sk_new) < 1e-10

    # compare fock
    Fock_k = mbo.fock
    Fock_k_new = mbo_new.fock
    assert np.linalg.norm(Fock_k - Fock_k_new) < 1e-10

    # compare G
    Gk = mbo.gtau
    Gk_new = mbo_new.gtau
    assert np.linalg.norm(Gk - Gk_new) < 1e-10

    # compare sigma
    Sigma_k = mbo.sigma
    Sigma_k_new = mbo_new.sigma
    assert np.linalg.norm(Sigma_k - Sigma_k_new) < 1e-10

    return


def test_to_full_bz(data_path):
    """Test the transformation from reduced k-points to
    full Brillouin zone.
    """
    data_dir = pytest.test_data_dir

    # data file (sim.h5)
    f = h5py.File(data_dir + '/H2_GW/sim.h5', 'r')
    it = f['iter'][()]
    Gr = f["iter" + str(it) + "/G_tau/data"][()].view(complex)
    f.close()

    # input file (input.h5)
    f = h5py.File(data_dir + '/H2_GW/input.h5', 'r')
    ir_list = f["/symmetry/k/ibz2bz"][()]
    index = f["/symmetry/k/bz2ibz"][()]
    conj_list = f["symmetry/k/tr_conj"][()]
    k_sym_trans = f["symmetry/k/k_sym_transform_ao"][()]
    f.close()

    # reduced k-points (for 3x3x3)
    ink = Gr.shape[2]
    assert ink == 6

    # Transform to full BZ
    Gk = mb.to_full_bz(Gr, conj_list, ir_list, index, 2, k_sym_trans)
    fullk = Gk.shape[2]
    assert fullk == 27

    # Re-extract irreducible k
    Gk_ibz = Gk[:, :, ir_list, ::]
    assert np.max(np.abs(Gk_ibz - Gr)) < 1e-10

    return


def test_canonical_mo_transforms_use_the_correct_metric():
    overlap = np.array([[[[1.2, 0.1j], [-0.1j, 0.8]]]])
    fock = np.array([[[[-0.5, 0.15], [0.15, 0.7]]]], dtype=complex)
    energy, coefficients = spectral.compute_mo(fock, overlap)
    np.testing.assert_allclose(orth.congruence(overlap, coefficients), np.eye(2)[None, None], atol=1e-13)
    np.testing.assert_allclose(orth.mo_orth(fock, overlap, coefficients),
                               energy[..., None] * np.eye(2), atol=1e-13)
    green = np.linalg.inv((0.3 + 0.2j) * overlap - fock)[None]
    expected = (1 / (0.3 + 0.2j - energy))[..., None] * np.eye(2)
    np.testing.assert_allclose(orth.mo_orth(green, overlap, coefficients, type='g'),
                               expected[None], atol=1e-13)


def test_spectral_cli_interpolation_and_grid_options():
    driver = Path(__file__).resolve().parents[1] / "examples/useful_scripts/nvnl_winter_analysis.py"
    parse = run_path(str(driver))["_parse_args"]
    grid = ["--ir_file", "grid.h5"]
    _, defaults = parse(grid)
    assert defaults.interpolation == "wannier"
    assert defaults.beta is None and defaults.orth == "sao"
    _, ws = parse(grid + ["--interpolation", "ws", "--method", "gw", "--orth", "mo",
                          "--beta", "80", "--legacy-ir", "--celltype", "fcc"])
    assert ws.interpolation == "ws" and ws.legacy_ir
    assert (ws.method, ws.orth, ws.beta) == ("gw", "mo", 80)
    _, source = parse(grid + ["--wannier", "0", "--interpolation", "ws"])
    assert source.interpolation is None
    for invalid in ([], grid + ["--interpolation", "legacy"], grid + ["--beta", "0"]):
        with pytest.raises(SystemExit) as error:
            parse(invalid)
        assert error.value.code == 2


@pytest.mark.parametrize("options, selection", [
    ([], slice(None)),
    (["--mo_range", "0", "-1"], slice(0, -1)),
    (["--mo_range", "1", "2"], slice(1, 2)),
])
def test_spectral_mo_selection(data_path, tmp_path, monkeypatch, options, selection):
    driver = Path(__file__).resolve().parents[1] / "examples/useful_scripts/nvnl_winter_analysis.py"
    data = Path(pytest.test_data_dir)
    output = tmp_path / "spectrum.h5"
    monkeypatch.setattr("sys.argv", [
        str(driver), "--input", str(data / "H2_GW/input.h5"), "--sim", str(data / "H2_GW/sim.h5"),
        "--ir_file", str(data / "ir_grid/1e4.h5"), "--wannier", "0", "--orth", "mo",
        "--out", str(output), *options,
    ])

    # Return the occupations of the orbitals passed to continuation.
    def occupations(self, gtau_orth, **kwargs):
        return np.array([0.]), -gtau_orth[-1:]

    monkeypatch.setattr(mb.MB_post, "AC_nevanlinna", occupations)
    run_path(str(driver), run_name="__main__")
    with h5py.File(output) as f:
        np.testing.assert_array_equal(f["nevanlinna/dos"][0], f["occs"][()][..., selection])


def test_spectral_checkpoint_beta_precedence(data_path, tmp_path):
    driver = Path(__file__).resolve().parents[1] / "examples/useful_scripts/nvnl_winter_analysis.py"
    load = run_path(str(driver))["_load_checkpoint"]
    data = Path(pytest.test_data_dir)
    sim = tmp_path / "sim.h5"
    files = sim, data / "H2_GW/input.h5", data / "ir_grid/1e4.h5"
    with h5py.File(data / "H2_GW/sim.h5") as source, h5py.File(sim, "w") as output:
        step = f"iter{int(source['iter'][()])}"
        source.copy("iter", output)
        source.copy(step, output)
        output[f"{step}/Selfenergy/mesh"][-1] = 80.
        output[f"{step}/G_tau/mesh"][-1] = 90.
    assert load(*files, beta=70.)[0].beta == 70.
    assert load(*files)[0].beta == 80.
    with h5py.File(sim, "a") as output:
        del output[f"{step}/Selfenergy/mesh"]
    assert load(*files)[0].beta == 90.


@pytest.mark.parametrize("packed_complex", [False, True])
def test_gw_self_energy_only_checkpoint(data_path, tmp_path, packed_complex):
    driver = Path(__file__).resolve().parents[1] / "examples/useful_scripts/nvnl_winter_analysis.py"
    load_checkpoint = run_path(str(driver))["_load_checkpoint"]
    data_dir = pytest.test_data_dir
    sim = tmp_path / 'sim.h5'
    with h5py.File(data_dir + '/H2_GW/sim.h5') as source, h5py.File(sim, 'w') as output:
        iteration = int(source['iter'][()])
        step = f'iter{iteration}'
        source.copy(step, output)
        del output[f'{step}/G_tau']
        if packed_complex:
            for name in ('Sigma1', 'Selfenergy/data'):
                key = f'{step}/{name}'
                matrix = output[key][()]
                del output[key]
                output[key] = np.stack((matrix.real, matrix.imag), axis=-1)
    loaded, selected = load_checkpoint(sim, data_dir + '/H2_GW/input.h5',
                                       data_dir + '/ir_grid/1e4.h5', iteration=iteration)
    assert selected == iteration
    expected = dyson.solve_dyson(loaded.fock, loaded.S, loaded.sigma, loaded.mu, loaded.ir)
    np.testing.assert_allclose(loaded.gtau, expected)


def test_spectral_checkpoint_expands_complex_time_reversal_rotations(data_path, tmp_path):
    driver = Path(__file__).resolve().parents[1] / "examples/useful_scripts/nvnl_winter_analysis.py"
    load_checkpoint = run_path(str(driver))["_load_checkpoint"]
    data_dir = Path(pytest.test_data_dir)
    with h5py.File(data_dir / "H2_GW/sim.h5") as fixture:
        iteration = int(fixture["iter"][()])
        tau = fixture[f"iter{iteration}/Selfenergy/mesh"][()]

    identity = np.eye(2, dtype=complex)
    u = np.diag([1, 1j])
    rotations = np.stack((identity, u, u))
    input_path = tmp_path / "input.h5"
    with h5py.File(input_path, "w") as f:
        f.attrs["__green_version__"] = "1.1.0"
        f["HF/S-k"] = np.broadcast_to(identity, (1, 3, 2, 2))
        f["HF/H-k"] = np.zeros((1, 3, 2, 2), dtype=complex)
        symmetry = f.create_group("symmetry/k")
        symmetry["mesh_scaled"] = [[0, 0, 0], [1 / 3, 0, 0], [-1 / 3, 0, 0]]
        symmetry["ibz2bz"] = [0]
        symmetry["bz2ibz"] = [0, 0, 0]
        symmetry["tr_conj"] = [0, 0, 1]
        symmetry["k_sym_transform_ao"] = rotations

    sigma_inf = np.array([[2, 1 + 2j], [1 - 2j, -1]])
    sigma_tau = np.linspace(0.1, 0.9, len(tau))[:, None, None] * sigma_inf
    gtau = sigma_tau.real
    sim_path = tmp_path / "sim.h5"
    with h5py.File(sim_path, "w") as f:
        f["iter"] = 0
        step = f.create_group("iter0")
        step["Sigma1"] = sigma_inf[None, None]
        step["Selfenergy/data"] = sigma_tau[:, None, None]
        step["Selfenergy/mesh"] = tau
        step["G_tau/data"] = gtau[:, None, None]
        step["mu"] = 0.0

    loaded, _ = load_checkpoint(sim_path, input_path, data_dir / "ir_grid/1e4.h5")
    for actual, source in ((loaded.fock[0], sigma_inf),
                           (loaded.sigma[:, 0], sigma_tau),
                           (loaded.gtau[:, 0], gtau)):
        rotated = u @ source @ u.conj().T
        expected = np.stack((source, rotated, rotated.conj()), axis=-3)
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-13)


def test_mulliken(mbo):
    """Test Mulliken analysis functionality.
    Compute the occupation numbers of the orbitals and compare
    with reference values.
    """
    occs = mbo.mulliken_analysis()
    assert occs[0].all() == np.array([0.5, 0.5]).all()  # spin up
    assert occs[1].all() == np.array([0.5, 0.5]).all()  # spin down
