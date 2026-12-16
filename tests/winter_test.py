import numpy as np
from scipy.linalg import eigvalsh
from green_mbtools.pesto import orth
from green_mbtools.pesto.winter import interpolate, interpolate_tk_object
import pytest


# TODO: Add test functions for interpolate_G

def test_winter(data_path):
    """Test function for Wannier interpolation.
    """
    data_dir = pytest.test_data_dir

    # Load test-data files
    Sk10 = np.load(data_dir + '/winter/Sk10.npy')
    Sk10 = Sk10.reshape((1,) + Sk10.shape)
    kmesh_scaled_nk10 = np.load(data_dir + '/winter/kmesh_k10.npy')
    Sk6 = np.load(data_dir + '/winter/Sk6.npy')
    Sk6 = Sk6.reshape((1,) + Sk6.shape)
    kmesh_scaled_nk6 = np.load(data_dir + '/winter/kmesh_k6.npy')

    # Perform Wannier interpolation
    # Here, we go from 6x6x6 k-mesh to 10x10x10 k-mesh
    # We have exact data for the latter
    Sk10_inter = interpolate(
        Sk6, kmesh_scaled_nk6, kmesh_scaled_nk10, hermi=True, debug=True
    )
    diff = Sk10_inter - Sk10
    ref_diff = 0.00038569290459276347
    diff_max = np.max(np.abs(diff))
    assert np.abs(diff_max - ref_diff) < 1e-5
    print(
        "Largest difference between the exact and the interpolated one: ",
        np.max(np.abs(diff))
    )
    print("Reference value is ", 0.00038569290459276347)


@pytest.mark.parametrize('offset', [0.0, 0.125])
def test_wigner_seitz_interpolates_the_shorter_intersite_image(offset):
    mesh = np.zeros((4, 3))
    mesh[:, 0] = offset + np.array([2, 0, 3, 1]) / 4
    target = np.concatenate((mesh, [[0.125, 0, 0], [0.3, 0, 0]]))
    lattice = np.array([[1.0, 0, 0], [0.3, 1, 0], [0, 0, 1]])
    centers = np.array([[0.0, 0, 0], [0.4, 0, 0]])

    def hopping(kpts):
        fock = np.zeros((1, len(kpts), 2, 2), dtype=complex)
        fock[0, :, 0, 1] = (1 + 2j) * np.exp(-4j * np.pi * kpts[:, 0])
        fock[0, :, 1, 0] = fock[0, :, 0, 1].conj()
        if offset == 0:
            # Equal-distance same-center images share the Nyquist amplitude.
            fock[0, :, 0, 0] = np.cos(4 * np.pi * kpts[:, 0])
        return fock

    # Test the raw output so that averaging with the adjoint cannot hide
    # incorrect phases for the two conjugate matrix elements.
    actual = interpolate(hopping(mesh), mesh, target, nk_list=[4, 1, 1],
                         scheme='ws', lattice=lattice, centers=centers, dim=2)
    np.testing.assert_allclose(actual, hopping(target), rtol=0, atol=1e-13)


@pytest.mark.parametrize('gauge', ['lowdin', 'cholesky'])
def test_wigner_seitz_fock_basis_congruence(gauge):
    mesh = np.zeros((4, 3))
    mesh[:, 0] = np.arange(4) / 4
    target = np.array([[0, 0, 0], [0.125, 0, 0], [0.3, 0, 0]])
    overlap = np.broadcast_to([[1.2, 0.1j], [-0.1j, 0.9]], (4, 2, 2))
    target_overlap = np.broadcast_to([[1.1, 0.2], [0.2, 1.3]], (3, 2, 2))
    diagonal = np.cos(2 * np.pi * mesh[:, 0])
    fock = np.zeros((2, 4, 2, 2), dtype=complex)
    fock[:, :, 0, 0] = diagonal
    fock[:, :, 0, 1] = 0.4 + 0.2j
    fock[:, :, 1, 0] = fock[:, :, 0, 1].conj()
    fock[1] *= 1.6
    transform = np.broadcast_to(np.eye(2, dtype=complex), (3, 2, 2)).copy()
    transform[:, 1, 0] = 0.2 * np.exp(2j * np.pi * target[:, 0])
    transform[:, 0, 0] = 1.3
    source = orth.orthogonalize_operator(fock, orth.metric_factor(overlap, gauge))
    orthogonal = interpolate(source, mesh, target, dim=1, nk_list=[4, 1, 1],
                             lattice=np.eye(3), centers=np.zeros((2, 3)), scheme='ws')
    ao = orth.congruence(orthogonal, orth.metric_factor(target_overlap, gauge))
    transformed = orth.congruence(ao, transform)
    changed_metric = orth.congruence(target_overlap, transform)
    expected = np.linalg.eigvalsh(orthogonal)
    for s, k in np.ndindex(expected.shape[:2]):
        np.testing.assert_allclose(eigvalsh(ao[s, k], target_overlap[k]), expected[s, k], atol=1e-13)
        np.testing.assert_allclose(eigvalsh(transformed[s, k], changed_metric[k]),
                                   expected[s, k], atol=1e-13)
    np.testing.assert_allclose(expected[:, 0], [eigvalsh(f[0], overlap[0]) for f in fock],
                               atol=1e-13)


@pytest.mark.parametrize('interpolator,shape',
                         [(interpolate, (1, 2, 2, 2)), (interpolate_tk_object, (1, 1, 2, 2, 2))],
                         ids=['static', 'dynamic'])
@pytest.mark.parametrize('centers', [np.zeros((1, 3)), np.zeros((3, 3)), np.zeros((2, 2)),
                                    np.full((2, 3), np.nan)],
                         ids=['too-few', 'too-many', 'wrong-dimension', 'nonfinite'])
def test_wigner_seitz_rejects_invalid_centers(interpolator, shape, centers):
    mesh = np.array([[0, 0, 0], [0.5, 0, 0]])
    with pytest.raises(ValueError, match='centers'):
        interpolator(np.zeros(shape), mesh, mesh, nk_list=[2, 1, 1], scheme='ws',
                     lattice=np.eye(3), centers=centers)


def test_dynamic_interpolation_uses_the_same_kernel():
    mesh = np.array([[0, 0, 0], [0.5, 0, 0]])
    target = np.array([[0.1, 0, 0], [0.3, 0, 0], [0.4, 0, 0]])
    matrices = np.arange(16).reshape(2, 1, 2, 2, 2).astype(complex)
    kwargs = dict(nk_list=[2, 1, 1])
    expected = np.array([interpolate(block, mesh, target, **kwargs) for block in matrices])
    np.testing.assert_allclose(interpolate_tk_object(matrices, mesh, target, **kwargs), expected)
    with pytest.raises(ValueError, match='Use interpolate_tk_object'):
        interpolate(matrices, mesh, target, **kwargs)


@pytest.mark.parametrize('scheme', ['wannier', 'ws'])
def test_dynamic_interpolation_preserves_time_and_spin(scheme):
    mesh = np.zeros((4, 3))
    mesh[:, 0] = np.arange(4) / 4
    target = np.array([[0.1, 0, 0], [0.44, 0, 0]])
    amplitudes = np.array([0.0, 0.2, 0.9, 0.1, 1.0])

    def matrices(times, points):
        time = times[:, None, None]
        spin = np.array([1.0, 2.5])[None, :, None]
        phase = np.exp(-2j * np.pi * points[:, 0])[None, None, :]
        result = np.zeros((len(times), 2, len(points), 2, 2), dtype=complex)
        result[..., 0, 0] = spin + time
        result[..., 0, 1] = (spin + 1j * time) * phase
        result[..., 1, 0] = time * spin * phase.conj()
        return result

    source = matrices(amplitudes, mesh)
    kwargs = dict(nk_list=[4, 1, 1], dim=1, scheme=scheme,
                  lattice=np.eye(3), centers=np.zeros((2, 3)))
    expected = matrices(amplitudes, target)
    result = interpolate_tk_object(source, mesh, target, **kwargs)
    assert result.shape == (5, 2, 2, 2, 2)
    np.testing.assert_allclose(result, expected, atol=1e-13, rtol=0)
    hermitian = (expected + expected.swapaxes(-1, -2).conj()) / 2
    np.testing.assert_allclose(interpolate_tk_object(source, mesh, target, hermi=True, **kwargs),
                               hermitian, atol=1e-13, rtol=0)
