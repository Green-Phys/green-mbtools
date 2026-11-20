from itertools import product

import numpy as np

"""
Fourier transform between real and reciprocal space
"""


def construct_rmesh(nkx, nky, nkz):
    """Generate real-space mesh, in the units of lattice translation vectors. e.g.,

    .. code-block:: python

        nkx = 6
        L = (nkx - 1) // 2  # = 2
        rx = -2, -1, 0, 1, 2, 3

    Parameters
    ----------
    nkx : int
        number of k-points in the x direction
    nky : int
        number of k-points in the y direction
    nkz : int
        number of k-points in the z direction

    Returns
    -------
    numpy.ndarray
        real-space mesh
    """
    Lx, Ly, Lz = (nkx - 1) // 2, (nky - 1) // 2, (nkz - 1) // 2
    leftx, lefty, leftz = (nkx - 1) % 2, (nky - 1) % 2, (nkz - 1) % 2

    rx = np.linspace(-Lx, Lx+leftx, nkx, endpoint=True)
    ry = np.linspace(-Ly, Ly+lefty, nky, endpoint=True)
    rz = np.linspace(-Lz, Lz+leftz, nkz, endpoint=True)
    RX, RY, RZ = np.meshgrid(rx, ry, rz)
    rmesh = np.array([RX.flatten(), RY.flatten(), RZ.flatten()]).T

    return rmesh


def construct_symmetric_rmesh(nkx, nky, nkz):
    """Generate a real-space mesh that is symmetric along coordinate axes. e.g.,

    .. code-block:: python

        nkx = 6
        L = (nkx - 1) // 2  # = 2
        rx = -3, -2, -1, 0, 1, 2, 3

    Parameters
    ----------
    nkx : int
        number of k-points in the x direction
    nky : int
        number of k-points in the y direction
    nkz : int
        number of k-points in the z direction

    Returns
    -------
    numpy.ndarray
        unique / symmetric real-space mesh
    """
    Lx, Ly, Lz = (nkx - 1) // 2, (nky - 1) // 2, (nkz - 1) // 2
    leftx, lefty, leftz = (nkx - 1) % 2, (nky - 1) % 2, (nkz - 1) % 2

    rx = np.linspace(-Lx, Lx + leftx, nkx, endpoint=True)
    ry = np.linspace(-Ly, Ly + lefty, nky, endpoint=True)
    rz = np.linspace(-Lz, Lz + leftz, nkz, endpoint=True)
    RX, RY, RZ = np.meshgrid(rx, ry, rz)
    rmesh = np.array([RX.flatten(), RY.flatten(), RZ.flatten()]).T
    pm_rmesh = np.append(rmesh, -rmesh, axis=0)
    rmesh = np.unique(pm_rmesh, axis=0)

    return rmesh


def compute_fourier_coefficients(kmesh, rmesh):
    """Compute Fourier coefficients for direct and inverse transforms between k and real space

    Parameters
    ----------
    kmesh : numpy.ndarray
        k-mesh of shape (nk, 3)
    rmesh : numpy.ndarray
        real-space mesh

    Returns
    -------
    numpy.ndarray
        coefficients to transform from r to k space
    numpy.ndarray
        coefficients to transform from k to r space
    """
    fkr = np.zeros((kmesh.shape[0], rmesh.shape[0]), dtype=complex)
    frk = np.zeros((rmesh.shape[0], kmesh.shape[0]), dtype=complex)
    for ik, k in enumerate(kmesh):
        for jr, r in enumerate(rmesh):
            dp = 2.j*np.pi*np.dot(k, r)
            # coefficients from r to k
            fkr[ik, jr] = np.exp(-dp)
            # coefficients from k to r
            frk[jr, ik] = np.exp(dp)

    return fkr, frk


def k_to_real(frk, obj_k, weights):
    """Perform Fourier transform from reciprocal to real space

    Parameters
    ----------
    frk : numpy.ndarray
        coefficients to transform from k to r space
    obj_k : numpy.ndarray
        Reciprocal space object
    weights : numpy.ndarray
        Fourier coefficient's degeneracy weights

    Returns
    -------
    numpy.ndarray
        Real space (inverse Fourier transformed) object
    """
    obj_i = np.einsum("k...,k,ki->i...", obj_k, weights, frk.conj().T)
    obj_i /= np.sum(weights)
    return obj_i


def real_to_k(fkr, obj_i):
    """Perform Fourier transform from real to reciprocal space

    Parameters
    ----------
    fkr : numpy.ndarray
        coefficients to transform from r to k space
    obj_i : numpy.ndarray
        Real space (inverse Fourier transformed) object

    Returns
    -------
    numpy.ndarray
        Reciprocal space object
    """
    original_shape = obj_i.shape
    obj_k = np.dot(fkr.conj(), obj_i.reshape(original_shape[0], -1))
    obj_k = obj_k.reshape((obj_k.shape[0],) + original_shape[1:])
    return obj_k


def _ws_phases(kpts, origin, rmesh, nk, lattice, displacement, dim):
    supercell = nk[:, None] * lattice
    fractional = (rmesh + displacement) / nk
    wrap = -np.rint(fractional).astype(int)
    wrap[:, dim:] = 0
    reduced = fractional + wrap

    # A shorter image must lie inside the sphere defined by the rounded
    # image. The columns of the inverse supercell bound its fractional
    # coordinates, so the search also works for nonorthogonal lattices.
    radius = np.linalg.norm(reduced @ supercell, axis=-1).max()
    scale = np.linalg.norm(supercell, axis=1).max()
    tolerance = 1e-10 * scale
    bounds = np.floor((radius + tolerance) * np.linalg.norm(
        np.linalg.inv(supercell), axis=0) + 0.5).astype(int)
    bounds[dim:] = 0
    shifts = np.array(list(product(*(range(-b, b + 1) for b in bounds))))
    distances = np.linalg.norm((reduced[:, None, :] + shifts) @ supercell, axis=-1)
    shortest = np.isclose(distances, distances.min(axis=1, keepdims=True),
                          rtol=0, atol=tolerance)
    rows, cols = np.where(shortest)
    translations = nk * (wrap[rows] + shifts[cols])

    # The DFT coefficient includes a mesh-offset phase for each aliased
    # translation. Remove that phase when evaluating the selected image.
    exponent = kpts @ (rmesh[rows] + translations).T - origin @ translations.T
    image_phases = np.exp(2j * np.pi * exponent)
    phases = np.zeros((len(rmesh), len(kpts)), dtype=complex)
    np.add.at(phases, rows, image_phases.T)
    return (phases / shortest.sum(axis=1)[:, None]).T


def wigner_seitz_interpolate(obj_k, kmesh, kpts, nk_list, lattice, centers, dim=3):
    """Interpolate a static full-mesh tensor using orbital-center distances.

    The tensor has shape ``(spin, k, orbital, orbital)``. The k-points use
    fractional reciprocal coordinates. The three lattice vectors are rows
    of ``lattice``, and ``centers`` has one Cartesian center per orbital in
    the same length units. Only the first ``dim`` axes are periodic.
    """
    obj_k = np.asarray(obj_k)
    kmesh, kpts, lattice, centers = (np.asarray(x, dtype=float)
                                     for x in (kmesh, kpts, lattice, centers))
    nk = np.asarray(nk_list, dtype=float)
    if (dim not in (1, 2, 3) or nk.shape != (3,) or not np.isfinite(nk).all()
            or np.any(nk < 1) or not np.array_equal(nk, np.rint(nk))
            or np.any(nk[dim:] != 1)):
        raise ValueError('Wigner–Seitz interpolation requires three positive mesh sizes '
                         'and size one on nonperiodic axes')
    nk = nk.astype(int)
    if (kmesh.shape != (np.prod(nk), 3) or kpts.ndim != 2 or kpts.shape[1] != 3
            or len(kpts) == 0
            or not np.isfinite(kmesh).all() or not np.isfinite(kpts).all()
            or not np.allclose(kmesh[:, dim:], 0) or not np.allclose(kpts[:, dim:], 0)):
        raise ValueError('Expected finite full-mesh and target points on the periodic axes')
    origin = kmesh[0]
    grid = (kmesh - origin) * nk
    grid_points = np.rint(grid).astype(int)
    if (not np.allclose(grid, grid_points, atol=1e-8, rtol=0)
            or len(np.unique(grid_points % nk, axis=0)) != len(kmesh)):
        raise ValueError('Expected a complete uniform k mesh with unique points')
    if (lattice.shape != (3, 3) or not np.isfinite(lattice).all()
            or np.linalg.matrix_rank(lattice) != 3):
        raise ValueError('Expected three linearly independent lattice vectors')
    if (obj_k.ndim != 4 or obj_k.shape[1] != len(kmesh) or obj_k.size == 0
            or obj_k.shape[-2] != obj_k.shape[-1]
            or centers.shape != (obj_k.shape[-1], 3) or not np.isfinite(centers).all()):
        raise ValueError('Expected (spin, k, orbital, orbital) data and one center per orbital')

    rmesh = construct_rmesh(*nk)
    inverse = np.exp(-2j * np.pi * rmesh @ kmesh.T) / len(kmesh)
    ns, _, nao, _ = obj_k.shape
    coefficients = (inverse @ obj_k.reshape(ns, len(kmesh), -1)).reshape(obj_k.shape)
    positions, groups = np.unique(centers, axis=0, return_inverse=True)
    fractional = positions @ np.linalg.inv(lattice)
    blocks = [np.flatnonzero(groups == i) for i in range(len(positions))]
    result = np.empty((ns, len(kpts), nao, nao), dtype=complex)

    # All orbitals on a center share the same phase for a given partner
    # center. In particular the two spinor components keep the same center.
    for i, a in enumerate(blocks):
        for j, b in enumerate(blocks):
            phases = _ws_phases(kpts, origin, rmesh, nk, lattice,
                                fractional[j] - fractional[i], dim)
            block = coefficients[..., a[:, None], b]
            interpolated = phases @ block.reshape(ns, len(rmesh), -1)
            result[..., a[:, None], b] = interpolated.reshape(ns, len(kpts), len(a), len(b))
    return result
