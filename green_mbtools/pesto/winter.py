from itertools import product

import numpy as np

from . import dyson, ft


def _on_tau_mesh(obj_tk, tau_mesh, tau_mesh_inter):
    tau = np.asarray(tau_mesh, dtype=float)
    if (obj_tk.ndim < 4 or tau.shape != (obj_tk.shape[0],) or not len(tau)
            or not np.isfinite(tau).all() or np.any(np.diff(tau) <= 0)):
        raise ValueError('tau_mesh must be finite, strictly increasing, and match axis 0')
    if tau_mesh_inter is None:
        return obj_tk

    target = np.asarray(tau_mesh_inter, dtype=float)
    if (target.ndim != 1 or not len(target) or not np.isfinite(target).all()
            or np.any(target < tau[0]) or np.any(target > tau[-1])):
        raise ValueError('tau_mesh_inter must be a finite vector within tau_mesh')
    if len(tau) == 1:
        return np.broadcast_to(obj_tk, (len(target), *obj_tk.shape[1:]))

    # Work inside the sampled interval. In imaginary time, the values
    # at 0+ and beta- are distinct even when the mesh includes both ends.
    right = np.clip(np.searchsorted(tau, target, side='right'), 1, len(tau) - 1)
    left = right - 1
    fraction = (target - tau[left]) / (tau[right] - tau[left])
    fraction = fraction.reshape((-1,) + (1,) * (obj_tk.ndim - 1))
    return (1 - fraction) * obj_tk[left] + fraction * obj_tk[right]


def interpolate(obj_k, kmesh, kpts_inter, dim=3, hermi=False, debug=False, nk_list=None,
                *, scheme='legacy', lattice=None, centers=None, tau_mesh=None,
                tau_mesh_inter=None):
    """Wannier-interpolate matrices with shape (..., nk, nao, nao).

    Momentum interpolation acts independently at each spin and time.
    Both k meshes are in fractional reciprocal coordinates. Supply nk_list for a full
    uniform mesh with independent axis sizes. Without it the legacy mode
    infers a cubic or square mesh from dim.

    The WS scheme uses lattice vectors (rows) and Cartesian orbital
    centers in the same units. The first dim axes are periodic. Inputs
    must already be in the desired interpolation gauge. For Fock matrices
    in a nonorthogonal basis, use pesto.orth for the metric transforms.

    Set hermi for Hermitian quantities. This symmetrizes the result on
    the final two axes.

    For time-dependent data, tau_mesh describes axis 0. If tau_mesh_inter
    is supplied, linearly resample along that axis within the source
    interval before interpolating k. By default the time samples are
    preserved. Time interpolation is separate from the IR transforms.
    """
    obj_k = np.asarray(obj_k)
    if tau_mesh is not None or tau_mesh_inter is not None:
        if tau_mesh is None:
            raise ValueError('tau_mesh_inter requires the source tau_mesh')
        obj_k = _on_tau_mesh(obj_k, tau_mesh, tau_mesh_inter)
    nk, nao, _ = obj_k.shape[-3:]
    flat = obj_k.reshape(-1, nk, nao, nao)
    if scheme == 'ws':
        result = wigner_seitz_interpolate(flat, kmesh, kpts_inter, nk_list,
                                         lattice, centers, dim=dim)
    elif scheme == 'legacy':
        if nk_list is None:
            if dim not in (2, 3):
                raise ValueError('Supply nk_list for a mesh other than 2D or 3D')
            width = int(np.cbrt(nk)) if dim == 3 else int(np.sqrt(nk))
            nk_list = (width, width, width if dim == 3 else 1)
        rmesh = ft.construct_rmesh(*nk_list)
        _, frk = ft.compute_fourier_coefficients(kmesh, rmesh)
        weights = np.ones(nk)
        real = [ft.k_to_real(frk, block, weights) for block in flat]
        if debug:
            center = np.where(np.all(rmesh == 0, axis=1))[0][0]
            for i in range(nk_list[0]):
                print('obj_i[', i - nk_list[0] // 2, ', 0, 0] = ')
                print(np.diag(real[0][center - nk_list[0] // 2 + i].real))
        fkr_int, _ = ft.compute_fourier_coefficients(kpts_inter, rmesh)
        result = np.array([ft.real_to_k(fkr_int, block) for block in real])
    else:
        raise ValueError(f'Unknown interpolation scheme: {scheme}')

    if hermi:
        symmetrized = (result + result.swapaxes(-1, -2).conj()) / 2
        if scheme == 'legacy' or debug:
            print('The largest Hermitization error = ', np.max(np.abs(symmetrized - result)))
        result = symmetrized
    return result.reshape(*obj_k.shape[:-3], len(kpts_inter), nao, nao)


def interpolate_tk_object(obj_tk, kmesh, kpts_inter, dim=3, hermi=False, debug=False,
                          nk_list=None, *, scheme='legacy', lattice=None, centers=None,
                          tau_mesh=None, tau_mesh_inter=None):
    """Interpolate (tau, spin, k, orbital, orbital) data.

    Each time and spin slice uses the same k interpolation kernel. The
    result has shape (ntau, nspin, nk_target, norb, norb), with ntau taken
    from tau_mesh_inter when resampling time. See interpolate for options.
    """
    return interpolate(obj_tk, kmesh, kpts_inter, dim, hermi, debug, nk_list,
                       scheme=scheme, lattice=lattice, centers=centers,
                       tau_mesh=tau_mesh, tau_mesh_inter=tau_mesh_inter)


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
    nk = np.asarray(nk_list, dtype=int)
    origin = kmesh[0]
    rmesh = ft.construct_rmesh(*nk)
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


def interpolate_G(
    Fk, Sigma_tk, mu, Sk, kmesh, kpts_inter, ir, dim=3,
    hermi=False, debug=False, nk_list=None
):
    """Interpolate Green's function from full BZ k-mesh to specified k-points

    Parameters
    ----------
    Fk : numpy.ndarray
        Fock matrix
    Sigma_tk : numpy.ndarray
        Self-energy on imaginar time axis
    mu : float
        Chemical potential
    Sk : numpy.ndarray
        overlap matrix
    kmesh : numpy.ndarray
        input k-mesh in the Brillouin zone
    kpts_inter : numpy.ndarray
        interpolation k-points
    ir : IR_factory
        handler for Fourier transforms between imaginary time and Matsubara frequencies
    dim : int, optional
        dimensionality of lattice, by default 3; used only when nk_list is not given
    hermi : bool, optional
        Is Green's function expected to be Hermitian, by default False
    debug : bool, optional
        print extra messages for debugging, by default False
    nk_list : array-like of 3 ints, optional
        k-mesh dimensions [nkx, nky, nkz] from params/nk_list in the HDF5 input.
        Takes precedence over `dim` when provided.

    Returns
    -------
    numpy.ndarray
        Green's function interpolated on k-points

    Raises
    ------
    ValueError
        if `dim` other than 2 or 3 is specified and nk_list is not provided
    """
    ns, Nk, nao = Fk.shape[:3]
    if nk_list is None and dim != 3 and dim != 2:
        raise ValueError(
            "Wannier interpolation only supports 3D and 2D systems."
        )
    nts = ir.nts

    if Sigma_tk is not None:
        assert nts == Sigma_tk.shape[0], \
            "Number of imaginary time points mismatches: the IR grid has " \
            "{} points, Sigma_tk has {}.".format(nts, Sigma_tk.shape[0])

    if Sk is not None:
        print("Interpolating overlap...")
        Sk_int = interpolate(Sk, kmesh, kpts_inter, dim, hermi, debug, nk_list=nk_list)
    else:
        Sk_int = None

    print("Interpolating Fock...")
    Fk_int = interpolate(Fk, kmesh, kpts_inter, dim, hermi, debug, nk_list=nk_list)
    # FIXME Too memory demanding and too slow as well.
    if Sigma_tk is not None:
        print("Interpolating self-energy...")
        Sigma_tk_int = interpolate(
            Sigma_tk, kmesh, kpts_inter, dim, hermi, debug, nk_list=nk_list,
            tau_mesh=ir.tau_mesh,
        )
    else:
        Sigma_tk_int = None

    # Optional: Orthogonalization before Dyson

    # Solve Dyson
    Gtk_int = dyson.solve_dyson(Fk_int, Sk_int, Sigma_tk_int, mu, ir)

    return Gtk_int, Sigma_tk_int, ir.tau_mesh, Fk_int, Sk_int
