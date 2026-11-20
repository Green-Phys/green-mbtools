import numpy as np

from . import ft
from . import dyson


# Only work for full_bz object
def interpolate(obj_k, kmesh, kpts_inter, dim=3, hermi=False, debug=False, nk_list=None,
                *, scheme='legacy', lattice=None, centers=None):
    """Perform Wannier interpolation for static quantities

    Parameters
    ----------
    obj_k : numpy.ndarray
        input object on full Brillouin zone k-mesh, of shape (ns, nk, nao, nao)
    kmesh : numpy.ndarray
        original k-mesh (in scaled units)
    kpts_inter : numpy.ndarray
        k-points to interpolate on (in scaled units)
    dim : int, optional
        dimensionality of crystal (2D or 3D), used only when nk_list is not given
    hermi : bool, optional
        set to True if the interpolated matrix Hermitian, by default False
    debug : bool, optional
        set to True if debug information needs to be printed, by default False
    nk_list : array-like of 3 ints, optional
        k-mesh dimensions [nkx, nky, nkz] read from params/nk_list in the HDF5
        input file.  Takes precedence over `dim` when provided.
    scheme : {'legacy', 'ws'}, optional
        Use the original rectangular grid or orbital-center Wigner–Seitz images.
        The WS scheme requires ``nk_list``, ``lattice``, and ``centers`` and
        uses ``dim`` to determine which axes are periodic. With ``hermi=True``
        it checks Hermiticity and removes roundoff-sized residuals.
    lattice, centers : array-like, optional
        For WS, lattice vectors as three rows and one Cartesian center per
        orbital in the same units. Centers must describe the interpolation gauge.

    Returns
    -------
    numpy.ndarray
        Interpolated tensor

    Raises
    ------
    ValueError
        if `dim` other than 2 or 3 is specified and nk_list is not provided
    """
    if scheme == 'ws':
        if nk_list is None or lattice is None or centers is None:
            raise ValueError('WS interpolation requires nk_list, lattice and centers')
        if hermi:
            obj_k = _checked_hermitian(np.asarray(obj_k), 'source matrices')
        result = ft.wigner_seitz_interpolate(obj_k, kmesh, kpts_inter, nk_list,
                                             lattice, centers, dim=dim)
        if hermi:
            result = _checked_hermitian(result, 'WS-interpolated matrices', debug=debug)
        return result
    if scheme != 'legacy':
        raise ValueError(f'Unknown interpolation scheme: {scheme}')

    ns, Nk, nao = obj_k.shape[:3]
    if nk_list is not None:
        nkx, nky, nkz = nk_list
        rmesh = ft.construct_rmesh(nkx, nky, nkz)
        nk = nkx
    elif dim == 3:
        nk = int(np.cbrt(Nk))
        rmesh = ft.construct_rmesh(nk, nk, nk)
    elif dim == 2:
        nk = int(np.sqrt(Nk))
        rmesh = ft.construct_rmesh(nk, nk, 1)
    else:
        raise ValueError(
            "Wannier interpolation only supports 3D and 2D systems."
        )

    fkr, frk = ft.compute_fourier_coefficients(kmesh, rmesh)
    weights = [1] * kmesh.shape[0]
    obj_i = np.array([ft.k_to_real(frk, obj_k[s], weights) for s in range(ns)])
    if debug:
        center = np.where(np.all(rmesh == (0., 0., 0.), axis=1))[0][0]
        for i in range(nk):
            print("obj_i[", i-nk//2, ", 0, 0] = ")
            print(np.diag(obj_i[0, center - nk//2+i].real))

    fkr_int, frk_int = ft.compute_fourier_coefficients(kpts_inter, rmesh)
    obj_k_int = np.array([ft.real_to_k(fkr_int, obj_i[s]) for s in range(ns)])

    if hermi:
        error = 0.0
        for s in range(ns):
            for ik in range(kpts_inter.shape[0]):
                obj = obj_k_int[s, ik]
                obj_sym = 0.5 * (obj + obj.conj().T)
                error = max(error, np.max(np.abs(obj_sym - obj)))
                obj_k_int[s, ik] = obj_sym
        print("The largest Hermitization error = ", error)

    return obj_k_int


def _adjoint(matrix):
    return matrix.swapaxes(-1, -2).conj()


def _checked_hermitian(matrix, name, debug=False):
    if matrix.ndim < 2 or matrix.shape[-1] != matrix.shape[-2] or matrix.size == 0:
        raise ValueError(f'Expected nonempty square {name}')
    adjoint = _adjoint(matrix)
    error = np.max(np.abs(matrix - adjoint))
    if not np.isfinite(error) or error > 1e-8:
        raise ValueError(f'{name} have max |A - A†| = {error:.6g}, expected at most 1e-8')
    if debug:
        print(f'{name}: max |A - A†| = {error:.6g}')
    return (matrix + adjoint) / 2


def _overlap_factor(overlap, shape, gauge, cutoff, name):
    metric = _checked_hermitian(np.broadcast_to(overlap, shape), name)
    values, vectors = np.linalg.eigh(metric)
    if values.min() <= cutoff:
        raise ValueError(f'{name} have minimum eigenvalue {values.min():.6g} at or below '
                         f'{cutoff:.6g}. Choose one fixed retained subspace for all k points.')
    if gauge == 'lowdin':
        factor = (vectors * np.sqrt(values)[..., None, :]) @ _adjoint(vectors)
    else:
        factor = _adjoint(np.linalg.cholesky(metric))
    return metric, factor


def interpolate_fock(fock, overlap, kmesh, kpts_inter, *, nk_list, lattice, centers,
                     target_overlap=None, gauge='lowdin', output_basis='orthogonal',
                     output_transform=None, overlap_cutoff=1e-6, dim=3, debug=False):
    """Wigner–Seitz-interpolate a Fock matrix in a fixed, conditioned subspace.

    ``fock`` has shape ``(spin, k, orbital, orbital)``. Source and target
    overlaps may be spin independent. The input Fock and overlap must use
    the same orbital ordering and centers at all mesh points. If projection
    is needed, apply the same retained subspace to the source and target
    data before calling this function. The cutoff checks conditioning.

    ``gauge`` selects the source metric factorization (``lowdin`` or
    ``cholesky``). For ``output_basis='ao'``, provide the directly evaluated
    ``target_overlap`` in the input orbital basis. An optional square
    ``output_transform`` gives the coefficients of another basis in those
    orbitals, with leading dimensions broadcast over spin and path. Its
    columns must span the same retained subspace.

    Returns the path Fock matrix and its metric. The metric is ``None`` for
    orthogonal output, where the eigensolver uses the identity.
    """
    fock = np.asarray(fock)
    if fock.ndim != 4 or fock.shape[-1] != fock.shape[-2] or fock.size == 0:
        raise ValueError('Expected Fock matrices with shape (spin, k, orbital, orbital)')
    if gauge not in ('lowdin', 'cholesky'):
        raise ValueError(f'Unknown interpolation gauge: {gauge}')
    if output_basis not in ('ao', 'orthogonal'):
        raise ValueError(f'Unknown output basis: {output_basis}')
    if not np.isfinite(overlap_cutoff) or overlap_cutoff <= 0:
        raise ValueError('Overlap cutoff must be positive and finite')
    if output_basis == 'ao' and target_overlap is None:
        raise ValueError('AO output requires directly evaluated target_overlap')
    if output_transform is not None and output_basis != 'ao':
        raise ValueError('output_transform requires output_basis="ao"')

    _, source_factor = _overlap_factor(overlap, fock.shape, gauge, overlap_cutoff,
                                       'source overlap matrices')
    if target_overlap is not None:
        path_shape = (fock.shape[0], len(kpts_inter), *fock.shape[-2:])
        metric, target_factor = _overlap_factor(target_overlap, path_shape, gauge,
                                                overlap_cutoff, 'target overlap matrices')

    # For S = R† R, reduce F c = E S c to H = R^-† F R^-1.
    # Solve twice to avoid explicitly forming inverse metric factors.
    left = np.linalg.solve(_adjoint(source_factor), fock)
    standard = _adjoint(np.linalg.solve(_adjoint(source_factor), _adjoint(left)))
    path = interpolate(standard, kmesh, kpts_inter, dim=dim, hermi=True, debug=debug,
                       nk_list=nk_list, scheme='ws', lattice=lattice, centers=centers)
    if output_basis == 'orthogonal':
        return path, None

    # Reconstruct F in the target metric using the same gauge. This
    # congruence preserves the interpolated generalized eigenvalues.
    path = _adjoint(target_factor) @ path @ target_factor
    if output_transform is not None:
        change = np.asarray(output_transform)
        if change.shape[-2:] != path.shape[-2:]:
            raise ValueError('output_transform must be square in the retained basis')
        change = np.broadcast_to(change, path.shape)
        path = _adjoint(change) @ path @ change
        metric = _adjoint(change) @ metric @ change
        metric, _ = _overlap_factor(metric, path.shape, gauge, overlap_cutoff,
                                    'transformed overlap matrices')
    return _checked_hermitian(path, 'target Fock matrices'), metric


# Only work for full_bz object
# TODO merge interpolate_tk_object and interpolate
def interpolate_tk_object(obj_tk, kmesh, kpts_inter, dim=3, hermi=False, debug=False, nk_list=None):
    """Perform Wannier interpolation for dynamic quantities

    Parameters
    ----------
    obj_k : numpy.ndarray
        input object on full Brillouin zone k-mesh, of shape (ntau, ns, nk, nao, nao)
    kmesh : numpy.ndarray
        original k-mesh (in scaled units)
    kpts_inter : numpy.ndarray
        k-points to interpolate on (in scaled units)
    dim : int, optional
        dimensionality of crystal (2D or 3D), used only when nk_list is not given
    hermi : bool, optional
        set to True if the interpolated matrix Hermitian, by default False
    debug : bool, optional
        set to True if debug information needs to be printed, by default False
    nk_list : array-like of 3 ints, optional
        k-mesh dimensions [nkx, nky, nkz] read from params/nk_list in the HDF5
        input file.  Takes precedence over `dim` when provided.

    Returns
    -------
    numpy.ndarray
        Interpolated tensor

    Raises
    ------
    ValueError
        if `dim` other than 2 or 3 is specified and nk_list is not provided
    """
    nts, ns, Nk, nao = obj_tk.shape[:4]
    if nk_list is not None:
        nkx, nky, nkz = nk_list
        rmesh = ft.construct_rmesh(nkx, nky, nkz)
    elif dim == 3:
        nk = int(np.cbrt(Nk))
        rmesh = ft.construct_rmesh(nk, nk, nk)
    elif dim == 2:
        nk = int(np.sqrt(Nk))
        rmesh = ft.construct_rmesh(nk, nk, 1)
    else:
        raise ValueError(
            "Wannier interpolation only supports 3D and 2D systems."
        )
    fkr, frk = ft.compute_fourier_coefficients(kmesh, rmesh)
    weights = [1]*kmesh.shape[0]
    obj_ti = np.array(
        [
            ft.k_to_real(
                frk, obj_tk[it, s],
                weights
            ) for it in range(nts) for s in range(ns)
        ]
    )

    if debug:
        center = np.where(np.all(rmesh == (0., 0., 0.), axis=1))[0][0]
        for i in range(nk):
            print("obj_i[", i - nk // 2, ", 0, 0] = ")
            print(np.diag(obj_ti[0, center - nk // 2 + i].real))

    fkr_int, frk_int = ft.compute_fourier_coefficients(kpts_inter, rmesh)
    obj_tk_int = np.array(
        [ft.real_to_k(fkr_int, obj_ti[its]) for its in range(nts * ns)]
    )

    if hermi:
        error = 0.0
        for its in range(nts*ns):
            for ik in range(kpts_inter.shape[0]):
                obj = obj_tk_int[its, ik]
                obj_sym = 0.5 * (obj + obj.conj().T)
                error = max(error, np.max(np.abs(obj_sym - obj)))
                obj_tk_int[its, ik] = obj_sym
        print("The largest Hermitization error = ", error)
    obj_tk_int = obj_tk_int.reshape(nts, ns, kpts_inter.shape[0], nao, nao)

    return obj_tk_int


# Only work for full_bz object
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
        Sigma_tk_int = interpolate_tk_object(
            Sigma_tk, kmesh, kpts_inter, dim, hermi, debug, nk_list=nk_list
        )
    else:
        Sigma_tk_int = None

    # Optional: Orthogonalization before Dyson

    # Solve Dyson
    Gtk_int = dyson.solve_dyson(Fk_int, Sk_int, Sigma_tk_int, mu, ir)

    return Gtk_int, Sigma_tk_int, ir.tau_mesh, Fk_int, Sk_int
