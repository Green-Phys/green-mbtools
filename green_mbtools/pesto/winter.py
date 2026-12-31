import numpy as np

from . import dyson, ft


def interpolate(obj_k, kmesh, kpts_inter, dim=3, hermi=False, debug=False, nk_list=None,
                *, scheme='wannier', lattice=None, centers=None):
    """Interpolate static matrices in k in the supplied orbital basis.

    Use ``pesto.orth`` for metric transformations when required.

    Parameters
    ----------
    obj_k : array_like
        Matrices of shape (ns, nk, norb, norb) or (nk, norb, norb).
    kmesh : array_like, shape (nk, 3)
        Full uniform source mesh in fractional reciprocal coordinates.
    kpts_inter : array_like, shape (nk_target, 3)
        Target points in fractional reciprocal coordinates.
    dim : int, optional
        Number of periodic axes, starting with the first lattice vector.
        Defaults to 3. Used for mesh inference in Wannier mode.
    hermi : bool, optional
        Symmetrize each interpolated matrix with its adjoint. Default is False.
    debug : bool, optional
        Print real-space diagnostics in Wannier mode or the Hermitization
        error when using WS with ``hermi=True``.
    nk_list : sequence of three ints, optional
        Source mesh dimensions. Required for WS. Wannier mode infers a
        square or cubic mesh if omitted.
    scheme : {'wannier', 'ws'}, optional
        Use rectangular translations (default) or shortest orbital-pair
        images with equal weights for tied distances.
    lattice : array_like, shape (3, 3), optional
        Lattice vectors as rows. Required for WS.
    centers : array_like, shape (norb, 3), optional
        Cartesian centers in orbital order, in the same length units as
        ``lattice``. Required for WS.

    Returns
    -------
    numpy.ndarray
        Input shape with nk replaced by nk_target. The spin axis is
        preserved when present.

    Raises
    ------
    ValueError
        If ``obj_k`` has fewer than three or more than four dimensions,
        or if ``scheme`` is unknown. Wannier interpolation requires
        ``dim`` to be 2 or 3 when ``nk_list`` is omitted. WS interpolation
        rejects invalid mesh dimensions, lattice vectors or orbital centers.
    """
    obj_k = np.asarray(obj_k)
    if obj_k.ndim not in (3, 4):
        raise ValueError('Expected static matrices. Use interpolate_tk_object for time-dependent data.')
    spinless = obj_k.ndim == 3
    batches = obj_k[None] if spinless else obj_k
    result = _interpolate_k(batches, kmesh, kpts_inter, dim, hermi, debug, nk_list,
                            scheme, lattice, centers)
    return result[0] if spinless else result


def interpolate_tk_object(obj_tk, kmesh, kpts_inter, dim=3, hermi=False, debug=False,
                          nk_list=None, *, scheme='wannier', lattice=None, centers=None):
    """Interpolate in k independently at each imaginary time and spin.

    Parameters
    ----------
    obj_tk : array_like, shape (nt, ns, nk, norb, norb)
        Time-dependent matrices in the intended interpolation basis.
    kmesh : array_like, shape (nk, 3)
        Full uniform source mesh in fractional reciprocal coordinates.
    kpts_inter : array_like, shape (nk_target, 3)
        Target points in fractional reciprocal coordinates.
    dim : int, optional
        Number of periodic axes, starting with the first lattice vector.
        Defaults to 3. Used for mesh inference in Wannier mode.
    hermi : bool, optional
        Symmetrize each interpolated matrix with its adjoint. Default is False.
    debug : bool, optional
        Print real-space diagnostics in Wannier mode or the Hermitization
        error when using WS with ``hermi=True``.
    nk_list : sequence of three ints, optional
        Source mesh dimensions. Required for WS. Wannier mode infers a
        square or cubic mesh if omitted.
    scheme : {'wannier', 'ws'}, optional
        Use rectangular translations (default) or shortest orbital-pair
        images with equal weights for tied distances.
    lattice : array_like, shape (3, 3), optional
        Lattice vectors as rows. Required for WS.
    centers : array_like, shape (norb, 3), optional
        Cartesian centers in orbital order, in the same length units as
        ``lattice``. Required for WS.

    Returns
    -------
    numpy.ndarray
        Matrices of shape (nt, ns, nk_target, norb, norb) with all time
        samples and spin components in the original order.

    Raises
    ------
    ValueError
        If ``obj_tk`` does not have five dimensions or ``scheme`` is unknown.
        Wannier interpolation requires ``dim`` to be 2 or 3 when ``nk_list``
        is omitted. WS interpolation rejects invalid mesh dimensions,
        lattice vectors or orbital centers.
    """
    obj_tk = np.asarray(obj_tk)
    nt, ns, nk, norb, _ = obj_tk.shape
    # Batch spin inside time so all slices share one set of Fourier phases,
    # then restore the axes in their original order.
    batches = obj_tk.reshape(nt * ns, nk, norb, norb)
    result = _interpolate_k(batches, kmesh, kpts_inter, dim, hermi, debug, nk_list,
                            scheme, lattice, centers)
    return result.reshape(nt, ns, len(kpts_inter), norb, norb)


def _interpolate_k(batches, kmesh, kpts_inter, dim, hermi, debug, nk_list,
                   scheme, lattice, centers):
    """Interpolate the k axis using Fourier phases shared across batches.

    Each batch represents one spin channel for static input or one
    time and spin pair for dynamic input. The caller restores the
    original leading axes after interpolation.

    Parameters
    ----------
    batches : numpy.ndarray, shape (nbatch, nk, norb, norb)
        Orbital matrices in the chosen interpolation basis.
    kmesh : array_like, shape (nk, 3)
        Full uniform source mesh in fractional reciprocal coordinates.
    kpts_inter : array_like, shape (nk_target, 3)
        Target points in fractional reciprocal coordinates.
    dim : int
        Number of periodic lattice directions for WS, or dimensionality
        for Wannier mesh inference.
    hermi : bool
        Average each output matrix with its adjoint.
    debug : bool
        Print real-space diagnostics for Wannier interpolation or the
        Hermitization error for WS when ``hermi`` is true.
    nk_list : sequence of three ints or None
        Source mesh dimensions. Only Wannier interpolation can infer
        these from a square or cubic mesh.
    scheme : {'wannier', 'ws'}
        Use rectangular translations for all orbital pairs or average
        the phases of the shortest periodic images for each pair.
    lattice : array_like, shape (3, 3) or None
        Lattice vectors as rows. Used only for WS.
    centers : array_like, shape (norb, 3) or None
        Cartesian orbital centers in the same units as the lattice.
        Used only for WS.

    Returns
    -------
    numpy.ndarray
        Matrices of shape (nbatch, nk_target, norb, norb) in batch order.

    Raises
    ------
    ValueError
        If the scheme is unknown, Wannier mesh inference is requested
        outside two or three dimensions, or WS receives invalid mesh
        dimensions, lattice vectors or orbital centers.
    """
    nk = batches.shape[1]
    if scheme == 'ws':
        result = wigner_seitz_interpolate(batches, kmesh, kpts_inter, nk_list,
                                          lattice, centers, dim=dim)
    elif scheme == 'wannier':
        kmesh = np.asarray(kmesh)
        kpts_inter = np.asarray(kpts_inter)
        if nk_list is None:
            if dim not in (2, 3):
                raise ValueError('Supply nk_list for a mesh other than 2D or 3D')
            width = int(np.cbrt(nk)) if dim == 3 else int(np.sqrt(nk))
            nk_list = (width, width, width if dim == 3 else 1)
        rmesh = ft.construct_rmesh(*nk_list)
        _, frk = ft.compute_fourier_coefficients(kmesh, rmesh)
        weights = np.ones(nk)
        real = [ft.k_to_real(frk, block, weights) for block in batches]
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
        if scheme == 'wannier' or debug:
            print('The largest Hermitization error = ', np.max(np.abs(symmetrized - result)))
        result = symmetrized
    return result


class _WSImageSearch:
    """Reuse the periodic supercell factorization for every center pair."""

    def __init__(self, supercell, dim):
        # In QR coordinates each new integer fixes one more component of
        # the distance. Visit long axes first (last column of R).
        lengths = np.linalg.norm(supercell, axis=1)
        self.tolerance = 1e-10 * lengths.max()
        self.axes = np.argsort(lengths[:dim])
        self.q, self.upper = np.linalg.qr(supercell[self.axes].T, mode='complete')

    def _search(self, axis, rows, distance):
        if axis < 0:
            yield rows, distance
            return
        residual = self.projected[rows, axis]
        for j in range(axis + 1, len(self.axes)):
            residual += self.upper[axis, j] * self.shifts[rows, self.axes[j]]
        spacing = self.upper[axis, axis]
        nearest = np.rint(-residual / spacing).astype(int)
        # Move outwards on either side of the nearest integer. Once a
        # partial distance exceeds the row's radius it can only grow.
        for direction in (1, -1):
            step = 0 if direction == 1 else -1
            while True:
                candidate = nearest + step
                length = np.hypot(distance, residual + spacing * candidate)
                keep = length <= self.best[rows] + self.tolerance
                if not keep.any():
                    break
                active = rows[keep]
                self.shifts[active, self.axes[axis]] = candidate[keep]
                yield from self._search(axis - 1, active, length[keep])
                step += direction

    def images(self, points):
        """Yield shortest periodic shifts, including ties, one branch at a time."""
        dim = len(self.axes)
        self.projected = points @ self.q
        self.shifts = np.zeros((len(points), 3), dtype=int)
        self.best = np.full(len(points), np.inf)
        rows = np.arange(len(points))
        fixed = np.linalg.norm(self.projected[:, dim:], axis=1)
        # The first descent gives each row a finite radius. Revisit the pruned
        # tree with final minima so ties need no list of candidate translations.
        for selected, lengths in self._search(dim - 1, rows, fixed):
            self.best[selected] = np.minimum(self.best[selected], lengths)
        for selected, _ in self._search(dim - 1, rows, fixed):
            yield selected, self.shifts[selected]


def _ws_phases(kpts, origin, rmesh, nk, points, search):
    phases = np.zeros((len(kpts), len(rmesh)), dtype=complex)
    counts = np.zeros(len(rmesh), dtype=int)
    for rows, shifts in search.images(points):
        # Remove the mesh-offset phase already present in the DFT coefficient.
        translations = nk * shifts
        exponent = kpts @ (rmesh[rows] + translations).T - origin @ translations.T
        phases[:, rows] += np.exp(2j * np.pi * exponent)
        counts[rows] += 1
    phases /= counts
    return phases


def wigner_seitz_interpolate(obj_k, kmesh, kpts, nk_list, lattice, centers, dim=3):
    """Interpolate a static full-mesh tensor using orbital-center distances.

    The tensor has shape ``(spin, k, orbital, orbital)``. The k-points use
    fractional reciprocal coordinates. The three lattice vectors are rows
    of ``lattice``, and ``centers`` has shape ``(norb, 3)`` with finite
    Cartesian coordinates in the same length units. Only the first
    ``dim`` axes are periodic.
    """
    obj_k = np.asarray(obj_k)
    kmesh, kpts, lattice, centers = (np.asarray(x, dtype=float)
                                     for x in (kmesh, kpts, lattice, centers))
    ns, _, nao, _ = obj_k.shape
    if centers.shape != (nao, 3):
        raise ValueError(f'WS centers must have shape {(nao, 3)}, got {centers.shape}')
    if not np.isfinite(centers).all():
        raise ValueError('WS centers must contain only finite Cartesian coordinates')

    if lattice.shape != (3, 3) or not np.isfinite(lattice).all() or np.linalg.matrix_rank(lattice) < 3:
        raise ValueError('WS requires three independent finite lattice vectors')
    if nk_list is None:
        raise ValueError('WS requires nk_list')
    nk = np.asarray(nk_list, dtype=int)
    if nk.shape != (3,) or (nk <= 0).any() or np.prod(nk) != len(kmesh):
        raise ValueError('WS requires three positive nk_list entries matching the full mesh')
    if dim not in (0, 1, 2, 3):
        raise ValueError('WS requires between zero and three periodic axes')
    origin = kmesh[0]
    rmesh = ft.construct_rmesh(*nk)
    inverse = np.exp(-2j * np.pi * rmesh @ kmesh.T) / len(kmesh)
    coefficients = (inverse @ obj_k.reshape(ns, len(kmesh), -1)).reshape(obj_k.shape)
    del inverse
    positions, groups = np.unique(centers, axis=0, return_inverse=True)
    search = _WSImageSearch(nk[:, None] * lattice, dim)
    cartesian = rmesh @ lattice
    blocks = [np.flatnonzero(groups == i) for i in range(len(positions))]
    result = np.empty((ns, len(kpts), nao, nao), dtype=complex)

    # All orbitals on a center share the same phase for a given partner
    # center. In particular the two spinor components keep the same center.
    for i, a in enumerate(blocks):
        for j, b in enumerate(blocks):
            points = cartesian + (positions[j] - positions[i])
            phases = _ws_phases(kpts, origin, rmesh, nk, points, search)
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
        Sigma_tk_int = interpolate_tk_object(
            Sigma_tk, kmesh, kpts_inter, dim, hermi, debug, nk_list=nk_list
        )
    else:
        Sigma_tk_int = None

    # Optional: Orthogonalization before Dyson

    # Solve Dyson
    Gtk_int = dyson.solve_dyson(Fk_int, Sk_int, Sigma_tk_int, mu, ir)

    return Gtk_int, Sigma_tk_int, ir.tau_mesh, Fk_int, Sk_int
