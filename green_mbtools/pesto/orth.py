from functools import reduce
import numpy as np
import scipy.linalg as LA

"""
Orthogonalization utilities
"""


def canonical_matrices(S, thr=1e-7, type='f'):
    """Löwdin's canonical orthogonalization transformation matrix

    Parameters
    ----------
    S : numpy.ndarray
        overlap matrix
    thr : float, optional
        threshold for orthogonalization and inverses, by default 1e-7
    type : str, optional
        'f' for Fock and 'g' for Green's function or density matrix, by default 'f'

    Returns
    -------
    numpy.ndarray
        Transformation matrix for canonical orthogonalization

    Raises
    ------
    ValueError
        if type of input is anything other than 'g' or 'f'.
    """    
    # Form vectors for normalized overlap matrix
    Sval, Svec = LA.eigh(S)
    X = Svec[:, Sval >= thr] / np.sqrt(Sval[Sval >= thr])
    if type == 'f':
        return X
    elif type == 'g':
        X = LA.pinv(X)
        return X.T.conj()
    else:
        raise ValueError(
            "Invalid transofrmation type. Only 'f'/'g' type for \
            Fock/Green's function only."
        )


def canonical_orth(H, S, thr=1e-7, type='f'):
    """Löwdin's canonical orthogonalization

    Parameters
    ----------
    H : numpy.ndarray
        tensor/matrix to be orthogonalized (e.g., Fock, density or Green's function).
        It has shape (..., ns, nk, nao, nao)
    S : numpy.ndarray
        overlap matrix
    thr : float, optional
        threshold for orthogonalization and inverses, by default 1e-7
    type : str, optional
        'f' for Fock and 'g' for Green's function or density matrix, by default 'f'

    Returns
    -------
    numpy.ndarray
        Orthogonalized matrix / tensor
    """
    # if type != 'f':
    #     raise ValueError(
    #         "Invalid transformation type. "
    #         "Only 'f' type for Fock is supported currently."
    #     )
    print("Canonical orthogonalization with threshold = {}.".format(thr))
    ns = S.shape[0]
    nk = S.shape[1]
    nao = S.shape[2]
    original_shape = H.shape
    H = H.reshape(-1, ns, nk, nao, nao)
    H_orth = np.zeros(H.shape, dtype=H.dtype)
    for s in range(ns):
        for ik in range(nk):
            cond = np.linalg.cond(S[s, ik])
            if cond > 1e7:
                print(
                    "Warning: Condition number = {} is larger than"
                    " 1e7.".format(cond)
                )
            X = canonical_matrices(S[s, ik], thr, type)
            # nbands <= nao due to linear dependency
            nbands = X.shape[1]
            for d in range(H.shape[0]):
                H_orth[d, s, ik, :nbands, :nbands] = reduce(
                    np.dot, (X.T.conj(), H[d, s, ik], X)
                )
    H_orth = H_orth.reshape(original_shape)

    return H_orth


def sao_orth(X, S, type=None):
    """Löwdin's symmetric orthogonalization

    Parameters
    ----------
    X : numpy.ndarray
        tensor/matrix to be orthogonalized (e.g., Fock, density or Green's function).
        It has shape (..., ns, nk, nao, nao)
    S : numpy.ndarray
        overlap matrix
    type : str, optional
        'f' for Fock and 'g' for Green's function or density matrix, by default 'f'

    Returns
    -------
    numpy.ndarray
        Orthogonalized matrix / tensor
    
    Raises
    ------
    ValueError
        if type of input is anything other than 'g' or 'f'.
    """
    if not(type == 'g' or type == 'f'):
        raise ValueError(
            "Valid transformation types are 'g' for density, 'f' for Fock"
        )
    ns = S.shape[0]
    nk = S.shape[1]
    nao = S.shape[2]
    original_shape = X.shape
    X = X.reshape(-1, ns, nk, nao, nao)
    X_orth = np.zeros(X.shape, dtype=X.dtype)
    S12 = np.zeros(S.shape, dtype=S.dtype)
    for s in range(ns):
        for ik in range(nk):
            cond = np.linalg.cond(S[s, ik])
            if cond > 1e7:
                print(
                    "Warning: Condition number, {}, is larger than 1e7. "
                    "Possible numerical instability could appear. \n"
                    "Consider to use the canonical orthogonalization "
                    "instead.".format(cond)
                )
            if type == 'g':
                S12[s, ik] = LA.sqrtm(S[s, ik])
            elif type == 'f':
                S12[s, ik] = np.linalg.inv(LA.sqrtm(S[s, ik]))

    for d in range(X.shape[0]):
        for s in range(ns):
            for ik in range(nk):
                X_orth[d, s, ik] = reduce(
                    np.dot, (S12[s, ik], X[d, s, ik], S12[s, ik])
                )
    X_orth = X_orth.reshape(original_shape)
    return X_orth


def SAO_matrices(S):
    """Löwdin's symmetric orthogonalization transformation matrix

    Parameters
    ----------
    S : numpy.ndarray
        overlap matrix

    Returns
    -------
    numpy.ndarray
        Transformation matrix for symmetric orthogonalization
    """
    nk = S.shape[0]
    X_k = []
    X_inv_k = []

    for ik in range(nk):
        Sk = S[ik]
        x_pinv = LA.sqrtm(Sk)
        x = LA.inv(x_pinv)

        # store transformation basis for current k-point
        xx_inv = x_pinv.conj().T
        xx = x.conj().T
        X_inv_k.append(xx_inv.copy())
        X_k.append(xx.copy())

        # check that direct and inverse symmetries are consistent
        assert (np.allclose(np.dot(x, x_pinv), np.eye(x.shape[0])))
        assert (np.allclose(np.dot(X_inv_k[ik].conj().T, X_inv_k[ik]), S[ik]))

    return X_inv_k, X_k


def transform(Z, X, X_inv):
    """Transform Z into X basis using Z_X = X^* Z X

    Parameters
    ----------
    Z : numpy.ndarray
        Object to be transformed
    X : numpy.ndarray
        Transformation matrix
    X_inv : numpy.ndarray
        Inverse transformation matrix (used to check the sanity of transformation)
    
    Returns
    -------
    numpy.ndarray
        Z in new basis
    """
    Z_X = np.zeros(Z.shape, dtype=complex)
    for ik in range(Z.shape[0]):
        Z_X[ik] = transform_per_k(Z[ik, :], X[ik], X_inv[ik])

    return Z_X


def transform_per_k(Z, X, X_inv):
    """Transform Z into X basis as Z_X = X^* Z X for each k-point

    Parameters
    ----------
    Z : numpy.ndarray
        Object to be transformed
    X : numpy.ndarray
        Transformation matrix
    X_inv : numpy.ndarray
        Inverse transformation matrix (used to check the sanity of transformation)
    
    Returns
    -------
    numpy.ndarray
        Z in new basis for the given k-point
    """
    # Z_X = np.einsum('ij,jk...,kl->il...', X, Z, X.T.conj())
    Z_X = np.dot(X.conj().T, np.dot(Z, X))

    Z_restore = X_inv.conj().T @ Z_X @ X_inv
    if not np.allclose(Z, Z_restore):
        error = "Orthogonal transformation failed. "\
            "Max difference between origin and restored quantity "\
            "is {}".format(np.max(Z - Z_restore))
        raise RuntimeError(error)
    return Z_X


def adjoint(matrix):
    """Conjugate transpose on the last two axes."""
    return matrix.swapaxes(-1, -2).conj()


def congruence(matrix, transform):
    """Apply X† A X, broadcasting over any leading axes."""
    transform = np.asarray(transform)
    return adjoint(transform) @ matrix @ transform


def symmetric_factors(overlap, thr=None):
    """Compute both symmetric Löwdin factors of the overlap matrix.

    Parameters
    ----------
    overlap : array_like, shape (..., norb, norb)
        Hermitian overlap matrix :math:`S` or a batch of such matrices.
    thr : float or None, optional
        Both factors vanish on eigenvectors with eigenvalues below
        this threshold. By default all eigenvalues are retained.
        Retained eigenvalues must be positive.

    Returns
    -------
    inverse_root : numpy.ndarray
        Inverse square root :math:`S^{-1/2}` on the retained subspace.
    root : numpy.ndarray
        Square root :math:`S^{1/2}` on the same subspace. Both matrices
        have the same shape as the input, including any batch axes.

    Raises
    ------
    numpy.linalg.LinAlgError
        If the eigendecomposition fails to converge.
    """
    values, vectors = np.linalg.eigh(overlap)
    if thr is None:
        roots = np.sqrt(values)
        inverse = 1 / roots
    else:
        roots = np.zeros_like(values)
        inverse = np.zeros_like(values)
        keep = values >= thr
        roots[keep] = np.sqrt(values[keep])
        inverse[keep] = 1 / roots[keep]
    dual = adjoint(vectors)
    return (vectors * inverse[..., None, :]) @ dual, (vectors * roots[..., None, :]) @ dual


def metric_factor(overlap, gauge='lowdin'):
    r"""Compute a single factor :math:`R` satisfying :math:`S = R^\dagger R`.

    Parameters
    ----------
    overlap : array_like, shape (..., norb, norb)
        Hermitian positive-definite overlap matrix :math:`S` or a batch
        of such matrices.
    gauge : {'lowdin', 'cholesky'}, optional
        Choose the symmetric Löwdin square root (default) or the
        upper-triangular Cholesky factor.

    Returns
    -------
    numpy.ndarray
        Metric factor with the same shape as the input. For both the
        Löwdin factor and its inverse, use :func:`symmetric_factors`.

    Raises
    ------
    ValueError
        If the orbital gauge is unknown.
    numpy.linalg.LinAlgError
        If the eigendecomposition fails to converge or the Cholesky
        factorization fails because the overlap is not positive definite.
    """
    if gauge == 'lowdin':
        return symmetric_factors(overlap)[1]
    if gauge == 'cholesky':
        return adjoint(np.linalg.cholesky(overlap))
    raise ValueError(f'Unknown orbital gauge: {gauge}')


def orthogonalize_operator(matrix, factor):
    """Apply R^-† F R^-1 using linear solves in the given orbital gauge."""
    dual = adjoint(factor)
    left = np.linalg.solve(dual, matrix)
    return adjoint(np.linalg.solve(dual, adjoint(left)))


def mo_orth(matrix, overlap, coefficients, type='f'):
    """Transform a quantity into a canonical molecular orbital basis.

    Covariant operators transform as C† F C. Green's functions and
    densities transform with the dual S C in place of C.
    """
    if type == 'g':
        coefficients = overlap @ coefficients if overlap is not None else coefficients
    elif type != 'f':
        raise ValueError("type must be 'f' (operator) or 'g' (Green's function or density)")
    return congruence(matrix, coefficients)
