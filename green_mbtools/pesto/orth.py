"""Orbital basis transformations for AO operators and Green's functions."""

import numpy as np
import scipy.linalg as LA


def adjoint(matrix):
    """Conjugate transpose on the last two axes."""
    return matrix.swapaxes(-1, -2).conj()


def congruence(matrix, transform):
    """Apply X† A X, broadcasting over any leading axes."""
    transform = np.asarray(transform)
    return adjoint(transform) @ matrix @ transform


def canonical_factors(overlap, thr=1e-7, *, eigh=LA.eigh):
    """Return canonical Löwdin AO coefficients C and their dual S C.

    Columns with overlap eigenvalues below thr are excluded.
    """
    values, vectors = eigh(overlap)
    keep = values >= thr
    roots = np.sqrt(values[keep])
    return vectors[:, keep] / roots, vectors[:, keep] * roots


def canonical_matrices(S, thr=1e-7, type='f'):
    """Return C for an AO operator, or S C for a Green's function."""
    columns, dual = canonical_factors(S, thr)
    if type == 'f':
        return columns
    if type == 'g':
        return dual
    raise ValueError("type must be 'f' (operator) or 'g' (Green's function or density)")


def canonical_orth(H, S, thr=1e-7, type='f'):
    """Transform into canonical Löwdin orbitals, padding excluded bands with zeros."""
    overlap = np.broadcast_to(S, H.shape[-4:])
    result = np.zeros(H.shape, dtype=np.result_type(H, overlap))
    for s, k in np.ndindex(overlap.shape[:2]):
        columns = canonical_matrices(overlap[s, k], thr, type)
        rank = columns.shape[-1]
        result[..., s, k, :rank, :rank] = congruence(H[..., s, k, :, :], columns)
    return result


def symmetric_factors(overlap, thr=None):
    """Return the symmetric metric factors (S^-1/2, S^1/2).

    If thr is given, both factors vanish on columns with lower eigenvalues.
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


def sao_orth(X, S, type=None):
    """Apply symmetric Löwdin orthogonalization on the last two axes."""
    inverse, root = symmetric_factors(S)
    if type == 'f':
        return congruence(X, inverse)
    if type == 'g':
        return congruence(X, root)
    raise ValueError("type must be 'f' (operator) or 'g' (Green's function or density)")


def metric_factor(overlap, gauge='lowdin'):
    """Return R for S = R† R in the selected full-rank orbital gauge."""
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


def molecular_orbitals(fock, overlap=None, thr=None):
    """Solve F C = S C E for the canonical, energy-ordered molecular orbitals.

    With thr, solve in the retained canonical Löwdin subspace. Excluded
    columns and energies are padded with zeros, as in canonical_orth.
    """
    fock = np.asarray(fock)
    if overlap is not None:
        overlap = np.broadcast_to(overlap, fock.shape)
    energies = np.zeros(fock.shape[:-1])
    dtype = fock.dtype if overlap is None else np.result_type(fock, overlap)
    coefficients = np.zeros(fock.shape, dtype=dtype)
    for index in np.ndindex(fock.shape[:-2]):
        metric = overlap[index] if overlap is not None else None
        if thr is not None and metric is not None:
            columns = canonical_matrices(metric, thr)
            e, c = LA.eigh(congruence(fock[index], columns))
            c = columns @ c
        else:
            e, c = LA.eigh(fock[index], metric)
            # Preserve the established phase convention for unprojected MOs.
            largest_real = np.argmax(abs(c.real), axis=0)
            c[:, c[largest_real, np.arange(len(e))].real < 0] *= -1
        energies[index][..., :len(e)] = e
        coefficients[index][..., :len(e)] = c
    return energies, coefficients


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


def SAO_matrices(S):
    """Return lists of symmetric factors in the original (root, inverse) order."""
    inverse, root = symmetric_factors(S)
    return list(root), list(inverse)


def transform(Z, X, X_inv=None):
    """Transform Z as X† Z X. X_inv is retained for call compatibility."""
    return np.array([congruence(matrix, columns) for matrix, columns in zip(Z, X)],
                    dtype=complex)


def transform_per_k(Z, X, X_inv=None):
    """Transform a single k-point as X† Z X."""
    return congruence(Z, X)
