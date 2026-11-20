import numpy as np
from . import orth

#################
# Input - Fock matrix. Dim = (ns, nk, nao, nao)
# Input - Unrestricted or not
# Input - return quasi-particle basis or not
#
# Output - Quasi-particle states
#################


def compute_mo(F, S=None):
    """Compatibility entry point for the canonical molecular orbitals."""
    return orth.molecular_orbitals(F, S)


def compute_no(dm, S=None):
    """Compute natural orbitals by diagonalizing density matrix

    Parameters
    ----------
    dm : numpy.ndarray
        density matrix of shape (ns, nk, nao, nao)
    
    Returns
    -------
    numpy.ndarray
        natural orbital occupations
    numpy.ndarray
        natural orbital coefficients / vectors
    """
    ns, ink = dm.shape[0], dm.shape[1]
    dm_orth = orth.sao_orth(dm, S, 'g') if S is not None else dm.copy()
    occ = np.zeros(np.shape(dm)[:-1])
    no_coeff = np.zeros(np.shape(dm), dtype=complex)
    for ss in range(ns):
        for ik in range(ink):
            occ[ss, ik], no_coeff[ss, ik] = np.linalg.eigh(dm_orth[ss, ik])

    occ, no_coeff = occ[:, :, ::-1], no_coeff[:, :, :, ::-1]
    return occ, no_coeff
