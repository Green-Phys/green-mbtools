import numpy as np
from green_mbtools.version import require_input_version

from . import spectral as spec
from . import orth as orth
from .ir import IR_factory
from . import dyson as dyson
from . import winter as winter
from . import analyt_cont as AC


class MB_post(object):
    """Many-body analysis class for post processing of GREEN data.
    """

    def __init__(
        self, fock, sigma=None, mu=None, gtau=None, S=None, kmesh=None,
        beta=None, weight_ibz=None, ir_file=None, legacy_ir=False
    ):
        """Initialize MB_post class for post processing of GREEN data.

        Parameters
        ----------
        fock : array_like
            Fock matrix, generally from a scGW calculation.
        sigma : array_like, optional
            Imaginary time Self-energy, by default None
        mu : float, optional
            Chemical potential, by default None (will be set to 0.0)
        gtau : array_like, optional
            Imaginary time Green's function, by default None
            If None provided, new Greens function will be computed by solving
            Dyson equation with available Fock and Sigma
        S : array_like, optional
            Overlap matrix, by default None (orthonormal orbitals)
        kmesh : array_like, optional
            Brillouin-zone kmesh, by default None
        beta : float, optional
            Inverse temperature, by default None
        weight_ibz : 1D-list or array, optional
            weight for each k-vector in the k-grid
        ir_file : string, optional
            Path to IR-grid file, by default None
        legacy_ir : bool, optional
            Toggles to old format of IR-grid file, by default False

        Raises
        ------
        ValueError
            If dimension of fock is not compliant with GREEN data format
            i.e., UHF (ns, nk, nao, nao) or RHF(nk, nao, nao)
        ValueError
            If IR file is not provided
        """

        # Public instance variables
        self.sigma = None
        self.fock = None
        self.S = None
        self.kmesh = None
        self.nk_list = None  # [nkx, nky, nkz] from params/nk_list; None for legacy files

        # Private instance variables
        self._gtau = None
        self._S_inv_12 = None
        self._nts = None
        self._ns = None
        self._ink = None
        self._nao = None
        self._ibz2bz = None
        self._weight_ibz = None
        self.ir = None
        self._ir_file = None
        self._beta = None
        self._mu = None
        self.legacy_ir = legacy_ir

        """Setup"""
        if fock.ndim == 4:
            # For UHF data
            self._ns = fock.shape[0]
        elif fock.ndim == 3:
            # For RHF data, reshape matrices are originally in the shape:
            #   self_energy / gtau  :   (ntau, nk, nao, nao)
            #   fock                :   (nk, nao, nao)
            # To make RHF/UHF analysis easier, we transform the dimensions to:
            #   self_energy / gtau  :   (ntau, ns=1, nk, nao, nao)
            #   fock                :   (ns=1, nk, nao, nao)
            self._ns = 1
            fock = fock.reshape((1,) + fock.shape)
            if gtau is not None:
                gtau = gtau.reshape((gtau.shape[0], 1) + gtau.shape[1:])
            if sigma is not None:
                sigma = sigma.reshape((sigma.shape[0], 1) + sigma.shape[1:])
            if S is not None:
                S = S.reshape((1,) + S.shape)
        else:
            raise ValueError(
                'Incorrect dimensions of self-energy or Fock. Acceptable \
                shapes are (nts, ns, nk, nao, nao) or (nts, nk, nao, nao) \
                for self energy and (ns, nk, nao, nao) or (nk, nao, nao) \
                for Fock matrix.'
            )

        if mu is None:
            print("Warning: Default chemical potential, mu = 0.0, is used.")
            self._mu = 0.0
        else:
            self._mu = mu

        if beta is None:
            print("Warning: Inverse temperature is set to the default value\
                1000 a.u.^{-1}.")
            self._beta = 1000
        else:
            self._beta = beta

        if ir_file is None:
            raise ValueError(
                "{} is not an acceptable IR-grid file.".format(ir_file)
                + " Provide a valid hdf5 IR-grid file."
            )
        else:
            self.ir_file = ir_file

        self._ink = fock.shape[1]
        self._nao = fock.shape[2]
        if weight_ibz is None:
            self._weight_ibz = np.array([1 for i in range(self._ink)])
        else:
            self._weight_ibz = weight_ibz

        self.fock = fock.copy()
        if sigma is not None:
            self.sigma = sigma.copy()
        if S is not None:
            self.S = S.copy()
        if kmesh is not None:
            self.kmesh = kmesh.copy()
        if gtau is not None:
            self.gtau = gtau.copy()

        print(self)

    @property
    def beta(self):
        return self._beta

    @beta.setter
    def beta(self, value):
        """Update inverse temperature. Changing beta will automatically update self.ir for consistency

        Parameters
        ----------
        value : float
            inverse temperature
        """
        print("Updated beta = {}".format(value))
        self._beta = value
        if self.ir is None:
            self.ir = IR_factory(self.beta, self.ir_file, self.legacy_ir)
        else:
            self.ir.update(self.beta, self.ir_file)

    @property
    def ir_file(self):
        return self._ir_file

    @ir_file.setter
    def ir_file(self, value):
        """Changing ir_file will automatically update both self._nts
        and self.ir for consistency.

        Parameters
        ----------
        value : string
            path to IR-grid file.
        """
        print("Setting up IR grid for {}".format(value))
        self._ir_file = value
        if self.ir is None:
            self.ir = IR_factory(self.beta, self.ir_file, self.legacy_ir)
        else:
            self.ir.update(self.beta, self.ir_file)
        self._nts = self.ir.nts

    @property
    def mu(self):
        return self._mu

    @mu.setter
    def mu(self, value):
        """Updating chemical potential implicitly implies updating the
        Green's function and density matrix.

        Parameters
        ----------
        value : float
            chemical potential
        """
        print("Updated mu = {}".format(value))
        self._mu = value
        if self._gtau is not None:  # or self.dm is not None:
            self.solve_dyson()

    @property
    def gtau(self):
        if self._gtau is None:
            self.solve_dyson()
        return self._gtau

    @gtau.setter
    def gtau(self, G):
        """Updating gtau will implicitly update density matrix (dm).

        Parameters
        ----------
        value : array_like
            imaginary time Green's function
        """
        self._gtau = G

    @property
    def dm(self):
        return -1.0 * self.gtau[-1]

    def __str__(self):
        return "######### MBPT analysis class #########\n" \
            "nts  = {} \n" \
            "ns   = {}\n" \
            "nk   = {}\n" \
            "nao  = {}\n" \
            "mu   = {}\n" \
            "beta = {}\n" \
            "#######################################".format(
                self._nts, self._ns, self._ink, self._nao, self.mu, self.beta
            )

    def solve_dyson(self):
        """Compute Green's function through Dyson's equation and update self.gtau and self.dm
        """
        self.gtau = dyson.solve_dyson(
            self.fock, self.S, self.sigma, self.mu, self.ir
        )

    def eigh_canonical(self, F, S, thr=1e-7):
        return orth.molecular_orbitals(F, S, thr=thr)

    def get_mo(self, canonical=False, thr=1e-7):
        """Compute molecular orbital energy by solving the generalized eigenvalue problem FC=SCE

        Parameters
        ----------
        canonical : bool, optional
            use Lowdin's canonical AO basis, by default False
        thr : float, optional
            threshold for canonical orthogonalization, by default 1e-7

        Returns
        -------
        numpy.ndarray
            MO energies
        numpy.ndarray
            MO eigen vectors
        """
        if not canonical:
            mo_energy, mo_coeff = spec.compute_mo(self.fock, self.S)
        else:
            mo_energy, mo_coeff = self.eigh_canonical(self.fock, self.S, thr)
        return mo_energy, mo_coeff

    def get_no(self):
        """Compute natural orbitals by diagonalizing density matrix

        Returns
        -------
        numpy.ndarray
            natural orbital occupations
        numpy.ndarray
            natural orbital coefficients / vectors
        """
        occ, no_coeff = spec.compute_no(self.dm, self.S)
        return occ, no_coeff

    def mulliken_analysis(self, orbitals=None):
        """Perform Mulliken occupation analysis

        Parameters
        ----------
        orbitals : numpy.ndarray, optional
            provide orbital basis vectors, by default None

        Returns
        -------
        numpy.ndarray
            occupation numbers in the specified basis
        """
        if orbitals is None:
            orbitals = np.arange(self._nao)
        occupations = np.zeros((self._ns, orbitals.shape[0]), dtype=complex)
        if self.S is not None:
            occupations = np.einsum(
                'k,skij,skji->si', self._weight_ibz, self.dm, self.S, optimize=True
            )
        else:
            occupations = np.einsum('k,skii->si', self._weight_ibz, self.dm)
        num_k = len(self._weight_ibz)
        occupations /= num_k

        # Check imaginary part
        imag = np.max(np.abs(occupations.imag))
        print("The maximum of imaginary part is ", imag)

        return occupations.real

    def wannier_interpolation(self, kpts_inter, hermi=False, debug=False):
        """Perform Wannier interpolation

        Parameters
        ----------
        kpts_inter : numpy.ndarray
            k-points to interpolate on
        hermi : bool, optional
            set to True if the interpolated matrix Hermitian, by default False
        debug : bool, optional
            set to True if debug information needs to be printed, by default False

        Returns
        -------
        numpy.ndarray
            Interpolated tensor

        Raises
        ------
        ValueError
            if the MB_post object has no attribute for kmesh
        """
        if self.kmesh is None:
            raise ValueError(
                "kmesh of input data is unknown. Please provide it."
            )
        Gtk_int, Sigma_tk_int, tau_mesh, Fk_int, Sk_int = winter.interpolate_G(
            self.fock, self.sigma, self.mu, self.S,
            self.kmesh, kpts_inter, self.ir, hermi=hermi, debug=debug,
            nk_list=self.nk_list
        )
        return Gtk_int, Sigma_tk_int, tau_mesh, Fk_int, Sk_int

    def AC_maxent(
        self, error=5e-3, maxent_exe='maxent', params='green.param',
        outdir='Maxent', gtau_orth=None
    ):
        """Perform Maxent analytic continuation

        Parameters
        ----------
        error : float, optional
            threshold for continuation, by default 5e-3
        maxent_exe : str, optional
            Path to maxent compiled program, by default 'maxent'
        params : str, optional
            parameters for maxent program, by default 'green.param'
        outdir : str, optional
            path to dump output data, by default 'Maxent'
        gtau_orth : numpy.ndarray, optional
            Green's function in orthonormal basis, by default None
        """
        if gtau_orth is None:
            gtau_orth = orth.sao_orth(
                self.gtau, self.S, type='g'
            ) if self.S is not None else self.gtau
            gtau_inp = np.diagonal(gtau_orth, axis1=-2, axis2=-1)
        else:
            gtau_inp = gtau_orth
        tau_mesh = self.ir.tau_mesh

        AC.maxent_run(gtau_inp, tau_mesh, error, params, maxent_exe, outdir)

    def AC_nevanlinna(
        self, gtau_orth=None, n_real=10001, w_min=-10., w_max=10., eta=0.01
    ):
        """Perform Nevanlinna analytic continuation

        Parameters
        ----------
        gtau_orth : numpy.ndarray, optional
            imaginary time Green's function in the orthogonal basis, will be obtained from
            current self.gtau if None, by default None
        n_real : int, optional
            number of real frequency points, by default 10001
        w_min : float, optional
            smallest value on real frequency grid, by default -10.0
        w_max : float, optional
            largest value on real frequency grid, by default 10.0
        eta : float, optional
            broadening parameter, by default 0.01
        Returns
        -------
        numpy.ndarray
            real frequency grid along
        numpy.ndarray
            spectral function for the given Green's function
        """
        if gtau_orth is None:
            gtau_orth = orth.sao_orth(
                self.gtau, self.S, type='g'
            ) if self.S is not None else self.gtau
            gtau_orth = np.diagonal(gtau_orth, axis1=-2, axis2=-1)
        nw = self.ir.wsample.shape[0]
        Gw_inp = self.ir.tau_to_w(gtau_orth)[nw//2:]

        wsample = self.ir.wsample[nw//2:]
        freqs, A_w = AC.nevan_run(
            Gw_inp, wsample, n_real=n_real,
            w_min=w_min, w_max=w_max, eta=eta, spectral=True
        )

        return freqs, A_w



def to_full_bz(X, conj_list, ibz2bz, bz2ibz, k_ind, k_sym_trans):
    """Transform input quantity from irreducible number of k-points to full Brillouin zone.

    Parameters
    ----------
    X : numpy.ndarray
        input quantity that needs to be transformed
    conj_list : numpy.ndarray
        truth table for indices compressed based on complex conjugation (k -> -k)
    ibz2bz : numpy.ndarray
        list of unique or irreducible k-indices
    bz2ibz : numpy.ndarray
        irreducible k-index associated for every k-point in full Brillouin zone k-mesh
    k_ind : int
        location of k-index in the input array X.
    k_sym_trans : numpy.ndarray
        Symmetry transforms in AO basis for each full-BZ k-point with shape
        (nk, nao, nao). If provided, reconstructed matrices are rotated as
        U(k) X(k_ir) U(k)^dagger for k-resolved matrix data (k_ind in {1, 2}).

    Returns
    -------
    numpy.ndarray
        data on full Brillouin zone k-mesh
    """
    index_loc_in_ibz = np.zeros(bz2ibz.shape, dtype=int) - 1
    for i, irn in enumerate(ibz2bz):
        index_loc_in_ibz[irn] = i
    old_shape = X.shape
    new_shape = np.copy(old_shape)
    new_shape[k_ind] = conj_list.shape[0]
    Y = np.zeros(new_shape, dtype=X.dtype)
    for ik, kk in enumerate(bz2ibz):
        k = index_loc_in_ibz[kk]
        if k_ind == 0:
            Y[ik, ::] = X[k, ::].conj() if conj_list[ik] else X[k, ::]
        elif k_ind == 1:
            Xk = X[:, k, ::].conj() if conj_list[ik] else X[:, k, ::]
            Uk = k_sym_trans[ik]
            Uk_dag = Uk.conj().T
            Xk = (Uk @ Xk) @ Uk_dag
            Y[:, ik, ::] = Xk
        elif k_ind == 2:
            Xk = X[:, :, k, ::].conj() if conj_list[ik] else X[:, :, k, ::]
            Uk = k_sym_trans[ik]
            Uk_dag = Uk.conj().T
            Xk = (Uk @ Xk) @ Uk_dag
            Y[:, :, ik, ::] = Xk
    return Y


def initialize_MB_post(sim_path, input_path, ir_file, legacy_ir=False, *,
                       iteration=-1, beta=None):
    """Load a Green GW, GF2 or SEET checkpoint into MB_post.

    Read the selected iteration (the last one by default) and its saved
    imaginary-time grid. If G_tau was not saved, MB_post evaluates it
    from the static and dynamic self-energy through its usual Dyson path.
    """

    import h5py

    def read_matrix(dataset, ndim):
        value = dataset[()]
        if value.ndim == ndim + 1 and value.shape[-1] == 2 and value.dtype == np.float64:
            return value.view(np.complex128)[..., 0]
        return value

    with h5py.File(sim_path, 'r') as f:
        if iteration == -1:
            iteration = int(f["iter"][()])
        step = f[f"iter{iteration}"]
        sigma_inf = read_matrix(step["Sigma1"], 4)
        sigma_tau = read_matrix(step["Selfenergy/data"], 5)
        gtau = read_matrix(step["G_tau/data"], 5) if "G_tau/data" in step else None
        sigma_tau_mesh = step["Selfenergy/mesh"][()] if "Selfenergy/mesh" in step else None
        gtau_mesh = step["G_tau/mesh"][()] if gtau is not None and "G_tau/mesh" in step else None
        if beta is None:
            if sigma_tau_mesh is None:
                raise ValueError('Supply beta when the checkpoint has no Selfenergy/mesh')
            beta = sigma_tau_mesh[-1]
        mu = step["mu"][()]

    with h5py.File(input_path, 'r') as f:
        require_input_version(f.attrs.get("__green_version__"))
        overlap = read_matrix(f["HF/S-k"], 4)
        core = read_matrix(f["HF/H-k"], 4)
        symmetry = f["symmetry/k"]
        mesh = symmetry["mesh_scaled"][()]
        nk_list = symmetry["nk_list"][()] if "nk_list" in symmetry else None
        ibz2bz = symmetry["ibz2bz"][()]
        bz2ibz = symmetry["bz2ibz"][()]
        conjugate = symmetry["tr_conj"][()]
        rotation = symmetry["k_sym_transform_ao"][()] if "k_sym_transform_ao" in symmetry else None

    def full_bz(matrix, axis):
        # The same symmetry rotations apply to both ordinary and spinor
        # matrices. Keep the stored representation in its original basis.
        if rotation is not None and matrix.shape[axis] == len(ibz2bz):
            return to_full_bz(matrix, conjugate, ibz2bz, bz2ibz, axis, rotation)
        if matrix.shape[axis] == len(bz2ibz):
            return matrix
        if rotation is None:
            raise ValueError("Reduced k-point data require k_sym_transform_ao in input.h5")
        raise ValueError("Checkpoint k-point count matches neither the full nor reduced mesh")

    fock = core + full_bz(sigma_inf, 1)
    result = MB_post(fock=fock, sigma=full_bz(sigma_tau, 2), mu=mu,
                     gtau=full_bz(gtau, 2) if gtau is not None else None,
                     S=np.broadcast_to(overlap, fock.shape), kmesh=mesh, beta=beta,
                     ir_file=ir_file, legacy_ir=legacy_ir)
    result.nk_list = nk_list
    result.iteration = iteration
    result.sigma_tau_mesh = sigma_tau_mesh
    result.gtau_mesh = gtau_mesh
    return result
