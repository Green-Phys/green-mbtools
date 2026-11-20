import numpy as np
import argparse
import scipy.linalg as LA
import h5py

from ase.cell import Cell
from ase.dft.kpoints import special_paths
from pyscf.pbc import gto, dft
from green_mbtools.pesto import orth, winter
import matplotlib.pyplot as plt

#
# Example
# Calculate mean-field band structure by performing wannier interpolation
# of the Fock matrix
# This is more of a script, rather than an example, that can be
# used directly for applications
#

#
# Input data for Wannier interpolation of Fock eigenvalue
#

# Default parameters
parser = argparse.ArgumentParser(description="Wannier interpolation of Fock matrices to obtain bands")
parser.add_argument("--debug", type=bool, default=False, help="Debug mode (True/False)")
parser.add_argument(
    "--celltype", type=str, default=None,
    help="Deprecated; lattice type is inferred from the stored cell dimensionality.",
)
parser.add_argument(
    "--bz_type", type=str, default=None,
    help="Deprecated; explicitly selects a legacy path instead of ASE inference.",
)
parser.add_argument(
    "--bandpath", type=str, nargs="*", default=None,
    help="High symmetry path for the band structure, e.g. 'L G X G'. NOTE: Use spaces."
)
parser.add_argument("--bandpts", type=int, default=50, help="Number of k-points used in the band path.")
parser.add_argument("--input", type=str, default="input.h5", help="Input file used in GW calculation.")
parser.add_argument("--out", type=str, default='fock_bands.h5', help="Name for output file (should be .h5 format).")
parser.add_argument("--x2c", type=int, default=0, help="level of x2c approximation: 0=none, 1=sfx2c1e, 2=x2c1e.")
parser.add_argument("--interpolation", choices=("legacy", "ws"), default="legacy",
                    help="Rectangular interpolation or orbital-center Wigner–Seitz interpolation")
parser.add_argument("--basis", choices=("ao", "sao"),
                    help="Basis for legacy interpolation (default: ao)")
parser.add_argument("--gauge", choices=("lowdin", "cholesky"),
                    help="WS interpolation gauge (default: lowdin)")
parser.add_argument("--output-basis", choices=("ao", "orthogonal"),
                    help="WS path matrix basis (default: ao)")
parser.add_argument("--drop-ao", action="append", default=[], metavar="LABEL",
                    help='Exclude a spatial AO from the fixed WS basis, e.g. "0 Sm 6s"')
parser.add_argument("--overlap-cutoff", type=float, default=1e-6,
                    help="Minimum WS overlap eigenvalue on the mesh and path (default: 1e-6)")
args = parser.parse_args()
use_ws = args.interpolation == "ws"
if use_ws and args.basis is not None:
    parser.error("--basis applies to legacy interpolation. For WS use --gauge or --output-basis.")
if not use_ws and (args.gauge or args.output_basis or args.drop_ao):
    parser.error("--gauge, --output-basis and --drop-ao require --interpolation ws")

#
# First perform Wannier interpolation, then Nevanlinna to get the bands
#

# Parameters in the calculation
debug = args.debug
bandpath_str = args.bandpath
bandpts = args.bandpts
input_path = args.input
output = args.out
x2c = args.x2c


#
# Read Input
#

def read_matrix(dataset):
    matrix = dataset[()]
    # Older Green files store an explicit real/imaginary dimension.
    if matrix.ndim == 5 and matrix.shape[-1] == 2 and matrix.dtype == np.float64:
        return matrix.view(np.complex128)[..., 0]
    return matrix


print("Reading input file")
with h5py.File(input_path, 'r') as f:
    cell = f["Cell"][()]
    kmesh_abs = f["/symmetry/k/mesh"][()]
    kmesh_scaled = f["/symmetry/k/mesh_scaled"][()]
    nk_list = f["/symmetry/k/nk_list"][()]
    Fk = read_matrix(f["HF/Fock-k"])
    if use_ws or args.basis == 'sao':
        Sk = read_matrix(f["HF/S-k"])

# Pyscf object to generate k points
mycell = gto.loads(cell)

# Crystal structure.  PySCF stores a full-rank embedding cell for low-
# dimensional systems, so tell ASE explicitly which axes are periodic.
a_vecs = mycell.lattice_vectors(unit='Angstrom')
ase_cell = Cell(a_vecs)
pbc = np.arange(3) < mycell.dimension

if bandpath_str is not None:
    path = ase_cell.bandpath(
        ''.join(bandpath_str), npoints=bandpts, pbc=pbc)
elif args.bz_type is not None:
    path = ase_cell.bandpath(
        special_paths[args.bz_type], npoints=bandpts, pbc=pbc)
else:
    path = ase_cell.bandpath(npoints=bandpts, pbc=pbc)
band_kpts = path.kpts
kpath, sp_points, labels = path.get_linear_kpoint_axis()
band_kpts_abs = mycell.get_abs_kpts(band_kpts)


#
# Wannier interpolation
#

# mean-field object
kmf = dft.KUKS(mycell, kmesh_abs)
if x2c == 1:
    kmf = kmf.sfx2c1e()
elif x2c == 2:
    kmf = dft.KGKS(mycell, kmesh_abs).x2c1e()

# Evaluate the target AO metric directly. Fourier interpolation of the
# overlap can produce an indefinite matrix between the source k points.
Sk_int = np.asarray(kmf.get_ovlp(mycell, band_kpts_abs))
if use_ws:
    gauge = args.gauge or 'lowdin'
    output_basis = args.output_basis or 'ao'
    labels_ao = [' '.join(label.split()) for label in mycell.ao_labels()]
    nao_spatial = len(labels_ao)
    expected = 2 * nao_spatial if x2c == 2 else nao_spatial
    if Fk.ndim != 4 or Fk.shape[-2:] != (expected, expected):
        parser.error('Fock dimensions do not match the AO basis. Check --x2c.')
    source_metric = np.asarray(kmf.get_ovlp(mycell, kmesh_abs[:1]))[0]
    if not np.allclose(Sk[..., 0, :, :], source_metric, rtol=0, atol=1e-8):
        parser.error('WS expects Fock and overlap matrices in the saved cell AO basis.')

    excluded = set()
    for label in args.drop_ao:
        label = ' '.join(label.split())
        if labels_ao.count(label) != 1:
            parser.error(f'Expected one AO with label {label!r}')
        excluded.add(labels_ao.index(label))
    retained = np.array([i for i in range(nao_spatial) if i not in excluded], dtype=int)
    if not len(retained):
        parser.error('At least one spatial AO must be retained')
    if x2c == 2:
        # The spinor ordering is alpha followed by beta. Apply identical
        # exclusions to both components to keep one span at every k point.
        retained = np.r_[retained, retained + nao_spatial]
    centers = mycell.atom_coords()[[label[0] for label in mycell.ao_labels(fmt=False)]]
    Fk_int, metric = winter.interpolate_fock(
        Fk[..., retained[:, None], retained], Sk[..., retained[:, None], retained],
        kmesh_scaled, band_kpts, nk_list=nk_list, lattice=mycell.lattice_vectors(),
        centers=centers[retained % nao_spatial],
        target_overlap=Sk_int[..., retained[:, None], retained],
        gauge=gauge, output_basis=output_basis, overlap_cutoff=args.overlap_cutoff,
        dim=mycell.dimension, debug=debug,
    )
    print(f'WS interpolation: {gauge} gauge, {output_basis} output, '
          f'{len(retained)} of {expected} orbitals retained')
    # Store a metric in the same basis as the saved path Fock matrix.
    Sk_int = np.broadcast_to(np.eye(len(retained)), Fk_int.shape) if metric is None else metric
else:
    if args.basis == 'sao':
        Fk = orth.sao_orth(Fk, np.broadcast_to(Sk, Fk.shape), type='f')
    Fk_int = winter.interpolate(Fk, kmesh_scaled, band_kpts, nk_list=nk_list,
                                hermi=True, debug=debug)
    metric = None if args.basis == 'sao' else np.broadcast_to(Sk_int, Fk_int.shape)

# Solve the generalized eigenvalue problems
ns, nk_int, nao = Fk_int.shape[:3]
evals = np.zeros((ns, nk_int, nao))
for s in range(ns):
    for ik in range(nk_int):
        overlap = None if metric is None else metric[s, ik]
        evals[s, ik] = LA.eigvalsh(Fk_int[s, ik], overlap)

# fermi energy
print('Number of electrons: ', mycell.nelectron)
occupied = mycell.nelectron if x2c == 2 else mycell.nelectron // 2
if occupied < 1 or occupied > nao:
    parser.error('The retained basis does not contain the occupied band index')
efermi = np.max(evals[:, :, occupied - 1])

f = h5py.File(output, 'w')
f["S-k"] = Sk_int
if use_ws:
    f["Fock-k"] = Fk_int
    f["retained_ao_indices"] = retained
    f.attrs["interpolation"] = "ws"
    f.attrs["interpolation_gauge"] = gauge
    f.attrs["output_basis"] = output_basis
if bandpath_str is not None:
    ls_out = []
    for pt in bandpath_str:
        ls_out.append(pt.replace('G', r'$\Gamma$'))
    f["kptlist"] = ls_out
else:
    f["kptlist"] = labels
f["kpts_interpolate"] = band_kpts
f["kpath"] = kpath
f["sp_points"] = sp_points
f["e_kn"] = evals
f["efermi"] = efermi
f.close()


#
# Prepare a plot
#

au2ev = 27.211
emin = -10
emax = 15
evals -= efermi
# plt.style.use(['science', 'muted'])
plt.figure(figsize=(5, 6))

for n in range(nao):
    pa, = plt.plot(kpath, au2ev * evals[0, :, n])
    if ns > 1:
        pb, = plt.plot(kpath, au2ev * evals[1, :, n], color=pa.get_color())

# Special points
for p in sp_points:
    plt.plot([p, p], [emin, emax], 'k-')

# x-axis
plt.axhline(0, color='k')

# x-ticks
if bandpath_str is not None:
    plt.xticks(sp_points, ls_out)
else:
    plt.xticks(sp_points, labels)

# x-limit
plt.xlim([kpath[0], kpath[-1]])
plt.ylim([-10, 10])

# save
plt.savefig(
    output.replace('.h5', '.pdf'), format='pdf',
    bbox_inches='tight', pad_inches=0.1
)

# plt.show()
