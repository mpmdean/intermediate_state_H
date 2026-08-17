import edrixs
import matplotlib.pyplot as plt
import numpy as np
import scipy


v_noccu = 1 # GS state filling. XAS final state has v_noccu +1
v_cfmat = edrixs.cf_cubic_d(1)

info = edrixs.utils.get_atom_data("V", "3d", v_noccu, edge="L3")

# Extract the SOC constants and Slater integrals in the form expected by
# model_1v1c: (initial-state values, intermediate-state values).
v_soc = (info["v_soc_i"][0], info["v_soc_n"][0])
c_soc = info["c_soc"]
slater = (
    [value for _, value in info["slater_i"]],
    [value for _, value in info["slater_n"]],
)

emat_i, umat_i, basis_i, emat_n, umat_n, basis_n, trans_mat = (
    edrixs.model_1v1c(
        ["d", "p"],
        shell_level=None,
        v_soc=v_soc,
        c_soc=c_soc,
        v_noccu=v_noccu,
        slater=slater,
        v_cfmat=v_cfmat,
    )
)

hmat_n = edrixs.solvers.build_op(emat_n, umat_n, basis_n)

# The line below is a full diagonalization of all states suitable for computationally cheap calculation
eigenvalues, eigenvectors = scipy.linalg.eigh(hmat_n.toarray())
eigenvalues -= eigenvalues[0]

# Create a spin-summed number operator for each real-harmonic valence orbital.
# The physical d-orbital order is 3z2-r2, zx, zy, x2-y2, xy. These projectors
# are transformed to the complex-harmonic basis used by the Hamiltonian before
# being lifted to the many-body intermediate-state basis.
orbital_labels = (
    r"$3z^2-r^2$",
    r"$zx$",
    r"$zy$",
    r"$x^2-y^2$",
    r"$xy$",
)
v_norb = v_cfmat.shape[0]
ntot = emat_n.shape[0]
number_ops_real = np.zeros((len(orbital_labels), v_norb, v_norb), dtype=complex)
for orbital in range(len(orbital_labels)):
    number_ops_real[orbital, 2 * orbital, 2 * orbital] = 1
    number_ops_real[orbital, 2 * orbital + 1, 2 * orbital + 1] = 1

number_ops_complex = edrixs.cb_op(
    number_ops_real, edrixs.tmat_r2c("d", ispin=True)
)
number_ops = []
for valence_op in number_ops_complex:
    single_particle_op = np.zeros((ntot, ntot), dtype=complex)
    single_particle_op[:v_norb, :v_norb] = valence_op
    number_ops.append(edrixs.solvers.build_op(single_particle_op, None, basis_n))

# Evaluate <psi_n|N_orbital|psi_n> for every intermediate eigenstate.
occupancies = np.array(
    [
        np.einsum(
            "ij,ij->j",
            eigenvectors.conj(),
            number_op @ eigenvectors,
        ).real
        for number_op in number_ops
    ]
)

# Plot each intermediate-state energy against its orbital occupancy.
fig, ax = plt.subplots(figsize=(7, 6))
for label, occupancy in zip(orbital_labels, occupancies):
    ax.scatter(eigenvalues, occupancy, s=18, alpha=0.65, label=label)

ax.set_xlabel("Intermediate-state excitation energy (eV)")
ax.set_ylabel(r"Orbital occupancy $\langle N_\alpha \rangle$")
# ax.set_xlim(-0.05, 2.05)
ax.legend(title="V 3d orbital", ncols=2)
fig.tight_layout()
fig.savefig("XAS_final_state_occupancies.png", dpi=300)
