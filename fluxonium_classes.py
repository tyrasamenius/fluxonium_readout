import numpy as np
from qutip import *
import matplotlib.pyplot as plt
import math
import warnings
from scipy.sparse import kron, eye, diags
from scipy.sparse.linalg import eigsh

def _kappa_from_quality_factor(resonator, quality_factor):
    if quality_factor <= 0:
        raise ValueError("quality_factor must be positive")
    frequency = (
        resonator.get_freq_eff()
        if resonator.E_C_eff is not None
        else resonator.get_freq()
    )
    return frequency / quality_factor

class Device:
    e = 1.602*10**(-19)
    h = 6.626*10**(-34)
    hbar = h/(2*np.pi)
    phi_0 = h/(2*e)
    unit_fF_inv_to_GHz = e**2 /h * 10**6
    unit_nH_inv_to_GHz = 1/h * (phi_0/(2*np.pi))**2

    def get_h(self, *args, **kwargs): ...

    def plot_transitions(self, *args, **kwargs): ...



class Resonator(Device):
    def __init__(self, L_r, C_r, fock_dim):
        self.L_r = L_r
        self.C_r = C_r
        self.E_C_r = 1/(2*C_r) * self.unit_fF_inv_to_GHz
        self.E_L_r = 1/L_r  * self.unit_nH_inv_to_GHz
        self.freq = np.sqrt(8*self.E_C_r*self.E_L_r)
        self.fock_dim = fock_dim
        self.n_zpf = 1/2*(self.E_L_r/(2*self.E_C_r))**(1/4)

        self.E_C_eff = None
        self.eff_freq = None

    def get_h(self, freq):
        a = destroy(self.fock_dim)
        H = freq*(a.dag()*a)
        return H

    def get_h_sparse(self, freq):
        n = np.arange(self.fock_dim)
        H = freq * diags(n, 0, format="csr")
        return H

    def get_h_bare(self):
        return self.get_h(self.freq)

    def get_h_eff(self):
        return self.get_h(self.get_freq_eff())

    def get_h_eff_sparse(self):
        return self.get_h_sparse(self.get_freq_eff())

    def get_freq_eff(self):
        """Return the resonator frequency using its effective charging energy."""
        if self.E_C_eff is None:
            raise ValueError("E_C_eff not set")
        return np.sqrt(8*self.E_C_eff * self.E_L_r)

    def get_charge_op(self):
        a = destroy(self.fock_dim)
        n_op = 1j * self.n_zpf * (a.dag() - a)
        return n_op

    def get_charge_op_sparse(self):
        N = self.fock_dim

        a = diags(
            np.sqrt(np.arange(1, N)),
            1,
            shape=(N, N),
            format="csr"
        )

        a_dag = a.T

        n_op = 1j * self.n_zpf * (a_dag - a)

        return n_op

    def get_freq(self):
        return self.freq

    def get_n_zpf(self):
        return self.n_zpf

    def set_E_C_eff(self, E_C_eff):
        self.E_C_eff = E_C_eff

class Fluxonium(Device):

    def __init__(self, E_J, #GHz
                 C_J, # fF
                   C, # fF
                   E_L, # GHz
                   resonators = None,
                   N_phi = 301,
                   nbr_periods = 6):
        self.N_phi = N_phi
        self.nbr_periods = nbr_periods
        self.phi_vals = np.linspace(-nbr_periods*np.pi, nbr_periods*np.pi, N_phi)
        self.E_J = E_J
        self.C_J = C_J
        self.C = C
        self.E_C = 1/(2*(C_J+C)) * self.unit_fF_inv_to_GHz
        self.E_L = E_L
        self.resonators = resonators
        self.E_C_effs = None

    def get_h(self, E_C, phi_e):
        N_phi = self.N_phi
        phi_vals = self.phi_vals
        nbr_periods = self.nbr_periods

        n_up = Qobj(np.diag(np.ones(N_phi - 1), 1))
        n_down = Qobj(np.diag(np.ones(N_phi - 1), -1))
        n_diag = Qobj(np.diag(-2*np.ones(N_phi)))
        delta_phi = nbr_periods*2*np.pi/(N_phi-1)
        d_dphase_op = (n_up+n_down+n_diag)/delta_phi**2
        phase_op = Qobj(np.diag(phi_vals))
        cos_phase_op = Qobj(np.diag(np.cos(phi_vals)))

        Cterm = -4*E_C*d_dphase_op
        Jterm = -self.E_J*cos_phase_op
        Lterm = 1/2*self.E_L*(phase_op-phi_e)**2
        H = Cterm + Jterm + Lterm
        return H

    def get_h_bare(self, phi_e):
        return self.get_h(self.E_C, phi_e)

    def get_h_effs(self, phi_e):

        if self.E_C_effs is None:
            raise ValueError("E_C_eff not set")

        H_effs = []
        for E_C_eff in self.E_C_effs:

            h = self.get_h(E_C_eff, phi_e)
            H_effs.append(h)

        return H_effs

    def plot_wavefuncs(self, nbr_wavfuncs, phi_e):
        H = self.get_h_bare(phi_e)
        vals, vecs = H.eigenstates()
        fig, axes = plt.subplots(1, nbr_wavfuncs, figsize=(12, 3))

        for wavfunc_idx in range(nbr_wavfuncs):
            ax = axes[wavfunc_idx]
            psi = vecs[wavfunc_idx].full().flatten()
            ax.plot(self.phi_vals, psi.real)
            ax.set_xlabel('$\phi$')
            ax.set_title(fr"Phase distribution, $|{wavfunc_idx}\rangle$")

        plt.tight_layout()
        plt.show()

    def plot_transistions_over_flux(self, phi_es, N_levels):
        N_flux = len(phi_es)
        energy_over_flux_mat = np.empty((N_flux, N_levels))

        for phi_e_idx, phi_e in enumerate(phi_es):
            H = self.get_h_bare(phi_e)
            vals, vecs = H.eigenstates()
            for i in range(1, N_levels):
                energy_over_flux_mat[phi_e_idx, i] = vals[i] - vals[0]


        for i in range(1, N_levels):
            j = N_levels - i
            plt.plot(phi_es, energy_over_flux_mat[:, j], label = rf'E_{j}')
        plt.xlabel('$\Phi_e/\Phi_0$')
        plt.ylabel('$E-E_0$ (GHz)')
        plt.legend()

    def add_resonator_coupling(self, resonators, capacitance_matrices):

        if len(resonators) != len(capacitance_matrices):
            print('Number of resonators and couplings need to match')
            return

        self.resonators = resonators
        res_couplings = []
        res_coupling_strengths = []

        fluxonium_E_C_effs = []

        for res, cap_mat in zip(resonators, capacitance_matrices):
            inv_cap_mat = np.linalg.inv(cap_mat)
            E_Cr = inv_cap_mat[1,1]/2 * self.unit_fF_inv_to_GHz
            E_C = inv_cap_mat[0,0]/2 * self.unit_fF_inv_to_GHz
            g = 2*(inv_cap_mat[0,1] + inv_cap_mat[1,0]) * self.unit_fF_inv_to_GHz

            res.set_E_C_eff(E_Cr)
            fluxonium_E_C_effs.append(E_C)
            res_couplings.append(g * tensor(self.get_charge_op(), res.get_charge_op()))

            res_coupling_strengths.append(g)
        self.set_E_C_effs(fluxonium_E_C_effs)
        self.res_couplings = res_couplings
        self.res_coupling_strengths = res_coupling_strengths

    def find_chi_SW(self, eigvals, eigvecs, n_op, g, fr, nr_zpf, number_states):

        chi = 0

        for state_ind in range(number_states):

            chi = chi + get_chi_ij(0, state_ind, eigvals, eigvecs, n_op, g, fr, nr_zpf)-get_chi_ij(1, state_ind, eigvals, eigvecs, n_op, g, fr, nr_zpf)

        return chi

    def find_chi_over_flux_SW(self, res_ind, number_states, phi_es):

        g = self.res_coupling_strengths[res_ind]
        res = self.resonators[res_ind]
        fr = res.get_freq()
        nr_zpf = res.get_n_zpf()
        n_op = self.get_charge_op()

        chis = []

        for phi_ext in phi_es:
            h_effs = self.get_h_effs(phi_ext)
            h_eff = h_effs[res_ind]
            vals, vecs = h_eff.eigenstates()

            chi = self.find_chi_SW(vals, vecs, n_op, g, fr, nr_zpf, number_states)
            chis.append(chi)
        E_C_effs = self.E_C_effs
        plt.plot(phi_es, chis)
        plt.xlabel(r'$\phi_e$')
        plt.ylabel(r'$\chi/2\pi$ (MHz)')

        return chis

    def find_chi_full(self, res_ind, phi_es):
        if not hasattr(self, "res_couplings"):
            raise RuntimeError("Call add_resonator_coupling first")

        res = self.resonators[res_ind]
        a = destroy(res.fock_dim)
        a_dag = tensor(qeye(self.N_phi), a.dag())

        chis = []
        fqs = []
        frs = []
        for phi_ext in phi_es:
            h_effs = self.get_h_effs(phi_ext)
            h_eff = h_effs[res_ind]
            H_0 = tensor( h_eff, qeye(res.fock_dim) ) + tensor( qeye(self.N_phi), res.get_h_eff() )
            H_tot = H_0 + self.res_couplings[res_ind]
            energies, states = H_tot.eigenstates()

            ground_state = states[0]
            state_q1_r0 = states[1] # assumes qubit frequency is below resonator
            f_01 = energies[1]-energies[0]
            fqs.append(f_01)

            identified_state_ids = self.identify_state_index([(a_dag * ground_state).unit(), (a_dag * state_q1_r0).unit()], states)
            state_id_q0_r1 = identified_state_ids[0]
            state_id_q1_r1 = identified_state_ids[1]
            f01_plus_chi = energies[state_id_q1_r1]-energies[state_id_q0_r1]

            fr = energies[state_id_q0_r1] - energies[0]
            frs.append(fr)

            chi = (f01_plus_chi - f_01)*10**3
            chis.append(chi)
        plt.plot(phi_es, chis)
        plt.xlabel(r'$\phi_e$')
        plt.ylabel(r'$\chi/2\pi$ (MHz)')
        return chis, frs, fqs


    def Purcell_rate_analytical(self, res_ind, phi_e, resonator_quality_factor):
        H_effs = self.get_h_effs(phi_e)
        H_eff = H_effs[res_ind]
        vals, vecs = H_eff.eigenstates(eigvals=4)
        f_q = vals[1] - vals[0]

        res = self.resonators[res_ind]
        f_r = res.freq

        delta = f_r - f_q

        g_charge_charge = self.res_coupling_strengths[res_ind]
        g = g_charge_charge * ( self.get_n_zpf(phi_e) * res.get_n_zpf())

        kappa_r = _kappa_from_quality_factor(res, resonator_quality_factor)
        return kappa_r*np.abs(g/delta)**2

    def Purcell_rate_sim(self, res_ind, phi_e, resonator_quality_factor):
        H = self.get_coupled_hamiltonian(res_ind, phi_e)
        res = self.resonators[res_ind]

        a_op = tensor(qeye(self.N_phi), destroy(res.fock_dim))
        vals, vecs = H.eigenstates(eigvals=4)
        g_state = vecs[0]
        e_state = vecs[1] # assuming f_q < f_r
        kappa_r = _kappa_from_quality_factor(res, resonator_quality_factor)
        return kappa_r*np.abs(g_state.overlap(a_op * e_state))**2

    def get_charge_op(self):
        N_phi = self.N_phi
        delta_phi = self.nbr_periods*2*np.pi/(N_phi-1)
        n_up = Qobj(np.diag(np.ones(N_phi - 1), 1))
        n_down = Qobj(np.diag(-1*np.ones(N_phi - 1), -1))
        n_op = -1j/(2*delta_phi)*(n_up+n_down)
        return n_op

    def get_n_zpf(self, phi_e):
        n_charge_op = self.get_charge_op()
        H = self.get_h_bare(phi_e)
        vals, vecs = H.eigenstates()
        g_state = vecs[0]
        e_state = vecs[1]

        n_zpf = np.abs(g_state.overlap(n_charge_op*e_state))
        return n_zpf

    def set_E_C_effs(self, E_C_effs):
        self.E_C_effs = E_C_effs

    def identify_state_index(self, states_to_identify, eigenstates):

        indices = []
        overlaps = np.empty((len(states_to_identify), len(eigenstates)))

        for unknown_id in range(len(states_to_identify)):

            for state_ind in range(len(eigenstates)):
                eigstate = eigenstates[state_ind]
                overlap = np.abs(eigstate.overlap(states_to_identify[unknown_id]))
                overlaps[unknown_id, state_ind] = overlap
            eigstate_ind = np.argmax(overlaps[unknown_id,:])
            indices.append(eigstate_ind)
        return indices

    def get_coupled_hamiltonian(self, res_ind, phi_e):

        res = self.resonators[res_ind]
        h_effs = self.get_h_effs(phi_e)
        h_eff = h_effs[res_ind]
        H_0 = tensor( h_eff, qeye(res.fock_dim) ) + tensor( qeye(self.N_phi), res.get_h_eff() )
        H_tot = H_0 + self.res_couplings[res_ind]

        return H_tot

class Double_Junc_Fluxonium(Device):

    def __init__(self, E_J1, #GHz
                 E_J2, #GHz
                 C_J1, # fF
                 C_J2, # fF
                   C, # fF
                   E_L, # GHz
                   resonators = None,
                   delta_phi = 0.15,
                   nbr_periods = 6,
                   N_charge = 11):
        self.nbr_periods = nbr_periods
        self.E_J1 = E_J1
        self.E_J2 = E_J2

        self.C_J1 = C_J1
        self.C_J2 = C_J2
        self.C = C

        self.E_L = E_L
        self.resonators = resonators
        self.eff_ECs = None
        self.res_coupling_strengths = None
        self.res_couplings = None
        self.N_charge = N_charge

        self.phi_vals_symm = np.arange(-nbr_periods*np.pi, nbr_periods*np.pi+delta_phi, delta_phi)
        self.N_phi = len(self.phi_vals_symm)

        d1_op = diags([-np.ones(self.N_phi-1), np.ones(self.N_phi-1)], [-1, 1]) / (2*delta_phi)
        self.n_op = -1j * d1_op
        self.nq_op = kron(self.n_op, eye(self.N_charge))
        self.ni_op = kron(
            eye(self.N_phi),
            diags(
                np.arange(
                    -self.N_charge//2+1,
                    self.N_charge//2 + 1,
                    dtype=float,
                ),
            ),
        )
        n_i = diags(
            np.arange(
                -self.N_charge//2+1,
                self.N_charge//2 + 1,
                dtype=float,
            ),
            format="csr",
        )
        self.nq_ni_op = kron(self.n_op, n_i, format="csr")

        d2_op = diags([np.ones(self.N_phi-1), -2*np.ones(self.N_phi), np.ones(self.N_phi-1)], [-1, 0, 1]) / (delta_phi**2)
        self.n_sq_op = -1 * d2_op

    def _with_restored_coupling_state(self, resonator, calculation):
        state = (
            self.resonators,
            self.eff_ECs,
            self.res_coupling_strengths,
            self.res_couplings,
            resonator.E_C_eff,
            self.C_J1,
            self.C_J2,
        )
        try:
            return calculation()
        finally:
            (
                self.resonators,
                self.eff_ECs,
                self.res_coupling_strengths,
                self.res_couplings,
                resonator.E_C_eff,
                self.C_J1,
                self.C_J2,
            ) = state

    def _get_fast_mode_eigensystem_symm(self, E_Ci, ng, phi_vals, N_charge):
        if (
            not isinstance(N_charge, (int, np.integer))
            or N_charge < 3
            or N_charge % 2 == 0
        ):
            raise ValueError("N_charge must be an odd integer of at least 3")

        phi_vals = np.asarray(phi_vals, dtype=float)
        if phi_vals.ndim != 1 or phi_vals.size < 3:
            raise ValueError("phi_vals must be a one-dimensional grid of at least 3 points")
        if np.any(np.diff(phi_vals) <= 0):
            raise ValueError("phi_vals must be strictly increasing")

        n_vals = np.arange(N_charge) - N_charge // 2
        cos_theta_op = (
            np.diag(np.ones(N_charge - 1), 1)
            + np.diag(np.ones(N_charge - 1), -1)
        ) / 2
        charging_i = np.diag(4 * E_Ci * (n_vals-ng)**2)
        energies = np.empty((phi_vals.size, N_charge))
        states = np.empty((phi_vals.size, N_charge, N_charge), dtype=complex)

        for phi_idx, phi in enumerate(phi_vals):
            H_i = charging_i - (
                self.E_J1 + self.E_J2
            ) * np.cos(phi / 2) * cos_theta_op
            eigenvalues, eigenvectors = np.linalg.eigh(H_i)
            energies[phi_idx] = eigenvalues
            states[phi_idx] = eigenvectors

        for phi_idx in range(1, phi_vals.size):
            for mode_idx in range(N_charge):
                overlap = np.vdot(
                    states[phi_idx - 1, :, mode_idx],
                    states[phi_idx, :, mode_idx],
                )
                if overlap != 0:
                    states[phi_idx, :, mode_idx] *= np.exp(
                        -1j * np.angle(overlap)
                    )

        return phi_vals, energies, states

    def get_classical_approximation_symm(self, phi_e, phi_vals=None):
        """Return the slow-mode potential with the fast mode at its classical minimum."""
        if phi_vals is None:
            phi_vals = self.phi_vals_symm
        phi_vals = np.asarray(phi_vals, dtype=float)
        potential = (
            -np.abs((self.E_J1 + self.E_J2) * np.cos(phi_vals / 2))
            + 0.5 * self.E_L * (phi_vals - phi_e)**2
        )
        return diags(potential)

    def get_BO_correction_symm(
        self, E_Ci, phi_vals=None, N_charge=41, ng=0
    ):
        """Return the conditional ground energy above the classical minimum."""
        if phi_vals is None:
            phi_vals = self.phi_vals_symm
        phi_vals, energies, _ = self._get_fast_mode_eigensystem_symm(
            E_Ci, ng, phi_vals, N_charge
        )
        classical_josephson = -np.abs(
            (self.E_J1 + self.E_J2) * np.cos(phi_vals / 2)
        )
        return diags(energies[:, 0] - classical_josephson)

    def get_A_00(self, E_Ci, phi_vals=None, N_charge=41, ng=0):
        """Return A_00 = i <chi_0|d_phi chi_0> in the parallel-transport gauge."""
        if phi_vals is None:
            phi_vals = self.phi_vals_symm
        phi_vals, _, states = self._get_fast_mode_eigensystem_symm(
            E_Ci, ng, phi_vals, N_charge
        )
        ground_states = states[:, :, 0]
        derivative = np.gradient(ground_states, phi_vals, axis=0, edge_order=2)
        connection = 1j * np.sum(np.conj(ground_states) * derivative, axis=1)
        return np.real_if_close(connection)

    def get_A_a0(self, E_Ci, ng, phi_vals=None, N_charge=41):
        """Return A_a0 = i <chi_a|d_phi chi_0> for all excited fast states."""
        if phi_vals is None:
            phi_vals = self.phi_vals_symm
        phi_vals, energies, states = self._get_fast_mode_eigensystem_symm(
            E_Ci, ng, phi_vals, N_charge
        )
        cos_theta_op = (
            np.diag(np.ones(N_charge - 1), 1)
            + np.diag(np.ones(N_charge - 1), -1)
        ) / 2
        A_a0 = np.empty((phi_vals.size, N_charge - 1), dtype=complex)

        for phi_idx, phi in enumerate(phi_vals):
            if np.any(energies[phi_idx, 1:] <= energies[phi_idx, 0]):
                raise ValueError(
                    "The conditional internal ground state must be nondegenerate"
                )
            dH_i_dphi = (
                (self.E_J1 + self.E_J2)
                / 2
                * np.sin(phi / 2)
                * cos_theta_op
            )
            derivative_couplings = (
                states[phi_idx, :, 1:].conj().T
                @ dH_i_dphi
                @ states[phi_idx, :, 0]
            )
            A_a0[phi_idx] = (
                1j
                * derivative_couplings
                / (energies[phi_idx, 0] - energies[phi_idx, 1:])
            )

        return A_a0, energies

    def get_BH_correction_symm(
        self, E_Cq, E_Ci, ng=0, phi_vals=None, N_charge=41
    ):
        """Return the diagonal geometric correction 4 E_Cq sum_a |A_a0|^2."""
        if phi_vals is None:
            phi_vals = self.phi_vals_symm
        phi_vals = np.asarray(phi_vals, dtype=float)
        A_a0, energies = self.get_A_a0(E_Ci, ng, phi_vals, N_charge)
        quantum_metric = np.sum(np.abs(A_a0)**2, axis=1)
        H_00_SW = -64*E_Cq**2 * np.sum(np.abs(A_a0)**2 / (energies[:, 1:] - energies[:, [0]]), axis=1)

        return diags(4 * E_Cq * quantum_metric)

    def multiband_BH_correction(
        self, E_Cq, E_Ci, ng=0, phi_vals=None, N_charge=41
    ):
        if phi_vals is None:
            phi_vals = self.phi_vals_symm
        phi_vals = np.asarray(phi_vals, dtype=float)
        A_a0, energies = self.get_A_a0(E_Ci, ng, phi_vals, N_charge)
        H_00_SW = diags(-64*E_Cq**2 * np.sum(np.abs(A_a0)**2 / (energies[:, 1:] - energies[:, [0]]), axis=1))*self.n_sq_op
        return H_00_SW
    
    def plot_corrected_potentials_symm(
        self,
        E_Cq,
        E_Ci,
        phi_e,
        phi_vals=None,
        N_charge=41,
        ax=None,
        show_clasical=True,
        show_BO=True,
        show_BH=True,
        ng=0,
    ):
        """Plot the classical, BO-corrected, and BO+BH-corrected potentials."""
        if phi_vals is None:
            phi_vals = self.phi_vals_symm
        phi_vals = np.asarray(phi_vals, dtype=float)

        classical = self.get_classical_approximation_symm(
            phi_e, phi_vals=phi_vals
        ).diagonal()
        bo_correction = self.get_BO_correction_symm(
            E_Ci, phi_vals=phi_vals, N_charge=N_charge, ng=ng
        ).diagonal()
        bh_correction = self.get_BH_correction_symm(
            E_Cq, E_Ci, ng=ng, phi_vals=phi_vals, N_charge=N_charge
        ).diagonal()

        if ax is None:
            fig, ax = plt.subplots()
        else:
            fig = ax.get_figure()

        if show_clasical:
            ax.plot(phi_vals, classical, label="Classical", color = "pink")
        if show_BO:
            ax.plot(
                phi_vals,
                classical + bo_correction,
                label="BO corrected", color = "red"
            )
        if show_BH:
            ax.plot(
                phi_vals,
                classical + bo_correction + bh_correction,
                label="BO + BH corrected", color = "green"
            )
        n_min = int(np.ceil(phi_vals.min() / np.pi))
        n_max = int(np.floor(phi_vals.max() / np.pi))

        ticks = np.arange(n_min, n_max + 1) * np.pi

        labels = [
            "0" if i == 0 else
            r"$\pi$" if i == 1 else
            r"$-\pi$" if i == -1 else
            rf"${i}\pi$"
            for i in range(n_min, n_max + 1)
        ]

        ax.set_xticks(ticks)
        ax.set_xticklabels(labels)
        ax.set_xlabel(r"$\phi_q$")
        ax.set_ylabel("Potential energy (GHz)")
        ax.legend()
        return fig, ax

    def BO_h_symm(self, E_Cq, E_Ci, phi_e, N_charge=41, ng=0):
        """Build the single-band reduced Hamiltonian with the exact BO potential."""
        return (
            4 * E_Cq * self.n_sq_op
            + self.get_classical_approximation_symm(phi_e)
            + self.get_BO_correction_symm(
                E_Ci,
                N_charge=N_charge,
                ng=ng,
            )
        )

    def BH_h_symm(self, E_Cq, E_Ci, phi_e, ng=0, N_charge=41):
        """Build the single-band reduced Hamiltonian with the diagonal geometric correction."""
        return (
            4 * E_Cq * self.n_sq_op
            + self.get_classical_approximation_symm(phi_e)
            + self.get_BO_correction_symm(
                E_Ci,
                N_charge=N_charge,
                ng=ng,
            )
            + self.get_BH_correction_symm(
                E_Cq,
                E_Ci,
                ng,
                N_charge=N_charge,
            )
        )

    def plot_transitions_over_flux_base(
        self, hamiltonian_factory, phi_es, N_levels
    ):
        """Plot transitions for a Hamiltonian factory evaluated at each flux."""
        energy_over_flux = np.empty((len(phi_es), N_levels))
        for flux_idx, phi_e in enumerate(phi_es):
            hamiltonian = hamiltonian_factory(phi_e)
            energies = eigsh(
                hamiltonian, k=max(N_levels, 15), which="SA", return_eigenvectors=False
            )
            energies.sort()
            energy_over_flux[flux_idx] = energies[:N_levels] - energies[0]

        for level in range(1, N_levels):
            plt.plot(phi_es, energy_over_flux[:, level], label=rf"$E_{level}$")
        plt.xlabel(r"$\Phi_e/\Phi_0$")
        plt.ylabel(r"$E-E_0$ (GHz)")
        plt.legend()
        return energy_over_flux

    def f01_over_ng_BO(self, E_Cq, E_Ci, ngs, phi_e, N_levels, N_charge=41):
        """Return the f01 transition frequency as a function of ng using the single-band Born-Oppenheimer Hamiltonian."""
        f01s = []
        for ng in ngs:
            hamiltonian = self.BO_h_symm(
                E_Cq,
                E_Ci,
                phi_e,
                N_charge=N_charge,
                ng=ng,
            )
            energies = eigsh(
                hamiltonian, k=max(N_levels, 15), which="SA", return_eigenvectors=False
            )
            energies.sort()
            f01s.append(energies[1] - energies[0])
        return np.array(f01s)

    def f01_over_ng_BH(self, E_Cq, E_Ci, ngs, phi_e, N_levels, N_charge=41):
            """Return the f01 transition frequency as a function of ng using the single-band Born-Oppenheimer Hamiltonian."""
            f01s = []
            for ng in ngs:
                hamiltonian = self.BH_h_symm(
                    E_Cq,
                    E_Ci,
                    phi_e,
                    N_charge=N_charge,
                    ng=ng,
                )
                energies = eigsh(
                    hamiltonian, k=max(N_levels, 15), which="SA", return_eigenvectors=False
                )
                energies.sort()
                f01s.append(energies[1] - energies[0])
            return np.array(f01s)

    def plot_transitions_over_flux_BO(
        self, E_Cq, E_Ci, phi_es, N_levels, N_charge=41, ng=0
    ):
        """Plot transitions using the single-band Born-Oppenheimer Hamiltonian."""
        return self.plot_transitions_over_flux_base(
            lambda phi_e: self.BO_h_symm(
                E_Cq, E_Ci, phi_e, N_charge=N_charge, ng=ng
            ),
            phi_es,
            N_levels,
        )

    def plot_transitions_over_flux_BH(
        self, E_Cq, E_Ci, phi_es, N_levels, N_charge=41, ng=0
    ):
        """Plot transitions using the BO Hamiltonian with the diagonal BH correction."""
        return self.plot_transitions_over_flux_base(
            lambda phi_e: self.BH_h_symm(
                E_Cq, E_Ci, phi_e, ng=ng, N_charge=N_charge
            ),
            phi_es,
            N_levels,
        )

    def charge_dispersion_sweep(self, ratio_values = np.linspace(1, 30, 25), EC_values = [0.5, 1.0, 1.5], phi_e=np.pi, C_shunt=0, ng_values = np.linspace(0, 0.5, 21), n_levels = 4):

        mediator_dispersion = np.zeros((len(EC_values), len(ratio_values)))
        qubit_dispersion = np.zeros((len(EC_values), len(ratio_values)))
        qubit_0_frequencies = np.zeros((len(EC_values), len(ratio_values)))

        for i, ECJ in enumerate(EC_values):
            CJ = ECJ_to_CJ(ECJ)
            E_cq, E_ci = Ecs_from_caps_qi(CJ, CJ, C_shunt)

            for j, r in enumerate(ratio_values):
                E_J = ECJ * r
                self.E_J1 = E_J
                self.E_J2 = E_J

                qubit_frequencies = []
                mediator_frequencies = []

                for ng in ng_values:
                    H = self.get_h_symm(E_cq, E_ci, phi_e, ng)

                    energies, states = eigsh(
                        H,
                        k=n_levels,
                        which="SA",
                        return_eigenvectors=True,
                    )

                    order = np.argsort(energies)
                    energies = energies[order]
                    states = states[:, order]

                    ground = states[:, 0]

                    mediator_state = self.identify_mediator_state_index(
                        ground, states, excluded_indices=[0]
                    )
                    qubit_state = next(
                        state_index
                        for state_index in range(1, n_levels)
                        if state_index != mediator_state
                    )

                    mediator_frequencies.append(
                        energies[mediator_state] - energies[0]
                    )

                    qubit_frequencies.append(
                        energies[qubit_state] - energies[0]
                    )
                    if ng == 0:
                        qubit_0_frequencies[i, j] = energies[qubit_state] - energies[0]
                mediator_dispersion[i, j] = (
                    np.max(mediator_frequencies)
                    - np.min(mediator_frequencies)
                )
                qubit_dispersion[i, j] = (
                    np.max(qubit_frequencies)
                    - np.min(qubit_frequencies)
                )
        return ratio_values, EC_values, qubit_dispersion, mediator_dispersion, qubit_0_frequencies

    def charge_dispersion_EJ_over_EL_sweep(self, ratio_values = np.linspace(1.5, 15, 25), EL_values = [1, 2, 3], phi_e=np.pi, CJ=19, C_shunt=0, ng_values = np.linspace(0, 0.5, 21), n_levels = 4):

            mediator_dispersion = np.zeros((len(EL_values), len(ratio_values)))
            qubit_dispersion = np.zeros((len(EL_values), len(ratio_values)))
            qubit_0_frequencies = np.zeros((len(EL_values), len(ratio_values)))

            for i, EL in enumerate(EL_values):
                self.E_L = EL
                E_cq, E_ci = Ecs_from_caps_qi(CJ, CJ, C_shunt)

                for j, r in enumerate(ratio_values):
                    E_J = EL * r
                    self.E_J1 = E_J
                    self.E_J2 = E_J

                    qubit_frequencies = []
                    mediator_frequencies = []

                    for ng in ng_values:
                        H = self.get_h_symm(E_cq, E_ci, phi_e, ng)

                        energies, states = eigsh(
                            H,
                            k=n_levels,
                            which="SA",
                            return_eigenvectors=True,
                        )

                        order = np.argsort(energies)
                        energies = energies[order]
                        states = states[:, order]

                        ground = states[:, 0]

                        mediator_state = self.identify_mediator_state_index(
                            ground, states, excluded_indices=[0]
                        )
                        qubit_state = next(
                            state_index
                            for state_index in range(1, n_levels)
                            if state_index != mediator_state
                        )

                        mediator_frequencies.append(
                            energies[mediator_state] - energies[0]
                        )

                        qubit_frequencies.append(
                            energies[qubit_state] - energies[0]
                        )
                        if ng == 0:
                            qubit_0_frequencies[i, j] = energies[qubit_state] - energies[0]
                    mediator_dispersion[i, j] = (
                        np.max(mediator_frequencies)
                        - np.min(mediator_frequencies)
                    )
                    qubit_dispersion[i, j] = (
                        np.max(qubit_frequencies)
                        - np.min(qubit_frequencies)
                    )
            return ratio_values, EL_values, qubit_dispersion, mediator_dispersion, qubit_0_frequencies

    def charge_dispersion_EJ_and_EC_sweep(self, EJ_values = [1, 2, 3, 4], EC_values = [0.5, 1, 1.5], EJ_over_EL_ratio=1, phi_e=np.pi, C_shunt=0, ng_values = np.linspace(0, 0.5, 21), n_levels = 4):
                if n_levels < 3:
                    raise ValueError(
                        "n_levels must be at least 3 to contain a ground state, "
                        "a mediator state, and a qubit state"
                    )

                mediator_dispersion = np.zeros((len(EJ_values), len(EC_values)))
                qubit_dispersion = np.zeros((len(EJ_values), len(EC_values)))
                qubit_0_frequencies = np.zeros((len(EJ_values), len(EC_values)))

                for i, EJ in enumerate(EJ_values):
                    self.E_J1 = EJ
                    self.E_J2 = EJ
                    self.E_L = EJ/EJ_over_EL_ratio

                    for j, EC in enumerate(EC_values):
                        CJ = ECJ_to_CJ(EC)
                        E_cq, E_ci = Ecs_from_caps_qi(CJ, CJ, C_shunt)

                        qubit_frequencies = []
                        mediator_frequencies = []

                        for ng in ng_values:
                            H = self.get_h_symm(E_cq, E_ci, phi_e, ng)

                            energies, states = eigsh(
                                H,
                                k=n_levels,
                                which="SA",
                                return_eigenvectors=True,
                            )

                            order = np.argsort(energies)
                            energies = energies[order]
                            states = states[:, order]

                            ground = states[:, 0]

                            mediator_state = self.identify_mediator_state_index(
                                ground, states, excluded_indices=[0]
                            )
                            qubit_state = next(
                                state_index
                                for state_index in range(1, n_levels)
                                if state_index != mediator_state
                            )

                            mediator_frequencies.append(
                                energies[mediator_state] - energies[0]
                            )

                            qubit_frequencies.append(
                                energies[qubit_state] - energies[0]
                            )
                            if ng == 0:
                                qubit_0_frequencies[i, j] = energies[qubit_state] - energies[0]
                        mediator_dispersion[i, j] = (
                            np.max(mediator_frequencies)
                            - np.min(mediator_frequencies)
                        )
                        qubit_dispersion[i, j] = (
                            np.max(qubit_frequencies)
                            - np.min(qubit_frequencies)
                        )
                return EJ_values, EC_values, qubit_dispersion, mediator_dispersion, qubit_0_frequencies

    def f01_over_ng(self, ng_vals, phi_e, E_cq, E_ci):
        f01 = []

        for ng in ng_vals:
            energies, states = self.eigenstates_symm(
                E_cq, E_ci, phi_e, N_levels=2, ng=ng
            )
            f01.append(energies[1] - energies[0])

        plt.figure(figsize=(7, 4))
        plt.plot(ng_vals, f01)
        plt.xlabel(r"$n_g$")
        plt.ylabel(r"$f_{01}$ (GHz)")
        plt.xlim(0, 1)
        plt.tight_layout()
        plt.show()

    def get_h_symm(self, E_Cq, E_Ci, phi_e, ng = 0):
        N_charge = self.N_charge
        n_vals = np.arange(-N_charge//2+1, N_charge//2 + 1)
        ni_squared = kron(
            eye(self.N_phi),
            (
                diags(n_vals.astype(float))
                - ng*eye(N_charge)
            )**2,
        )
        nq_squared = kron(self.n_sq_op, eye(N_charge))
        Cterm = 4 * E_Cq * nq_squared + 4 * E_Ci * ni_squared
        cos_phase_over_2_op = diags(np.cos(1/2*self.phi_vals_symm))
        cos_q_op = kron(cos_phase_over_2_op, eye(N_charge))
        cos_i_op = kron(eye(self.N_phi), diags([np.ones(N_charge-1), np.ones(N_charge-1)], [-1, 1])/2)

        phase_sq_op = diags((self.phi_vals_symm-phi_e)**2)
        Jterm = -(self.E_J1+self.E_J2)*cos_q_op*cos_i_op
        Lterm = 1/2*self.E_L*kron(phase_sq_op, eye(N_charge))
        H = Cterm + Jterm + Lterm
        return H
    
    def get_h_asymm(self, E_Cq, E_Ci, g_qi, phi_e, ng = 0):
            N_charge = self.N_charge
            n_vals = np.arange(-N_charge//2+1, N_charge//2 + 1)
            ni_squared = kron(
                eye(self.N_phi),
                (
                    diags(n_vals.astype(float))
                    - ng*eye(N_charge)
                )**2,
            )
            nq_squared = kron(self.n_sq_op, eye(N_charge))
            Cterm = 4 * E_Cq * nq_squared + 4 * E_Ci * ni_squared + g_qi * self.nq_ni_op
            cos_phase_over_2_op = diags(np.cos(1/2*self.phi_vals_symm))
            cos_q_op = kron(cos_phase_over_2_op, eye(N_charge))
            cos_i_op = kron(eye(self.N_phi), diags([np.ones(N_charge-1), np.ones(N_charge-1)], [-1, 1])/2)
            sin_phase_over_2_op = diags(np.sin(1/2*self.phi_vals_symm))
            sin_q_op = kron(sin_phase_over_2_op, eye(N_charge))
            sin_i_charge_op = diags(
                [-0.5j * np.ones(N_charge - 1),
                0.5j * np.ones(N_charge - 1)],
                offsets=[-1, 1]
            )
            sin_i_op = kron(eye(self.N_phi), sin_i_charge_op)
    
            phase_sq_op = diags((self.phi_vals_symm-phi_e)**2)
            Jterm = -(self.E_J1+self.E_J2)*cos_q_op*cos_i_op-(self.E_J1-self.E_J2)*sin_q_op*sin_i_op
            Lterm = 1/2*self.E_L*kron(phase_sq_op, eye(N_charge))
            H = Cterm + Jterm + Lterm
            return H

    def get_h_effs_symm(self, phi_e):

            if self.eff_ECs is None:
                raise ValueError("Effective charging energies not set")

            H_effs = []

            for E_C_eff in self.eff_ECs:
                if E_C_eff[2] != 0:
                    raise ValueError("Junctions are not symmetric")
                h = self.get_h_symm(E_C_eff[0], E_C_eff[1], phi_e)
                H_effs.append(h)

            return H_effs
    
    def get_h_effs_asymm(self, phi_e):
    
                if self.eff_ECs is None:
                    raise ValueError("Effective charging energies not set")
    
                H_effs = []
    
                for E_C_eff in self.eff_ECs:
                    h = self.get_h_asymm(E_C_eff[0], E_C_eff[1], E_C_eff[2], phi_e)
                    H_effs.append(h)
    
                return H_effs

    def find_chi_SW(self, eigvals, eigvecs, gqr, gir, fr, nr_zpf, number_states):
            """Return the resonator pull f_r|1 - f_r|0 and its state shifts."""
            chi0 = 0
            chi1 = 0
            mediator_state_index = self.identify_mediator_state_index(
                eigvecs[:, 0],
                eigvecs,
                excluded_indices=[0],
            )
            qubit_state_index = next(
                state_index
                for state_index in range(1, number_states)
                if state_index != mediator_state_index
            )

            nq_op = self.nq_op
            ni_op = self.ni_op

            for state_ind in range(number_states):
                chi0 = chi0 + get_chi_ij_two_mode(
                    0, state_ind, eigvals, eigvecs, nq_op, ni_op,
                    gqr, gir, fr, nr_zpf
                )

                chi1 = chi1 + get_chi_ij_two_mode(
                    qubit_state_index, state_ind, eigvals, eigvecs, nq_op, ni_op,
                    gqr, gir, fr, nr_zpf
                )
            chi = chi1 - chi0

            return chi, chi0, chi1

    def find_chi_over_flux_SW(self, res_ind, number_states, phi_es):
        """Return the SW chi sweep in MHz without creating a plot."""
        gqr, gir = self.res_coupling_strengths[res_ind]
        res = self.resonators[res_ind]
        fr = res.get_freq_eff()
        nr_zpf = res.get_n_zpf()

        chis = []

        for phi_ext in phi_es:
            h_effs = self.get_h_effs_symm(phi_ext)
            h_eff = h_effs[res_ind]
            vals, vecs = eigsh(h_eff, k=number_states, which="SA")

            idx = np.argsort(vals)
            vals = vals[idx]
            vecs = vecs[:, idx]

            chi = self.find_chi_SW(vals, vecs, gqr, gir, fr, nr_zpf, number_states)
            chis.append(chi)

        return chis

    def find_chi_full(
        self,
        res_ind,
        phi_ext,
        reference_states=None,
        return_tracking_states=False,
        n_eigenstates=43,
        return_spectrum=False,
        eigenpairs=None,
    ):
            """Calculate the full-model chi at one flux, optionally tracking states."""
            res = self.resonators[res_ind]
            Nr = res.fock_dim
            device_dimension = self.N_phi*self.N_charge
            a_dag = diags(np.sqrt(np.arange(1, Nr)), -1, shape=(Nr, Nr), format="csr")
            a_dag_full = kron(eye(device_dimension, format="csr"), a_dag, format="csr")

            hilbert_dimension = device_dimension * Nr
            if not isinstance(n_eigenstates, (int, np.integer)) or n_eigenstates < 4:
                raise ValueError(
                    "n_eigenstates must be an integer of at least 4"
                )
            if n_eigenstates >= hilbert_dimension:
                raise ValueError(
                    "n_eigenstates must be smaller than the Hamiltonian dimension"
                )
            if eigenpairs is None:
                h_effs = self.get_h_effs_symm(phi_ext)
                h_eff = h_effs[res_ind]
                H_0 = kron(h_eff, eye(Nr)) + kron(
                    eye(device_dimension),
                    res.get_h_eff_sparse(),
                )
                resonator_coupling_mode_q = self.res_couplings[res_ind][0]
                resonator_coupling_mode_i = self.res_couplings[res_ind][1]
                H_tot = H_0 + resonator_coupling_mode_q + resonator_coupling_mode_i
                energies, states = eigsh(
                    H_tot,
                    k=n_eigenstates,
                    which="SA",
                )
            else:
                energies, states = eigenpairs
                energies = np.asarray(energies)
                states = np.asarray(states)
                if (
                    energies.ndim != 1
                    or states.ndim != 2
                    or states.shape[0] != hilbert_dimension
                    or states.shape[1] != energies.size
                    or energies.size < n_eigenstates
                ):
                    raise ValueError("eigenpairs have incompatible dimensions")
                energies = energies[:n_eigenstates]
                states = states[:, :n_eigenstates]

            order = np.argsort(energies)
            energies = energies[order]
            states = states[:, order]

            ground_state = states[:, 0]
            mediator_operator = kron(
                self.ni_op, eye(Nr, format="csr"), format="csr"
            )
            mediator_state_index = self.identify_mediator_state_index(
                ground_state,
                states,
                mediator_operator=mediator_operator,
                excluded_indices=[0],
                min_overlap=0.5,
            )

            target_q0_r1 = a_dag_full @ ground_state
            target_q0_r1_norm = np.linalg.norm(target_q0_r1)
            if target_q0_r1_norm == 0:
                raise RuntimeError("Cannot identify the resonator-like state from the ground state")
            target_q0_r1 /= target_q0_r1_norm
            state_q0_r1_index = self.identify_state_index(
                [target_q0_r1],
                states,
                excluded_indices=[0, mediator_state_index],
                min_overlap=0.5,
            )[0][0]
            state_q1_r0_index = next(
                state_index
                for state_index in range(1, n_eigenstates)
                if state_index not in {mediator_state_index, state_q0_r1_index}
            )

            target_q1_r1 = a_dag_full @ states[:, state_q1_r0_index]
            target_q1_r1_norm = np.linalg.norm(target_q1_r1)
            if target_q1_r1_norm == 0:
                raise RuntimeError("Cannot identify the q1-r1 state from the q1-r0 state")
            target_q1_r1 /= target_q1_r1_norm
            state_q1_r1_index = self.identify_state_index(
                [target_q1_r1],
                states,
                excluded_indices=[
                    0,
                    mediator_state_index,
                    state_q1_r0_index,
                    state_q0_r1_index,
                ],
                min_overlap=0.5,
            )[0][0]

            f_01 = energies[state_q1_r0_index] - energies[0]
            fr0 = energies[state_q0_r1_index] - energies[0]
            fr1 = energies[state_q1_r1_index] - energies[state_q1_r0_index]

            chi = (fr1 - fr0)*10**3

            result = (chi, fr0, fr1, f_01)
            if return_tracking_states:
                tracking_states = (
                    states[:, state_q0_r1_index],
                    states[:, state_q1_r0_index],
                    states[:, state_q1_r1_index],
                )
                result = (*result, tracking_states)
            if return_spectrum:
                result = (*result, energies - energies[0])
            return result

    def find_chi_full_over_flux(
        self,
        res_ind,
        phi_es,
        n_eigenstates=43,
        return_spectrum=False,
        eigensystem=None,
    ):
            """Sweep chi, leaving flux points with ambiguous states unplotted."""
            if not hasattr(self, "res_couplings"):
                raise RuntimeError("Call add_resonator_coupling first")
            chis = []
            chi0s = []
            chi1s = []
            fqs = []

            res = self.resonators[res_ind]
            fr_eff_bare = res.get_freq_eff()

            phi_es = np.asarray(phi_es, dtype=float)
            if phi_es.ndim != 1 or phi_es.size == 0:
                raise ValueError("phi_es must be a non-empty one-dimensional array")
            sorted_indices = np.argsort(phi_es)
            sorted_phi_es = phi_es[sorted_indices]
            if np.any(np.diff(sorted_phi_es) <= 0):
                raise ValueError("phi_es values must be unique")
            if eigensystem is not None:
                eigensystem_phi_es = np.asarray(eigensystem["phi_es"], dtype=float)
                if (
                    eigensystem.get("res_ind") != res_ind
                    or eigensystem.get("symmetric") is not True
                    or not np.array_equal(eigensystem_phi_es, phi_es)
                ):
                    raise ValueError(
                        "eigensystem must match res_ind, use the symmetric "
                        "Hamiltonian, and contain phi_es in the same order"
                    )
                energies_over_flux = np.asarray(eigensystem["energies"])
                states_over_flux = np.asarray(eigensystem["states"])
                if (
                    energies_over_flux.ndim != 2
                    or states_over_flux.ndim != 3
                    or energies_over_flux.shape[0] != phi_es.size
                    or states_over_flux.shape[0] != phi_es.size
                    or states_over_flux.shape[2] != energies_over_flux.shape[1]
                    or energies_over_flux.shape[1] < n_eigenstates
                ):
                    raise ValueError("eigensystem has incompatible energy/state shapes")

            results = [None] * phi_es.size
            for flux_index, phi_ext in enumerate(sorted_phi_es):
                try:
                    input_index = sorted_indices[flux_index]
                    eigenpairs = None
                    if eigensystem is not None:
                        eigenpairs = (
                            energies_over_flux[input_index],
                            states_over_flux[input_index],
                        )
                    result = self.find_chi_full(
                        res_ind,
                        phi_ext,
                        return_spectrum=return_spectrum,
                        n_eigenstates=n_eigenstates,
                        eigenpairs=eigenpairs,
                    )
                    results[input_index] = (
                        result[:4] + ((result[4],) if return_spectrum else ())
                    )
                except (RuntimeError, ValueError) as error:
                    warnings.warn(
                        f"Skipping phi_e={phi_ext}: {error}",
                        RuntimeWarning,
                        stacklevel=2,
                    )

            spectra = []
            for result in results:
                if result is None:
                    chis.append(np.nan)
                    chi0s.append(np.nan)
                    chi1s.append(np.nan)
                    fqs.append(np.nan)
                    if return_spectrum:
                        spectra.append(np.full(n_eigenstates, np.nan))
                    continue
                chi, fr0, fr1, fq = result[:4]
                chis.append(chi)
                chi0s.append((fr0 - fr_eff_bare) * 10**3)
                chi1s.append((fr1 - fr_eff_bare) * 10**3)
                fqs.append(fq)
                if return_spectrum:
                    spectra.append(result[4])
            if return_spectrum:
                spectra = np.asarray(spectra)

            sweep_results = (chis, chi0s, chi1s, fqs)
            if return_spectrum:
                return (*sweep_results, np.asarray(spectra))
            return sweep_results

    def full_eigensystem_over_flux(
        self,
        res_ind,
        phi_es,
        n_eigenstates=43,
        symmetric=False,
    ):
        """Diagonalize the coupled Hamiltonian at each flux and retain eigenpairs.

        Resonator coupling must already be configured with
        ``add_resonator_coupling``. The returned dictionary stores fluxes in
        the input order, energies with shape ``(n_flux, n_eigenstates)``, and
        eigenvectors with shape
        ``(n_flux, hilbert_dimension, n_eigenstates)``. Retaining all
        eigenvectors can require substantial memory for large flux grids.
        """
        phi_es = np.asarray(phi_es, dtype=float)
        if phi_es.ndim != 1 or phi_es.size == 0:
            raise ValueError("phi_es must be a non-empty one-dimensional array")
        if not hasattr(self, "res_couplings") or self.res_couplings is None:
            raise RuntimeError("Call add_resonator_coupling first")
        if (
            not isinstance(n_eigenstates, (int, np.integer))
            or n_eigenstates < 1
        ):
            raise ValueError("n_eigenstates must be a positive integer")
        if not isinstance(symmetric, (bool, np.bool_)):
            raise TypeError("symmetric must be a boolean")

        resonator = self.resonators[res_ind]
        dimension = self.N_phi * self.N_charge * resonator.fock_dim
        if n_eigenstates >= dimension:
            raise ValueError(
                "n_eigenstates must be smaller than the Hamiltonian dimension"
            )

        energies_over_flux = np.empty((phi_es.size, n_eigenstates), dtype=float)
        states_over_flux = np.empty(
            (phi_es.size, dimension, n_eigenstates),
            dtype=complex,
        )
        hamiltonian_builder = (
            self.get_coupled_hamiltonian_symm
            if symmetric
            else self.get_coupled_hamiltonian_asymm
        )

        for flux_index, phi_ext in enumerate(phi_es):
            energies, states = eigsh(
                hamiltonian_builder(res_ind, phi_ext),
                k=n_eigenstates,
                which="SA",
            )
            order = np.argsort(energies)
            energies_over_flux[flux_index] = energies[order]
            states_over_flux[flux_index] = states[:, order]

        return {
            "phi_es": phi_es.copy(),
            "energies": energies_over_flux,
            "states": states_over_flux,
            "symmetric": bool(symmetric),
            "res_ind": res_ind,
        }

    def find_chi_analytical_over_flux(
            self,
            res_ind,
            phi_es
        ):

        """Sweep chi using the analytical formula, leaving flux points with ambiguous states unplotted."""
        if not hasattr(self, "res_couplings"):
            raise RuntimeError("Call add_resonator_coupling first")

        res = self.resonators[res_ind]
        fr_eff_bare = res.get_freq_eff()
        EC_eff = self.eff_ECs[res_ind]

        g_ir = self.res_coupling_strengths[res_ind][1]

        phi_es = np.asarray(phi_es, dtype=float)
        if phi_es.ndim != 1 or phi_es.size == 0:
            raise ValueError("phi_es must be a non-empty one-dimensional array")
        sorted_indices = np.argsort(phi_es)
        sorted_phi_es = phi_es[sorted_indices]
        if np.any(np.diff(sorted_phi_es) <= 0):
            raise ValueError("phi_es values must be unique")

        chis = []
        chi_qis = []
        delta_irs = []

        for phi_ext in sorted_phi_es:
            chi_qi, f_i_01 = self.find_chi_qi(
                EC_eff[0],
                EC_eff[1],
                phi_ext,
                g_qi=EC_eff[2],
            )
            delta_ir = f_i_01 - fr_eff_bare
            chi = np.abs(g_ir)**2*chi_qi / (delta_ir*(delta_ir+chi_qi))
            chis.append(chi*10**3) 
            chi_qis.append(chi_qi*10**3)
            delta_irs.append(delta_ir)
        return np.asarray(chis), np.asarray(chi_qis), np.asarray(delta_irs)

    def _purcell_T1_from_eigenpairs(
        self,
        phi_es,
        energies_over_flux,
        states_over_flux,
        res_ind,
        resonator_quality_factor,
    ):
        """Calculate Purcell rates and T1 in ns from eigenpairs."""
        n_eigenstates = energies_over_flux.shape[1]
        resonator = self.resonators[res_ind]
        Nr = resonator.fock_dim
        device_dimension = self.N_phi * self.N_charge
        a_dag = diags(
            np.sqrt(np.arange(1, Nr)),
            -1,
            shape=(Nr, Nr),
            format="csr",
        )
        a_dag_full = kron(
            eye(device_dimension, format="csr"),
            a_dag,
            format="csr",
        )
        purcell_rates = np.empty(phi_es.size, dtype=float)
        for flux_index in range(phi_es.size):
            purcell_rates[flux_index] = self.Purcell_rate(
                energies_over_flux[flux_index],
                states_over_flux[flux_index],
                n_eigenstates,
                a_dag_full,
                resonator,
                resonator_quality_factor,
                Nr,
            )

        purcell_T1_ns = np.divide(
            1.0,
            purcell_rates,
            out=np.full_like(purcell_rates, np.inf),
            where=purcell_rates > 0,
        )
        return {
            "phi_es": phi_es.copy(),
            "purcell_rates_GHz": purcell_rates,
            "purcell_T1_ns": purcell_T1_ns,
        }

    def Purcell_T1_from_eigensystem(
        self,
        eigensystem,
        resonator_quality_factor,
    ):
        """Calculate Purcell rates and T1 in ns from stored eigenpairs."""
        phi_es = np.asarray(eigensystem["phi_es"], dtype=float)
        energies_over_flux = np.asarray(eigensystem["energies"])
        states_over_flux = np.asarray(eigensystem["states"])
        res_ind = eigensystem["res_ind"]
        dimension = (
            self.N_phi
            * self.N_charge
            * self.resonators[res_ind].fock_dim
        )
        if (
            phi_es.ndim != 1
            or phi_es.size == 0
            or energies_over_flux.ndim != 2
            or states_over_flux.ndim != 3
            or energies_over_flux.shape[0] != phi_es.size
            or states_over_flux.shape[0] != phi_es.size
            or states_over_flux.shape[1] != dimension
            or states_over_flux.shape[2] != energies_over_flux.shape[1]
        ):
            raise ValueError("eigensystem has inconsistent flux, energy, or state shapes")
        if energies_over_flux.shape[1] < 4:
            raise ValueError(
                "At least 4 eigenstates are required to identify the Purcell transition"
            )

        return self._purcell_T1_from_eigenpairs(
            phi_es,
            energies_over_flux,
            states_over_flux,
            res_ind,
            resonator_quality_factor,
        )

    def plot_spectrum_full_over_flux(
        self,
        res_ind,
        phi_es,
        qubit_phi_e=np.pi,
        n_eigenstates=43,
        eigensystem=None,
    ):
        """Plot the coupled spectrum and overlap-tracked resonator/qubit states."""
        phi_es = np.asarray(phi_es, dtype=float)
        _, chi0s, chi1s, fqs, spectra = self.find_chi_full_over_flux(
            res_ind,
            phi_es,
            qubit_phi_e=qubit_phi_e,
            n_eigenstates=n_eigenstates,
            return_spectrum=True,
            eigensystem=eigensystem,
        )
        order = np.argsort(phi_es)
        sorted_phi_es = phi_es[order]
        sorted_spectra = spectra[order]
        resonator = self.resonators[res_ind]
        resonator_frequency = resonator.get_freq_eff()
        fr0 = resonator_frequency + np.asarray(chi0s) / 10**3
        fr1 = resonator_frequency + np.asarray(chi1s) / 10**3
        fqs = np.asarray(fqs)

        fig, ax = plt.subplots()
        ax.plot(sorted_phi_es, sorted_spectra, color="0.8", linewidth=0.7)
        ax.plot(sorted_phi_es, fr0[order], color="tab:blue", label="Resonator |0,1>")
        ax.plot(sorted_phi_es, fqs[order], color="tab:orange", label="Qubit |1,0>")
        ax.plot(
            sorted_phi_es,
            (fqs + fr1)[order],
            color="tab:green",
            label="Qubit-resonator |1,1>",
        )
        ax.set_xlabel(r"$\phi_e$")
        ax.set_ylabel("Energy above ground (GHz)")
        ax.legend()
        return fig, ax

    def eigenstates_symm(self, E_Cq, E_Ci, phi_e, N_levels = 5, ng=0):
        H = self.get_h_symm(E_Cq, E_Ci, phi_e,ng=ng)
        vals, vecs = eigsh(H, k = max(N_levels, 15), which="SA")

        idx = np.argsort(vals)
        vals = vals[idx]
        vecs = vecs[:, idx]
        return vals, vecs

    def plot_wavefuncs_symm(
        self,
        E_Cq,
        E_Ci,
        nbr_wavfuncs,
        phi_e,
        ng=0,
        plot_in_phase_basis=True,
        internal_phase_vals = np.linspace(-np.pi, np.pi, 84, endpoint=False),
    ):
        return self._plot_wavefuncs_symm(
            E_Cq,
            E_Ci,
            nbr_wavfuncs,
            phi_e,
            plot_probability=True,
            ng=ng,
            plot_in_phase_basis=plot_in_phase_basis,
            internal_phase_vals = internal_phase_vals,
        )

    def plot_wavefuncs_real_symm(
        self,
        E_Cq,
        E_Ci,
        nbr_wavfuncs,
        phi_e,
        ng=0,
        plot_in_phase_basis=True,
        internal_phase_vals = np.linspace(-np.pi, np.pi, 84, endpoint=False),
    ):
        return self._plot_wavefuncs_symm(
            E_Cq,
            E_Ci,
            nbr_wavfuncs,
            phi_e,
            plot_probability=False,
            ng=ng,
            plot_in_phase_basis=plot_in_phase_basis,
            internal_phase_vals = internal_phase_vals
        )

    def _plot_wavefuncs_symm(
        self,
        E_Cq,
        E_Ci,
        nbr_wavfuncs,
        phi_e,
        plot_probability,
        ng=0,
        plot_in_phase_basis=True,
        internal_phase_vals = np.linspace(-np.pi, np.pi, 84, endpoint=False)
    ):
        vals, vecs = self.eigenstates_symm(E_Cq, E_Ci, phi_e, N_levels=nbr_wavfuncs, ng = ng)

        N_charge = self.N_charge

        wavefunctions = [
            vecs[:, i].reshape(self.N_phi, N_charge)
            for i in range(nbr_wavfuncs)
        ]

        if plot_in_phase_basis:
            n_vals = np.arange(-N_charge//2 + 1, N_charge//2 + 1)
            charge_to_phase = np.exp(
                1j * np.outer(n_vals, internal_phase_vals)
            ).T / np.sqrt(N_charge)
            wavefunctions = [
                wavefunction @ charge_to_phase.T
                for wavefunction in wavefunctions
            ]
            horizontal_vals = internal_phase_vals
            horizontal_label = r'$\phi_i$'
            phase_basis_labels = (
                r'$|\langle \phi_q,\phi_i|i\rangle|^2$'
                if plot_probability
                else r'$\mathrm{Re}\,\langle \phi_q,\phi_i|i\rangle$'
            )
        else:
            n_vals = np.arange(-N_charge//2 + 1, N_charge//2 + 1)
            horizontal_vals = n_vals
            horizontal_label = r'$n_i$'
            phase_basis_labels = (
                r'$|\langle \phi_q,n_i|i\rangle|^2$'
                if plot_probability
                else r'$\mathrm{Re}\,\langle \phi_q,n_i|i\rangle$'
            )

        plot_data = [
            np.abs(wavefunction)**2 if plot_probability else wavefunction.real
            for wavefunction in wavefunctions
        ]

        X, Y = np.meshgrid(horizontal_vals, self.phi_vals_symm)
        data_max = max(np.max(np.abs(values)) for values in plot_data)
        if plot_probability:
            color_limits = (0, data_max)
            color_map = "viridis"
        else:
            color_limits = (-data_max, data_max)
            color_map = "RdBu_r"
        colorbar_label = phase_basis_labels

        fig_cols = math.ceil(math.sqrt(nbr_wavfuncs))
        fig_rows = math.ceil(nbr_wavfuncs / fig_cols)

        fig, axes = plt.subplots(
            fig_rows,
            fig_cols,
            figsize=(12, 10),
            squeeze=False
        )

        for i in range(nbr_wavfuncs):

            fig_row = i // fig_cols
            fig_col = i % fig_cols

            ax = axes[fig_row, fig_col]

            pcm = ax.pcolormesh(
                X,
                Y,
                plot_data[i],
                shading="auto",
                cmap=color_map,
                vmin=color_limits[0],
                vmax=color_limits[1],
            )

            ax.set_xlabel(horizontal_label)
            ax.set_ylabel(r'$\phi_q$')
            ax.set_title(fr"State $|{i}\rangle$")

            colb = fig.colorbar(pcm, ax=ax, shrink=0.8)
            colb.set_label(colorbar_label)

        # Hide unused axes
        for i in range(nbr_wavfuncs, fig_rows * fig_cols):
            fig_row = i // fig_cols
            fig_col = i % fig_cols
            axes[fig_row, fig_col].set_visible(False)

        plt.tight_layout()
        plt.show()
        return fig, axes

    def plot_transitions_over_flux_symm(self, E_Cq, E_Ci, phi_es, N_levels, ng=0):
        N_flux = len(phi_es)
        energy_over_flux_mat = np.empty((N_flux, N_levels))

        for phi_e_idx, phi_e in enumerate(phi_es):
            vals, vecs = self.eigenstates_symm(E_Cq, E_Ci, phi_e, N_levels = N_levels, ng=ng)
            for i in range(1, N_levels):
                energy_over_flux_mat[phi_e_idx, i] = vals[i] - vals[0]

        for i in range(1, N_levels):
            j = N_levels - i
            plt.plot(phi_es, energy_over_flux_mat[:, j], label = rf'E_{j}')
        plt.xlabel('$\Phi_e/\Phi_0$')
        plt.ylabel('$E-E_0$ (GHz)')
        plt.legend()

    def add_resonator_coupling(self, resonators, capacitance_matrices):

            if len(resonators) != len(capacitance_matrices):
                print('Number of resonators and couplings need to match')
                return

            self.resonators = resonators
            eff_ECs = []
            res_coupling_strengths = []
            res_couplings = []

            for res, cap_mat in zip(resonators, capacitance_matrices):
                inv_cap_mat = np.linalg.inv(cap_mat)
                E_Cq = inv_cap_mat[0,0]/2 * self.unit_fF_inv_to_GHz
                E_Ci = inv_cap_mat[1,1]/2 * self.unit_fF_inv_to_GHz
                E_Cr = inv_cap_mat[2,2]/2 * self.unit_fF_inv_to_GHz
                gqr = 2*(inv_cap_mat[0,2] + inv_cap_mat[2,0]) * self.unit_fF_inv_to_GHz
                gir = 2*(inv_cap_mat[1,2] + inv_cap_mat[2,1]) * self.unit_fF_inv_to_GHz
                gqi = 2*(inv_cap_mat[1,0] + inv_cap_mat[0,1]) * self.unit_fF_inv_to_GHz

                res.set_E_C_eff(E_Cr)
                eff_EC_array = np.array([E_Cq, E_Ci, gqi])
                eff_ECs.append(eff_EC_array)

                res_coupling_strength_array = np.array([gqr, gir])
                res_coupling_strengths.append(res_coupling_strength_array)
                res_coupling_mode_q = gqr * kron(self.nq_op, res.get_charge_op_sparse())
                res_coupling_mode_i = gir * kron(self.ni_op, res.get_charge_op_sparse())
                res_couplings.append(np.array([res_coupling_mode_q, res_coupling_mode_i]))

            self.eff_ECs = eff_ECs
            self.res_coupling_strengths = res_coupling_strengths
            self.res_couplings = res_couplings
            return E_Cr, E_Cq, E_Ci, gqr, gir, gqi

    def get_coupled_hamiltonian_symm(self, res_ind, phi_e):
            """Build the iq-basis device-resonator Hamiltonian for one resonator."""
            resonator = self.resonators[res_ind]
            device_dimension = self.N_phi*self.N_charge
            h_eff = self.get_h_effs_symm(phi_e)[res_ind]
            h_uncoupled = (
                kron(h_eff, eye(resonator.fock_dim))
                + kron(
                    eye(device_dimension),
                    resonator.get_h_eff_sparse(),
                )
            )
            coupling = sum(self.res_couplings[res_ind])
            return h_uncoupled + coupling
    
    def get_coupled_hamiltonian_asymm(self, res_ind, phi_e):
                """Build the iq-basis device-resonator Hamiltonian for one resonator."""
                resonator = self.resonators[res_ind]
                device_dimension = self.N_phi*self.N_charge
                h_eff = self.get_h_effs_asymm(phi_e)[res_ind]
                h_uncoupled = (
                    kron(h_eff, eye(resonator.fock_dim))
                    + kron(
                        eye(device_dimension),
                        resonator.get_h_eff_sparse(),
                    )
                )
                coupling = sum(self.res_couplings[res_ind])
                return h_uncoupled + coupling

    def identify_mediator_state_index(
        self,
        ground_state,
        eigenstates,
        mediator_operator=None,
        excluded_indices=None,
        min_overlap=None,
    ):
        """Identify the eigenstate with the strongest internal-mode excitation."""
        if mediator_operator is None:
            mediator_operator = self.ni_op
        mediator_target = mediator_operator @ ground_state
        target_norm = np.linalg.norm(mediator_target)
        if target_norm == 0:
            raise RuntimeError(
                "Cannot identify the mediator-like state from the ground state"
            )
        mediator_target /= target_norm
        return self.identify_state_index(
            [mediator_target],
            eigenstates,
            excluded_indices=excluded_indices,
            min_overlap=min_overlap,
        )[0][0]

    def identify_state_index(
        self, states_to_identify, eigenstates, excluded_indices=None, min_overlap=None
    ):

        indices = []
        all_overlaps = []
        excluded_indices = np.asarray(
            [] if excluded_indices is None else excluded_indices, dtype=int
        )
        if np.any(excluded_indices < 0) or np.any(
            excluded_indices >= eigenstates.shape[1]
        ):
            raise IndexError("excluded_indices contains an invalid eigenstate index")
        allowed_indices = np.setdiff1d(
            np.arange(eigenstates.shape[1]), excluded_indices
        )
        if allowed_indices.size == 0:
            raise ValueError("No eigenstates remain after applying excluded_indices")

        for state in states_to_identify:

            overlaps = np.abs(eigenstates.conj().T @ state)
            best_index = allowed_indices[np.argmax(overlaps[allowed_indices])]
            if min_overlap is not None and overlaps[best_index] < min_overlap:
                raise RuntimeError(
                    f"Best state overlap {overlaps[best_index]:.3f} is below "
                    f"the required minimum {min_overlap:.3f}; increase "
                    "n_eigenstates or refine the flux grid"
                )
            indices.append(best_index)
            all_overlaps.append(overlaps)

        return indices, all_overlaps

    def find_chi_qi(
        self,
        E_Cq,
        E_Ci,
        phi_e,
        g_qi=0.0,
        ng=0,
        n_eigenstates=20,
        min_overlap=0.5,
    ):
        """Return the full two-mode qubit/internal-mode cross-Kerr in GHz."""
        if not isinstance(n_eigenstates, (int, np.integer)) or n_eigenstates < 4:
            raise ValueError("n_eigenstates must be an integer of at least 4")

        hamiltonian = self.get_h_asymm(
            E_Cq,
            E_Ci,
            g_qi,
            phi_e,
            ng=ng,
        )
        energies, states = eigsh(
            hamiltonian,
            k=n_eigenstates,
            which="SA",
        )
        order = np.argsort(energies)
        energies = energies[order]
        states = states[:, order]

        ground_state = states[:, 0]
        i1_index = self.identify_mediator_state_index(
            ground_state,
            states,
            mediator_operator=self.ni_op,
            excluded_indices=[0],
            min_overlap=min_overlap,
        )
        q1_index = next(
            state_index
            for state_index in range(1, n_eigenstates)
            if state_index != i1_index
        )

        target_q1_i1 = self.ni_op @ states[:, q1_index]
        target_norm = np.linalg.norm(target_q1_i1)
        if target_norm == 0:
            raise RuntimeError(
                "Cannot identify the joint qubit/internal-mode excitation "
                "from the qubit excitation"
            )
        target_q1_i1 /= target_norm
        q1_i1_index = self.identify_state_index(
            [target_q1_i1],
            states,
            excluded_indices=[0, q1_index],
            min_overlap=min_overlap,
        )[0][0]

        chi_qi = (
            energies[q1_i1_index]
            - energies[q1_index]
            - energies[i1_index]
            + energies[0]
        )

        f_i_01 = energies[i1_index] - energies[0]
        return chi_qi, f_i_01

    def Purcell_rate_perturbative(
        self,
        energies,
        states,
        n_eigenstates,
        G_qr,
        resonator,
        resonator_quality_factor,
    ):
        """Calculate the perturbative Purcell rate in GHz."""
        idx = np.argsort(energies)
        energies = energies[idx]
        states = states[:, idx]

        ground_state = states[:, 0]
        mediator_state_index = self.identify_mediator_state_index(
            ground_state,
            states,
            mediator_operator=self.ni_op,
            excluded_indices=[0],
            min_overlap=0.5,
        )

        state_q1_index = next(
            state_index
            for state_index in range(1, n_eigenstates)
            if state_index != mediator_state_index
        )

        q1_state = states[:, state_q1_index]
        nq_matrix_element_sq = np.abs(
            q1_state.conj() @ (self.nq_op @ ground_state)
        )**2
        kappa_r = _kappa_from_quality_factor(
            resonator,
            resonator_quality_factor,
        )
        delta = resonator.get_freq_eff() - (energies[state_q1_index] - energies[0])
        gamma = kappa_r * (G_qr / delta)**2 * nq_matrix_element_sq
        return gamma

    def Purcell_rate_over_cap_asym(self, C_J_asymmetries, C_J, C, Cg, resonator, phi_e, resonator_quality_factor, n_eigenstates=4):
        """Sweep the perturbative Purcell rate over junction capacitance asymmetry."""
        def calculate_sweep():
            gammaPs = []
            Cr = resonator.C_r
            for C_J_asymmetry in C_J_asymmetries:
                C_J1 = C_J * (1 + C_J_asymmetry)
                C_J2 = C_J * (1 - C_J_asymmetry)
                k = (C_J1 - C_J2) / (C_J1 + C_J2 + Cg)
                cap_mat = np.matrix([
                    [C_J1 + C + Cg/2, C, Cg/2],
                    [C, C_J2 + C + Cg/2, -Cg/2],
                    [Cg/2, -Cg/2, Cg + Cr],
                ])
                transformed_cap_mat = cap_matrix_qi_basis(k, cap_mat)
                _, _, _, gqr, _, _ = self.add_resonator_coupling(
                    [resonator],
                    [transformed_cap_mat],
                )
                G_qr = gqr * resonator.get_n_zpf()
                H = self.get_h_effs_asymm(phi_e)[0]
                energies, states = eigsh(H, k=n_eigenstates, which="SA")
                gammaPs.append(
                    self.Purcell_rate_perturbative(
                        energies,
                        states,
                        n_eigenstates,
                        G_qr,
                        resonator,
                        resonator_quality_factor,
                    )
                )
            return gammaPs

        return self._with_restored_coupling_state(resonator, calculate_sweep)

    def Purcell_rate_over_cap_asym_full(self, C_J_asymmetries, C_J, C, Cg, resonator, phi_e, resonator_quality_factor, n_eigenstates=4):
        """Calculate the full Purcell rate versus CJ asymmetry."""
        def calculate_sweep():
            Nr = resonator.fock_dim
            device_dimension = self.N_phi * self.N_charge
            a_dag = diags(
                np.sqrt(np.arange(1, Nr)),
                -1,
                shape=(Nr, Nr),
                format="csr",
            )
            a_dag_full = kron(
                eye(device_dimension, format="csr"),
                a_dag,
                format="csr",
            )
            gammaPs = []
            Cr = resonator.C_r
            for C_J_asymmetry in C_J_asymmetries:
                C_J1 = C_J * (1 + C_J_asymmetry)
                C_J2 = C_J * (1 - C_J_asymmetry)
                k = (C_J1 - C_J2) / (C_J1 + C_J2 + Cg)
                cap_mat = np.matrix([
                    [C_J1 + C + Cg/2, C, Cg/2],
                    [C, C_J2 + C + Cg/2, -Cg/2],
                    [Cg/2, -Cg/2, Cg + Cr],
                ])
                transformed_cap_mat = cap_matrix_qi_basis(k, cap_mat)
                self.add_resonator_coupling([resonator], [transformed_cap_mat])
                H_tot = self.get_coupled_hamiltonian_asymm(0, phi_e)
                energies, states = eigsh(
                    H_tot,
                    k=n_eigenstates,
                    which="SA",
                )
                gammaPs.append(
                    self.Purcell_rate(
                        energies,
                        states,
                        n_eigenstates,
                        a_dag_full,
                        resonator,
                        resonator_quality_factor,
                        Nr,
                    )
                )
            return gammaPs

        return self._with_restored_coupling_state(resonator, calculate_sweep)

    def Purcell_rate_over_EJ_and_cap_asym_full(
        self,
        EJ_asymmetries,
        C_J_asymmetries,
        C_J,
        C,
        Cg,
        resonator,
        phi_e,
        resonator_quality_factor,
        n_eigenstates=4,
    ):
        """Calculate the full-spectrum Purcell rate on an EJ/CJ asymmetry grid.

        The returned array has shape
        ``(len(EJ_asymmetries), len(C_J_asymmetries))``.
        """
        E_J1_orig = self.E_J1
        E_J2_orig = self.E_J2
        C_J1_orig = self.C_J1
        C_J2_orig = self.C_J2

        def calculate_sweep():
            Nr = resonator.fock_dim
            device_dimension = self.N_phi * self.N_charge
            a_dag = diags(
                np.sqrt(np.arange(1, Nr)),
                -1,
                shape=(Nr, Nr),
                format="csr",
            )
            a_dag_full = kron(
                eye(device_dimension, format="csr"),
                a_dag,
                format="csr",
            )
            gammaPs = np.empty(
                (len(EJ_asymmetries), len(C_J_asymmetries)),
                dtype=float,
            )
            Cr = resonator.C_r
            for EJ_index, EJ_asymmetry in enumerate(EJ_asymmetries):
                self.E_J1 = E_J1_orig * (1 + EJ_asymmetry)
                self.E_J2 = E_J2_orig * (1 - EJ_asymmetry)
                for C_J_index, C_J_asymmetry in enumerate(C_J_asymmetries):
                    C_J1 = C_J * (1 + C_J_asymmetry)
                    C_J2 = C_J * (1 - C_J_asymmetry)
                    self.C_J1 = C_J1
                    self.C_J2 = C_J2
                    k = (C_J1 - C_J2) / (C_J1 + C_J2 + Cg)
                    cap_mat = np.matrix([
                        [C_J1 + C + Cg/2, C, Cg/2],
                        [C, C_J2 + C + Cg/2, -Cg/2],
                        [Cg/2, -Cg/2, Cg + Cr],
                    ])
                    transformed_cap_mat = cap_matrix_qi_basis(k, cap_mat)
                    self.add_resonator_coupling(
                        [resonator],
                        [transformed_cap_mat],
                    )
                    H_tot = self.get_coupled_hamiltonian_asymm(0, phi_e)
                    energies, states = eigsh(
                        H_tot,
                        k=n_eigenstates,
                        which="SA",
                    )
                    gammaPs[EJ_index, C_J_index] = self.Purcell_rate(
                        energies,
                        states,
                        n_eigenstates,
                        a_dag_full,
                        resonator,
                        resonator_quality_factor,
                        Nr,
                    )
            return gammaPs

        try:
            return self._with_restored_coupling_state(
                resonator,
                calculate_sweep,
            )
        finally:
            self.E_J1 = E_J1_orig
            self.E_J2 = E_J2_orig
            self.C_J1 = C_J1_orig
            self.C_J2 = C_J2_orig

    def Purcell_rate_over_EJ_asym(self, EJ_asymmetries, res_ind, phi_e, resonator_quality_factor, n_eigenstates=4):
            res = self.resonators[res_ind]
            Nr = res.fock_dim
            device_dimension = self.N_phi*self.N_charge
            a_dag = diags(np.sqrt(np.arange(1, Nr)), -1, shape=(Nr, Nr), format="csr")
            a_dag_full = kron(eye(device_dimension, format="csr"), a_dag, format="csr")
            E_J1_orig = self.E_J1
            E_J2_orig = self.E_J2
    
            try:
                gammaPs = []
                for EJ_asymmetry in EJ_asymmetries:
                    self.E_J1 = E_J1_orig*(1+EJ_asymmetry)
                    self.E_J2 = E_J2_orig*(1-EJ_asymmetry)

                    H_tot = self.get_coupled_hamiltonian_asymm(res_ind, phi_e)
                    energies, states = eigsh(H_tot, k=n_eigenstates, which="SA")

                    gamma_p = self.Purcell_rate(
                        energies,
                        states,
                        n_eigenstates,
                        a_dag_full,
                        res,
                        resonator_quality_factor,
                        Nr,
                    )
                    gammaPs.append(gamma_p)
                return gammaPs
            finally:
                self.E_J1 = E_J1_orig
                self.E_J2 = E_J2_orig
    
    def Purcell_rate(self, energies, states, n_eigenstates, a_dag_full, resonator, resonator_quality_factor, Nr):
        
        idx = np.argsort(energies)
        energies = energies[idx]
        states = states[:, idx]

        ground_state = states[:, 0]
        mediator_operator = kron(
            self.ni_op, eye(Nr, format="csr"), format="csr"
        )
        mediator_state_index = self.identify_mediator_state_index(
            ground_state,
            states,
            mediator_operator=mediator_operator,
            excluded_indices=[0],
            min_overlap=0.5,
        )

        target_q0_r1 = a_dag_full @ ground_state
        target_q0_r1_norm = np.linalg.norm(target_q0_r1)
        if target_q0_r1_norm == 0:
            raise RuntimeError("Cannot identify the resonator-like state from the ground state")
        target_q0_r1 /= target_q0_r1_norm
        state_q0_r1_index = self.identify_state_index(
            [target_q0_r1],
            states,
            excluded_indices=[0, mediator_state_index],
            min_overlap=0.5,
        )[0][0]
        state_q1_r0_index = next(
            state_index
            for state_index in range(1, n_eigenstates)
            if state_index not in {mediator_state_index, state_q0_r1_index}
        )

        q1_state = states[:, state_q1_r0_index]
        matrix_element_sq = np.abs(q1_state.conj() @ (a_dag_full @ ground_state))**2

        kappa_r = _kappa_from_quality_factor(
            resonator,
            resonator_quality_factor,
        )
        return kappa_r * matrix_element_sq


def get_g_ij(state_i, state_j, eigstates,  n_op, g, nr_zpf):

    g_ij = nr_zpf * eigstates[state_i].overlap(2*np.pi*(g*n_op) * eigstates[state_j]) # radians

    return g_ij

def get_w_ij(i, j, eigenergies):

    w_ij = 2*np.pi*(eigenergies[i] - eigenergies[j])

    return w_ij

def get_chi_ij(i, j, eigenergies, eigstates, n_op, g, fr, nr_zpf):

    w_ij = get_w_ij(i, j, eigenergies)
    g_ij = get_g_ij(i, j, eigstates, n_op, g, nr_zpf)

    w_res = 2*np.pi*fr
    chi_ij = np.abs(g_ij)**2*(1/(w_ij-w_res)+1/(w_ij+w_res))*10**3/(2*np.pi) # MHz

    return chi_ij

def get_g_ij_two_mode(state_i, state_j, eigstates, n1_op, n2_op, g1r, g2r, nr_zpf):

    operator = 2*np.pi*(g1r*n1_op+g2r*n2_op)
    g_ij = nr_zpf * np.vdot( eigstates[:, state_i],operator @ eigstates[:, state_j]) # radians

    return g_ij

def get_chi_ij_two_mode(i, j, eigenergies, eigstates, n1_op, n2_op, g1r, g2r, fr, nr_zpf):

    w_ij = get_w_ij(i, j, eigenergies)
    g_ij = get_g_ij_two_mode(i, j, eigstates, n1_op, n2_op, g1r, g2r, nr_zpf)

    w_res = 2*np.pi*fr
    chi_ij = np.abs(g_ij)**2*(1/(w_ij-w_res)+1/(w_ij+w_res))*10**3/(2*np.pi) # MHz

    return chi_ij

def Ecs_from_caps_qi(CJ1, CJ2, C_shunt):

    C_tot = CJ1 + CJ2

    E_cq = 1/2/(CJ1*(CJ2)/C_tot+C_shunt) * unit_fF_inv_to_GHz

    E_ci = 1/(2*C_tot) * unit_fF_inv_to_GHz

    return E_cq, E_ci

def ECJ_to_CJ(E_cj):
    return 1/(2*E_cj/unit_fF_inv_to_GHz)

def cap_matrix_qi_basis(k, cap_matrix):
    S = np.matrix([

                [1 , 1, 0],

                [(1+k)/2, (k-1)/2, 0],

                [0, 0, 1]

            ])
    
    transformed_cap_matrix = np.linalg.inv(S.T) * cap_matrix * np.linalg.inv(S)
    return transformed_cap_matrix

e = 1.602*10**(-19)
h = 6.626*10**(-34)
hbar = h/(2*np.pi)
phi_0 = h/(2*e)
unit_fF_inv_to_GHz = e**2 /h * 10**6
unit_nH_inv_to_GHz = 1/h * (phi_0/(2*np.pi))**2
