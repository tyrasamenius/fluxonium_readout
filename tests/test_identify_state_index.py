import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import matplotlib.pyplot as plt
import numpy as np

import fluxonium_classes
from fluxonium_classes import Double_Junc_Fluxonium


class IdentifyStateIndexTests(unittest.TestCase):
    def test_mixed_charge_operator_has_device_hilbert_space_shape(self):
        device = Double_Junc_Fluxonium(
            E_J1=8.0,
            E_J2=8.0,
            C_J1=1.0,
            C_J2=1.0,
            C=0.0,
            E_L=1.0,
            delta_phi=0.5,
            nbr_periods=1,
            N_charge=3,
        )

        expected_shape = (device.N_phi * device.N_charge,) * 2
        self.assertEqual(device.nq_ni_op.shape, expected_shape)
        np.testing.assert_array_equal(
            device.nq_ni_op.shape,
            device.nq_op.shape,
        )

    def test_ng_is_forwarded_to_bo_and_a00_fast_mode_solve(self):
        device = Double_Junc_Fluxonium.__new__(Double_Junc_Fluxonium)
        device.E_J1 = 2.0
        device.E_J2 = 2.0
        phi_vals = np.array([-1.0, 0.0, 1.0])
        energies = np.tile(np.arange(3, dtype=float), (3, 1))
        states = np.tile(np.eye(3, dtype=complex), (3, 1, 1))

        with patch.object(
            device,
            "_get_fast_mode_eigensystem_symm",
            return_value=(phi_vals, energies, states),
        ) as fast_mode_solve:
            device.get_BO_correction_symm(
                1.5,
                phi_vals=phi_vals,
                N_charge=3,
                ng=0.25,
            )
            call_args = fast_mode_solve.call_args.args
            self.assertEqual(call_args[:2], (1.5, 0.25))
            np.testing.assert_array_equal(call_args[2], phi_vals)
            self.assertEqual(call_args[3], 3)

            device.get_A_00(
                1.5,
                phi_vals=phi_vals,
                N_charge=3,
                ng=0.4,
            )
            call_args = fast_mode_solve.call_args.args
            self.assertEqual(call_args[:2], (1.5, 0.4))
            np.testing.assert_array_equal(call_args[2], phi_vals)
            self.assertEqual(call_args[3], 3)

    def test_ng_is_propagated_through_reduced_hamiltonians(self):
        device = Double_Junc_Fluxonium.__new__(Double_Junc_Fluxonium)
        device.n_sq_op = np.eye(2)
        device.get_classical_approximation_symm = Mock(return_value=np.eye(2))
        device.get_BO_correction_symm = Mock(return_value=np.eye(2))
        device.get_BH_correction_symm = Mock(return_value=2 * np.eye(2))

        device.BO_h_symm(1.0, 2.0, 0.0, N_charge=5, ng=0.3)
        self.assertEqual(
            device.get_BO_correction_symm.call_args.kwargs["ng"],
            0.3,
        )

        device.get_BO_correction_symm.reset_mock()
        device.BH_h_symm(1.0, 2.0, 0.0, ng=0.4, N_charge=5)
        self.assertEqual(
            device.get_BO_correction_symm.call_args.kwargs["ng"],
            0.4,
        )
        self.assertEqual(
            device.get_BH_correction_symm.call_args.args[:3],
            (1.0, 2.0, 0.4),
        )

    def test_returns_best_matching_eigenstate_and_overlap(self):
        device = Double_Junc_Fluxonium.__new__(Double_Junc_Fluxonium)
        eigenstates = np.eye(3, dtype=complex)
        states_to_identify = [
            1j * eigenstates[:, 2],
            0.6 * eigenstates[:, 0] + 0.8j * eigenstates[:, 1],
        ]

        indices, overlaps = device.identify_state_index(
            states_to_identify, eigenstates
        )

        self.assertEqual(indices, [2, 1])
        np.testing.assert_allclose(overlaps[0], [0, 0, 1])
        np.testing.assert_allclose(overlaps[1], [0.6, 0.8, 0])

    def test_identification_uses_best_non_excluded_eigenstate(self):
        device = Double_Junc_Fluxonium.__new__(Double_Junc_Fluxonium)
        eigenstates = np.eye(4, dtype=complex)
        reference_state = (
            0.6 * eigenstates[:, 1] + 0.8 * eigenstates[:, 2]
        )

        indices, overlaps = device.identify_state_index(
            [reference_state], eigenstates, excluded_indices=[2]
        )

        self.assertEqual(indices, [1])
        np.testing.assert_allclose(overlaps[0], [0, 0.6, 0.8, 0])

    def test_identification_rejects_weak_matches(self):
        device = Double_Junc_Fluxonium.__new__(Double_Junc_Fluxonium)
        eigenstates = np.eye(5, dtype=complex)
        reference_state = np.ones(5, dtype=complex) / np.sqrt(5)

        with self.assertRaisesRegex(RuntimeError, "below the required minimum"):
            device.identify_state_index(
                [reference_state], eigenstates, min_overlap=0.5
            )

    def test_find_chi_qi_uses_identified_two_mode_states(self):
        device = Double_Junc_Fluxonium.__new__(Double_Junc_Fluxonium)
        device.ni_op = np.zeros((4, 4))
        device.ni_op[0, 2] = device.ni_op[2, 0] = 1.0
        device.ni_op[1, 3] = device.ni_op[3, 1] = 1.0
        device.get_h_asymm = Mock(return_value="hamiltonian")

        energies = np.array([8.0, 0.0, 5.0, 2.0])
        states = np.eye(4, dtype=complex)[:, [3, 0, 2, 1]]
        with patch.object(
            fluxonium_classes,
            "eigsh",
            return_value=(energies, states),
        ) as diagonalize:
            chi_qi = device.find_chi_qi(
                1.2,
                0.4,
                np.pi,
                g_qi=0.03,
                ng=0.2,
                n_eigenstates=4,
            )

        self.assertEqual(len(chi_qi), 2)
        self.assertAlmostEqual(chi_qi[0], 1.0)
        self.assertAlmostEqual(chi_qi[1], 5.0)
        device.get_h_asymm.assert_called_once_with(
            1.2,
            0.4,
            0.03,
            np.pi,
            ng=0.2,
        )
        diagonalize.assert_called_once_with(
            "hamiltonian",
            k=4,
            which="SA",
        )

    def test_find_chi_qi_requires_four_eigenstates(self):
        device = Double_Junc_Fluxonium.__new__(Double_Junc_Fluxonium)

        with self.assertRaisesRegex(ValueError, "at least 4"):
            device.find_chi_qi(1.0, 0.5, np.pi, n_eigenstates=3)

    def test_analytical_chi_flux_sweep_returns_values_and_uses_correct_arguments(self):
        device = Double_Junc_Fluxonium.__new__(Double_Junc_Fluxonium)
        device.resonators = [SimpleNamespace(get_freq_eff=lambda: 5.0)]
        device.eff_ECs = [np.array([2.0, 0.5, 0.1])]
        device.res_coupling_strengths = [np.array([0.0, 0.2])]
        device.res_couplings = ["sparse coupling operators"]
        device.find_chi_qi = Mock(
            side_effect=[(0.3, 7.0), (0.2, 6.0)]
        )

        chi = device.find_chi_analytical_over_flux(0, [0.2, -0.1])

        expected = np.array([
            -0.2**2 * 0.3 / ((7.0 - 5.0) * (7.0 - 5.0 + 0.3)) * 1e3,
            -0.2**2 * 0.2 / ((6.0 - 5.0) * (6.0 - 5.0 + 0.2)) * 1e3,
        ])
        np.testing.assert_allclose(chi, expected)
        self.assertEqual(
            device.find_chi_qi.call_args_list[0].args,
            (2.0, 0.5, -0.1),
        )
        self.assertEqual(
            device.find_chi_qi.call_args_list[0].kwargs,
            {"g_qi": 0.1},
        )

    def test_full_spectrum_plot_highlights_tracked_states(self):
        device = Double_Junc_Fluxonium.__new__(Double_Junc_Fluxonium)
        device.resonators = [SimpleNamespace(get_freq_eff=lambda: 5.0)]
        eigensystem = {"test": "eigenpairs"}
        device.find_chi_full_over_flux = Mock(
            return_value=(
                [0.0, 0.0],
                [100.0, 200.0],
                [300.0, 400.0],
                [4.0, 3.0],
                np.array([[0.0, 1.0], [0.0, 2.0]]),
            )
        )

        fig, ax = device.plot_spectrum_full_over_flux(
            0,
            [2.0, 1.0],
            eigensystem=eigensystem,
        )
        self.addCleanup(plt.close, fig)

        self.assertEqual(
            [line.get_label() for line in ax.lines[-3:]],
            ["Resonator |0,1>", "Qubit |1,0>", "Qubit-resonator |1,1>"],
        )
        np.testing.assert_allclose(ax.lines[-3].get_ydata(), [5.2, 5.1])
        np.testing.assert_allclose(ax.lines[-2].get_ydata(), [3.0, 4.0])
        np.testing.assert_allclose(ax.lines[-1].get_ydata(), [8.4, 9.3])
        self.assertIs(
            device.find_chi_full_over_flux.call_args.kwargs["eigensystem"],
            eigensystem,
        )

    def test_chi_flux_sweep_reuses_matching_eigensystem(self):
        device = Double_Junc_Fluxonium.__new__(Double_Junc_Fluxonium)
        device.resonators = [
            SimpleNamespace(get_freq_eff=lambda: 5.0),
        ]
        device.res_couplings = [["configured coupling"]]
        energies = np.array([[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]])
        states = np.zeros((2, 8, 4), dtype=complex)
        eigensystem = {
            "phi_es": np.array([0.2, 0.1]),
            "energies": energies,
            "states": states,
            "symmetric": True,
            "res_ind": 0,
        }
        device.find_chi_full = Mock(
            side_effect=[
                (10.0, 5.1, 5.2, 4.0, energies[1] - energies[1, 0]),
                (20.0, 5.3, 5.4, 3.0, energies[0] - energies[0, 0]),
            ]
        )

        with patch.object(fluxonium_classes, "eigsh") as diagonalize:
            result = device.find_chi_full_over_flux(
                0,
                [0.2, 0.1],
                n_eigenstates=4,
                return_spectrum=True,
                eigensystem=eigensystem,
            )

        np.testing.assert_allclose(
            result[:4],
            (
                [20.0, 10.0],
                [300.0, 100.0],
                [400.0, 200.0],
                [3.0, 4.0],
            ),
        )
        self.assertEqual(device.find_chi_full.call_count, 2)
        first_call, second_call = device.find_chi_full.call_args_list
        self.assertEqual((first_call.args[0], first_call.args[1]), (0, 0.1))
        self.assertEqual((second_call.args[0], second_call.args[1]), (0, 0.2))
        self.assertEqual(first_call.kwargs["return_spectrum"], True)
        self.assertEqual(first_call.kwargs["n_eigenstates"], 4)
        np.testing.assert_array_equal(first_call.kwargs["eigenpairs"][0], energies[1])
        np.testing.assert_array_equal(first_call.kwargs["eigenpairs"][1], states[1])
        np.testing.assert_array_equal(second_call.kwargs["eigenpairs"][0], energies[0])
        np.testing.assert_array_equal(second_call.kwargs["eigenpairs"][1], states[0])
        diagonalize.assert_not_called()


if __name__ == "__main__":
    unittest.main()
