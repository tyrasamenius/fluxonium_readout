import unittest
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import numpy as np

import fluxonium_classes
from fluxonium_classes import Double_Junc_Fluxonium


class PurcellSweepTests(unittest.TestCase):
    def test_capacitance_sweep_restores_existing_couplings(self):
        device = Double_Junc_Fluxonium.__new__(Double_Junc_Fluxonium)
        device.N_phi = 2
        device.N_charge = 3
        device.C_J1 = 1.1
        device.C_J2 = 0.9
        device.resonators = ["original resonator"]
        device.eff_ECs = ["original effective energies"]
        device.res_coupling_strengths = ["original coupling strengths"]
        device.res_couplings = ["original coupling operators"]

        resonator = SimpleNamespace(C_r=120.0, fock_dim=2, E_C_eff=3.0)

        def mutate_coupling_state(*args):
            device.C_J1 = 1.5
            device.C_J2 = 0.5
            device.resonators = ["temporary resonator"]
            device.eff_ECs = ["temporary effective energies"]
            device.res_coupling_strengths = ["temporary coupling strengths"]
            device.res_couplings = ["temporary coupling operators"]
            resonator.E_C_eff = 12.0

        device.add_resonator_coupling = Mock(side_effect=mutate_coupling_state)
        device.get_coupled_hamiltonian_asymm = Mock(return_value=None)
        device.Purcell_rate = Mock(return_value=4.0)

        with patch.object(
            fluxonium_classes,
            "eigsh",
            return_value=(
                np.arange(4, dtype=float),
                np.eye(4, dtype=complex),
            ),
        ):
            result = device.Purcell_rate_over_cap_asym_full(
                C_J_asymmetries=[0.0],
                C_J=1.0,
                C=0.0,
                Cg=7.0,
                resonator=resonator,
                phi_e=np.pi,
                resonator_quality_factor=1000.0,
                n_eigenstates=4,
            )

        self.assertEqual(result, [4.0])
        self.assertEqual(device.resonators, ["original resonator"])
        self.assertEqual(device.eff_ECs, ["original effective energies"])
        self.assertEqual(
            device.res_coupling_strengths,
            ["original coupling strengths"],
        )
        self.assertEqual(
            device.res_couplings,
            ["original coupling operators"],
        )
        self.assertEqual(resonator.E_C_eff, 3.0)
        self.assertEqual(device.C_J1, 1.1)
        self.assertEqual(device.C_J2, 0.9)

    def test_ej_sweep_restores_junction_parameters_after_failure(self):
        device = Double_Junc_Fluxonium.__new__(Double_Junc_Fluxonium)
        device.E_J1 = 8.0
        device.E_J2 = 7.0
        device.C_J1 = 1.1
        device.C_J2 = 0.9
        device.N_phi = 2
        device.N_charge = 3
        resonator = SimpleNamespace(fock_dim=2)
        device.resonators = [resonator]
        device.get_coupled_hamiltonian_asymm = Mock(return_value=None)
        device.Purcell_rate = Mock(side_effect=RuntimeError("test failure"))

        with patch.object(
            fluxonium_classes,
            "eigsh",
            return_value=(
                np.arange(4, dtype=float),
                np.eye(4, dtype=complex),
            ),
        ):
            with self.assertRaisesRegex(RuntimeError, "test failure"):
                device.Purcell_rate_over_EJ_asym(
                    [0.2],
                    res_ind=0,
                    phi_e=np.pi,
                    resonator_quality_factor=1000.0,
                    n_eigenstates=4,
                )

        self.assertEqual(device.E_J1, 8.0)
        self.assertEqual(device.E_J2, 7.0)
        self.assertEqual(device.C_J1, 1.1)
        self.assertEqual(device.C_J2, 0.9)

    def test_full_ej_and_capacitance_sweep_returns_expected_grid(self):
        device = Double_Junc_Fluxonium.__new__(Double_Junc_Fluxonium)
        device.E_J1 = 8.0
        device.E_J2 = 7.0
        device.C_J1 = 1.1
        device.C_J2 = 0.9
        device.N_phi = 2
        device.N_charge = 3
        device.resonators = ["original resonator"]
        device.eff_ECs = ["original effective energies"]
        device.res_coupling_strengths = ["original coupling strengths"]
        device.res_couplings = ["original coupling operators"]

        def mutate_coupling_state(*args):
            device.resonators = ["temporary resonator"]
            device.eff_ECs = ["temporary effective energies"]
            device.res_coupling_strengths = ["temporary coupling strengths"]
            device.res_couplings = ["temporary coupling operators"]
            resonator.E_C_eff = 12.0

        device.add_resonator_coupling = Mock(side_effect=mutate_coupling_state)
        parameter_values_seen = []

        def record_sweep_parameters(*args):
            parameter_values_seen.append(
                (device.E_J1, device.E_J2, device.C_J1, device.C_J2)
            )
            return None

        device.get_coupled_hamiltonian_asymm = Mock(
            side_effect=record_sweep_parameters
        )
        device.Purcell_rate = Mock(
            side_effect=[10.0, 20.0, 30.0, 40.0]
        )
        resonator = SimpleNamespace(C_r=120.0, fock_dim=2, E_C_eff=3.0)

        with patch.object(
            fluxonium_classes,
            "eigsh",
            return_value=(
                np.arange(4, dtype=float),
                np.eye(4, dtype=complex),
            ),
        ):
            result = device.Purcell_rate_over_EJ_and_cap_asym_full(
                EJ_asymmetries=[0.0, 0.1],
                C_J_asymmetries=[0.0, 0.02],
                C_J=1.0,
                C=0.0,
                Cg=7.0,
                resonator=resonator,
                phi_e=np.pi,
                resonator_quality_factor=1000.0,
                n_eigenstates=4,
            )

        np.testing.assert_array_equal(
            result,
            [[10.0, 20.0], [30.0, 40.0]],
        )
        self.assertEqual(device.Purcell_rate.call_count, 4)
        self.assertEqual(
            parameter_values_seen,
            [
                (8.0, 7.0, 1.0, 1.0),
                (8.0, 7.0, 1.02, 0.98),
                (8.8, 6.3, 1.0, 1.0),
                (8.8, 6.3, 1.02, 0.98),
            ],
        )
        self.assertEqual(device.E_J1, 8.0)
        self.assertEqual(device.E_J2, 7.0)
        self.assertEqual(device.C_J1, 1.1)
        self.assertEqual(device.C_J2, 0.9)
        self.assertEqual(device.resonators, ["original resonator"])
        self.assertEqual(device.eff_ECs, ["original effective energies"])
        self.assertEqual(
            device.res_coupling_strengths,
            ["original coupling strengths"],
        )
        self.assertEqual(
            device.res_couplings,
            ["original coupling operators"],
        )
        self.assertEqual(resonator.E_C_eff, 3.0)

    def test_full_ej_and_capacitance_sweep_restores_parameters_on_failure(self):
        device = Double_Junc_Fluxonium.__new__(Double_Junc_Fluxonium)
        device.E_J1 = 8.0
        device.E_J2 = 7.0
        device.C_J1 = 1.1
        device.C_J2 = 0.9
        device.N_phi = 2
        device.N_charge = 3
        device.resonators = ["original resonator"]
        device.eff_ECs = ["original effective energies"]
        device.res_coupling_strengths = ["original coupling strengths"]
        device.res_couplings = ["original coupling operators"]
        resonator = SimpleNamespace(C_r=120.0, fock_dim=2, E_C_eff=3.0)

        def mutate_coupling_state(*args):
            device.resonators = ["temporary resonator"]
            device.eff_ECs = ["temporary effective energies"]
            device.res_coupling_strengths = ["temporary coupling strengths"]
            device.res_couplings = ["temporary coupling operators"]
            resonator.E_C_eff = 12.0

        device.add_resonator_coupling = Mock(side_effect=mutate_coupling_state)
        device.get_coupled_hamiltonian_asymm = Mock(return_value=None)
        device.Purcell_rate = Mock(side_effect=RuntimeError("test failure"))

        with patch.object(
            fluxonium_classes,
            "eigsh",
            return_value=(
                np.arange(4, dtype=float),
                np.eye(4, dtype=complex),
            ),
        ):
            with self.assertRaisesRegex(RuntimeError, "test failure"):
                device.Purcell_rate_over_EJ_and_cap_asym_full(
                    EJ_asymmetries=[0.1],
                    C_J_asymmetries=[0.02],
                    C_J=1.0,
                    C=0.0,
                    Cg=7.0,
                    resonator=resonator,
                    phi_e=np.pi,
                    resonator_quality_factor=1000.0,
                    n_eigenstates=4,
                )

        self.assertEqual(device.E_J1, 8.0)
        self.assertEqual(device.E_J2, 7.0)
        self.assertEqual(device.C_J1, 1.1)
        self.assertEqual(device.C_J2, 0.9)
        self.assertEqual(device.resonators, ["original resonator"])
        self.assertEqual(device.eff_ECs, ["original effective energies"])
        self.assertEqual(
            device.res_coupling_strengths,
            ["original coupling strengths"],
        )
        self.assertEqual(
            device.res_couplings,
            ["original coupling operators"],
        )
        self.assertEqual(resonator.E_C_eff, 3.0)

    def test_full_eigensystem_over_flux_sorts_and_retains_eigenpairs(self):
        device = Double_Junc_Fluxonium.__new__(Double_Junc_Fluxonium)
        device.N_phi = 2
        device.N_charge = 2
        resonator = SimpleNamespace(fock_dim=2)
        device.resonators = [resonator]
        device.res_couplings = [["configured coupling"]]
        device.get_coupled_hamiltonian_asymm = Mock(
            side_effect=["H at flux 0.2", "H at flux 0.0"]
        )
        unsorted_energies = np.array([3.0, 1.0, 2.0, 0.0])
        unsorted_states = np.eye(8, 4, dtype=complex)

        with patch.object(
            fluxonium_classes,
            "eigsh",
            return_value=(unsorted_energies, unsorted_states),
        ) as diagonalize:
            result = device.full_eigensystem_over_flux(
                res_ind=0,
                phi_es=[0.2, 0.0],
                n_eigenstates=4,
            )

        np.testing.assert_array_equal(result["phi_es"], [0.2, 0.0])
        np.testing.assert_array_equal(
            result["energies"],
            np.tile([0.0, 1.0, 2.0, 3.0], (2, 1)),
        )
        np.testing.assert_array_equal(
            result["states"],
            np.tile(unsorted_states[:, [3, 1, 2, 0]], (2, 1, 1)),
        )
        self.assertEqual(diagonalize.call_count, 2)
        self.assertEqual(
            device.get_coupled_hamiltonian_asymm.call_args_list,
            [
                call(0, 0.2),
                call(0, 0.0),
            ],
        )

    def test_purcell_t1_over_flux_uses_stored_eigenpairs(self):
        device = Double_Junc_Fluxonium.__new__(Double_Junc_Fluxonium)
        device.N_phi = 2
        device.N_charge = 2
        resonator = SimpleNamespace(fock_dim=2)
        device.resonators = [resonator]
        device.Purcell_rate = Mock(side_effect=[0.5, 0.25])
        eigensystem = {
            "phi_es": np.array([0.0, 0.1]),
            "energies": np.tile(np.arange(4), (2, 1)),
            "states": np.tile(np.eye(8, 4, dtype=complex), (2, 1, 1)),
            "res_ind": 0,
        }

        result = device.Purcell_T1_from_eigensystem(
            eigensystem,
            resonator_quality_factor=1000.0,
        )

        np.testing.assert_array_equal(result["phi_es"], [0.0, 0.1])
        np.testing.assert_allclose(result["purcell_rates_GHz"], [0.5, 0.25])
        np.testing.assert_allclose(result["purcell_T1_ns"], [2.0, 4.0])
        self.assertEqual(device.Purcell_rate.call_count, 2)

if __name__ == "__main__":
    unittest.main()
