# Change log

## 2026-12-08

- Added `Double_Junc_Fluxonium.find_chi_qi` to calculate the full two-mode
  qubit/internal-mode cross-Kerr at one flux point without a resonator. It
  identifies the internal-mode excitation, takes the lowest remaining
  excitation as the qubit state, and uses the internal-mode charge operator
  to identify the joint excitation.
- Fixed the analytical chi flux sweep to pass the flux and qubit-internal
  coupling to `find_chi_qi` correctly, use the numeric internal-resonator
  coupling strength rather than its sparse operator, and return the sweep.

## 2026-12-01

- Propagated offset charge `ng` through the symmetric fast-mode eigensystem,
  BO/BH corrections, reduced Hamiltonians, and corrected-potential plotting.
- Added a reusable full coupled-eigensystem flux sweep and Purcell T1-over-
  flux post-processing from the stored eigenpairs, keeping diagonalization
  independent of the analysis performed on those eigenstates. Full chi sweeps
  and spectrum plots can now consume the same stored eigensystem. The notebook
  computes it once immediately after resonator setup and reuses it downstream.

## 2026-11-24

- Changed Purcell APIs to return the Purcell rate in GHz and accept resonator
  quality factor instead of `kappa_r`; the linewidth is computed as
  `kappa_r = f_r / Q`.
- Made capacitance-asymmetry rate sweeps restore the device's previous
  effective charging energies, resonator couplings, and resonator effective
  charging energy after completion or failure.
- Made the 2D EJ/CJ asymmetry sweep restore the device's original junction
  energies and capacitances after completion or failure.
- Added a notebook heatmap of the full Purcell rate over EJ asymmetry from
  0–20% and CJ asymmetry from 0–10%; shared coupling-state restoration now
  also preserves the device's original junction capacitances.
- Added regression tests verifying EJ and CJ parameters remain unchanged
  after sweeps, including restoration of EJ values when an EJ sweep fails.
- Added named perturbative and full coupled-spectrum Purcell-rate capacitance-
  asymmetry sweeps for `Double_Junc_Fluxonium`, with a reusable pointwise
  perturbative `Purcell_rate_perturbative` calculation, plus a two-dimensional
  full-spectrum sweep over EJ and CJ asymmetries. Fixed the mixed
  qubit/internal charge operator to act on the same Hilbert space as the Hamiltonian,
  and made shared full-spectrum T1 calculations handle zero matrix elements
  without emitting divide-by-zero values.

## 2026-11-17

- Added shared internal-mode charge-operator state identification and used it
  to exclude the mediator when selecting the qubit state in charge-dispersion
  and full-model dispersive calculations. The full model now identifies the
  resonator at each flux and assigns the lowest remaining excited state to the
  qubit. Flux points where state identification fails are now returned as
  `NaN` gaps in sweeps instead of aborting the sweep. The double-junction
  Schrieffer-Wolff calculation now uses the lowest non-mediator state as qubit
  1. Fixed full-spectrum sweeps to retain spectra at successfully evaluated
  flux points. Fixed the EJ/EC charge-dispersion sweep output shape to index
  EJ first and EC second, matching its nested parameter loops.
  The symmetric double-junction wavefunction plots now default to showing the
  internal mode in phase basis and accept `plot_in_phase_basis=False` for the
  charge-basis view. The internal phase-basis plots cover
  `-2*pi <= phi_i < 2*pi`.

## 2026-11-13

- Fixed `Double_Junc_Fluxonium.charge_dispersion_sweep` to apply each
  `E_J/E_CJ` ratio to both junction Josephson energies.

## 2026-11-09

- Added `Double_Junc_Fluxonium.plot_corrected_potentials_symm` to compare the
  classical, BO-corrected, and BO+BH-corrected slow-mode potentials.

## 2026-11-04

- Seeded full-model dispersive-state identification at the flux point nearest
  pi and track the resonator and qubit branches by neighboring-point overlap.
  The full-model sweep now accepts an eigenstate truncation and errors when
  the best state overlap is too small to support reliable tracking.
- Extended `Double_Junc_Fluxonium.identify_state_index` to exclude previously
  assigned eigenstates and enforce a minimum overlap during state tracking.
- Added a full coupled-spectrum plot over external flux with overlap-tracked
  resonator, qubit, and joint qubit-resonator states highlighted.
- Added an effective resonator-frequency getter and used it consistently in
  the q-i SW and full calculations; the SW dispersive pull now follows the
  full-model convention `f_r|1 - f_r|0`.
- Removed the two-junction phase-basis methods and their dedicated operators
  from `Double_Junc_Fluxonium`; the notebook no longer includes cells that call
  the removed API.

## 2026-11-03

- Fixed `Ecs_from_caps_qir` in `Double_fluxonium_notebook.ipynb` to invert the
  full 3x3 capacitance matrix and derive diagonal charging energies and
  pairwise couplings from the inverse-matrix elements.
- Added the `_12_basis` suffix to the double-junction methods that operate in
  the two-junction phase basis, updated their notebook call sites, and added a
  matching device-resonator Hamiltonian builder.
- Moved the symmetric double-junction reduced-Hamiltonian helpers from
  `Fluxonium` to `Double_Junc_Fluxonium`. The latter now exposes the classical
  approximation, exact conditional BO correction, ground-band `A_00` and
  excited-band `A_a0` couplings, and the separate diagonal BH correction.
  `two_mode_h_symm` uses the exact conditional ground energy and leaves the
  BH correction out unless explicitly added.
- Added a reusable flux-sweep plotter that accepts a flux-dependent Hamiltonian
  factory, plus separate transition-sweep helpers for the BO and BH
  Hamiltonians.
- Extracted the conditional internal-mode Born-Oppenheimer analysis from
  `Double_fluxonium_notebook.ipynb` into a standalone Python module outside
  this repository. Its `plot_conditional_bo_analysis` function plots the
  lowest conditional bands, classical and geometrically corrected potentials,
  and neighboring-grid ground-state fidelity.

## 2026-10-28

- Updated `Double_Junc_Fluxonium.plot_wavefuncs_symm` in
  [`fluxonium_classes.py`](./fluxonium_classes.py) to plot the joint-basis
  probability `|psi(phi_q, n_i)|^2` instead of only the real part of each
  eigenvector. The color scale is shared across states, and the phase axis is
  labeled `phi_q`.
- Added `plot_wavefuncs_real_symm` to display signed real amplitudes with a
  diverging color scale centered at zero. Both plotting methods share the
  layout implementation and return their figure and axes.
- Added unit tests for the plotted data, labels, and color scales.
- Added this change log and workspace-level persistent instructions in
  [`.github/copilot-instructions.md`](./.github/copilot-instructions.md).

## Earlier conversation changes

- Added a phase-only `Fluxonium.get_two_mode_h` helper and routed the
  single-mode flux sweep through it. The helper has since been edited locally;
  consult the current source for its exact terms.
- Tried an absolute-value Fourier operator for `cos(Phi_i)` in the symmetric
  double-junction Hamiltonian, then removed that change at the user's request.
  The current operator is the signed charge-basis representation of
  `cos(Phi_i)`.

This log records assistant-authored changes identifiable from the conversation;
it does not attribute other pre-existing or local worktree edits.
