# Fit, accuracy and limitations

This report covers `params/alpb-ff.json`, the parameters of the model in
`docs/MODEL.md`. `docs/PROTOCOL.md` holds the rules it was judged by and
how they changed; `docs/DATA.md` describes the data. Free energies are in kJ/mol.
Intervals are 95 % bootstraps over molecules, paired for differences.

## Result

The set passes every acceptance rule of the protocol. With 95 % intervals:

- **Torsional forces** (rule A1) are better than with plain OBC2/ACE on the blind set,
  0.648 against 0.701 (difference −0.073 to −0.036), and on the external test set, 0.719
  against 0.836 (−0.137 to −0.097).
- **Atomic forces** (A2) have a relative error of 0.321 against 0.569 on the blind set.
- **Hydration free energies** (A3) and **ions** (A4) are better than OBC2/ACE's on every test
  set, but are too positive for large lipophilic molecules, see Limitations.

It is suited to minimizing and comparing conformations of small organic molecules in water.
It has not been tested on conformer populations or proteins.

## Baselines

- **OBC2/ACE**, the usual implicit water of molecular dynamics: OBC-II Born radii,
  Still kernel, mbondi2 radii, ACE surface term, permittivity 78.5. Nothing in it is
  fitted to the data here. It uses the same Ash charges.
- **Elements**: this project's earlier ALPB set with parameters per element instead
  of per atom type (not published). It was fitted to part of the
  SolProp solutes, so its SolProp error is not a test.
- **Atom counts**: a linear regression of the free energy on the numbers of atoms per
  element, fitted to the FreeSolv training molecules.

## Fit

`params/recipe.json` holds every setting. The loss is a sum of mean square errors,
each divided by the variance of its target, for

- hydration free energies of 463 FreeSolv molecules,
- mean solvent forces on the atoms of 5,000 molecules, two conformers each,
- the part of those forces that turns bonds (torsional forces, below),
- in the ion stages, hydration free energies of ions, weighted by their uncertainty,

plus a prior that holds the parameters near their start. L-BFGS minimizes it, and the
iterate with the best score on validation molecules is kept.

1. **Neutral stage.** Starts from literature values (`params/alpb-ff-initial.json`)
   with `born_scale` 1.25, and fits the Born radius, descreening, surface tension and
   charge-surface coefficient of every type, `born_scale`, the probe radius and the
   shift. It reached the limit of 80 iterations, but its validation score had not
   changed by more than 0.0003 since iteration 45.
2. **Ion stage 1.** Fits the types at charged centres to 212 ions with experimental
   values. Neutral data stay in the loss.
3. **Ion stage 2.** Fits the three types of amide-like anions, which only the computed
   D2A values cover, to 2,743 ions.

**Torsional force.** For an acyclic bond between two heavy atoms that each have another
heavy neighbour, it is the torque of the solvent forces about the bond, the negative
derivative of the solvation free energy along the torsion. It decides which conformers
water prefers. `docs/PROTOCOL.md` defines the estimate, which weights the two sides of
the bond for the least noise.

The ion stages change no value that a molecule without formal charges uses.
The OBC constants, `alpha`, `zeta`, the Born offset, the surface radii and the width
of the switch keep literature values: the data did not determine them.

### Which form, and why another fit

The history matters for how much the result can be trusted. The rules were written
before these fits, but not before all of the work: the starting point, called the previous
set below, existed already.

1. **The charge-surface term.** In the previous set it is strongly unfavourable for
   hydrogen-bond acceptors, the opposite of a hydrogen-bond correction. So the model was
   refitted without it, and with only favourable values. The rule was to take the simplest
   form whose validation error stays within 3 % of the previous set's 0.2673, that is at
   most 0.2754. Without the term it is 0.2858, with favourable values only 0.279. The term
   stays, with either sign, as an empirical correction.
2. **Torsional forces.** The previous set has a much lower error of atomic forces than
   OBC2/ACE, but no lower error of torsional forces: 0.841 against 0.836 on the external
   test set. It had never been fitted to them. The rules would have ended the fitted model
   there. Instead, one more fit with a torsional loss term was allowed, and the decision
   moved to 1,000 molecules that nothing had used before (the blind set), evaluated once.
   This was decided after seeing a failure. The external test set was kept as a second
   condition.
3. **A repeated fit.** The first fit with favourable values only held the term about 120
   times more tightly than the others. It gave 0.2787 and was repeated once with
   comparable freedom, with the same limit.

Three of these fits were stopped by hand: the one without the term and the first with
favourable values, after their validation error had stopped falling, and a torsional fit of
the form without the term, when that form missed the limit. The final fit and the repeated
one ran to their own stopping rule. The fits without the torsional term used an earlier
version of the trainer.

This repository was published after the fits, as one commit. The order of protocol, fits and
tests is therefore stated in `docs/PROTOCOL.md` and here, but cannot be checked from the
public commits.

## Accuracy

A relative error of 1 is that of a model without forces. The noise of the reference alone
gives 0.26 for torsional forces on the blind set and 0.28 on the external one (0.42 and
0.50 for the plain estimate).

| Relative RMSE | Molecules | alpb-ff | OBC2/ACE | Difference | Previous | Elements |
|---|---|---|---|---|---|---|
| Torsional forces, blind set | 973 | 0.648 | 0.701 | −0.054 (−0.073 to −0.036) | not run | 0.732 |
| Torsional forces, external test set | 1000 | 0.719 | 0.836 | −0.116 (−0.137 to −0.097) | 0.841 | 0.875 |
| Atomic forces, blind set | 1000 | 0.321 | 0.569 | −0.248 (−0.258 to −0.237) | not run | 0.549 |
| Atomic forces, external test set | 1000 | 0.321 | 0.564 | −0.242 (−0.253 to −0.232) | 0.337 | 0.527 |
| Torsional forces, plain estimate, blind set | 973 | 0.697 | 0.740 | −0.044 (−0.060 to −0.029) | not run | 0.766 |
| Torsional forces, plain estimate, external test set | 1000 | 0.778 | 0.868 | −0.089 (−0.106 to −0.074) | 0.873 | 0.899 |

The blind set comes from the same collection as the training molecules and the external
set does not, so the external one is the better guide to new chemistry. All differences
from the elements set also exclude 0 (torsional: −0.084 blind, −0.156 external).

| MAE, kJ/mol | Molecules | alpb-ff | OBC2/ACE | Difference | Previous | Elements | Atom counts |
|---|---|---|---|---|---|---|---|
| FreeSolv test | 128 | 3.8 | 6.6 | −2.8 (−3.8 to −1.8) | 3.8 | 4.5 | 9.2 |
| SolProp, outside FreeSolv | 530 | 6.9 | 9.2 | −2.3 (−2.9 to −1.7) | 5.7 | 4.4 * | 8.9 |
| FlexiSol, drug-like | 270 | 10.1 | 13.1 | −3.0 (−4.3 to −1.8) | 9.0 | 8.6 | 12.8 |
| Ions, experimental | 61 | 10.5 | 26.8 | −16.3 (−20.5 to −12.1) | 11.6 | 19.4 | – |
| Anions, computed (D2A) | 703 | 20.2 | 22.1 | −1.8 (−3.1 to −0.5) | 20.4 | 22.6 | – |

\* fitted to part of these solutes. Differences are alpb-ff minus OBC2/ACE. OBC2/ACE is not
fitted to any of these data; alpb-ff is fitted to other FreeSolv molecules and ions, and
atom counts show how much such a fit alone gives. The FreeSolv, FlexiSol, ion and external
force tests were looked at many times during development; SolProp and the torsional forces
were new to this round, and only the blind set was evaluated once.

Experimental ions by source and sign, mean absolute and mean signed error:

| | Ions | alpb-ff | OBC2/ACE |
|---|---|---|---|
| IonSolv-Aq anions | 24 | 12.0 (−7.4) | 19.8 (−11.5) |
| IonSolv-Aq cations | 30 | 9.2 (+1.7) | 32.2 (+32.2) |
| DISSOLVE anions | 5 | 10.6 (+2.5) | 25.6 (−12.2) |
| DISSOLVE cations | 2 | 11.8 (−11.8) | 33.0 (+33.0) |

The errors on computed anions are about as large as OBC2/ACE's: 20.2 against 22.1.

## Checks

- The PyTorch and Rust implementations were written separately from the
  specification. They agree on the 44 molecules of `fixtures/golden.json`: same atom
  types, energies and gradients to a relative 1e-10.
- Gradients agree with finite differences of the energy, and the worked examples of
  the specification were computed with 50 digits.
- OpenFF Rosemary with this water model minimizes every reference molecule that
  Rosemary covers, 35 or more, to a gradient below 0.1 kJ/mol/nm.
- The surface grid does not turn with the molecule. Over 24 orientations of
  12 molecules, the energy varies by 0.005 to 0.045 kJ/mol (standard deviation), an
  atomic force by 0.2 to 1.2 kJ/mol/nm, and a torsional force by 0.15 kJ/mol, 2 % of its
  size.

## Limitations

- **Torsional forces are improved, not solved.** A model that predicts none has a relative
  error of 1, the noise of the reference alone gives 0.28, and this set reaches 0.72 on
  external molecules. About half of the variance of the signal is still missed.
- **Free energies of larger molecules are too positive.** On SolProp the mean error is
  +0.6 up to 10 heavy atoms, +5.3 from 11 to 15, +8.5 from 16 to 20 and +12.9 above
  that, where OBC2/ACE has the lower absolute error (8.3 against 13.5). Long alkyl chains
  are worst, by up to 42. Half of the FreeSolv training molecules have at most 8 heavy
  atoms. The previous set had smaller errors here: the torsional term was bought with them.
  An exposed surface that costs too much may also favour compact conformers of long chains.
  No test here shows whether it does.
- **The terms are not separate physical effects.** The probe radius became 0.046 nm, far
  below that of water (0.14 nm), and the charge-surface coefficients are large and of both
  signs. Only the sum of the terms has a meaning.
- **No test of conformer populations, free energy differences or proteins.** The tests are
  static: forces and free energies at given geometries. The forces come from a fixed-charge
  force field in TIP3P water, so the model inherits its errors.
- **Charges.** The reference forces were computed with AM1-BCC charges and the model uses
  Ash charges, which differ by 0.031 e (root mean square). Ash is the only supported
  charge model.
- **Ions.** Single charges only. Experimental values carry errors of 6 to 17 kJ/mol. Amide-like
  anions rest on computed values alone, which are on average 6.7 kJ/mol more negative than
  experimental ones where both exist. There are 156 cations in all. `F.minus` keeps its
  literature value.
- **Drawing.** Types follow the drawn structure, so for some delocalized ions the energy
  depends on the resonance form (`docs/MODEL.md`).
- **Cost** grows with the square of the number of atoms; there is no cutoff.
