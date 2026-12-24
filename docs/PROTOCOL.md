# Water model: protocol and acceptance rules

Written and committed on 2026-12-23, before any fit or new test described here
was run. Results go into `docs/REPORT.md`; this file is not changed afterwards
except by dated amendments at its end.

## Purpose

An implicit water model for kekule's minimizer and for dynamics of
OpenFF-parameterized molecules with NAGL Ash charges. Solvent forces that act on
conformation come first, hydration free energies second.

## Candidates

All candidates are ALPB with the atom types of spec version 2.

| arm | charge-dependent surface term `g q^2 sigma / (4 pi R^2)` |
|---|---|
| T0 | free sign: the set of 2026-12-08, not refitted |
| T1 | none (`g = 0`) |
| T2 | `g <= 0`, favourable only, as in xTB |

Why: in T0 the term is strongly unfavourable for hydrogen-bond acceptors
(+26 kJ/mol/e^2 for C=O oxygen, +25 for OH oxygen, +24 for sulfur). It cannot be
called a hydrogen-bond term, and it may not be needed.

T1 and T2 use T0's neutral stage unchanged otherwise: start
`params/alpb-ff-initial.json` with `born_scale` 1.25, FreeSolv training part and
5000 x 2 Riniker conformers, prior weight 0.1, validation every 5 iterations,
patience 4, at most 80 iterations.

## Choosing between the candidates: validation data only

Score `S = 0.8 F / 0.41315 + 0.2 G / 0.37800`, with `F` and `G` the validation
force and free-energy losses of the neutral stage and T0's reference values.
T0 has S = 0.26734.

**Rule: take the simplest arm (T1, then T2, then T0) with S <= 0.2754**, that is
within 3 % of T0. Equivalent refits differ by about 1 % in the force loss.

The chosen arm then gets the two ion stages of the 2026-12-08 set, without the
charge-dependent term if the arm has none.

## Baselines

Reported next to every headline number:

- **OBC2/ACE**: OBC-II radii, Still kernel, mbondi2 radii, ACE surface term at
  0.0054 kcal/mol/A^2, eps 78.5, Ash charges, nothing fitted;
- the elements-only Ash water set of 2026-12-22;
- atom counts (linear regression on the FreeSolv training part) for free energies.

## New tests

Neither has been computed for any candidate or baseline so far.

1. **Torsional mean forces.** For each acyclic bond between two heavy atoms that
   each have another heavy neighbour and are not linear, project solvent forces
   on the rotation about the bond:
   `Q = 1/2 (Q_1 - Q_2)`, `Q_s = sum over atoms i of side s of a . ((r_i - r_a) x F_i)`.
   `Q` is minus the derivative of the solvation free energy with respect to the
   torsion, so it is the part of the solvent force that decides between
   conformers. For the reference, `Q_1 + Q_2` should vanish and measures its
   sampling noise. Data: all conformers of the Riniker test set. Metric:
   relative RMSE over all bonds and conformers.
2. **SolProp water solutes that are not in FreeSolv** (matched by InChIKey
   connectivity block). Experimental hydration free energies never used for a
   typed set.

FreeSolv test, FlexiSol, the ion test split and the Riniker test forces were
looked at many times during development. They are reported, but they are no
longer blind tests.

## Acceptance

Intervals are 95 % paired bootstraps over molecules. The final set ships if:

- **A1** torsional relative RMSE is below OBC2/ACE's and the elements-only set's,
  both intervals of the difference excluding 0;
- **A2** the same for the Cartesian mean forces;
- **A3** MAE below OBC2/ACE's on FreeSolv test, FlexiSol and the SolProp solutes;
- **A4** MAE on the experimental test ions not above OBC2/ACE's.

If A1 fails, the project ships plain OBC2/ACE and drops the fitted model. If
another rule fails, it is reported as a stated limitation in the README and the
report, and the set ships only if A1 and A2 hold.

## What this cannot show

No test here measures conformer populations or thermodynamics from simulation,
proteins, or anything outside the elements and charge states of the data.

## Amendment 1, 2026-12-23

Written after T0, the elements-only set and OBC2/ACE were run through the tests
above, before T1 or T2 had a result and before any fit described here.

**What was seen.** T0 fails A1: its torsional relative RMSE on the Riniker test
set is 0.873 against 0.868 for OBC2/ACE (difference +0.005, interval -0.004 to
+0.015), although its Cartesian error is far lower (0.337 against 0.564). By the
rule above that would end the fitted model if T1 or T2 fail the same way.

**Why a further fit is justified.** On 350 Riniker validation molecules both
models predict torsional forces without bias (slope of reference on model 0.97
and 1.08) but with a correlation of only 0.66, and the fits never had torsional
forces in their loss. The Cartesian loss is dominated by components that do not
turn bonds. The reference noise also turned out to be large: 44 % of the signal
for `Q = 1/2 (Q_1 - Q_2)`. Weighting the sides by the variance that equal atomic
force noise gives them, `Q = (L_2 Q_1 - L_1 Q_2) / (L_1 + L_2)` with `L_s` the sum
of squared distances of the atoms of side `s` from the bond axis, lowers it to
26 %. Any model's exact forces give the same `Q` either way.

**One additional arm.** The form of the model (T1, T2 or T0) is chosen by the
rule above, unchanged. That form is then fitted once more with
`L = L_dg + L_force + L_torsion + 0.1 prior`, where `L_torsion` is the mean square
error of the lever-weighted `Q` over the training conformers divided by the
variance of the reference; everything else is as in the neutral stage. Early
stopping uses the validation score `0.4 force + 0.4 torsion + 0.2 dg`, each
relative to its starting value. The ion stages keep the torsional term. This arm
(name suffix Q) replaces the one without it if its torsional error on the 2000
validation molecules is lower.

**Blind set.** Because the Riniker test set has now influenced a decision, A1 and
A2 are decided on molecules that no fit, validation or test has used: ranks 5001
to 6000 of the training part of `splits/riniker.json` (order of
`sha256("0:<id>")`; every earlier fit used ranks up to 5000 at most), all their
conformers. A1 uses the lever-weighted `Q`; the original estimator and the
Riniker test set are reported next to it. The set is evaluated once, with the
final parameters and the baselines.

**No further attempts.** If A1 fails on the blind set, OBC2/ACE ships.

## Amendment 2, 2026-12-23

Written after the neutral fits of T1 and T2 and before the refit described here had a
result. The blind set has not been evaluated.

**What was seen.** T1 converged at S = 0.2858 and T2 at S = 0.2787, both above 0.2754.
Both were stopped by hand, at iteration 45, after at least two flat validation checks.
For T1 this stands.

**What was wrong with T2.** To keep `g <= 0`, T2 fitted `g = -10 softplus(a + z)` from
-2. One unit of the prior's variable then moves `g` by 1.8 kJ/mol/e^2, against 20 in T0,
which makes the prior on this term about 120 times tighter. The fitted values stayed
between -1.7 and -2.1. The fit tested a constant, not a free favourable term.

**Correction.** T2 is refitted once with `g = -2 softplus(a + 16 z)`, which moves `g` by
20 per unit at the start, as in T0. Everything else, the limit of 0.2754 included, is
unchanged, and this fit replaces T2. If it reaches the limit, T2's form gets the fit with
the torsional term of Amendment 1; if not, T0's form does. That fit has already been
started for T0's form, to save time, and is discarded in the first case.

## Amendment 3, 2026-12-23

Written after an independent review of the code and this protocol, while the refit of
Amendment 2 (S = 0.2806 at iteration 30) and the torsional fit of T0's form (first stage)
were running. No fitted set with the torsional term has been evaluated on any test, and
the blind set has not been evaluated.

**The blind set is easier than the Riniker test set.** It comes from the same collection
of molecules as the training data, while the test set was chosen by the publishers as an
external one. The lever-weighted relative RMSE of OBC2/ACE is 0.835 on the test set and
about 0.72 on validation molecules. A set fitted to torsional forces could therefore pass
A1 on the blind set and still be no better than OBC2/ACE on molecules of another kind.

**Rule added to A1.** On the Riniker test set, the lever-weighted relative RMSE of the
final set must not be above OBC2/ACE's by an interval that excludes 0. If it is, A1 fails.
If the interval includes 0, the set can ship, but the report and the readmes must say in
their headline results that no gain in torsional forces was shown on external molecules.
This makes A1 stricter; nothing else in it changes.

**Corrections of what is written above.**

- The correlation of 0.66 and the slopes of 0.97 and 1.08 in Amendment 1 hold for
  validation molecules. On the Riniker test set the plain estimator gives correlations of
  0.52 (OBC2/ACE) and 0.49 (T0) and slopes of 0.79 and 0.87.
- "Any model's exact forces give the same `Q` either way" holds for a rotation-invariant
  energy. The surface grid of this model is fixed in space, and the two estimates differ
  by about 5 % of the signal.
- The blind molecules are new as stereoisomers. Without stereochemistry, 6 of the 1000 are
  the same as a training molecule and 4 the same as a validation molecule.
- FlexiSol shares 20 of its 290 solutes with the training part of FreeSolv. They are left
  out of the test, which now has 270 (`splits/flexisol.json`).
- Rotatable bonds are now taken from the bonds of the record. Before, and in the fits,
  they were perceived from distances, which differs for 3 of the 1000 test and 11 of the
  5000 training molecules.
- A torsional fit was also started for T1's form while T1's fit was still running. It was
  stopped, unfinished, when T1 missed the limit. At its iteration 40 its torsional
  validation loss was 0.440.
- A3 and A4 do not decide whether the set ships, and A3 compares a model fitted to
  FreeSolv with one that is not fitted.

## Amendment 4, 2026-12-24

Written before any fit or test described here was run. The set for Ash charges does not
change.

**Purpose.** The user of this project asked for water sets for two further charge models of
kekule, so that every charge model it offers can be used with water. This reverses the
earlier decision to have a set for Ash charges only. Both models need only the molecular
graph:

- `kekule.gasteiger`: Gasteiger–Marsili charges with kekule's default options;
- `kekule.eeq_graph`: the published EEQ 2019 parameters (doi:10.1063/1.5090222) with
  distances along bonds. Neither is refitted, to Ash or anything else.

**Fit.** Each gets one fit with `params/recipe.json`: same start, stages, data, splits,
weights and stopping rules. Only the charges, `charge_model`, name and description differ.
There is no choice between forms and no second attempt.

**What was seen before.** Trial fits of both models in December 2026, with other atom types and
without the torsional loss term, were run on the FreeSolv, FlexiSol, ion and Riniker test
sets. MAE or relative RMSE for Gasteiger and EEQ-graph: FreeSolv 5.3 and 5.3 kJ/mol,
FlexiSol 11.1 and 14.1, all test ions 25 and 30, atomic forces 0.64 and 0.53. EEQ-graph was
worst for molecules with four or more fluorine atoms. In all of these trials a start with
`born_scale` 1.25 was better than one with 1.0, so only 1.25 is run. OBC2/ACE with both kinds of
charges has been run on the same sets too. SolProp and torsional forces of a fitted set are new for both.

**Second blind set.** Ranks 6001 to 7000 of the training part of `splits/riniker.json`,
all conformers. No fit, validation or test has used them. It is evaluated once, with the
final sets. The first blind set is used up and is not evaluated.

**Baselines.** OBC2/ACE with the same charges as the set (the alternative without a fit),
OBC2/ACE with Ash charges, atom counts, and the Ash set.

**Rules**, for each set on its own, with 95 % paired bootstraps over molecules:

- **B1** torsional forces (lever-weighted relative RMSE): on the second blind set below
  OBC2/ACE with the same charges, the interval of the difference excluding 0, and on the
  external test set not above it by an interval excluding 0. On both sets the upper end of the
  set's own interval is below 1, the error of a model without solvent forces.
- **B2** the same for atomic forces.
- **B3** the MAE on FreeSolv test, SolProp and FlexiSol is not above that of atom counts by an
  interval excluding 0.
- **B4** the MAE on the experimental test ions is below that of OBC2/ACE with the same charges,
  the interval of the difference excluding 0.

A set that fails B1 or B2 is not shipped. A set that fails B3 or B4 can ship, but its
description, the readmes and the report must say for which molecules its free energies are not
better than counting atoms, or that it is not suited to ions.

**Reported, but without a rule:** computed anions; FlexiSol molecules with fewer than four and
with four or more fluorine atoms; every test next to the Ash set, which is expected to stay the
most accurate.
