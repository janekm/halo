# Motion under an artist rig

Does a skin survive rotations that were never used to fit it? On all 270 models of the [UniRig RigNet test split](https://github.com/VAST-AI-Research/UniRig/blob/6793c6640ff01c8fb389f3993434124bb43d2933/datalist/rignet_test.txt), a rotation-aware penalty reduced mean edge strain more than our rerun of [Pose-Interpolation Smoothness (PIS)](https://arxiv.org/abs/2612.10443) in 246 cases. There were 23 losses and one tie. Both methods received the same artist skeleton and initial weights. This auxiliary test measures a skinning algorithm independently of the Halo adapter, with no new skeleton prediction.

## How the skin is fitted

For a rest edge from x to y, let d = y − x. Let c(x,j) sum the influences on x in joint j's subtree, including j itself. A small local rotation ω about pivot p changes x by c(x,j) ω × (x − p). The part shared by the two endpoints contributes no first-order change in length. For independent isotropic joint rotations the variance of fractional edge extension is proportional to

```
sum over nonroot joints j of
  (c(x,j) − c(y,j))² · ‖(x − p_j) × d‖² / ‖d‖⁴ .
```

[Angular skinning](angular_skin.py) minimizes the mean smoothed square root of this quantity. It can keep a sharp weight transition where the lever arm is small. A constant-coefficient control uses the same support, optimizer and motion bound, with the squared lever-arm factor replaced by one. The [finite-difference test](tests/test_angular_skin.py) isolates every axis of each joint.

Four influence slots per vertex come from the original skin and its neighbors. Existing positive weights take priority. Only model 18617 initially exceeded four. A soft penalty and a final projection bound the change in **linearized** RMS motion to 2.5% of the four-weight reference. This does not bound each vertex or each finite rotation. A skin that moved less could look deceptively good, so we also measure actual trajectory change and amplitude against the original artist motion.

## Paired test

We used the first eight numeric IDs outside the test split for development. Both MotionRig outputs for all 270 models were frozen before scoring. PIS ran its released artist control with 500 steps, 16 pairs per step, full dense output and the same 64 unseen poses as the other arms. The PIS result passed an independent call to the scoring functions for each model. All rows count, including unchanged weights and weak results.

| Median over 270 models | PIS rerun | Constant | Angular |
|---|---:|---:|---:|
| Mean edge strain reduction | 2.64% | 16.65% | 30.73% |
| 95th percentile edge strain reduction | 7.81% | 24.25% | 33.74% |
| ARAP membrane reduction | 1.33% | 11.74% | 26.28% |
| Absolute log-area change reduction | 1.55% | 10.87% | 19.79% |
| Jacobian anisotropy reduction | 0.30% | 1.32% | 2.55% |
| Held-out PIS loss reduction | 0.108% | 0.191% | 0.099% |
| Normalized trajectory error ↓ | 0.0330 | 0.0222 | 0.0248 |
| Global amplitude retained | 99.93% | 99.93% | 99.96% |

The [decision rule](artifacts/rignet/artist/protocol.json) required a positive lower interval endpoint for reduction in mean edge strain versus PIS, no worse median trajectory error and median amplitude within 5% of the original. All three passed. First form the difference in reductions **within** each mesh, then take the median. The paired advantage was 27.40 percentage points [25.64, 30.51] against PIS and 12.07 [11.08, 12.99] against the constant control. Intervals use 10,000 paired resamples of models, seed 42. Absolute mean edge strain averaged over all models fell from 1.993% to 1.918% with PIS and 1.386% with angular skinning.

The constant control preserved trajectories slightly better than angular skinning. Angular skinning showed no clear advantage on PIS's own interpolation loss. Its paired median difference in reduction was −0.019 points [−0.063, +0.003]. Several meshes have negligible initial 95th percentile strain or nearly singular faces, making averages of per-model percentage changes unstable. The [full summary](artifacts/rignet/artist/summary.json) retains those tails, counts, absolute scores, motion and bone activity. [All measurements](artifacts/rignet/artist/scores/rows.jsonl) link to [frozen hashes](artifacts/rignet/artist/frozen/index.jsonl).

Our PIS rerun differs from the [published aggregate](https://github.com/Fugtemypt123/PIS/blob/fcbc7e8eaafba5f041ab379f7f8eccdcd25851f5/reported_results/rebuttal_2026/rignet_artist_attach0_summary.json). The latter reports 2.48% median mean-edge reduction, with the same median trajectory error. We compare against the paired rerun throughout. The current evaluator omits edges at or below 1e−7 times the bounding-box diagonal. Counting those edges directly identifies 20 affected meshes. Using the reported fraction as an exact equality test misclassifies another 29, whose recorded fraction is 0.99999994 despite retaining every edge. Of the 250 meshes with all edges retained, angular skinning won on 228 with a paired median advantage of 27.18 points.

## Larger rotations and surface area

A [follow-up](artifacts/rignet/stress/protocol.json) ran the upstream optimizer again and checked every original baseline before any further comparisons. A diagnostic that includes **all** edges with length clamped below at 1e−8 gives 2.4790% median PIS improvement against 2.4789% published. Under that convention angular skinning gives 30.43%. The PIS 95th percentile reduction remains slightly different at 7.62% versus 7.53% published. The source of the remaining gap is unresolved.

We then tested the unchanged weights with independent double-precision forward kinematics. Each link swept about a random axis for 64 frames with a peak angle between 0.5 and 1.05 radians. To keep dense tessellation from dominating the score, each edge received one third of each incident triangle's rest area.

| Median over 270 models | PIS | Constant | Angular |
|---|---:|---:|---:|
| Equal-edge strain reduction | 2.37% | 15.92% | 28.92% |
| Area-weighted strain reduction | 2.61% | 10.71% | 9.98% |
| 95th percentile strain reduction | 6.10% | 23.76% | 32.42% |
| Trajectory error relative to artist motion | 0.0337 | 0.0220 | 0.0249 |
| RMS amplitude retained | 99.95% | 99.93% | 99.97% |

With area weighting the paired advantage over PIS drops to 6.38 points [4.45, 8.17]. Angular loses to the constant control by 1.23 points [0.78, 1.60]. The two controls therefore expose a real trade-off between preserving broad surfaces and fine edges. On the 18 meshes with coincident rest positions, the mean of each mesh's maximum separation as a fraction of its diagonal is 1.90% for the artist, 1.27% for PIS, 1.83% for constant and 1.75% for angular. Coincident points may belong to separate moving parts. This diagnostic cannot establish watertightness. See [per-model measurements](artifacts/rignet/stress/audit.jsonl) and [paired intervals](artifacts/rignet/stress/summary.json).

## Reproduce

Use an independent [PIS checkout](https://github.com/Fugtemypt123/PIS/tree/fcbc7e8eaafba5f041ab379f7f8eccdcd25851f5) at the linked commit. Run in an environment with NumPy, SciPy and PyTorch. The original run used two CPU threads for MotionRig and an RTX PRO 6000 Blackwell for the PIS control and scoring. Device timings are not a matched speed test. Use an empty scratch folder. Both downloads are checked by SHA-256 before loading. No object pickle is executed.

```bash
p=/tmp/motionrig-rignet
mkdir -p "$p/source"
curl -fsSL https://raw.githubusercontent.com/VAST-AI-Research/UniRig/6793c6640ff01c8fb389f3993434124bb43d2933/datalist/rignet_test.txt -o "$p/source/test.txt"
curl -fsSL https://huggingface.co/VAST-AI/UniRig/resolve/36842e2b5947e9e60f89275b83208c8e74071c63/data/rignet/processed.zip -o "$p/source/data.zip"
export PYTHONPATH="$PIS_ROOT:$PIS_ROOT/scripts:$PWD"
python -m projects.motionrig.rignet_study freeze --source "$p/source" --folder "$p/frozen"
python -m projects.motionrig.rignet_study evaluate --source "$p/source" --folder "$p/frozen" --output "$p/scores" --device cuda
python -m projects.motionrig.rignet_report "$p/scores/rows.jsonl" "$p/frozen/index.jsonl" "$p/summary.json"
python -m projects.motionrig.rignet_recheck --source "$p/source" --folder "$p" --output "$p/stress" --device cuda
python -m projects.motionrig.stress_report "$p" "$p/stress/audit.jsonl" "$p/stress/summary.json"
```

The recorded hash of the study driver predates an import-path adjustment and the corresponding docstring change. The run imported `scripts.rebuttal_2026.run_motion_experiment` from the PIS root. The driver now imports that same file as `rebuttal_2026.run_motion_experiment` from its scripts directory. The protocol records the external file hashes. To recompute the table without any external checkout or GPU, use the two report commands with the checked-in journals and fresh output paths.

## Independent surface-area test

Uniform edge averages give densely tessellated regions more influence. We mixed equal parts uniform and incident-area weights, added a transverse lever penalty, adjusted the fidelity multiplier during optimization and kept the compact starting weights at co-located vertices. The [protocol](artifacts/rignet/balanced/protocol.json) fixes an independent test before the optimizer sees the evaluation poses. This is a skinning comparison. Every method receives the artist skeleton and initial skin.

We ordered non-test meshes by a seeded hash of their IDs and screened 1,392 against the original 278 and each other. We excluded 42 close matches using a 1% symmetric mean distance on centred, laterally folded points. This screen can miss shape variants. We set aside 1,120 for a separate rig study and used all 230 remaining meshes. The four compact skins were frozen before scoring. We ran upstream PIS on the CPU for each mesh with its own full output, plus a separate top-four control.

The table gives the paired median difference in percentage points of strain reduction on the larger rotations. Positive favours the balanced skin. Intervals use 10,000 paired bootstrap draws over meshes, seed 42.

| Control | Uniform edges | Incident area | Area wins |
|---|---:|---:|---:|
| Full PIS | +26.95 [24.21, 30.22] | +11.72 [9.05, 14.80] | 177/230 |
| Original angular skin | −0.12 [−0.64, 0.37] | +4.62 [4.08, 5.27] | 215/230 |
| Balanced with constant coefficient | +25.59 [21.41, 27.64] | +1.85 [1.37, 2.61] | 174/230 |

Median motion amplitude stayed within 0.1% of the starting skin on both pose sets. Median trajectory error stayed below PIS. The balanced skin lost on the upstream interpolation objective by 0.09 points [0.05, 0.16]. The predeclared strain and fidelity checks all passed. This evidence supports an advantage on deformation under these rotations. It does not establish superiority on interpolation, generated skeletons, or real videos. See the [complete results](artifacts/rignet/balanced/summary.json) and [per-mesh scores](artifacts/rignet/balanced/scores.jsonl).

Use the source files and PIS checkout above. The selection step also writes bare meshes for the separate study. After the run, we tightened input validation to reject triangles with only round-off area when every face is degenerate. This does not change weights for accepted inputs. The report alone uses the two JSONL journals.

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m projects.motionrig.rig_selection --source "$p/source" --output "$p/bare" --workers 14
for stage in freeze evaluate; do
    python -m projects.motionrig.rignet_balance "$stage" --source "$p/source" --bare "$p/bare" --output "$p/balanced" --workers 14
done
python -m projects.motionrig.balance_report "$p/balanced"
```
