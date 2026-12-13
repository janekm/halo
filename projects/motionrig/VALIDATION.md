# MotionRig validation protocol

The primary post-training comparison uses the frozen Glimmer base and the step-441 Halo SFT adapter with identical images, prompts, sampling, mesh topology and verifier. Run from this checkout in the Halo Blackwell 1.3.0 image.

```bash
bash projects/motionrig/eval_pair.sh janekm/motionrig-video-eval-v2 janekm/motionrig-glimmer-30b-sft /tmp/motionrig
```

Use every video for every seed (42, 43, 44). The test split contains one video per held-out character. The first 24 are the original video tasks with corrected geometry. The additional 24 are rendered from the existing held-out text and repair targets on the remaining characters. Report both groups separately. The latter group is new to the video solver, although the characters appeared in earlier multitask evaluation. The multitask split overlaps the video split. The input extractor ignores assistant messages. Raw predictions retain the seed and ID.

## Independent surface checks

The primary metric is the existing video composite on all rows. It measures rig, motion and physics before refinement. As a separate check, use the full rest mesh and only the model output and synchronized filmstrip to refine the skeleton, skin and motion. Run the same solver for both models. Report malformed outputs and compare on paired successes. Check rest, the rigid proposal, pose-only, joint fit, a weight pass on pose-only and a weight pass on joint fit. The weight pass minimizes edge stretch over the entire recovered trajectory with a tether to the initial positions. The rig and weights are shared across frames. Ground-truth joints and skin are only used to score after fitting.

Report mean surface distance and interframe displacement error as fractions of mesh height, area weighted over vertices. Also report travel to expose freezing, and mean per-character 95th percentile absolute relative edge-length change to expose tearing. Check against the PIS implementation with the same pose-only tracks, four influences and original upstream iteration count. A lower strain alone can result from suppressing motion. Report tradeoffs and avoid ranking methods by a composite designed after seeing the results.

The earlier correspondence experiment has stronger inputs. It estimates one skin using posed 3D vertices from another clip on the same character, then tests on a different action with supplied motion. Its pivot ablation uses synthetic perturbations. It cannot establish video-only accuracy.
