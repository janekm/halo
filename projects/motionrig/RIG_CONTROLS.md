# Rig and motion controls

[Primary validation](VALIDATION.md) compares the base and Halo adapter before any fitting. The auxiliary experiments here separate skeleton proposal quality, the usefulness of the proposed motion, and the effect of optimizing a skin over time. All intervals are paired bootstrap intervals over characters, averaging seeds or actions within character first. The additional studies use several of the same meshes, so their results cannot be pooled as independent trials.

## Full geometry on four tasks

The [RTX PRO 6000 run](artifacts/multitask96.json) used the corrected triangles on 96 tasks, 24 per task and seeds 42, 43 and 44. Each model has 288 score records. Raw completions were retained for the first seed only. All 96 first-seed log scores match the corresponding score records. The characters also appear in the primary video evaluation.

| Task | Base | Halo SFT | Paired score difference, 95% interval |
| --- | ---: | ---: | ---: |
| Static skeleton | 55.81 | 57.73 | +1.93 [−1.97, +5.25] |
| Text to animation | 50.77 | 46.23 | −4.54 [−8.73, −0.53] |
| Video to animation | 46.51 | 57.58 | +11.07 [+7.70, +14.21] |
| Repair an existing answer | 59.34 | 86.50 | +27.16 [+19.38, +34.89] |
| Overall | 53.11 | 62.01 | +8.90 [+5.23, +12.61] |

The repair prompt includes a corrupted proposal. That task accounts for much of the increase. The decline on text is a concrete regression. Static improvement remains uncertain.

## Can the model help an independent rig generator?

The [SkinTokens implementation](https://github.com/VAST-AI-Research/SkinTokens/tree/273b691d35989d71cd17ff2895fdc735097b92d1) generated fresh skeletons and weights from triangle positions and indices. We call this baseline TokenRig. The generator received no skin, skeleton, labels or animation. It did substantially better on bind geometry. Mean normalized joint Chamfer distance was 2.83% for TokenRig and 9.70% for the adapter on all 144 proposals. Bone distance sampled at five positions per segment was 2.17% and 8.33%. The base had 143 usable proposals and one failure.

We transferred motions between unrelated skeletons by sampling 128 rest vertices and fitting to their trajectories **predicted by the language model**. No captured 3D positions enter this experiment. Starting from identity rotations, the base proposal or the SFT proposal, the same solver then uses the front and side filmstrip. An invalid proposal starts from identity. For every character and seed, all starts share exactly one exported specialist rig. The following are [per-run measurements](artifacts/specialist/video.jsonl) and [paired effects](artifacts/specialist/paired.json). Surface error and travel are percentages of height. Strain is the mean of each run's 95th percentile absolute relative edge-length change.

| Start and fit | Surface error | Strain | Travel |
| --- | ---: | ---: | ---: |
| Identity, pose only | 13.28 | 16.39 | 9.94 |
| Identity, joint and skin fit | 12.98 | 8.86 | 10.13 |
| Base, joint and skin fit | 13.08 | 9.03 | 10.36 |
| SFT, pose only | 10.69 | 19.33 | 10.66 |
| SFT, joint and skin fit | 10.57 | 9.66 | 10.46 |

On the SFT start, fitting the rig and skin reduced strain on all 48 characters. The paired change was −9.67 percentage points [−11.31, −8.19]. Surface error changed by −0.12 points [−0.32, +0.09] and travel by −0.20 [−0.44, +0.02]. Bind joint distance worsened from 2.83% to 3.80%. The image objective can trade pivot accuracy for fit.

Using the SFT start instead of identity in the full solver helped surface error on 25 of 48 characters. The mean difference of −2.41 points [−6.68, +0.23] is sensitive to one extreme failure. The median paired difference was −0.032 points. This experiment supports a deformation benefit from optimizing the rig and skin. It leaves the added value of the learned motion prior uncertain on this specialist.

### Reproducibility of the specialist

The [export audit](artifacts/specialist/export.json) covers both complete attempt sets. Upstream export yielded 122 files, 12 connection failures on small meshes and 10 further runtime failures. The pinned Blender parser asks to remove 990 vertex group entries even if fewer vertices exist. We bounded that range to the mesh size in an independent copy, then regenerated the entire set once. All 144 files passed bidirectional geometry checks and skin import. The guard changes export only. Regeneration remains stochastic despite seeds set in the inference process. Only 80 of the 122 common successes shared parent arrays and none matched exactly across parents, pivots, indices and weights. Reuse the saved GLBs within every paired comparison. The audit includes both file hashes.

## Do corrections survive a change of action?

[Microsoft Rocketbox](https://huggingface.co/datasets/codepawl/rocketbox-motions-glb/tree/68ac3d12356eb5708b5ba0025d70bf364bcc060c) supplies native animation and bind geometry. See [source clips and hashes](artifacts/capture/sources.json), [development results](artifacts/capture/development.json), [frozen protocol](artifacts/capture/protocol.json) and [per-action measurements](artifacts/capture/holdout.json). The four development characters are separate from the eight reserved characters. Clip selection uses metadata only. The same character appears in its own calibration and transfer clips.

This is sparse 3D capture. We supply 128 corresponding surface markers selected by geometry, including on the new motions. TokenRig receives only a bare mesh. Fitting gets the rest geometry and marker locations. Reference bones and the other surface points are confined to observation generation and scoring. The solver fits world rotations with a damped Gauss–Newton step and solves translation by centering. It estimates shared pivots on nine frames per calibration clip and checks the resulting skin on eight interleaved frames per clip with 32 markers withheld. A rejected calibration retains the original rig. The skin and pivots are then frozen. All variants fit only poses on three previously unseen actions of 33 frames each.

| Calibration | Untracked error | Untracked displacement error | Strain | Travel |
| --- | ---: | ---: | ---: | ---: |
| TokenRig | 0.442 | 0.131 | 43.09 | 2.342 |
| PIS on original positions | 1.082 | 0.355 | 85.67 | 2.411 |
| PIS on shared positions | 1.075 | 0.346 | 99.70 | 2.397 |
| Distance filter alone | 0.395 | 0.107 | 19.72 | 2.335 |
| Motion-aware influence filter | 0.395 | 0.107 | 19.74 | 2.335 |
| Filter and pivot calibration | 0.339 | 0.099 | 19.94 | 2.339 |
| Plus unrestricted weight fit | 0.429 | 0.119 | 10.20 | 2.335 |
| Bounded weight fit and acceptance check | 0.384 | 0.120 | 33.83 | 2.346 |

Untracked errors exclude every marker and exact duplicate of a marker. Each vertex contributes according to its incident rest area. Relative to TokenRig, the bounded method reduced untracked error by 13.2% and strain by 21.5%. The paired changes in percentage points were −0.058 [−0.091, −0.029] and −9.25 [−14.43, −4.88]. Seven actors improved on both. The check rejected the eighth, preserving a severely distorted result. The simpler pivot calibration has the best untracked accuracy. The unrestricted skin has the lowest strain. The influence filter alone gives nearly the same result with or without motion. Lower strain can erase intended movement, and a static error can survive a conservative acceptance check.

## Reproduction

Use the pinned inputs and raw completions in [validation](VALIDATION.md). The optional utilities need SciPy and pygltflib 1.16.5. For sparse capture use the PIS revision and Python path specified there. The model scoring command in the manifest has no dependency on the external rigging environments.

Generate rest-only inputs in the MotionRig environment. Here `p` is an absolute scratch path outside the checkout.

```bash
p=/tmp/motionrig
python -m projects.motionrig.bare_mesh --meshes "$p/meshes" --output "$p/bare"
python -m projects.motionrig.rocketbox --output "$p/rocket"
```

In a separate SkinTokens environment follow the pinned repository setup. The run used Python 3.11, torch 2.7.1+cu128, flash-attn 2.8.3, Blender Python 4.3.0, transformers 4.57.6 and NumPy 1.26.4. Use VAST-AI/SkinTokens weights at revision `79736cad0fd84de384d5eede659b4ebd24effe33` and Qwen/Qwen3-0.6B tokenizer files at `c1899de289a04d12100db370d81485cdf75e47ca`. Set `entry` to the absolute MotionRig checkout path. Run from the independent SkinTokens checkout with its own model files. Use a disposable copy for the export guard.

```bash
export PYTHONPATH="$PWD"
python "$entry/projects/motionrig/run_tokenrig.py" --input "$p/rocket/bare" --output "$p/rocket-rigs" --seeds 42
python "$entry/projects/motionrig/run_tokenrig.py" --input "$p/bare" --output "$p/original-rigs"
python "$entry/projects/motionrig/prepare_tokenrig.py" "$PWD"
python "$entry/projects/motionrig/run_tokenrig.py" --input "$p/bare" --output "$p/rigs"
```

Back in the MotionRig environment run the matched controls. Use one RTX PRO 6000 for the specialist and video solver. The Rocketbox fitting and scoring run used CPU.

```bash
python -m projects.motionrig.specialist_video --dataset "$p/test" --meshes "$p/meshes" \
  --predictions "$p" --rigs "$p/rigs" --output "$p/video-controls" --device cuda
for group in dev holdout; do
  for stage in prepare freeze evaluate; do
    python -m projects.motionrig.capture_study --source "$p/rocket" --rigs "$p/rocket-rigs/42" \
      --output "$p/transfer" --group "$group" --stage "$stage"
  done
done
```

The full-geometry multitask control uses the multitask split in place of the video split in the same paired evaluator. Run `python -m projects.motionrig.multitask_report --models "$p/multitask-results" --output "$p/multitask96.json"` on its two score files and completion logs.

Rocketbox credit goes to Microsoft Rocketbox Avatar Library, copyright 2020 Microsoft, and Gonzalez-Franco et al., [The Rocketbox library and the utility of freely available rigged avatars](https://doi.org/10.3389/frvir.2020.561558). The preparation script retrieves the dataset license alongside the clips.
