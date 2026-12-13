# MotionRig

**Track** `ft-meta` · **Model** `meta-models/Muse-Glimmer-30B` · **Best-use tracks** Modal and [Lovable](https://ren-motion-gallery.lovable.app/)
Team lead: @janekm
Public branch: [`janekm/halo:work`](https://github.com/janekm/halo/tree/work) · [MotionRig](https://huggingface.co/spaces/janekm/MotionRig) · [X](https://x.com/janekm/status/2132235754944233698)

## What changed

We trained a LoRA adapter with Halo on two B200s. Given rest views and a synchronized front and side filmstrip, the model proposes a skeleton, stiffness and keyframes together. A separate solver fits shared pivots, joint rotations and skin weights against the observed motion. It ties weights across mesh seams and exports a skinned GLB.

## Result

Over 48 characters and seeds 42, 43 and 44 on one B200, the mean video composite rose from 47.57842148017183 to 55.65484669522925. The physics component accounted for most of the gain. The adapter produced fewer frozen sequences but more invalid skeletons. The paired comparison after fitting also found lower mean surface error.

## Reproduction

Run in the Halo Blackwell image from the competition checkout. The model score is computed before the solver. [Validation](../projects/motionrig/VALIDATION.md) describes the motion controls and data preparation.

```bash
bash projects/motionrig/eval_pair.sh janekm/motionrig-video-eval-v2 janekm/motionrig-glimmer-30b-sft /tmp/motionrig
```

## Prior work and limits

This submission builds on Meta Muse Glimmer and uses Seed3D Articulation-XL2.0, CodePawl 100STYLE, and motions from CMU and Parkour, with data augmentations credited to video2rig-mac. Our evaluations and rig comparisons include [TokenRig](../projects/motionrig/RIG_CONTROLS.md), Rocketbox, RigNet, Quaternius, and [Pose-Interpolation Smoothness (PIS)](../projects/motionrig/RIGNET.md). We distinguish experiments that supply extra synthetic rest-coordinate colours from a separate followup that uses [OpenCV](../projects/motionrig/MATTE.md) to track plain grey film without colour cues. For the staged performances, we combine pi-H3 video references with offline MuJoCo correction.

Evaluation uses synthetic calibrated views and shared procedural motion families without claiming general SoTA. Earlier text-only scores declined, and fine-tuning worsened raw surface error versus the base model on a [separate Quaternius action set](../projects/motionrig/VALIDATION.md#external-quaternius-check-for-halo-glimmer-30b-and-sft-441). Separate controls with supplied artist skeletons differ from [learned TokenRig proposal refinements](../projects/motionrig/RIG_PRIOR.md) that helped RigNet but hurt Quaternius joint placement.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @janekm, 2026-12-05
