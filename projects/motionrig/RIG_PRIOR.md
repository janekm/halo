# Graph Correction of TokenRig Skeletons on RigNet and Quaternius

## Pipeline and training arms

Separate from the Halo LoRA score, this test starts from a bare RigNet mesh at inference. Seed 42 TokenRig with default voxel postprocessing predicts a skeleton and weights, then a graph corrector adjusts branch retention, joint locations, and four skin weights. Training uses 764 usable RigNet identities of 768 (two generation, two import failures), three seeds per type. Static transfers artist joints and skin, motion fits positions from synthetic rotations, mixed learns both, and composed takes static ensemble keep probabilities with motion ensemble pivot and skin changes.

[TokenRig](RIG_CONTROLS.md) · [Configuration](rig_prior.yaml) · [Training](train_prior.py) · [Training records](artifacts/rignet/prior/models/training.jsonl) · [Targets](artifacts/rignet/prior/targets.jsonl)

## Frozen selection and scoring

On 95/96 validation pairs, 180 settings across four arms were chosen by weighted held surface, joint, bone, and velocity error ratios (50/25/15/10%) within 95–105% reference travel, then frozen before posing. Scoring fits a common solver to up to 64 synthetic 3D surface tracks, weights unseen vertices by incident area, and normalizes distances by longest rest box side. Predeclared raw checks require paired mean 95% bootstrap upper bounds below zero for surface and joint error, mean bone distance no worse, and 95–105% retention, crediting motion only if its surface bound against learned static is below zero.

[Protocol](artifacts/rignet/prior/protocol.json) · [Selection](artifacts/rignet/prior/validation/selection.json) · [All settings](artifacts/rignet/prior/validation/records.jsonl) · [Code](prior_study.py)

## Held-out and official RigNet

On 256 unseen RigNet cases (254 pairs, seed 42), both raw checks pass, cutting surface error from 0.9330% to 0.8945% and joint error from 4.0821% to 3.6635% at 99.65% travel, and still pass using the same rigid fallback for one import and one generation failure. Learned static reaches 0.8949% and 3.5646%, establishing no motion advantage. Separately, 269/270 official test mesh pairs (one import failure) replicate raw gains from 0.6037% to 0.5584% versus 0.5574% static, though official and development data were studied before.

[Held-out RigNet](artifacts/rignet/prior/unseen/summary.json) · [All scores](artifacts/rignet/prior/unseen/scores.jsonl) · [Official RigNet](artifacts/rignet/prior/test/summary.json) · [Repeat protocol](artifacts/rignet/prior/prior-repeat-protocol.json)

## External transfer does not pass

External transfer of the frozen rule does not pass on 24 Quaternius characters (two native actions each, 31 sample times per action), scored with one common solver on up to 64 quantized 3D points per frame after freezing predictions. Mean surface error moves from 0.6760% to 0.6650% (paired 95% change interval -0.0418 to +0.0250 pp), while joint distance worsens from 4.6076% to 5.2403% (+0.3124 to +0.9596 pp). Surface drops from 0.3811% to 0.3270% in 12 fish from one pack but rises from 0.9709% to 1.0031% in the remaining 12. New characters with unfamiliar proportions can get misplaced joint shifts from a RigNet-tuned corrector.

[Protocol](artifacts/rignet/prior/transfer/protocol.json) · [Summary](artifacts/rignet/prior/transfer/paired/summary.json) · [All actions](artifacts/rignet/prior/transfer/paired/scores.jsonl) · [Code](prior_transfer.py)

## Reproduce

[RigNet source files](RIGNET.md#reproduce) · [TokenRig environment](RIG_CONTROLS.md) · [Run script](rig_study.sh)

```bash
TOKENRIG=/path/to/SkinTokens bash projects/motionrig/rig_study.sh /path/to/rignet /new/output
```
