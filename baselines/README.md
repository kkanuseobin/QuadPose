# Baselines

Settings used to retrain the compared methods on the synthetic Go2 set. All methods use the scenes of `configs/go2_full_splits.json`: 42,523 training, 7,275 validation, and 6,099 test frames.

This folder does not contain code of the baselines. Get it from the original repositories and follow their licenses. Each one needs a data loader that reads our annotation format (see the main README).

| Method | Repository | Network | Training |
|---|---|---|---|
| DREAM | https://github.com/NVlabs/DREAM | `dream_vgg_f` | 100 epochs, batch size 128, learning rate 1.5e-4 |
| SGTAPose | https://github.com/Nimolty/SGTAPose | `dlapawdl3new_34` | 20 epochs, batch size 12 |
| RoboPEPP | https://github.com/raktimgg/RoboPEPP | default | 200 epochs |

Options of SGTAPose, for training and testing:

```
--pre_hm --same_aug --hm_disturb 0.75 --lost_disturb 0.2 --fp_disturb 0.1 --arch dlapawdl3new_34 --phase PlanA_win
```

SGTAPose learns from pairs of consecutive frames. Number the frames of each scene 0, 1, 2, ... so that consecutive frames differ by one. We do not use its optional pose refinement (`--rf`).

## Input at test time

| Method | Image | Joint angles |
|---|---|---|
| QuadPose, RoboPEPP | Crop of the ground-truth box | Predicted |
| DREAM, SGTAPose | Full image | Ground truth, used for PnP |

All methods are scored on the same frames with the metrics of `quadpose/metrics.py`. Missed keypoints and unsolved frames count as failures.
