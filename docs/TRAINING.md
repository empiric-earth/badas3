# Training and fine-tuning BADAS-3.0

`badas3.training` is a plain-torch training module for the four heads and the
stitcher of `BADAS3Model`. It ports the recipes that produced the shipped weights
(references listed at the end) onto the Hugging Face model, so a fine-tuned result
saves with `save_pretrained` and loads with `BADAS3Model.from_pretrained`.

```bash
python -m badas3.training trajectory  --config cfg.yaml            # two-phase trajectory fine-tune
python -m badas3.training cache       --config cfg.yaml            # frozen-backbone pooled-feature cache
python -m badas3.training pose_speed  --config cfg.yaml            # pose + speed heads on the cache
python -m badas3.training risk        --config cfg.yaml            # risk head (optionally + backbone)
python -m badas3.training stitcher    --config cfg.yaml            # trajectory-assembly stitcher
python -m badas3.training build_nexar_risk  --config cfg.yaml      # public risk windows (Nexar Collision Prediction)
python -m badas3.training build_physicalai  --config cfg.yaml      # public V3 windows (NVIDIA PhysicalAI-AV)
python -m badas3.training extract_stitcher  --config cfg.yaml      # stitcher npz from long videos + GT tracks
python -m badas3.training <task> --config cfg.yaml --set trajectory.lr_head=1e-5 --dump   # resolve and print
```

Every field of `TrainConfig` (badas3/training/configs.py) can be set in the YAML or
with `--set a.b=value`. `model` is a Hugging Face id or a local directory; leave it
empty for a random initialisation (`backbone_num_hidden_layers` shrinks the backbone
for tests). Each run writes `config.yaml`, `history.json`, light per-head checkpoints
and one or more `save_pretrained` directories (`best/`, `last/`, `release/`).

## First fine-tune in about five minutes

The risk head on 30 public Nexar Collision Prediction videos (15 positive, 15 negative, about 500 MB instead of the
split's 25.5 GB), 60 steps with the backbone frozen, on one GPU (`pip install -e ".[train]"`):

```bash
python -m badas3.training build_nexar_risk --out-dir runs/quick --set nexar_collision.limit=30
python -m badas3.training risk --model empiricearth/badas-3.0 --out-dir runs/quick_ft \
    --set risk.windows_csv=runs/quick/nexar_risk_windows/windows.csv \
    --set risk.clips_dir=runs/quick/nexar_risk_windows/clips \
    --set risk.lam_distill=0 --set risk.steps=60 --set risk.val_every=30 --set risk.val_frac_groups=0.2
python -c "from badas3 import BADAS3Model; m = BADAS3Model.from_pretrained('runs/quick_ft/release'); print(m.config.lineage['finetune']['task'])"
python -m badas3 run "$(ls runs/quick/nexar_collision_prediction/train/positive/*.mp4 | head -1)" \
    --model runs/quick_ft/release --out runs/quick_ft/clip.badas3.jsonl
```

`nexar_collision.limit` downloads and cuts only that many videos (`limit` unset: the whole `train/` split, about
25.5 GB, and a build of a few hours). `runs/quick_ft/release/` is a complete four-head model: every `from_pretrained`
path takes it (`--model` of `python -m badas3 run` and of `python -m badas3.eval`), and only the risk head differs
from the base. Section 7.1 is the full-size recipe.

## 1. The input contract, shared by every head

16 RGB frames at 8 Hz, end-anchored (the last frame is "now"), each frame squashed to
256x256 with cv2 INTER_AREA, ImageNet mean/std; tensor (B, 3, 16, 256, 256). The
dataset classes reuse `BADAS3VideoProcessor.normalize_np` and refuse clips that are not
16x256x256. Clips are written by the builders with `write_clip_mp4` at 8 fps.

## 2. Labels

### 2.1 Trajectory head (`train_trajectory`)

Source rows: a V3 manifest (parquet). Pose arrays are (x, y, z, qx, qy, qz, qw), quaternion
xyzw, 10 Hz, expressed in the SE(3) frame of the OLDEST present pose (present[0] is the
identity; the dataset asserts it). Verified against `representations.py` of the reference
repo by `tests/test_training_targets.py`.

| label | how computed | units | frame | source dataset | where in the manifest |
|---|---|---|---|---|---|
| `gt_xy_future` (64, 2) | `repr_B_agent_xy(present, future)[20:84]`: world xy minus present[-1] xy, rotated by minus the anchor yaw | m | anchor frame, x forward, y left, t = 0.1 .. 6.4 s | PhysicalAI-AV egomotion, Nexar SfM tracks | `present_pose_ego`, `future_pose_ego` |
| `target_ak` (64, 2) | "Es": Tikhonov-smooth xy (lambda 5), speed and heading; a = d/dt speed, kappa = yaw rate / max(speed, 0.5) clipped to +-0.5; a clipped to +-5 | m/s^2, 1/m | anchor frame, future grid | same | same |
| `v0` () | norm(present[-1] xy minus present[-2] xy) / 0.1 | m/s | scalar | same | `present_pose_ego` |
| `past_pose_ego` (20, 7) | `repr_G_se3(present, future)[:20]`: (x, y, z, roll, pitch, sin yaw, cos yaw) relative to present[-1]; roll/pitch/yaw from the relative quaternion conj(q_anchor) * q | m, rad | anchor frame, t = -1.9 .. 0 s (row 19 = zeros, cos yaw 1) | same | `present_pose_ego` |
| `weight` (64,) | ones (target set "V2": future only) | | | | |

Loss (`losses.anchored_multimodal_loss`, faithful port of `anchored_multimodal_loss` in xy mode): every mode's
(a, kappa) is integrated with the unicycle from (0, 0, 0, v0) (state advances, then takes the current
control; no floor on the speed: the model's output decode, `integrate_forward_stopping`, holds the speed at zero once it reaches zero from 3.10.0, while training and the K-way selector keep the unclamped roll-out), per-step Huber with beta 1.0 m against `gt_xy_future` gives a per-mode error; the best mode's
Huber (mean over steps, weighted) is the regression term; cross-entropy of the mode logits against the
best mode's index, weighted 0.5, is the classifier term. `distill_temp` switches the classifier to KL against
softmax(-err / temp). The anchors buffer (6, 64, 2) travels with the model; `targets.compute_xy_anchors`
re-derives anchors by k-means on xy roll-outs for a new domain.

History input: the head receives `past_pose_ego` and, during training, a per-sample 50 percent replacement
of the projected history by the learned null block (`TrajectoryTrainable`), so the same weights serve
video-only and video + history inference. The shipped `TrajectoryHead` has no dropout path, so this
forward is duplicated in the trainer and must be kept in sync by hand.

### 2.2 Speed head (`train_pose_speed`, heads = speed)

| label | how computed | units | frame | source dataset | where |
|---|---|---|---|---|---|
| speed target | log(v0 + 0.1) with v0 as above | log m/s | scalar | any V3 manifest | `present_pose_ego` (cached in `v0.npy`) |

Loss: Huber(head(pooled tokens), log(v0 + 0.1)). Inference: speed = exp(out) - 0.1, clamped at 0.

### 2.3 Pose head (`train_pose_speed`, heads = pose)

| label | how computed | units | frame | source dataset | where |
|---|---|---|---|---|---|
| `past_xy` (20, 2) | first two columns of `past_pose_ego` | m | anchor frame, t = -1.9 .. 0 s, row 19 = (0, 0) | any V3 manifest | `present_pose_ego` (cached in `past_xy.npy`) |

Loss: the head emits degree-1 (a, kappa) coefficients sampled on 19 steps; `integrate_backward` rolls the
unicycle backward from (0, 0, 0, v0) with speed clamped at 0; Huber(xy, `past_xy`). Trained with the
SENSOR v0 from the manifest (as the reference did); inference substitutes the speed head.

### 2.4 Risk head (`train_risk`)

| label | how computed | units | frame | source dataset | where |
|---|---|---|---|---|---|
| `target` | 1 if a collision or near-miss is imminent in the window, else 0 | 0/1 | per 2 s window | Nexar Collision Prediction (public); Nexar relabel corpus (internal) | `windows.csv` column `target` |
| `soft` | teacher probability (badas-2.0 in the shipped run), matched by `wid` | [0, 1] | per window | teacher json files `{wid: prob}` | `--set risk.teacher_glob=...`; without a teacher soft = hard |
| `ok` | 1 if the clip decoded, else 0 (masks the row, keeps batch shapes static) | 0/1 | | | computed |

Loss: `(1 - lam) BCE(logit, hard) + lam BCE(logit, soft)`, both weighted by `ok`. Split by SOURCE VIDEO
(`src`, default `wid.rsplit("_win", 1)[0]`): adjacent windows of one video are near duplicates. Warm-start
from the loaded model's head is the default; `risk.warm_start=false` re-initialises it.

Public label rule (`data/nexar_collision.py`), end-anchored windows, anchor = window end:

| case | label |
|---|---|
| positive video, 0 <= event - anchor <= `horizon_s` (default 1.5 s) | 1 |
| positive video, event - anchor > `negative_gap_s` (default 5 s) | 0 |
| positive video, `horizon_s` < event - anchor <= `negative_gap_s` | skipped (ambiguous band) |
| positive video, anchor > event | skipped (the event is already visible) |
| negative video, any anchor | 0 |

1.5 s is the longest time-to-accident the challenge test set scores (0.5 / 1.0 / 1.5 s).
`event_column=time_of_alert` labels relative to the alert instant instead (mean 1.6 s earlier).
Window ids are `{pos|neg}_{video stem}_win{k:03d}`; the split unit is the video.

### 2.5 Stitcher (`train_stitcher`)

| label | how computed | units | frame | source dataset | where |
|---|---|---|---|---|---|
| GT heading `gh` (T,) | interpolate the GT xy track on the sample's 10 Hz grid; heading = atan2(dy, dx), undefined below 0.5 m/s (forward-filled), unwrapped | rad | ground frame, CCW positive | PhysicalAI-AV egomotion, Nexar / AV2 tracks | npz `gt`, `gt_t` |
| GT position `gxy` (T, 2) | same interpolation, then rotated into the roll-out's initial heading | m | initial-heading frame | same | same |
| GT climb rate `gcz` (T,) | d/dt of interpolated z (zero when the track has no z) | m/s | | same | npz `gt` column 2 |
| inputs per window | pooled tokens (128 x 1408), pose-head (a, kappa) (2 x 19), v0, seconds since the previous window | | | model outputs | npz `feats`, `ak`, `v0`, `anchor_t` |

Loss (port of `stitcher_train.py` defaults): wrapped cumulative-yaw Huber (delta 0.1) at 0.5 / 1 / 2 / 4 / 8 s
with 5x weight on samples turning more than 10 degrees, 0.3 x Huber on the SE(2) roll-out position,
0.05 x sigma NLL, 0.01 x residual L2, 0.3 x Huber on climb rate where z exists. Fusion of overlapping
windows by inverse variance and the 0.5 m/s standstill gate are the shipped assembly's. GT y sign: badas3
is forward-left; a forward-right corpus needs `stitcher.gt_y_sign=-1`.

## 3. The two-phase trajectory recipe (shipped weights)

The trajectory head and backbone of the release are `badas-3.0-exp002`, produced by `train_from_config`
(reference 1) continuing the trajectory champion `T5_ppopt_mix50` (= exp001) under `PhaseB_w5soft2.yaml`:

| hyperparameter | value | config field |
|---|---|---|
| phase A (head only, backbone frozen and in eval) | 500 steps | `trajectory.head_warmup_steps` |
| phase B (backbone unfrozen, new AdamW, new schedule) | 8,500 steps (12,000 planned, resumed after a node failure) | `trajectory.full_ft_steps` |
| head learning rate | 5e-6 | `trajectory.lr_head` |
| backbone learning rate | 5e-7 | `trajectory.lr_backbone` |
| optimizer | AdamW, weight decay 1e-4 | `trajectory.weight_decay` |
| schedule | cosine to zero (champion); WSD with 10 percent decay (phase B continuation) | `trajectory.schedule`, `wsd_decay_frac` |
| batch | 4 per GPU x 8 GPUs = 32 | `data.batch_size` x world size |
| autocast | bf16 on the backbone; heads and loss in fp32 | `amp` |
| gradient clip | 1.0 (global norm over every trainable parameter) | `trajectory.grad_clip` |
| loss | xy-mode anchored loss, Huber beta 1.0 m, classifier weight 0.5 | `huber_beta_m`, `classifier_weight` |
| history | past pose fed, 50 percent null dropout | `use_past_pose`, `past_pose_drop_prob` |
| data | manifest_T2 (87,043 Nexar + 87,043 NVIDIA windows), split by uuid, chunk-99 holdout | `data.*` |
| validation | every 250 to 500 steps on 2,000 windows; early stop after 10 flat validations | `val_every`, `val_subsample`, `early_stop_patience` |

The exp002 run also carried a joint risk term (weight 5, lambda 0.9 against badas-2.0). This module
trains one head per run instead; run `trajectory` then `risk` with `risk.lr_backbone=0` to keep the
backbone the trajectory run produced. The champion's own phase A / phase B step counts and its
warm-start chain (F2 -> T2 -> T5) are recorded in Nexar's internal training repository, not in this checkout.

Validation here reports oracle minADE (best of K by full-horizon L2), top-1 ADE and minFDE over
6.4 s; the reference selected checkpoints on an L1-picked best mode, which differs slightly.

## 4. Pose and speed heads (shipped weights)

`train_heads_cached.py` (reference 2), on the exp002 backbone's cached 128-token features:
AdamW lr 3e-4, weight decay 1e-4, 8 epochs, batch 24, Huber losses as above, pose degree 1 and trunk
depth 3, speed depth 3 (the sweep winners). Steps here: `cache` (encoder + pool once, float16 memmap),
then `pose_speed`. A cache is resumable (`done.npy`). The speed head is evaluated by median relative
error, the pose head by mean track error and speed-jitter RMS.

## 5. Risk head (shipped weights)

`risk_task.py` (reference 3) inside the joint run, then the exp003 dense-snapshot continuation:
risk head lr 1e-4, weight decay 1e-4, batch 4 per GPU, lambda 1.0 against badas-2.0 soft scores,
6,000 steps with the backbone and trajectory head at learning rate 0, snapshot every 250 steps, step
4,500 selected. Reproduce with `risk` and `lr_backbone=0`. Joint backbone training needs gradient
checkpointing on the encoder in the reference; this port does not enable it, so keep `batch_size` at 4
per 80 GB GPU when `lr_backbone > 0`.

## 6. Stitcher (shipped weights)

`stitcher_train.py` (reference 4), variant c2, width 256, 3 layers, S = 8, trained on Nexar + NVIDIA
long clips only (checkpoint `stitcher_c2_s3_s41a`, EMA). AdamW lr 3e-4, weight decay 1e-4, batch 16,
8 epochs, cosine with 2 percent warmup and a 5 percent floor. The reference driver takes many
environment flags; the exact flag set of the shipped run is not recorded in this checkout, so the port
exposes them as `StitcherConfig` fields with the script defaults (the speed factor 1.077 of the reference
roll-out is exposed as `speed_factor`, default 1.0 here).

## 7. Public-data recipes

### 7.1 Risk on Nexar Collision Prediction

```yaml
task: build_nexar_risk
out_dir: runs/nexar_risk
nexar_collision: {root: null, horizon_s: 1.5, negative_gap_s: 5.0, stride_s: 0.5, negative_stride_s: 1.0, limit: null}
```
`root: null` downloads the `train/` split (1,500 videos, about 25.5 GB) with `huggingface_hub`; `limit: N` takes the
first N videos, half positive, and downloads only those. Then:
```yaml
task: risk
model: empiricearth/badas-3.0
out_dir: runs/nexar_risk_ft
risk: {windows_csv: runs/nexar_risk/nexar_risk_windows/windows.csv, clips_dir: runs/nexar_risk/nexar_risk_windows/clips,
       lam_distill: 0.0, lr_head: 1.0e-4, lr_backbone: 0.0, batch_size: 8, steps: 6000, val_frac_groups: 0.05}
```
There is no public teacher, so `lam_distill: 0` (hard labels only). Positive windows are about 4 per
positive video at 0.5 s stride; the `negative_stride_s` knob controls the class balance.

### 7.2 Trajectory, pose and speed on NVIDIA PhysicalAI-AV

```yaml
task: build_physicalai
out_dir: runs/pai
physicalai: {root: null, hf_chunks: [0, 1], window_stride_s: 1.0, first_anchor_s: 2.0}
```
Downloads the front-wide camera and egomotion zips of the listed chunks and cuts 12 windows per 20 s
clip (anchors 2 .. 13 s) into a V3 manifest, exactly the nvidia-744 grid. Checked on 2 real clips:
present[0] identity, anchor speeds 14 to 21 m/s, future path length within 3 percent of v0 x 6.4 s.
Then `trajectory` on that manifest, `cache` and `pose_speed` for the two small heads.

### 7.3 Stitcher on any long video with a GT track

`extract_stitcher` runs the model at 8 Hz over each mp4 (window every 0.5 s) and writes the npz beside
a GT track given as an egomotion parquet (timestamp, x, y, z) or an npz (gt, gt_t). Then `stitcher`.

## 8. Fine-tuning one head without touching the others

Every trainer freezes the whole model first and re-enables only the parameters of its head (plus the
encoder when the recipe asks for it). The saved release therefore differs from the base model only in
that head, and `config.lineage["finetune"]` records task, base model and resolved config. A task lead
needs:

1. a base model: `model: empiricearth/badas-3.0` (or a local `save_pretrained` directory);
2. the data of that head (section 2), on the shared input contract (section 1);
3. the head's config section; the other sections are ignored;
4. one GPU for `pose_speed`, `risk` with a frozen backbone and `stitcher`; several for `trajectory`
   (`torchrun --nproc_per_node=N` with `ddp.enabled: true`).

The smoke test `tests/test_training_smoke.py` runs every trainer for a few steps on a synthetic manifest
and reloads each release with `from_pretrained`; `tests/test_training_targets.py` checks label parity
against the reference implementation.

## References (verbatim sources, not shipped)

1. internal `badas_autonomy/training/trainer.py` (train_from_config) and
   `core/models/heads/anchored.py` (anchored_multimodal_loss), `core/data/representations.py`, `core/data/dataset.py`
2. `badas_autonomy/training/tools/train_heads_cached.py`, `compact_cache.py`
3. `badas_autonomy/training/risk_task.py`, `core/configs/experiment.py` (RiskTaskConfig), `badas3_exp002/PhaseB_w5soft2.yaml`
4. `ego_bench/stitcher_train.py`, `stitcher_extract.py`, `badas3_exp005/stitcher_reference.py`
5. internal scripts, not published: `recut_gold644_t51.py` (pose resampling, oldest-frame convention),
   `extract_physicalai_744.py` (hub zip layout), `ego_bench/windows.py`
