# The shipped v3 cut: fingerprints

These files define "the shipped cut" of the six public sets as the HF mirror the private operator repo serves them (tag in `encoder_fingerprint.json`, now `v1.21-cvpr`, whose data tars `v1.23-cvpr`, the tag `harness/pins.json` `inputs` names, serves unchanged; the tars of gold-eval-644 and chunk99-eval-100 are unchanged since `v1.10-cvpr`, those of nuscenes, av2-sensor, av2-tbv and waymo are the lens-matched cut, `prepare --lens-match 0.60`, from `v1.20-cvpr` on), so a re-cut from upstream (level 2 of the public path; the operator's tiers B to D compare with it) has something exact to compare against. The pins a re-cut reads ship with the package, in `badas3/eval/datasets/ids/` beside the published id lists; the measurements stay here.

| file | what it holds |
|---|---|
| `ids/<set>.clips.sha256` | sha256 of every regular file in `data/v3/<set>.tar`, path as in the tar, sorted by path. `sha256sum -c` format. Clips; the two PhysicalAI tars also carry `<set>/manifest.parquet`. The four lens-matched tars hold clips only (their manifests are `data/v3/<set>.manifest.parquet`). |
| `ids/encoder_fingerprint.json` | per set, the distinct (container `encoder` tag, codec, x264 SEI string) values over its clips, with a count for each |
| `encoder_fidelity.json` | per (set, encoder) group, how far one more generation of the pinned x264, a lossless round trip and a second x264 build move the decoded frames (`recut_fidelity.py`) |

(`ids/` is `badas3/eval/datasets/ids/`.)

## Checking a tar (operator)

With the mirror's `data/v3/<set>.tar` unpacked by hand (the private repo; no public code path downloads it):

```bash
sha256sum -c <badas3 checkout>/badas3/eval/datasets/ids/nuscenes.clips.sha256
```

Every line should print `OK`. To check the downloaded tars, manifests, tables and encoder file together, run `python benchmarks/future_trajectory/recut/recut_fingerprints.py <root>/_hf/<operator-repo>/data/v3 --check`. It needs only the Python 3 standard library and exits 1 on any difference. Without `--check` it rewrites the tables and the encoder file.

## How the encoder was read

`recut_fingerprints.py` parses each mp4 in pure Python and calls no ffmpeg, so the result can't depend on the local ffmpeg build:

- the encoder tag comes from `moov/udta/meta/ilst/©too`;
- the codec comes from the `stsd` sample entry;
- the x264 string comes from the unregistered user-data SEI (payload type 5) in the first sample, with emulation-prevention bytes removed.

A raw byte scan of all 3,202 clips for `x264 - core` gives the same split. The tags also agree with `ffmpeg -i` from `imageio-ffmpeg==0.6.0` on one clip from each of the five groups below.

## Finding: four encoder builds, not one

Every clip is H.264 (`avc1`) from libx264 at `crf=23`. The builds and options differ across sets, and within gold-eval-644:

| sets | clips | container | x264 | options |
|---|---|---|---|---|
| nuscenes, av2-sensor, av2-tbv | 272, 150, 532 | `Lavf61.1.100` (FFmpeg 7.0.2, the pinned build) | core 164 r3191 4613ac3 | preset `fast` (ref=2, subme=6, trellis=1, rc_lookahead=30), threads=8 |
| waymo | 404 | `Lavf61.1.100` (FFmpeg 7.0.2, the pinned build) | core 164 r3191 4613ac3 | preset `fast`, threads=6 |
| gold-eval-644 | 473 | `Lavf61.7.100` (FFmpeg 7.1) | core 164 r3095 baee400 | preset `veryfast` (ref=1, subme=2, trellis=0, rc_lookahead=10), threads=1 |
| gold-eval-644 | 171 | `Lavf62.3.100` (FFmpeg 8.0) | core 165, no revision in the string | preset `veryfast`, threads=1 |
| chunk99-eval-100 | 1,200 | `Lavf61.7.100` (FFmpeg 7.1) | core 164 r3095 baee400 | preset `veryfast`, threads=4, sliced_threads=1, slices=4 |

The first two rows are the lens-matched cut (`v1.20-cvpr` on), encoded by the pinned binary with the x264 options of the clips it replaced (until `v1.19-cvpr`: `Lavf58.76.100`, x264 r3095 for nuscenes and AV2, r3060 for waymo, same options); a re-cut of those four sets is byte-identical ("Status per set"). The bullets below about builds that cannot be reproduced now concern the two PhysicalAI sets only. The full SEI strings are in `encoder_fingerprint.json`. The preset names come from matching the option values to x264's preset table; the SEI itself doesn't record a preset.

What this means for pinning the encoder:

- No single ffmpeg build reproduces the cut. Byte identity needs at least four builds: two FFmpeg 4.4 builds linked against different libx264 versions, an FFmpeg 7.1 build with x264 r3095, and an FFmpeg 8.0 build with an x264 core 165 that has no recorded revision.
- The thread layout is in the bitstream. x264 output depends on the thread count, so a byte-identical re-cut also has to pass the threads (and, for chunk99-eval-100, the slice settings) explicitly. The default is derived from the core count.
- `imageio-ffmpeg==0.6.0` bundles a different build per platform. The macOS arm64 wheel has FFmpeg 7.1 with x264 core 164 r3190 7ed753b, which matches gold-eval-644's 473-clip container version but not its x264 revision. The Linux x86_64 wheel has FFmpeg 7.0.2 with x264 core 164 r3191 4613ac3, which matches neither.
- The waymo pair (FFmpeg 4.4 with x264 0.163.3060) is consistent with a distro ffmpeg build. The other three aren't identified yet.

# Upstream sources

A re-cut reads public upstream files. The `ids/*.sources.tsv` files pin each one by size and sha256, so a re-cut can tell upstream drift apart from builder or encoder drift. This covers av2-sensor, av2-tbv, nuscenes, waymo, gold-eval-644 and chunk99-eval-100.

waymo pins size, crc32c, md5 and GCS generation instead of sha256: hashing it would mean downloading 73 GB of licensed data, and the GCS values are the provider's own.

The key lists come from running the internal builders of the 3.2.0 package (AV2, nuScenes) up to their `plan` stage. For all three sets, the planned window ids equal the shipped `v1.10-cvpr` manifest exactly: 150/150, 532/532, 272/272, none missing and none extra. The rebuilt poses differ from the shipped ones by at most 4.3e-14 m.

## av2-sensor, av2-tbv

Source: `s3://argoverse` (us-west-2, anonymous, CC BY-NC-SA 4.0).

`<set>.sources.tsv` has columns `set, log_id, key, bytes, sha256`, one row per S3 object the builder reads:

- `index` reads `<log>/city_SE3_egovehicle.feather` for every log in the vendored val list, including logs that produce no window;
- `cut` reads the 16 `ring_front_center` JPEGs per shipped window.

The builder reads no calibration file.

`index` also lists `<log>/sensors/cameras/ring_front_center/`, and window placement depends on that listing. `<set>.listings.tsv` pins it: `set, log_id, prefix, n_jpg, sha256_names`, where `sha256_names` is the sha256 of the sorted JPEG basenames, newline-joined, with a trailing newline.

| set | logs | windows | feathers | JPEGs | files | bytes |
|---|---|---|---|---|---|---|
| av2-sensor | 150 | 150 | 150 | 2,400 | 2,550 | 708,138,602 |
| av2-tbv | 111 | 532 | 111 | 8,512 | 8,623 | 804,394,112 |

Together that's 1.51 GB (1.41 GiB).

## nuscenes

Source: the nuScenes v1.0-trainval archives, CC BY-NC-SA 4.0 plus Motional's Terms of Use. The release names one channel (H3, decided): the anonymous Motional bucket `motional-nuscenes.s3.ap-northeast-1.amazonaws.com`, which `recut.py fetch nuscenes` uses and which the hashes cover. A nuscenes.org download is the same archives under the same terms but unverified.

Size and time: the fetch downloads 161.68 GB (the metadata archive and the nine camera-only blobs). Run 9 took about 1 h 33 min at roughly 29 MB/s, run 8 about 2 h; plan on about 2 h at 20 to 35 MB/s. The whole nuscenes re-cut, with the K-way rows, measure and gate, took 2 h 05 min in run 9.

- nuscenes.org download page. You need an account and must accept the terms first.
- Motional's public bucket on the AWS Open Data registry: `s3://motional-nuscenes/public/v1.0/` (ap-northeast-1, anonymous), also at `https://motional-nuscenes.s3.ap-northeast-1.amazonaws.com/public/v1.0/<archive>`. The registry entry is managed by Motional and links the same terms of use. The `LICENSE` inside `v1.0-trainval_meta.tgz` says "When You download or use the Datasets from the Websites or elsewhere, You are agreeing to comply with the terms".

Only the bucket copies have been hashed, so the bucket is the channel the release names. Whether the nuscenes.org downloads are byte-identical hasn't been checked.

The builder reads `v1.0-trainval/{scene,sensor,calibrated_sensor,sample,sample_data,ego_pose}.json` from the metadata archive. Its `fetch` stage streams every `*blobs*.tgz` in `blobs=DIR` and extracts the CAM_FRONT JPEGs it needs. The glob matches both the full `v1.0-trainvalNN_blobs.tgz` and the camera-only `v1.0-trainvalNN_blobs_camera.tgz` the bucket also serves. Every member the cut needs has the same bytes in both, so either set works.

| file | what it holds |
|---|---|
| `nuscenes.sources.tsv` | `set, archive, member, kind, url, bytes, sha256, md5, md5_bucket, n_clip_members`. One row per archive (`kind` = `meta`, `blobs`, `blobs_camera`), hashed over the archive bytes as served, plus one `meta_member` row per JSON the builder reads. `md5_bucket` is the bucket's own `md5.checksum` entry. `n_clip_members` counts the lines of `nuscenes.members.txt` in that archive. |
| `nuscenes.members.txt` | the 4,352 CAM_FRONT members the 272 shipped clips are made of (16 per window), in `sha256sum -c` format, relative to the builder's `frames_root` |
| `nuscenes.md5.checksum` | the bucket's `public/v1.0/md5.checksum`, copied verbatim |

| what | files | bytes |
|---|---|---|
| metadata archive | 1 | 461,678,030 |
| full blobs, all ten | 10 | 314,424,925,642 |
| full blobs that hold a needed member (all but `trainval07`) | 9 | 284,890,709,034 |
| camera-only blobs, all ten | 10 | 177,288,110,316 |
| camera-only blobs that hold a needed member | 9 | 161,222,450,385 |
| clip members | 4,352 | 647,678,872 |

The builder's `plan` also writes 271 anchor frames into `wanted_cam_front.txt`, so `fetch` extracts 4,623 JPEGs. The cut doesn't read the anchors, so they're not in `members.txt`.

**The bucket's `md5.checksum` matches none of the 21 archives above.** Every archive gunzips and untars cleanly, and the members it yields hash the same across the full and camera-only blobs. For the metadata archive, the md5 of the compressed file is `537d3954…` by two independent tools, and of the tar inside it `36f6793f…`; neither is the listed `3eee6988…`. The checksum file's date (2024-01-30 21:39 UTC) is earlier than the upload time of every archive above. So the archives' own sha256 values and the member hashes are the pin. `md5_bucket` is kept for cross-reference only.

## waymo

Source: Waymo Open Dataset Perception v2.0.1, `gs://waymo_open_dataset_v_2_0_1/validation/` (Waymo Open Dataset License Agreement, non-commercial).

Access (decision H4): the bucket isn't public. A re-cutter needs a Google account that has accepted the Waymo terms at waymo.com/open, and the operator places that account's application-default credential on the run by file. The builder calls `gcloud storage cp` with the pinned Google Cloud SDK (its state goes to a throwaway `CLOUDSDK_CONFIG` directory under `--work`, removed after the fetch, so nothing is written beside the credential) (`harness/env/python.json` → `cloudsdk`, installed under "Installing it"), taken from `RECUT_GCLOUD` or `--gcloud` as an absolute path and never from PATH. If neither is set, or the path is not an executable file, `fetch waymo` stops with a message before fetching anything. `gcloud storage` does not read the default ADC location by itself, so `recut.py fetch waymo` sets `CLOUDSDK_AUTH_CREDENTIAL_FILE_OVERRIDE` to `$HOME/.config/gcloud/application_default_credentials.json` for the child process when the variable is unset and the file exists. There is no `gsutil` fallback: it ignores that credential and runs anonymously. The licence forbids redistribution, so nothing is mirrored here or on HF: `waymo.sources.tsv` holds object metadata only.

`WaymoBuilder` (one of the internal builders of the 3.2.0 package) reads one file per segment: `validation/camera_image/<segment>.parquet`. Its `fetch` copies that file and keeps only the FRONT rows (`key.camera_name == 1`); `cut` takes the JPEGs and the per-image `[CameraImageComponent].pose` from it. Its `raw_source` string also names `camera_calibration`, but no code path opens it. `vehicle_pose` is read only by `WaymoLongBuilder` (`waymo-long`), which isn't one of the six sets.

The 404 shipped windows come from 202 segments, two each at native start frames 0 and 84. Those 202 are every segment in `validation/camera_image/`, none missing and none extra. Without a `segments=` list the builder lists that prefix and keeps names ending in `.parquet`; the prefix also holds `_metadata` (2,471,086 bytes) and a 6-byte folder placeholder, which the filter drops.

`waymo.sources.tsv` has columns `set, segment, gs_path, bytes, crc32c_hex, md5_hex, generation, updated`, one row per object. `crc32c_hex` (big-endian, 8 digits) and `md5_hex` are lowercase hex of the bytes GCS reports in base64. They're hex because a base64 checksum can contain a word the org secret scanner flags (a crc32c whose base64 form contained the substring "key" did). Read 2026-10-06 through the JSON API with object-level access; nothing was downloaded.

| what | files | bytes |
|---|---|---|
| `camera_image` parquet the 202 segments need | 202 | 73,209,820,827 (68.2 GiB) |
| largest single file | 1 | 534,375,054 |

Version check:

- No `waymo_open_dataset_v_2_0_2` or `v_2_1_0` bucket exists (both 404). v2.0.1 is the newest v2 perception release served.
- Every object under `v_2_0_1/validation/` has `metageneration` 1 and `updated` equal to its creation time. The 202 pinned files were written 2024-02-27 23:56–2024-02-28 00:01 UTC and haven't changed since.
- The 202 files are byte-identical to `waymo_open_dataset_v_2_0_0/validation/camera_image/` by md5 and size; that copy was written 2023-03-15. v2.0.1 changed nothing the builder reads for validation.

The docstring says the shipped cut read "a Nexar-internal mirror holding a FRONT-only `camera_image_front.parquet` per segment", not the public bucket. That mirror's link to these objects isn't recorded, so the pin says what a re-cut reads, not what the shipped cut read. The rebuild is the test: tiers A–C against `waymo.clips.sha256` and the shipped manifest.

Moving the data: the bucket isn't requester-pays (listing works without a billing project), so Google egress is billed to the bucket owner, not the re-cutter. Inbound to AWS is free. A rebuild moves 73.2 GB once. `recut.py` reads the parquet as served and rewrites nothing (the builder's `front_only` filter is not used), so all 202 files stay under `up/waymo` until the set finishes: the measured peak is about 73 GB of upstream (69 GB on disk with the 202 files fetched, before `verify`).

## gold-eval-644, chunk99-eval-100

Source: the HF dataset `nvidia/PhysicalAI-Autonomous-Vehicles` (gated, [NVIDIA Autonomous Vehicle Dataset License Agreement](https://huggingface.co/datasets/nvidia/PhysicalAI-Autonomous-Vehicles/blob/main/LICENSE.pdf); the token's account must accept it), pinned at revision `33f9bf447ed3bcb7d545ce13f4226f824214fafb` (`main` on 2026-10-06). Nothing of NVIDIA's is redistributed.

`<set>.sources.tsv` has columns `set, revision, path, kind, bytes, sha256, n_uuids`, one row per file:

- `clip_index.parquet` maps each uuid to its chunk;
- the `camera_front_wide_120fov` chunk zip holds each clip's mp4 and its `.timestamps.parquet`;
- the `egomotion.offline` or `egomotion` (online) label zip holds the pose label. Which one a clip needs is set by the ground-truth recipe below, and `n_uuids` counts the clips that read each file.

`sha256` is the LFS sha256 HF reports (`get_paths_info`). The 28 label zips, `clip_index.parquet` and the chunk-99 camera zip were also downloaded and hashed, and they match. The 13 gold-eval-644 camera zips were checked by metadata only.

| set | uuids | chunks | camera zips | label zips | bytes |
|---|---|---|---|---|---|
| chunk99-eval-100 | 100 | 99 | 1 (1.42 GB) | 1 offline | 1,436,541,084 |
| gold-eval-644 | 644 | 3116–3132 (13) | 13 (19.6 GB) | 13 offline (473 clips), 13 online (171 clips) | 20,133,394,990 |

The pin is stable. Every one of these files has the same bytes at `main`, `26.09`, `26.03` and `2778e29c`. The camera zips, the online label zips and `clip_index.parquet` are also unchanged at `25.10` and back to the 2025-11-29 re-release (`39a1cd3d`). The offline label first appears on 2026-03-10.

# The pinned encoder

A re-cut uses one ffmpeg: the static build bundled in the `imageio-ffmpeg==0.6.0` wheel. On Linux x86_64, the reference platform, that's `ffmpeg-linux-x86_64-v7.0.2`: FFmpeg 7.0.2 (johnvansickle.com static build, libavformat 61.1.100) with x264 core 164 r3191 4613ac3, sha256 `e7e7fb30477f717e6f55f9180a70386c62677ef8a4d4d1a5d948f4098aa3eb99`. Each platform's wheel bundles a different build (macOS arm64 has FFmpeg 7.1 with x264 r3190), so the pin is the binary's sha256, not just the wheel version. `harness/env/python.json` → `recut.ffmpeg` has the wheel and binary hashes.

The four lens-matched sets were encoded with this binary, so their re-cut is byte-identical. No public build matches the encoders of the two PhysicalAI sets, so there the pin can't make clips byte-identical, and nothing here tries to: the container tag and the SEI version string differ from the shipped clips in any case. What the pin gives is one encoder for every set, reachable without PATH.

## Installing it

On Linux x86_64, from the repo root. The commands create `py-recut/`, `venv-recut/` and `cloudsdk/` inside the checkout; `.gitignore` covers them. They work from any directory if you replace `benchmarks/future_trajectory/...` with the checkout's path.

```bash
curl -sSfL -o cpython-3.10.12+20230726-x86_64-unknown-linux-gnu-install_only.tar.gz https://github.com/astral-sh/python-build-standalone/releases/download/20230726/cpython-3.10.12%2B20230726-x86_64-unknown-linux-gnu-install_only.tar.gz
echo "a476dbca9184df9fc69fe6309cda5ebaf031d27ca9e529852437c94ec1bc43d3  cpython-3.10.12+20230726-x86_64-unknown-linux-gnu-install_only.tar.gz" | sha256sum -c -
mkdir -p py-recut && tar -xzf cpython-3.10.12+20230726-x86_64-unknown-linux-gnu-install_only.tar.gz -C py-recut
py-recut/python/bin/python3.10 -m venv venv-recut
venv-recut/bin/pip install --only-binary :all: -r benchmarks/future_trajectory/harness/env/recut-venv.lock
venv-recut/bin/pip check
export IMAGEIO_FFMPEG_EXE=$(venv-recut/bin/python -c "import imageio_ffmpeg as i; print(i.get_ffmpeg_exe())")
echo "e7e7fb30477f717e6f55f9180a70386c62677ef8a4d4d1a5d948f4098aa3eb99  $IMAGEIO_FFMPEG_EXE" | sha256sum -c -
```

The Waymo set (only) also needs the pinned Google Cloud SDK, `harness/env/python.json` → `cloudsdk`, which ships its own Python:

```bash
curl -sSfL -o google-cloud-cli-588.0.0-linux-x86_64.tar.gz https://dl.google.com/dl/cloudsdk/channels/rapid/downloads/google-cloud-cli-588.0.0-linux-x86_64.tar.gz
echo "e38ceac43022bb5a4d94d5a4a9c9c51f90f28c910b59a018ae07011e220c4412  google-cloud-cli-588.0.0-linux-x86_64.tar.gz" | sha256sum -c -
mkdir cloudsdk && tar -xzf google-cloud-cli-588.0.0-linux-x86_64.tar.gz -C cloudsdk
export RECUT_GCLOUD=$PWD/cloudsdk/google-cloud-sdk/bin/gcloud
$RECUT_GCLOUD --version | head -1    # Google Cloud SDK 588.0.0
```

- The interpreter is `harness/env/python.json` → `recut`, the same CPython 3.10.12 asset as `kway`.
- `harness/env/recut-venv.lock` has 32 packages. Each one shared with `harness/env/kway-venv.lock` has the same version there (numpy 2.2.6, opencv-python-headless 5.0.0.93, pyarrow, pandas, boto3, ijson, huggingface_hub). The only additions are imageio-ffmpeg, google-crc32c (a pure binary wheel with no dependencies, so `verify` can check the crc32c in the sources tables) and, from 3.8.0, scipy (1.15.3, the version `kway-venv.lock` pins: CubicSpline and Slerp for the t0-anchored 4cam ground truth of gold-eval-644, below). No torch: `recut.py` doesn't run `badas3/__init__.py`. `kway-venv.lock` is unchanged, so level 2 is unaffected.
- `RECUT_GCLOUD` is what `recut.py fetch waymo` reads when `--gcloud` isn't given, an absolute path to the SDK's `bin/gcloud`. The check is the same as for the ffmpeg variable: unset or not executable stops the command, and PATH is never searched. The SDK is not needed for the other five sets.
- `IMAGEIO_FFMPEG_EXE` is what `recut.py` reads when `--ffmpeg` isn't given, and it must be an absolute path. imageio-ffmpeg's own `get_ffmpeg_exe()` honours the same variable, so the line above prints the bundled binary only while the variable is unset.
- Off Linux x86_64 the wheel installs a different binary and the sha256 check fails. A re-cut there states its platform and binary in the build report and isn't the reference.

With the venv above, `recut.py fetch/verify/build --limit 10/compare` on av2-sensor gave tier A exact (10/10) and 10/10 clips decoded frame-identical to the shipped ones, with 0/10 sha256-equal.

## How far a generation of x264 moves the pixels

`benchmarks/future_trajectory/recut/recut_fidelity.py` measures this on the shipped clips, with no upstream needed. It decodes every shipped clip (3,202 clips, 51,232 frames) to rgb24 with the pinned binary and compares each frame with three re-encodes of those frames:

- **reencode**: `encode_mp4`'s command (rgb24 pipe at 8 fps, libx264 crf 23, yuv420p) at the group's preset, `threads` and slice layout read from its SEI. This is one more generation of x264 on top of the shipped one.
- **lossless**: libx264 `qp 0` in yuv420p. This is the rgb24 → yuv420p → rgb24 round trip alone.
- **cross_build**: the same `reencode` settings through a second build, FFmpeg 4.4.2 (Ubuntu 22.04's `ffmpeg`, libavformat 58.76.100, x264 core 163 r3060 5db6aa6, the build that made the waymo clips), compared with the pinned build's re-encode. This row is an explanation, not a gate, and it cannot be reproduced from pinned sources: no file in this repo pins that FFmpeg, which came from Ubuntu 22.04's package archive.

The pinned settings reproduce every group's SEI options string exactly (`options_match`). Results, from `encoder_fidelity.json`:

| set | shipped encoder | clips | frames | reencode PSNR min / p1 / median (dB) | reencode max abs | lossless PSNR min / median | lossless max abs | cross_build |
|---|---|---|---|---|---|---|---|---|
| nuscenes | Lavf61.1.100, x264 r3191, fast, threads=8 | 272 | 4,352 | 36.41 / 38.23 / 42.62 | 49 | 46.59 / 48.24 | 19 | not measured |
| av2-sensor | Lavf61.1.100, x264 r3191, fast, threads=8 | 150 | 2,400 | 35.79 / 37.54 / 42.18 | 79 | 46.23 / 48.73 | 36 | not measured |
| av2-tbv | Lavf61.1.100, x264 r3191, fast, threads=8 | 532 | 8,512 | 35.77 / 37.94 / 43.18 | 65 | 46.89 / 48.62 | 37 | not measured |
| waymo | Lavf61.1.100, x264 r3191, fast, threads=6 | 404 | 6,464 | 37.93 / 39.46 / 44.51 | 69 | 48.35 / 50.28 | 33 | not measured |
| gold-eval-644 | Lavf61.7.100, x264 r3095, veryfast, threads=1 | 473 | 7,568 | 32.84 / 35.70 / 40.11 | 80 | 44.93 / 46.04 | 33 | identical, 7,568/7,568 |
| gold-eval-644 | Lavf62.3.100, x264 core 165, veryfast, threads=1 | 171 | 2,736 | 34.92 / 36.27 / 39.95 | 63 | 44.89 / 46.06 | 22 | identical, 2,736/2,736 |
| chunk99-eval-100 | Lavf61.7.100, x264 r3095, veryfast, threads=4, slices=4 | 1,200 | 19,200 | 31.98 / 35.08 / 39.80 | 77 | 44.71 / 45.84 | 43 | identical, 19,200/19,200 |

The four lens-matched rows were re-measured on the `v1.21-cvpr` tars (2026-11-12) without `--cross`: those clips come from the pinned build itself and no FFmpeg 4.4.2 was on that host. The PhysicalAI rows re-measured the same day equal the 2026-10-06 values. The notes below were written on the earlier cut (all 51,232 frames cross-built); the cross-build finding stands on the 29,504 PhysicalAI frames still in the file.

What the numbers say:

- **The x264 build doesn't change the pixels.** Given the same input frames and settings, x264 r3060 inside FFmpeg 4.4.2 and r3191 inside FFmpeg 7.0.2 decode to identical frames, all 51,232 of them. The two revisions bracket r3095, the build behind most of the cut. Core 165 (171 gold-eval-644 clips) is outside the bracket and wasn't tested. So when a rebuilt clip decodes differently from the shipped one, the cause is almost certainly the encoder's input (JPEG decode, resize, colour conversion, or for PhysicalAI the decoder and scaler of `cut_clip_ffmpeg`), not the x264 revision. That narrows the open question in "Status per set" below.
- **One generation of x264 costs about 40 dB median and 32–35 dB at worst** on these 256×256 clips. The worst frames are in busy scenes: the three lowest clips of each group are listed in the JSON. Max abs differences reach 53–80 even then, so a max-abs rule would be noise.
- **The colour round trip alone costs about 46 dB** (min 43.9 dB, max abs up to 43). Decoded rgb24 frames don't survive another trip through yuv420p unchanged, so tier C has to compare frames decoded by one binary, as `compare` does, never frames re-converted along the way.
- **Three clips per group isn't enough to set a floor.** A first pass on the first three clips of each group put the minimum at 35.5–40.1 dB, 1.4–5.9 dB above the full-set minimum.

## Proposed tier-C rule (a proposal; R6 confirms it on full rebuilds)

Per set, for every rebuilt clip, decode the rebuilt and the shipped clip with the pinned binary and compare frame by frame:

1. **Report**, not gated: the clips and frames that decode identically, and the clips sha256-equal to `<set>.clips.sha256`. Identity is what to expect where the encoder input matches. The av2 re-cut above got 10/10 clips identical, and the full av2 builds got 148/150 and 527/532.
2. **Gate**: every frame of every clip at or above the set's PSNR floor (all three channels, 8-bit peak). The floor is the set's measured one-generation minimum, rounded down to a whole dB, minus 2 dB of headroom.

| set | measured one-generation min (dB) | proposed floor (dB) |
|---|---|---|
| nuscenes | 36.41 | 34 |
| av2-sensor | 35.79 | 33 |
| av2-tbv | 35.77 | 33 |
| waymo | 37.93 | 35 |
| gold-eval-644 | 32.84 | 30 (superseded: gated by best match, see "Acceptance") |
| chunk99-eval-100 | 31.98 | 29 |

Why one generation sets the scale: the x264 build contributes nothing (cross_build), so a rebuilt frame that differs got a slightly different input. A full extra generation of x264 is a bigger change than that on every rebuilt frame measured so far. The full av2 builds' worst differing frames, 40.2 dB (av2-sensor) and 39.0 dB (av2-tbv), sit 6–7 dB above this table's av2 minimums. R6 replaces the minimums with the rebuilt-vs-shipped distribution of each set and keeps the floor only if no rebuilt frame comes within the headroom of it. Max abs difference is reported, not gated.

# Re-cutting a set

A set is rebuilt from its pinned upstream by its dataset adapter, `badas3/eval/datasets/{av2,nuscenes,waymo,physicalai}.py`: the one code path (`python -m badas3.eval fetch|verify|prepare`, and `recut.py`, a thin wrapper that maps a set name to its adapter). An adapter imports `badas3.eval` without torch, so a re-cut needs neither torch nor a GPU. What it guarantees:

- **The windows come from the published ids.** It reads `(uuid, window_idx)` and, where the ids have them, `t0_cam_us` and `clip_frames` from `badas3/eval/datasets/ids/<set>.ids.parquet`. It never places windows itself, so it needs no vendored log or scene list, no anchor-grid rule and no gold parquet. `--ids` names another list (the operator's shipped manifest, whose poses are then compared: tier B).
- **The upstream is checked first.** `verify` compares every file with `ids/<set>.sources.tsv` by size and sha256 (waymo: size, md5 and crc32c, the provider's own values) and stops on any miss. `prepare` runs it before it cuts anything.
- **The encoder is pinned.** Clips go through the binary given with `--ffmpeg` or `IMAGEIO_FFMPEG_EXE`; the `ffmpeg` on PATH is never used, and on Linux x86_64 a binary other than the pinned one stops the build. The x264 preset, `threads`, `sliced_threads` and `slices` come from the set's SEI in `ids/encoder_fingerprint.json` (`badas3/eval/datasets/encoder.py`). Everything else is `formats.encode_mp4`'s command line: rawvideo rgb24 pipe, libx264, crf 23, yuv420p, faststart.
- **It writes a report**, `<out>/<set>/prepare_report.json`.

## Running it

```bash
export IMAGEIO_FFMPEG_EXE=<the pinned ffmpeg>   # or pass --ffmpeg; see "Installing it" above
export RECUT_GCLOUD=<the pinned SDK's bin/gcloud>   # waymo only, or --opt gcloud=...; see "Installing it" above
python -m badas3.eval fetch   av2 --raw up --set av2-sensor          # anonymous S3, the 2,550 pinned keys + 150 camera listings
python -m badas3.eval verify  av2 --raw up --set av2-sensor          # exit 1 on any missing or different file
python -m badas3.eval prepare av2 --raw up --set av2-sensor --out <bench>
python benchmarks/future_trajectory/recut/recut.py build av2-sensor --upstream up --out <bench>   # the same, by set name
python benchmarks/future_trajectory/recut/recut.py compare av2-sensor --shipped <shipped v3>/av2-sensor --rebuilt <bench>/av2-sensor --n 5   # operator
```

- The published ids carry the windows (and, for nuScenes, `t0_cam_us`, `clip_frames`) but no poses: tier A is checked exactly, tier B is written to the report as `not available (commitments deferred)` and `harness/recut_check.py` shows it as `N/A`, never as a failure. `fetch --poses-only` downloads only the pose files where a set has separate ones (av2 feathers, the nuscenes metadata archive).
- `prepare` writes `<out>/<set>/manifest.parquet`, `clips/` and `prepare_report.json`, the layout `run --root <out>` and the K-way launcher's `--bench` read (`rerun/run.sh`).
- `--poses-only` stops after tiers A and B. It verifies and reads only the pose sources (av2: feathers and listings; nuscenes: the metadata archive; PhysicalAI and waymo: everything, since the camera files carry the timestamps and poses), writes the manifest and cuts nothing. That is all level 1 needs (`harness/rescore_check.py --rebuilt <out>`).
- `--limit N` prepares only the first N ids, for smoke runs.
- `--work` sets the scratch for indices and extracted sources (default `<out>/_work`).
- Two builds from the same upstream and binary are byte-identical: all 150 av2-sensor clips and the manifest matched (`tests/test_datasets.py` checks it on a synthetic log).

Upstream layout under `--raw` (`--upstream`):

- av2: the S3 keys as-is. Also `<log>/sensors/cameras/ring_front_center.names.txt`, the camera listing: sorted JPEG basenames, newline-terminated. That's the exact form `ids/<set>.listings.tsv` hashes, and `verify` checks it like any other file. The 84-pose grid and the 16 clip frames follow from that listing.
- gold-eval-644, chunk99-eval-100: the repo paths of `ids/<set>.sources.tsv`, as `fetch` downloads them from `nvidia/PhysicalAI-Autonomous-Vehicles` at the pinned revision. The dataset is gated, so the HF token's account must have accepted its terms (H2). `prepare` extracts each clip's source mp4 into `<work>/physicalai/<set>/` and reads labels and timestamps straight from the zips.
- waymo: `validation/camera_image/<segment>.parquet`, the bucket paths without the bucket. `fetch` runs `gcloud storage cp` with the gcloud named by `RECUT_GCLOUD` (no `gsutil`, no PATH lookup), which needs a credential that has accepted the Waymo terms (H4). The parquet is read as served; nothing rewrites it to FRONT rows, so it can be checked against `ids/waymo.sources.tsv` at any time. `verify` checks crc32c with `google-crc32c` (in `harness/env/recut-venv.lock`); md5 and size are always checked, and crc32c is skipped only in an environment without that module.
- nuscenes: the archives by name. `prepare` extracts the six metadata JSONs to `meta/`, and the 4,352 members of `ids/nuscenes.members.txt` to `frames/`. It checks both against their pins before it reads them.

## The prepare report

`<out>/<set>/prepare_report.json` holds:

| key | what it holds |
|---|---|
| `ids` | path and sha256 of the id list the build read |
| `verify`, `sources_touched` | result of the upstream check, and every file read with its size and sha256 |
| `tier_a` | `(uuid, window_idx)` sets of the shipped and rebuilt manifests (missing, extra), `t0_cam_us` and `clip_frames` mismatches where the manifest has those columns, windows the adapter rejected. `exact` is true only if every list is empty. `prepare` exits 1 otherwise. |
| `tier_b` | with `--ids` naming a manifest that carries poses: per window, the max abs position difference (m) of `present_pose_ego` and `future_pose_ego` against it; its max, median and p99 over windows; the max quaternion component difference up to sign; the worst window; how many windows are bit-identical |
| `encoder` | binary name, its sha256 against the encoder pin (`encoder.FFMPEG_PIN`, equal to `harness/env/python.json` `interpreters.recut.ffmpeg.binary`; on Linux x86_64 a different binary stops `prepare` and `compare`, elsewhere `pinned` is false and the sha256 is only recorded), version line, the x264 settings passed, the SEI each written clip carries, and whether its options equal the shipped SEI's |
| `tier_c_bytes` | how many clips are sha256-equal to `ids/<set>.clips.sha256` |
| `wall_s` | wall time |

`compare` decodes rebuilt and shipped clips with the same binary and reports, per clip, the identical frames, min PSNR over the differing frames, and the max and mean abs difference, plus a `summary` over all clips compared (`--n` large compares every clip). `recut_check.py` applies the tier-C gate to that output ("Acceptance" below).

## Acceptance

`benchmarks/future_trajectory/harness/recut_check.py <rebuilt-root> --shipped <mirror dir> --rerun <kway out>` gates a re-cut, set by set: tier A exact, tier B within an epsilon, tier C above a PSNR floor, tier D within a per-row delta on the K-way cell means (minADE6 and minFDE6 at five horizons, and a separate top-1 delta on `ade1` and `ade1_base` at 6.4 s). It reads `prepare_report.json` (`<rebuilt-root>/<set>/`) and a `compare` report for tiers A to C, and the re-run ledgers against the shipped ones for tier D. Tier D's "windows with a changed base pick" counts ledger windows whose base pick differs between the shipped and the re-run row; `recut_measure.py`'s "oracle best-mode changed" and "ranked-first candidate changed" are different counts (see below). It exits 1 on any miss, and on a tolerance that is still null unless `--allow-pending` is given. `--measure <set>.measure.json` runs the same gates on `recut_measure.py` reports. `tests/test_recut_check.py` is its self-test.

The tolerances and the rule that sets them are in the mirror's `golden.json` under `recut`, beside `rerun`. The floors are the proposal above; tier-D deltas are twice the largest measured cell-mean difference, rounded up to the mm, at least `min_delta_m`: 5 cm from `v1.22-cvpr` on (5 mm before); `recut.tier_d_top1` applies the same rule to `ade1` and `ade1_base` at 6.4 s with a 10 cm floor. The tier-C floors of nuscenes, av2-sensor, av2-tbv and waymo are 34, 33, 33 and 35 dB from `v1.22-cvpr` on, the table above. All six sets are measured. gold-eval-644's tier C is a best-match gate (H6): its shipped frames came from a cutter whose frame pick upstream does not reproduce, so `benchmarks/future_trajectory/recut/recut_framematch.py` matches each shipped frame to its best upstream frame and `recut_check.py --framematch <report>` gates the offset (at most 200 ms) and the best-match PSNR (at least 28 dB). `measured/gold-eval-644.framediag.json` is that tool's summary on the full set. The public path's use of a re-cut (levels 2 and 3) is in the arm README, `../README.md`; this gate is the operator's.

## Three counts that look alike

- **Windows with a changed base pick** (`recut_check.py`, tier D, `base_pick_differs` in the measure report): windows of a K-way row whose base pick differs between the shipped ledger and the re-run's. The results repo's "the pick between candidates flips" for chunk99-eval-100 means this count: 77 to 84 per row. Reported, not gated.
- **Oracle best-mode changed** (`recut_measure.py`, diagnostics, `flips.oracle_best_mode_changed`): windows where the best of the K modes, picked against each side's own ground truth, is a different mode on the rebuilt cut. 229 to 312 per row on chunk99-eval-100.
- **Ranked-first candidate changed** (`recut_measure.py`, `flips.ranked_first_candidate_changed`): windows where the first-ranked candidate differs at all between shipped and rebuilt predictions. 1,190 to 1,200 of 1,200 windows per row on chunk99-eval-100.

The JSON key `flips` keeps its name so the reports under `measured/` read as before; `recut_check.py` does not read it.

## Status per set (imageio-ffmpeg 0.6.0's FFmpeg 7.0.2 / x264 core 164 r3191)

Full rebuilds from the pinned upstream, every clip compared: the two PhysicalAI sets on one L4 (2026-10-06); nuscenes, av2-sensor, av2-tbv and waymo against the lens-matched cut of `v1.21-cvpr` on one B200 (2026-11-12, `prepare --lens-match 0.60`). The reports are `measured/<set>.measure.json`; the arm README's "Level 2" and "Level 3" (`../README.md`) say what the public path does with a re-cut, and "Acceptance" above has the operator's gate.

| set | verify | tier A | tier B (max abs, m) | clips sha256-equal | decoded frames identical |
|---|---|---|---|---|---|
| av2-sensor | pass, 2,550 files + 150 listings | exact, 150/150 | 0 (150/150 bit-identical) | 150/150 | 150/150 clips; 2,400/2,400 frames; no frame differs |
| av2-tbv | pass, 8,623 files + 111 listings | exact, 532/532 | 0 (532/532 bit-identical) | 532/532 | 532/532 clips; 8,512/8,512 frames; no frame differs |
| nuscenes | pass, the metadata archive and the nine camera-only blobs | exact, 272/272 | 0 (272/272 bit-identical) | 272/272 | 272/272 clips; 4,352/4,352 frames; no frame differs |
| waymo | pass, 202 files | exact, 404/404 | 3.6e-15 (139/404 bit-identical) | 404/404 | 404/404 clips; 6,464/6,464 frames; no frame differs |
| chunk99-eval-100 | pass, 3 files at `33f9bf44` | exact, 1,200/1,200 | 2.7e-5 (quaternions 3.0e-7; 6/1,200 bit-identical) | 0/1,200 | 0/19,200 frames; worst PSNR 33.0 dB |
| gold-eval-644 | pass, 40 files at `33f9bf44` | exact, 644/644 | 9.5e-6 (quaternions 2.4e-7; 18/644 bit-identical) | 0/644 | 0/10,304 frames; worst PSNR 15.8 dB; gated by best match instead, see the README's gold-eval-644 subsection |

"Worst PSNR" is the minimum over every differing frame of the set. It is not a per-clip statistic. `compare` writes each clip's own worst-frame PSNR as `clips[].psnr_min` in `<set>.compare.json`. On chunk99-eval-100 that distribution has minimum 33.0 dB, median 41.0 dB and maximum 47.9 dB, so "33 to 41 dB" for that set means the minimum and the median of the per-clip worst frames.

- **The four lens-matched sets rebuild byte for byte**: every clip is sha256-equal to `<set>.clips.sha256`, and the four K-way rows re-run on the rebuild give the shipped ledgers and predictions exactly (cell-mean and per-window |diff| 0 on the GPU class the shipped rows ran on, one B200). Their tier-D deltas are therefore the floor: 5 cm, and 10 cm for top-1 (`v1.22-cvpr`).
- **Clips aren't sha256-equal on the two PhysicalAI sets**, as expected: the container tag and the x264 revision in the SEI differ. The x264 options written equal the shipped ones.
- **Before the lens-matched cut** (the squash cut, until `v1.19-cvpr`, measured 2026-10-06 on one L4) no clip of these four sets was sha256-equal, waymo decoded identically and AV2 and nuscenes differed in 2 to 5 clips per set (worst PSNR 39.0 to 42.3 dB).
- **chunk99-eval-100: no frame is identical, and the encoder isn't the cause.** The encoder measurements re-encoded the same frames with the pinned binary and with an x264 r3095 build and got identical decoded pixels on all 19,200 frames (`encoder_fidelity.json`, `cross_build`). The difference is in the input path: HEVC decode, YUV to RGB conversion and the `INTER_AREA` resize. The K-way camera rows move the cell mean by about 0.1 m.
- **gold-eval-644 does not rebuild.** The shipped frames are upstream frames displaced by 0, 2 or 4 frames on 91.8% of the non-static frames (8,561 of 9,328; 80.7% of 1 s halves hold one offset), and the best-matching frame agrees at 29.6 dB worst (`measured/gold-eval-644.framediag.json`).
- **Tier B is float-order noise on AV2, nuScenes and Waymo: 0 to 4e-14 m, depending on the host.** On the B200 host AV2 and nuscenes are bit-identical and waymo differs by 3.6e-15 m; on the L4 host it was 4.3e-14 m on AV2 and nuscenes and 0 on waymo. The shipped poses came from the reference cutters, not from the internal builders of the 3.2.0 package. PhysicalAI is float32 by recipe, so its epsilon is 1e-4 m.
- **Rebuilt ground truth moves the scores by under 1e-15 m on the AV2, nuScenes and Waymo sets and under 3e-8 m on the two PhysicalAI sets.** This is the shipped predictions scored on the rebuilt ground truth, minus the shipped scores, as the largest absolute cell-mean difference of minADE6 and minFDE6 over the diagnostic rows (`tier_b_effect.cell_mean_diff` in `measured/<set>.measure.json`): 8.9e-16 m at most on the first three, 2.5e-8 m at most on the PhysicalAI sets. `tests/test_tier_b_bound.py` checks these bounds against the measure files and this sentence.

## Waymo and PhysicalAI adapters

The shipped manifests of these three sets carry only `uuid`, `window_idx`, `mp4_path` and the poses. That's still enough to fix every window, so neither the gold parquet nor a bucket listing is needed.

**gold-eval-644, chunk99-eval-100.**

- Poses follow the recipe in "PhysicalAI ground truth" below, not `physicalai.window_poses_at`. That means: offline label, else online; pose k of window w at `t_cam0 + w + 0.1 k` on the label clock; clamp to the label span; `windows.interp_poses` and `windows.rebase_se3_to_frame0`; cast to float32.
- Clip frame i is the camera frame whose timestamp (the clip's `.timestamps.parquet`) is nearest `t_cam0 + w + i/8` s. On an exact tie it takes the later frame, the rule `av2.clip_frame_ts` and `nuscenes.clip_frames` use. Frames are decoded with `windows.read_frames` (cv2) and resized with `windows.squash` (`INTER_AREA`), then go through the rawvideo pipe like every other set.
- The builder's clip route doesn't reproduce the shipped clips. `cut_clip_ffmpeg` runs `ffmpeg -ss <anchor - 2.0> ... -vf fps=8,scale=256:256`, and it lands about one source frame (33 ms) late on every window: it picks source frames 1, 5, 9, 13, … where the shipped clips hold 0, 4, 7, 11, …. FFmpeg 4.4 and 7.0 pick the same frames, so this isn't version drift. Matching each shipped frame against every decoded source frame gave the rule above. On 12 windows of two clips it agrees with all 16 frames, and the tie rule settled the 40 windows that `argmin` had missed. Among resizers, `INTER_AREA` on cv2- or ffmpeg-decoded RGB is closest to the shipped pixels: about 41 dB, against 37–39 dB for ffmpeg's `scale` (any of its flags) and for cv2's linear or cubic resize.
- Upstream: `fetch` downloads the `<set>.sources.tsv` paths from the gated HF dataset at the pinned revision, and `verify` checks size and sha256. gold-eval-644 reads both label kinds; the wrapper looks for each clip's label in every pinned zip.
- Encoder: gold-eval-644 has `threads=1` (both of its builds); chunk99-eval-100 has `threads=4`, `sliced_threads=1`, `slices=4`.
- Framematch (gold-eval-644 only, operator): the best-match tier C needs `recut_framematch.py`, which reads the upstream camera zips and the shipped clips, so the upstream must outlive the build: run `recut_framematch.py --shipped <shipped v3>/gold-eval-644/clips --upstream <raw> --sources badas3/eval/datasets/ids/gold-eval-644.sources.tsv --ffmpeg $IMAGEIO_FFMPEG_EXE --report <reports>/gold-eval-644.framematch.json`, pass it to `recut_check.py --framematch`, then delete the upstream (about 20 GB of licensed data).

**waymo: rebuilt on the real upstream and bit-identical (see Status per set).**

- `uuid = <segment>:<start frame>` fixes the window.
- `waymo.Segment` reads the provider's `camera_image` parquet in place and keeps the FRONT rows. `sample_window_poses(seg, seg.pose_t_s[start])`, `clip_frame_indices` and `decode_squish` give the poses and frames, the adapter's `WaymoSet.window`.
- `verify` checks size and md5 against `waymo.sources.tsv`, and crc32c too (`google-crc32c` is in `harness/env/recut-venv.lock`). It also records each file's sha256 in the report.
- `fetch` runs `gcloud storage cp` per segment, with the gcloud named by `RECUT_GCLOUD` (no `gsutil`, no PATH lookup), into `validation/camera_image/`.
- Encoder: x264 core 163 r3060, `threads=6`.
- I ran it end to end on a synthetic segment in the provider's schema. verify passes and detects a one-byte change; both windows build; the clips are encoded with the shipped x264 options string. The real-data run is in Status per set.

# PhysicalAI ground truth

**Tier B is exact for both PhysicalAI sets to float32 rounding.** Over all 1,844 windows, the largest per-coordinate position difference between rebuilt and shipped poses is 2.67e-5 m, and quaternion components agree to 3e-7. About 56% of the 154,896 poses are bit-identical; the rest differ by a few float32 ulps. R7 should gate on ε_pose = 1e-4 m, which is about 4x the measured maximum. `physicalai_gt.json` holds the recipe, the per-set and per-label numbers and the worst windows.

## The recipe the shipped poses were made with

It was found by fitting against the shipped manifests, then checked on every window:

1. **Label.** Use `<uuid>.egomotion.offline.parquet` if the clip has one, else `<uuid>.egomotion.parquet` (online). All 100 chunk99-eval-100 clips and 473 gold-eval-644 clips use the offline label. The other 171 gold clips have no offline label upstream. They are exactly the 171 clips encoded with `Lavf62.3.100` (FFmpeg 8.0) in the table above, so gold-eval-644 was cut in two batches.
2. **Grid.** Pose k = 0..83 of window w sits at `t_cam0 + w + 0.1 k` s on the label's clock. `t_cam0` is the first row of the clip's `camera_front_wide_120fov.timestamps.parquet`, between -0.164 and +0.033 s. So `present[0]` is the pose at the clip's first video frame plus w seconds.
3. **Clamp.** Clip the query times to the label's span. Only window 0 can be affected, when `t_cam0` falls before the offline label's first row at 0 s. That touches 100 chunk99 windows and 81 gold windows.
4. **Interpolate and rebase.** Use `windows.interp_poses` (np.interp positions, slerp rotations) and `windows.rebase_se3_to_frame0` from this checkout's `badas3/eval/formats.py` (sha-equal to the same file in the 3.2.0 package), unchanged, then cast to float32.

| set | label | windows | max \|Δpos\| (m) | p99 (m) | quat max | bit-identical poses |
|---|---|---|---|---|---|---|
| chunk99-eval-100 | offline | 1,200 | 2.67e-5 | 7.6e-6 | 3.0e-7 | 49,436 / 100,800 |
| gold-eval-644 | offline | 473 | 9.5e-6 | 5.6e-6 | 2.4e-7 | 23,058 / 39,732 |
| gold-eval-644 | online | 171 | 4.8e-7 | 5.7e-8 | 9.3e-10 | 14,165 / 14,364 |

These were checked with numpy 2.5.3 and scipy 1.18.1. To reproduce them:

```bash
HF_TOKEN=... python benchmarks/future_trajectory/recut/physicalai_tierb.py <root>/_hf/<operator-repo>/data/v3 \
    --cache <dir> --check
```

The script downloads the label zips (about 520 MB, hash-checked against `sources.tsv`) and reads the camera timestamps out of the camera zips with HTTP range requests.

## What the docs and the port get wrong

- **Not `physical_ai_av`, mostly not the online label.** EVALUATION.md §3 and the `physicalai.py` docstring say the shipped poses came from NVIDIA's `physical_ai_av` interpolator on the online label. In fact 1,673 of 1,844 windows come from the offline label, and the other 171 come from the online label through linear interpolation. `physical_ai_av` can't even load the offline label, because `EgomotionState.from_egomotion_df` needs `vx..az` and `curvature`. Its default interpolator (cubic-spline translation) on the online label misses the 171 online windows by up to 1.4e-4 m and the rest by about 0.25 m (median). No `physical_ai_av` version is recorded with the manifests. the operator mirror's Alpamayo baseline freeze in `env/` lists `physical_ai_av==0.2.2`, but that is the Alpamayo baseline's environment, not the cut's. **No `physical_ai_av` pin is needed.**
- **The port's grid is off by 0.07–0.27 s.** `window_poses_at` puts the anchor at `2.0 + w` on the label clock, so its grid starts at `0.1 + w` instead of `t_cam0 + w`. Against the shipped poses, its median per-window max error is 0.94 m on chunk99-eval-100 and 0.82 m on gold-eval-644's offline windows, with a maximum of 7.5 m. The "decimetres" in the docs understates this. On the corrected grid, `interp_poses` raises outside the label span, so a re-cut must clamp first. Without the clamp, window 0 of every chunk99 clip and 81 gold windows would fail.
- **`fetch` with `egomotion=offline` downloads only the offline zips,** so the 171 online-only gold clips would drop out at `index`. A gold-eval-644 re-cut must fetch both label zips. `index` already falls back to the online parquet when the offline one is missing.

# The t0-anchored 4cam cut of gold-eval-644 (3.8.0)

A2S 34B, Alpamayo R1 10B and Alpamayo 1.5 ran gold-eval-644 at NVIDIA's fixed anchor, t0 = 5.1 s, on a 4-camera cut (`data/4cam` of the private mirror), not on the v3 window nearest the event time. Their predictions are in the public repo and score against that cut's ground truth, which is rebuilt here from the ids `ids/gold-eval-644.4cam.ids.parquet` (`uuid`, `window_idx` 0, `t0_s` 5.1):

```bash
python -m badas3.eval fetch   physicalai --raw up --set gold-eval-644          # the same files as the v3 build; nothing extra
python -m badas3.eval prepare physicalai --raw up --set gold-eval-644.4cam --out <out>
# -> <out>/gold-eval-644.4cam/{manifest.parquet,prepare_report.json}
```

The set `gold-eval-644.4cam` is a set of the physicalai adapter (`formats.T0`), poses only: the 4cam frames are not rebuilt here. Its ids carry `t0_s`, and the recipe is:

- label: the online `<uuid>.egomotion.parquet` of every clip, never the offline one;
- clock: the label's own timestamps in seconds (`timestamp / 1e6`), absolute; t0 = `t0_s` on it, not relative to `t_cam0` or to the first sample;
- grid: 16 present poses (t0 - 1.5 s ... t0, the last is t0) and 64 future poses (t0 + 0.1 s ... t0 + 6.4 s) at 0.1 s;
- interpolation: `scipy.interpolate.CubicSpline` (not-a-knot) on x, y, z and `Slerp` on the quaternions, physical_ai_av's interpolator; linear interpolation misses the shipped poses by up to 1.4e-4 m;
- frame: the frame at t0 (`present[-1]` is the identity), `R0^-1 (p - p0)` and `q0^-1 q`, w >= 0, cast to float32. The v3 cut puts the origin at the oldest present pose instead;
- the manifest has `uuid`, `window_idx`, `present_pose_ego` (16 x 7), `future_pose_ego` (64 x 7), `t0_s`, `label`.

Against the private mirror's `data/4cam/gold-eval-644.manifest.parquet`, 644 of 644 windows match: positions bit-identical (max 0.0 m), quaternions within 3.7e-8, rebuilt from upstream on CPython 3.10.12 with `recut-venv.lock` (scipy 1.15.3); `physicalai_gt.json` `recipe_4cam.check` records it. The ids file is not a v3 window list, so `harness/rescore_check.py` takes each cell's rebuilt manifest from the stem of its own `hf.ids` (`gold-eval-644.4cam`); the other 15 non-v3 cells (the three external planners on the other five sets, the two Qwen rows) use the v3 windows, which their own manifests share. How the recipe was recovered is in `build_gold644_pai_4cam.py` (the anchor, the four cameras) and this section (the poses).
