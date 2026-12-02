"""DCA-Bench -> `dca` (100 scenarios): the model's 16 input frames per clip cut from the official Kaggle download, plus
the Nexar reconstructions the scorer reads. Sample kind SCENARIO.

Official sources, both Nexar's own:
  - the 100 clips: Kaggle test positives of the Nexar Dashcam Collision Prediction Challenge, HF dataset
    nexar-ai/nexar_collision_prediction (gated, auto-approved on accepting the Nexar Open Data License), pinned at
    KAGGLE_REVISION; ids/dca.kaggle.tsv names each clip's file and its LFS sha256.
  - the reconstructions (tier3 tracks with the hand-annotated road users), the roster and the frozen thresholds: HF
    dataset nexar-ai/badas3-bench-dca at DCA_COMMIT (Nexar annotations, hosted by us). Its `videos/` are not read here.

This is the path of the published DCA rows (benchmarks/dca/public/): the public clips plus our metadata layer. The
internal clips the golden's plans ran on are an operator-only path (`tasks.dca` on a snapshot of the private mirror).
The clips the plans were dumped on (`final100_*/videos/<uuid>.mp4` of the dca mirror) are NRE deliveries: the internal
full-length recording of the same event, undistorted with the clip's own SimpleRadial calibration and re-encoded, keyed
by an internal uuid. The Kaggle test videos are an independent encode of the same recordings, cut about 10 s long and
ending 0.5, 1.0 or 1.5 s before the event, with the bottom rows masked. So no frame is byte-identical between the two;
what this adapter reproduces is the geometry and the instant of every frame the model reads.

ids/dca.kaggle.tsv, one row per roster uuid (made once by `plan`, by content):
  kaggle_id, kaggle_path, kaggle_bytes, kaggle_sha256   the official file and its pin
  f, cx, cy, k1, k2                                     the camera from the Kaggle frame to the delivery's view
                                                        (SimpleRadial; the NRE calibration refitted by `refine`)
  affine                                                2x3 residual warp, output pixel -> pinhole pixel (empty: none),
                                                        fitted by content where the delivery is not the plain pinhole
  kaggle_frames                                         the 16 Kaggle frame positions (decode order) the model reads,
                                                        oldest first, at anchor_t - k/8 s; a half position is the blend
                                                        of two frames (`read_positions`)
  n_clamped                                             how many of those instants fall after the Kaggle clip ends
                                                        (it stops 0.5 to 1.5 s before the event): they take its last
                                                        frame, and the clip is not a faithful input there
  psnr_db_min, psnr_db_mean                             the regenerated frames against the internal ones at the model's
                                                        view (256 x 256), when planned

prepare, per uuid: decode `kaggle_frames` with OpenCV (formats.read_frames), undistort each to the pinhole camera with
the same focal and principal point through the row's affine (`undistort_maps`, `remap_bilinear` in float64 NumPy, rounded half up), and write OUT/dca/frames/<uuid>.npz
(`frames`: uint8 (16, 720, 1280, 3) BGR, compressed), plus OUT/dca/T/<uuid>/tier3_export_smoothed.json, roster.csv and
frozen_thresholds.json copied from the reconstruction snapshot. The report gives, per clip, the sha256 of the regenerated
frame array against ids/dca.frames.sha256 (tier A: same decoder, same bytes) and, with `reference` (the mirror's
videos, `prepare --reference DIR`), the PSNR of each regenerated frame against the hosted clip's frame (tier C, reported).

plan (maintainer only): coarse match of each hosted clip against every Kaggle test positive on 64x36 grey thumbnails,
the event's 0.5/1.0/1.5 s variants from time_to_accident_test_map.csv, then one time offset per clip and variant:
Kaggle frame = round(30 t + o) for the 16 model instants t = anchor_t - k/8, with o searched +-20 frames around the
coarse estimate for the highest mean PSNR of the undistorted frames against the hosted ones (rows 40-640, clear of the
masked bottom band); the variant with the highest mean PSNR is kept. Last, an affine residual (`fit_affine`, ECC on
model frames 4, 8 and 12, the median warp) is kept when it raises the mean PSNR.
"""
from __future__ import annotations

import json
import shutil
import time
from pathlib import Path
from typing import Iterable, List, Optional, Sequence

import numpy as np

from .base import SCENARIO, Adapter, PrepareReport, check_file, ids_file, read_tsv, say, sha256_file

KAGGLE_REPO = "nexar-ai/nexar_collision_prediction"
KAGGLE_REVISION = "7535d0656dac31d7da2846913bb69c6331d2a70a"
DCA_REPO = "nexar-ai/badas3-bench-dca"
DCA_COMMIT = "854618f53823fd7a26562e19a40fd7b8f4146954"      # tag v1.4-cvpr (benchmarks/dca/harness/pins.json)
FINAL = "final100_2026-10-08_clean"
N_FRAMES, FPS_MODEL = 16, 8.0
KAGGLE_FPS = 30.0
KAGGLE_LABEL_SPLITS = ("test-public", "test-private")
W1_LENS = (612.1165771484375, -0.2138787806034088, 0.030070576816797256)   # f, k1, k2 of the NRE W1 calibration                # the Kaggle test videos: constant 30 fps
TWIN_HORIZON_S = 4.0
TWINS = "twins_2026-11-18"        # the dataset prefix of the twins (selection, plans); benchmarks/dca/twins/
TWIN_TSV_COLS = ("uuid", "twin_cut", "v0_ms", "kaggle_id", "kaggle_path", "kaggle_bytes", "kaggle_sha256", "f", "cx", "cy",
                 "k1", "k2", "affine", "kaggle_frames", "kaggle_offset", "n_clamped", "psnr_db_min", "psnr_db_mean")
IDS = {"dca": ("dca.kaggle.tsv", "dca.frames.sha256"), "dca_twins": ("dca_twins.kaggle.tsv", "dca_twins.frames.sha256")}
TSV_COLS = ("uuid", "kaggle_id", "kaggle_path", "kaggle_bytes", "kaggle_sha256", "f", "cx", "cy", "k1", "k2", "affine",
            "kaggle_frames", "n_clamped", "psnr_db_min", "psnr_db_mean")
PSNR_ROWS = slice(40, 640)       # clear of the band the Kaggle encode masks at the bottom


def affine_of(cam: dict) -> np.ndarray:
    """The row's 2x3 `affine` (output pixel -> pinhole pixel), identity when absent."""
    a = str(cam.get("affine") or "").strip()
    return np.asarray([float(v) for v in a.split(",")], np.float64).reshape(2, 3) if a else np.eye(2, 3)


def undistort_maps(cam: dict, width: int = 1280, height: int = 720, dtype=np.float32):
    """Remap maps (float32 for cv2.remap, float64 for `remap_bilinear`) from the output pixel, through the row's 2x3
    `affine` (the residual between the NRE delivery and
    the pinhole camera, fitted by `fit_affine`), the pinhole camera (focal f, principal point cx, cy), to the
    SimpleRadial one (x_d = x (1 + k1 r^2 + k2 r^4)) the Kaggle frame is in: the NRE delivery's geometry."""
    f, cx, cy, k1, k2 = (float(cam[k]) for k in ("f", "cx", "cy", "k1", "k2"))
    u0, v0 = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64))
    a = affine_of(cam)
    u = a[0, 0] * u0 + a[0, 1] * v0 + a[0, 2]
    v = a[1, 0] * u0 + a[1, 1] * v0 + a[1, 2]
    x, y = (u - cx) / f, (v - cy) / f
    r2 = x * x + y * y
    s = 1.0 + k1 * r2 + k2 * r2 * r2
    return (f * x * s + cx).astype(dtype), (f * y * s + cy).astype(dtype)


def remap_bilinear(img: np.ndarray, mx: np.ndarray, my: np.ndarray) -> np.ndarray:
    """Bilinear sampling of `img` (H x W x C, any dtype) at (mx, my), in float64 numpy, outside pixels 0: the same
    result on any NumPy build, unlike cv2.remap, whose fixed-point paths differ between OpenCV builds (4.13 and 5.0 give
    different bytes from the same maps). Returns float64; `undistort` rounds."""
    h, w = img.shape[:2]
    x0, y0 = np.floor(mx), np.floor(my)
    fx, fy = mx - x0, my - y0
    x0, y0 = x0.astype(np.int64), y0.astype(np.int64)
    src = img.astype(np.float64)
    out = np.zeros(mx.shape + img.shape[2:], np.float64)
    for dy, wy in ((0, 1.0 - fy), (1, fy)):
        for dx, wx in ((0, 1.0 - fx), (1, fx)):
            xi, yi = x0 + dx, y0 + dy
            ok = (xi >= 0) & (xi < w) & (yi >= 0) & (yi < h)
            v = src[np.clip(yi, 0, h - 1), np.clip(xi, 0, w - 1)]
            wgt = np.where(ok, wx * wy, 0.0)
            out += v * (wgt[..., None] if img.ndim == 3 else wgt)
    return out


def undistort(frames: list, cam: dict) -> np.ndarray:
    """Remap each frame (uint8, or float64 when blended) to the delivery geometry with `remap_bilinear` on float64 maps;
    uint8 out, rounded half up (floor(v + 0.5)) and clipped. Pure NumPy float64: no OpenCV in the arithmetic, so the
    bytes depend only on the decoded frames."""
    mx, my = undistort_maps(cam, frames[0].shape[1], frames[0].shape[0], dtype=np.float64)
    return np.stack([np.clip(np.floor(remap_bilinear(f, mx, my) + 0.5), 0, 255).astype(np.uint8) for f in frames])


def positions(row: dict) -> List[float]:
    """The 16 Kaggle frame positions of a row (`kaggle_frames`; a fractional position is between two frames)."""
    return [float(k) for k in str(row["kaggle_frames"]).split(",")]


def read_positions(video: Path, pos: Sequence[float]) -> list:
    """The frames at `pos` in decode order: an integer position is that frame (uint8), a fractional one the linear blend
    (1 - w) F[floor] + w F[floor + 1] in float64, w = pos - floor (not rounded: `undistort` rounds once)."""
    from ..formats import read_frames
    need = sorted({int(np.floor(p)) for p in pos} | {int(np.floor(p)) + 1 for p in pos if p != int(p)})
    got = read_frames(video, need)
    if got is None:
        raise ValueError(f"frames {need[0]}..{need[-1]} not all in {Path(video).name}")
    f = dict(zip(need, got))
    out = []
    for p in pos:
        a, w = int(np.floor(p)), p - np.floor(p)
        out.append(f[a] if w == 0 else (1 - w) * f[a].astype(np.float64) + w * f[a + 1].astype(np.float64))
    return out


def fit_affine(pinhole: np.ndarray, ref: np.ndarray) -> tuple:
    """ECC (cv2.MOTION_AFFINE, rows 40-640) of a frame undistorted to the pinhole camera onto the hosted frame of the
    same instant: (2x3 warp output pixel -> pinhole pixel, correlation), or (identity, None) when ECC fails."""
    import cv2
    g = [cv2.cvtColor(x, cv2.COLOR_BGR2GRAY).astype(np.float32) for x in (ref, pinhole)]
    w = np.eye(2, 3, dtype=np.float32)
    try:
        cc, w = cv2.findTransformECC(g[0][PSNR_ROWS], g[1][PSNR_ROWS], w, cv2.MOTION_AFFINE,
                                     (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-6), None, 5)
    except cv2.error:
        return np.eye(2, 3), None
    w, o = w.astype(np.float64), float(PSNR_ROWS.start)       # back from the crop to full-frame pixels:
    w[0, 2] -= w[0, 1] * o                                     # A p = M (p - o) + t + o, o = (0, row origin)
    w[1, 2] += o * (1.0 - w[1, 1])
    return w, float(cc)


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    d = a[PSNR_ROWS].astype(np.float32) - b[PSNR_ROWS].astype(np.float32)
    return float(10 * np.log10(255.0 ** 2 / max(float((d * d).mean()), 1e-9)))


def frames_sha256(arr: np.ndarray) -> str:
    import hashlib
    return hashlib.sha256(np.ascontiguousarray(arr, dtype=np.uint8).tobytes()).hexdigest()


def model_frames(payload: dict, anchor_t: float) -> List[int]:
    """The 16 hosted-clip frames the dump reads (tasks.dca.input_frames)."""
    from ..tasks.dca import input_frames
    return input_frames(payload, float(anchor_t), N_FRAMES, FPS_MODEL)


def write_twin_roster(set_dir: Path, rows: Sequence[dict], tsv: Path) -> None:
    """roster.csv of the twin set (the columns `tasks.dca` reads; anchor_t is the twin cut) and twins.json, which marks
    the directory as the twin set and names its clip count and metadata file."""
    import csv
    with open(set_dir / "roster.csv", "w", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(("uuid", "anchor_t", "horizon_s", "v0_ms"))
        for r in rows:
            w.writerow((r["uuid"], r["twin_cut"], f"{TWIN_HORIZON_S:g}", r["v0_ms"]))
    with open(set_dir / "twins.json", "w") as fh:
        json.dump({"set": "dca_twins", "clips": len(rows), "ids": tsv.name, "ids_sha256": sha256_file(tsv),
                   "dataset_prefix": TWINS}, fh, indent=1)


class DCA(Adapter):
    name = "dca"
    sets = ("dca", "dca_twins")
    kind = SCENARIO
    source = (f"HF {KAGGLE_REPO} (Kaggle test positives, Nexar) and HF {DCA_REPO} (Nexar reconstructions, roster)")
    access = "an HF account that accepted the Nexar Open Data License (auto-approved), the public dca mirror; ~1 GB"
    licence = "Nexar Open Data License (the clips); the reconstructions are Nexar annotations"
    ids_dir: Optional[Path] = None

    def rows(self, set_name: str = "dca") -> list:
        """The metadata rows of a set: `dca` the 100 incidents, `dca_twins` their hazard-free twins
        (benchmarks/dca/twins/: one window of normal driving per incident, before the hazard is visible)."""
        return read_tsv(ids_file(IDS[set_name][0], self.ids_dir))

    def snapshot_dir(self, raw: Path) -> Path:
        return Path(raw) / "badas3-bench-dca"

    def kaggle_dir(self, raw: Path) -> Path:
        return Path(raw) / "nexar_collision_prediction"

    # ------------------------------------------------------------------ fetch / verify
    def fetch(self, raw: Path, set_name: str = "dca", poses_only: bool = False, **opts) -> None:
        self.check_set(set_name)
        from huggingface_hub import hf_hub_download, snapshot_download
        kd = self.kaggle_dir(raw)
        for r in self.rows(set_name):
            dst = kd / r["kaggle_path"]
            if dst.exists() and dst.stat().st_size == int(r["kaggle_bytes"]):
                continue
            hf_hub_download(KAGGLE_REPO, r["kaggle_path"], repo_type="dataset", revision=KAGGLE_REVISION, local_dir=str(kd))
        for split in KAGGLE_LABEL_SPLITS:           # the hazard labels the twin selection reads (time_of_alert)
            hf_hub_download(KAGGLE_REPO, f"{split}/positive/metadata.csv", repo_type="dataset", revision=KAGGLE_REVISION,
                            local_dir=str(kd))
        say(f"fetch: {DCA_REPO}@{DCA_COMMIT[:8]} reconstructions and roster (no videos)")
        snapshot_download(DCA_REPO, repo_type="dataset", revision=DCA_COMMIT, local_dir=str(self.snapshot_dir(raw)),
                          allow_patterns=[f"{FINAL}/T/**", f"{FINAL}/SHA256SUMS", "roster.csv", "frozen_thresholds.json"])

    def check(self, raw: Path, set_name: str = "dca", poses_only: bool = False) -> dict:
        self.check_set(set_name)
        t = time.time()
        bad, touched = [], []
        kd, snap = self.kaggle_dir(raw), self.snapshot_dir(raw)
        for r in self.rows(set_name):
            check_file(kd, r["kaggle_path"], r["kaggle_bytes"], r["kaggle_sha256"], bad, touched, uuid=r["uuid"])
        sums = snap / FINAL / "SHA256SUMS"
        if not sums.is_file():
            bad.append(f"missing {FINAL}/SHA256SUMS")
        else:
            for line in open(sums):
                h, rel = line.split(None, 1)
                rel = rel.strip()
                if rel.startswith("T/"):
                    p = snap / FINAL / rel
                    if not p.exists() or sha256_file(p) != h:
                        bad.append(f"{'missing' if not p.exists() else 'sha256'} {FINAL}/{rel}")
                    else:
                        touched.append({"path": f"{FINAL}/{rel}", "sha256": h})
        return {"problems": bad, "touched": touched, "ok": not bad, "wall_s": round(time.time() - t, 1)}

    def verify(self, raw: Path, set_name: str = "dca", poses_only: bool = False) -> int:
        self.check_set(set_name)
        v = self.check(raw, set_name)
        if not v["ok"]:
            raise ValueError(f"dca: {len(v['problems'])} files missing or not as pinned: " + "; ".join(v["problems"][:5]))
        return len(v["touched"])

    # ------------------------------------------------------------------ prepare
    def prepare(self, raw: Path, out: Path, set_name: str = "dca", poses_only: bool = False,
                reference: Optional[Path] = None, limit: Optional[int] = None, **_) -> PrepareReport:
        """Verify, then write OUT/<set>/{frames/<uuid>.npz, T/<uuid>/, roster.csv, frozen_thresholds.json}.
        `dca`: the 100 incidents, roster.csv copied from the reconstruction snapshot. `dca_twins`: their twins, roster.csv
        (uuid, anchor_t = the twin cut, horizon_s = 4, v0_ms) written from ids/dca_twins.kaggle.tsv, plus twins.json.
        `reference`: the mirror's NRE videos/ directory, for the PSNR report (optional; `prepare --reference DIR`)."""
        hosted = reference
        from ..formats import read_frames
        self.check_set(set_name)
        t_start = time.time()
        raw, out = Path(raw), Path(out)
        rows = self.rows(set_name)[:limit] if limit else self.rows(set_name)
        set_dir = out / set_name
        tsv_name, sha_name = IDS[set_name]
        tsv = ids_file(tsv_name, self.ids_dir)
        rep = PrepareReport(self.name, set_name, expected=len(rows), ids={"path": str(tsv), "sha256": sha256_file(tsv)})
        say("verify the Kaggle clips and the reconstructions against their pins")
        v = self.check(raw, set_name)
        rep.verify = {k: v[k] for k in v if k != "touched"}
        rep.verified_sources = len(v["touched"])
        if not v["ok"]:
            rep.write(set_dir)
            raise SystemExit(f"dca: upstream does not match its pins; nothing cut ({set_dir / 'prepare_report.json'})")
        pinned = {}
        try:
            for line in open(ids_file(sha_name, self.ids_dir)):
                h, u = line.split()
                pinned[u] = h
        except FileNotFoundError:
            pass
        snap = self.snapshot_dir(raw)
        (set_dir / "frames").mkdir(parents=True, exist_ok=True)
        shutil.copyfile(snap / "frozen_thresholds.json", set_dir / "frozen_thresholds.json")
        if set_name == "dca":
            shutil.copyfile(snap / "roster.csv", set_dir / "roster.csv")
        else:
            write_twin_roster(set_dir, rows, tsv)
        n_equal, failed, per_clip = 0, [], {}
        for i, r in enumerate(rows):
            u = r["uuid"]
            try:
                arr = undistort(read_positions(self.kaggle_dir(raw) / r["kaggle_path"], positions(r)), r)
            except (ValueError, OSError) as e:
                failed.append(f"{u}: {e}")
                continue
            np.savez_compressed(set_dir / "frames" / f"{u}.npz", frames=arr, kaggle_id=r["kaggle_id"])
            t_dst = set_dir / "T" / u
            t_dst.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(snap / FINAL / "T" / u / "tier3_export_smoothed.json", t_dst / "tier3_export_smoothed.json")
            h = frames_sha256(arr)
            n_equal += pinned.get(u) == h
            clip = {"kaggle_id": r["kaggle_id"], "frames_sha256": h, "equal_pinned": pinned.get(u) == h,
                    "n_clamped": int(r.get("n_clamped") or 0)}
            if hosted is not None:
                import cv2  # noqa: F401
                payload = json.loads((t_dst / "tier3_export_smoothed.json").read_text())
                anchor = float(next(x for x in _roster(set_dir) if x["uuid"] == u)["anchor_t"])
                ref = read_frames(Path(hosted) / f"{u}.mp4", model_frames(payload, anchor))
                p = [psnr(a, b) for a, b in zip(arr, ref)]
                clip.update(psnr_db_min=round(min(p), 2), psnr_db_mean=round(float(np.mean(p)), 2))
            per_clip[u] = clip
            if (i + 1) % 20 == 0:
                say(f"  {i + 1}/{len(rows)}")
        rep.built = len(per_clip)
        rep.missing = sorted(set(r["uuid"] for r in rows) - set(per_clip))
        rep.tier_a = {"rule": f"sha256 of each regenerated (16, 720, 1280, 3) uint8 frame array vs ids/{sha_name} "
                              "(OpenCV decode, then float64 NumPy blend and remap: equal across OpenCV 4.13 and 5.0 builds)",
                      "n_sha256_equal": int(n_equal), "n": len(per_clip), "failed": failed,
                      "clips_clamped": {u: c["n_clamped"] for u, c in per_clip.items() if c["n_clamped"]},
                      "exact": not failed and n_equal == len(rows)}
        if hosted is not None:
            m = [c["psnr_db_mean"] for c in per_clip.values()]
            rep.tier_c_bytes = {"rule": "PSNR (dB, rows 40-640) of each regenerated frame against the frame the dump read "
                                        "from the hosted NRE clip: not byte-equal by construction (two encodes)",
                                "psnr_db_mean_median": float(np.median(m)), "psnr_db_mean_min": float(np.min(m)),
                                "psnr_db_frame_min": float(min(c["psnr_db_min"] for c in per_clip.values()))}
        rep.notes = {"per_clip": per_clip}
        rep.wall_s = round(time.time() - t_start, 1)
        rep.write(set_dir)
        say(f"dca: {rep.built}/{len(rows)} clips, frames sha256 {n_equal}/{len(rows)} equal the pins"
            + ("" if hosted is None else f"; PSNR vs hosted median {rep.tier_c_bytes['psnr_db_mean_median']:.1f} dB"))
        return rep

    # ------------------------------------------------------------------ plan (maintainer)
    def plan(self, raw: Path, set_name: str = "dca", hosted: Optional[Path] = None, cams: Optional[Path] = None,
             search: int = 20) -> Iterable[dict]:
        """Derive ids/dca.kaggle.tsv rows by content (see the module docstring). `raw` holds the Kaggle test
        positives (all of them, test-*/positive/*.mp4, plus time_to_accident_test_map.csv) and the reconstruction
        snapshot; `hosted` the mirror's videos/; `cams` one NRE `distorted/cameras.json` per uuid (<uuid>.json)."""
        import csv
        import cv2
        from ..formats import read_frames
        kd, snap = self.kaggle_dir(raw), self.snapshot_dir(raw)
        allk = sorted(kd.glob("test-*/positive/*.mp4"))
        path_of = {p.stem: p for p in allk}
        variants = {}
        with open(kd / "time_to_accident_test_map.csv") as fh:
            for row in csv.reader(fh):
                ids = [x for x in row if x and x[0].isdigit() and "." not in x]
                for x in ids:
                    variants[x] = [y for y in ids if y in path_of]
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(16) as ex:
            thumbs = dict(zip((p.stem for p in allk), ex.map(_thumbs, allk)))
        names = sorted(thumbs)
        bank = np.concatenate([thumbs[n] for n in names])
        owner = np.concatenate([[i] * len(thumbs[n]) for i, n in enumerate(names)])
        for x in _roster(snap):
            u = x["uuid"]
            payload = json.loads((snap / FINAL / "T" / u / "tier3_export_smoothed.json").read_text())
            idxs = model_frames(payload, float(x["anchor_t"]))
            host_t = _thumbs(Path(hosted) / f"{u}.mp4")[idxs]
            votes = np.bincount(owner[(host_t @ bank.T).argmax(1)], minlength=len(names))
            first = names[int(votes.argmax())]
            cam = json.loads((Path(cams) / f"{u}.json").read_text())
            cam = next(iter(cam.values())) if "f" not in cam else cam
            ref = read_frames(Path(hosted) / f"{u}.mp4", idxs)
            mx, my = undistort_maps(cam)
            t_model = float(x["anchor_t"]) - np.arange(N_FRAMES - 1, -1, -1) / FPS_MODEL
            best = None
            for kid in variants.get(first, [first]):
                kt = thumbs[kid]
                # one offset per clip: Kaggle frame = round(30 t + o), t on the reconstruction clock
                o0 = int(np.median((host_t @ kt.T).argmax(1) - np.round(KAGGLE_FPS * t_model)))
                lo = max(0, int(round(KAGGLE_FPS * t_model[0])) + o0 - search)
                hi = min(len(kt) - 1, int(round(KAGGLE_FPS * t_model[-1])) + o0 + search)
                if hi < lo:
                    continue
                raw_f = dict(zip(range(lo, hi + 1), read_frames(path_of[kid], list(range(lo, hi + 1)))))
                cache = {}
                for o in range(o0 - search, o0 + search + 1):
                    want = [int(round(KAGGLE_FPS * t + o)) for t in t_model]
                    if want[0] < lo or (want[-1] > hi and hi < len(kt) - 1):
                        continue
                    picks = [min(k, hi) for k in want]          # past the clip's end: its last frame, counted
                    n_clamped = sum(k > hi for k in want)
                    for k in set(picks) - set(cache):
                        cache[k] = cv2.remap(raw_f[k], mx, my, cv2.INTER_LINEAR)
                    ps = [psnr(cache[k], ref[j]) for j, k in enumerate(picks)]
                    key = (-n_clamped, float(np.mean(ps)))
                    if best is None or key > best[3]:
                        best = (kid, picks, ps, key)
            if best is None:
                raise ValueError(f"{u}: no Kaggle variant of {first} covers the 16 model instants")
            kid, picks, ps, (neg_clamped, _) = best
            p = path_of[kid]
            row = {"uuid": u, "kaggle_id": kid, "kaggle_path": str(p.relative_to(kd)), "kaggle_bytes": p.stat().st_size,
                   "kaggle_sha256": sha256_file(p), **{k: cam[k] for k in ("f", "cx", "cy", "k1", "k2")}, "affine": "",
                   "kaggle_frames": ",".join(map(str, picks)), "n_clamped": -neg_clamped}
            yield refine(row, p, ref)


def plan_twins(adapter: "DCA", raw: Path, selection: Path, hosted: Path, out: Path, workers: int = 16) -> int:
    """Maintainer: write ids/dca_twins.kaggle.tsv (`out`) for the twins of benchmarks/dca/twins/select_twins.py
    (`selection`, status twin), one `plan_twin` per clip against the hosted NRE clips (`hosted`, the mirror's videos/)."""
    import csv
    from concurrent.futures import ProcessPoolExecutor
    raw = Path(raw)
    inc = {r["uuid"]: r for r in adapter.rows("dca")}
    with open(selection, newline="") as fh:
        sel = [r for r in csv.DictReader(fh) if r["status"] == "twin"]
    snap = adapter.snapshot_dir(raw)
    jobs = [(inc[r["uuid"]], r, str(adapter.kaggle_dir(raw) / inc[r["uuid"]]["kaggle_path"]), str(Path(hosted) / f"{r['uuid']}.mp4"),
             str(snap / FINAL / "T" / r["uuid"] / "tier3_export_smoothed.json")) for r in sel]
    with ProcessPoolExecutor(workers) as ex:
        got = list(ex.map(_plan_twin_job, jobs))
    rows = [r for r in got if "error" not in r]
    for r in got:
        if "error" in r:
            say(f"not placed: {r['error']}")
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=TWIN_TSV_COLS, delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    return len(rows)


def psnr_model(a: np.ndarray, b: np.ndarray, band: bool = True) -> float:
    """PSNR at the model's view: both frames squashed to 256 x 256 (INTER_AREA); without the bottom band (rows >= 238)
    when `band` is False."""
    import cv2
    x, y = (cv2.resize(f, (256, 256), interpolation=cv2.INTER_AREA).astype(np.float32) for f in (a, b))
    d = (x - y) if band else (x - y)[:238]
    return float(10 * np.log10(255.0 ** 2 / max(float((d * d).mean()), 1e-9)))


def refine(row: dict, video: Path, ref: Sequence[np.ndarray], shifts=np.arange(-3, 3.01, 0.5)) -> dict:
    """The two levers that brought the frames closest to the hosted ones (benchmarks/dca/public/README.md), in order:
    1. time: each model frame's Kaggle position moved on a half-frame grid within +-3 frames (a half position is the
       blend of two frames, `read_positions`), the best PSNR above the band per frame;
    2. camera: f, k1, k2, cx, cy refitted by Nelder-Mead on the 16 frames at quarter resolution (three starts, focal
       x1, x1.1, x0.9), from the clip's NRE calibration (a plain-pinhole one starts from the W1 lens).
    The affine residual and a colour gain were tried and dropped (no gain after 2). PSNR columns are at the model's view.
    The published table was made by this procedure in maintainer scripts; a re-run gives the same method, and the floats
    of a Nelder-Mead fit may differ in the last digits."""
    import cv2
    from scipy.optimize import minimize
    pos0 = positions(row)
    best_s = []
    for j, p0 in enumerate(pos0):
        sc = []
        for sft in shifts:
            try:
                f = read_positions(video, [p0 + sft])[0]
            except ValueError:
                continue
            sc.append((psnr_model(undistort([f], row)[0], ref[j], band=False), float(p0 + sft)))
        best_s.append(max(sc)[1])
    row = {**row, "kaggle_frames": ",".join(f"{q:g}" for q in best_s)}
    src = read_positions(video, best_s)
    small = [cv2.resize(np.asarray(f, np.float32), (320, 180), interpolation=cv2.INTER_AREA) for f in src]
    tgt = [cv2.resize(x, (320, 180), interpolation=cv2.INTER_AREA).astype(np.float32)[:167] for x in ref]
    f0, cx0, cy0, k10, k20 = (float(row[k]) for k in ("f", "cx", "cy", "k1", "k2"))
    if k10 == 0:
        f0, k10, k20 = W1_LENS

    def cam(x):
        return {"f": f0 * np.exp(x[0]), "k1": k10 + x[1], "k2": k20 + x[2], "cx": cx0 + 20 * x[3], "cy": cy0 + 20 * x[4]}

    def obj(x):
        c = cam(x)
        mx, my = undistort_maps({**{k: c[k] / 4 if k in ("f", "cx", "cy") else c[k] for k in c}, "affine": ""}, 320, 180)
        return float(np.mean([((cv2.remap(s_, mx, my, cv2.INTER_LINEAR)[:167] - t) ** 2).mean() for s_, t in zip(small, tgt)]))
    best = min((minimize(obj, x0, method="Nelder-Mead", options={"maxiter": 300, "xatol": 1e-4, "fatol": 1e-3})
                for x0 in (np.zeros(5), np.array([0.1, 0, 0, 0, 0]), np.array([-0.1, 0, 0, 0, 0]))), key=lambda r: r.fun)
    row.update({k: repr(float(v)) for k, v in cam(best.x).items()})
    out = undistort(src, row)
    ps = [psnr_model(a, b) for a, b in zip(out, ref)]
    return {**row, "psnr_db_min": round(min(ps), 2), "psnr_db_mean": round(float(np.mean(ps)), 2)}


def plan_twin(inc: dict, sel: dict, video: Path, hosted: Path, payload: dict, search: float = 3.0,
              span: float = 45.0) -> dict:
    """One row of ids/dca_twins.kaggle.tsv (maintainer; `DCA.plan_twins`), by content against the hosted NRE clip, the
    way `plan` and `refine` made the incident rows. The twin is cut from the same Kaggle video as its incident and keeps
    the incident row's file and camera (f, cx, cy, k1, k2, affine: one lens per recording, refitted by `refine`).
      1. time offset: the incident row's offset (selection.csv `kaggle_offset`) does not carry 6 s back on every clip
         (the two encodes' clocks drift by up to about half a second), so one offset per twin is searched on the
         half-frame grid within +-`span` frames of it, for the highest mean PSNR above the band of the 16 frames;
      2. per frame: each position is then moved on the half-frame grid within +-`search` frames to its best PSNR above
         the band (step 1 of `refine`). The camera refit (step 2) is not repeated.
    PSNR is at the model's view (`psnr_model`). The search scores unrounded float64 remaps; the row's PSNR columns are
    of the frames `prepare` writes."""
    import cv2
    from ..formats import read_frames
    cut, off0 = float(sel["twin_cut"]), float(sel["kaggle_offset"])
    t = cut - np.arange(N_FRAMES - 1, -1, -1) / FPS_MODEL
    p0 = np.round((KAGGLE_FPS * t + off0) * 2) / 2
    ref = read_frames(hosted, model_frames(payload, cut))
    refs = [cv2.resize(r, (256, 256), interpolation=cv2.INTER_AREA).astype(np.float32)[:238] for r in ref]
    frames = read_frames(video, None)
    n = len(frames)
    lo, hi = max(0, int(np.floor(p0.min() - span - search))), min(n - 1, int(np.ceil(p0.max() + span + search)) + 1)
    mx, my = undistort_maps(inc, frames[0].shape[1], frames[0].shape[0], dtype=np.float64)
    small = {}                                            # model-view float32 of each remapped frame (remap is linear)
    for k in range(lo, hi + 1):
        small[k] = cv2.resize(remap_bilinear(frames[k], mx, my).astype(np.float32), (256, 256), interpolation=cv2.INTER_AREA)
    del frames

    def view(q: float):
        a, w = int(np.floor(q)), q - np.floor(q)
        return small[a] if w == 0 else (1 - w) * small[a] + w * small[a + 1]

    def ok(q: float) -> bool:
        return lo <= q <= hi and (q == int(q) or int(np.floor(q)) + 1 <= hi)

    def ps(x, r) -> float:
        d = x[:238] - r
        return float(10 * np.log10(255.0 ** 2 / max(float((d * d).mean()), 1e-9)))
    # The offset is scored on the frames each candidate puts inside the clip (at least half of them), not limited to
    # offsets that keep all 16 inside: near the clip's start that limit would pin the search to the boundary. A twin
    # whose best offset puts any frame outside the clip is not placed (selection rule 4).
    best_o, best_s = None, None
    for o in np.arange(-span, span + 1e-9, 0.5):
        inside = [(float(x), r) for x, r in zip(p0 + o, refs) if ok(float(x))]
        if len(inside) < N_FRAMES // 2:
            continue
        sc = float(np.mean([ps(view(x), r) for x, r in inside]))
        if best_s is None or sc > best_s:
            best_o, best_s = float(o), sc
    if best_o is None or not all(ok(float(x)) for x in p0 + best_o):
        first = None if best_o is None else float((p0 + best_o)[0])
        raise ValueError(f"{inc['uuid']}: the twin's best alignment is not inside the Kaggle clip (first position "
                         f"{first if first is None else round(first, 1)}, clip 0..{n - 1})")
    # Per frame, jointly: the positions with the highest total PSNR that strictly increase. Frame by frame, a nearly
    # stationary scene can pick one position twice; where the frame-by-frame choice already increases, it is this one.
    cands = [[float(q0 + sft) for sft in np.arange(-search, search + 1e-9, 0.5) if q0 + sft >= 0 and ok(float(q0 + sft))]
             for q0 in p0 + best_o]
    score = [[ps(view(q), refs[j]) for q in c] for j, c in enumerate(cands)]
    tot, back = [list(score[0])], []
    for j in range(1, len(cands)):
        row, bk = [], []
        for q, sc in zip(cands[j], score[j]):
            prev = [(t, i) for i, (pq, t) in enumerate(zip(cands[j - 1], tot[-1])) if pq < q and t > -np.inf]
            t, i = max(prev) if prev else (-np.inf, -1)
            row.append(t + sc)
            bk.append(i)
        tot.append(row)
        back.append(bk)
    i = int(np.argmax(tot[-1]))
    if not np.isfinite(tot[-1][i]):
        raise ValueError(f"{inc['uuid']}: no increasing positions within +-{search} frames")
    best = [cands[-1][i]]
    for j in range(len(cands) - 1, 0, -1):
        i = back[j - 1][i]
        best.append(cands[j - 1][i])
    best = best[::-1]
    out = undistort(read_positions(video, best), inc)
    p = [psnr_model(a, b) for a, b in zip(out, ref)]
    return {"uuid": inc["uuid"], "twin_cut": f"{cut:g}", "v0_ms": sel["v0_ms"],
            **{k: inc[k] for k in ("kaggle_id", "kaggle_path", "kaggle_bytes", "kaggle_sha256", "f", "cx", "cy", "k1", "k2", "affine")},
            "kaggle_frames": ",".join(f"{q:g}" for q in best), "kaggle_offset": f"{off0 + best_o:g}", "n_clamped": 0,
            "psnr_db_min": round(min(p), 2), "psnr_db_mean": round(float(np.mean(p)), 2)}


def _plan_twin_job(args) -> dict:
    inc, sel, video, hosted, tpath = args
    try:
        return plan_twin(inc, sel, Path(video), Path(hosted), json.loads(Path(tpath).read_text()))
    except ValueError as e:                     # the twin is not inside the Kaggle clip: no row (selection rule 4)
        return {"uuid": inc["uuid"], "error": str(e)}


def _roster(d: Path) -> list:
    import csv
    with open(Path(d) / "roster.csv", newline="") as f:
        return list(csv.DictReader(f))


def _thumbs(path: Path) -> np.ndarray:
    """Zero-mean, unit-norm 64x36 grey thumbnails of every decoded frame."""
    import cv2
    cap, out = cv2.VideoCapture(str(path)), []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        out.append(cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (64, 36), interpolation=cv2.INTER_AREA))
    cap.release()
    a = np.stack(out).reshape(-1, 64 * 36).astype(np.float32)
    a -= a.mean(1, keepdims=True)
    return a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-6)

