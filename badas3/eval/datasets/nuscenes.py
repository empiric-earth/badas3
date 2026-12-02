"""nuScenes v1.0 val -> `nuscenes` (272 windows): the dataset knowledge and the adapter.

Official source: nuscenes.org (account and licence acceptance), served from Motional's bucket; ids/nuscenes.sources.tsv
pins every archive (URL, size, sha256): the metadata archive and the blob archives that hold a clip frame.
`fetch` downloads the pinned archives (--poses-only: the metadata only); `prepare` extracts the six metadata JSONs the
index reads and the CAM_FRONT members of ids/nuscenes.members.txt (the clip frames only), checks each against its pin,
and cuts the published windows.

`NuScenesIndex` is the index of the original builder:
  fetch   streams each blob archive once and extracts only the members of `wanted_cam_front.txt`.
  index   streams sample_data.json and ego_pose.json into a per-scene cache (index_val.pkl) for
          the 150 official val scenes (vendored list) and prints the fit-study gate numbers.
  plan    (maintainer, how ids/nuscenes.ids.parquet was made) places non-overlapping 8.4 s windows per scene:
          nominal slot = first sample_data ts + 0.1 s
          + w * 8.4 s, anchor t0 snapped to the nearest CAM_FRONT frame, 10 Hz grid rebuilt from it
          (t_ws = t0 - 1.9 s), poses interpolated off the union-of-sensors pose grid (worst
          neighbour <= 50 ms), yaw-only rebase to the window start, frozen-pose windows
          (< 1 cm over 6.4 s) excluded, clip frames = nearest CAM_FRONT to t0 - 2.0 + i / 8 s
          (max phase error 125 ms, no duplicates). uuid = nsval:<scene>:<t0_cam_us>.
The clip is the 16 JPEGs per window, full-frame 1600x900 squashed to 256x256 (`stretch_full`).
"""
from __future__ import annotations

import csv
import json
import os
import pickle
import tarfile
from pathlib import Path

import numpy as np

from .builder_base import Builder, data_file, limited, read_lines
from ..formats import N_FUTURE, N_PAST, N_POSES, WindowWriter, rebase_to_window_start, squash, yaw_to_quat
from .base import SetReader, WindowAdapter, read_tsv, say, sha256_file

CAMERA = "CAM_FRONT"
DT_US = 100_000
CLIP_FRAMES, CLIP_FPS = 16, 8.0
STRIDE_US = 8_400_000
CLIP_LEAD_US = 2_000_000
ANCHOR_OFFSET_US = (N_PAST - 1) * DT_US
MAX_NEIGHBOUR_US = 50_000
MAX_PHASE_US = 125_000
FROZEN_DISP_M = 0.01
MOVING_DISP_M = 2.0
SPLIT_META = {"val": "v1.0-trainval", "test": "v1.0-test"}


def quat_yaw_wxyz(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    return np.arctan2(2 * (x * y + w * z), 1 - 2 * (y * y + z * z))


def _load_json(path: Path):
    with open(path) as f:
        return json.load(f)


def _stream_json(path: Path):
    """Yield dicts from a top-level JSON array without loading it whole (ijson if available)."""
    try:
        import ijson
    except ImportError:
        for item in _load_json(path):
            yield item
        return
    with open(path, "rb") as f:
        yield from ijson.items(f, "item", use_float=True)


def window_poses(sc: dict, t_ws: int):
    """(84, 3) positions + (84,) yaw on the 10 Hz grid from t_ws; pose gaps over 50 ms fail the window."""
    ts = sc["pose_ts"]
    want = t_ws + np.arange(N_POSES, dtype=np.int64) * DT_US
    if want[0] < ts[0] or want[-1] > ts[-1]:
        raise ValueError("window outside pose span")
    idx = np.clip(np.searchsorted(ts, want), 1, len(ts) - 1)
    near = np.minimum(np.abs(want - ts[idx - 1]), np.abs(ts[idx] - want))
    if near.max() > MAX_NEIGHBOUR_US:
        raise ValueError(f"pose gap: nearest native {near.max() / 1000:.1f} ms")
    tf, pf = want.astype(np.float64), ts.astype(np.float64)
    pos = np.column_stack([np.interp(tf, pf, sc["pose_pos"][:, i]) for i in range(3)])
    yaw = np.arctan2(np.interp(tf, pf, np.sin(sc["pose_yaw"])), np.interp(tf, pf, np.cos(sc["pose_yaw"])))
    return pos, yaw


def anchor_pose(sc: dict, t0: int) -> None:
    """The anchor CAM_FRONT timestamp must have an exact native pose row."""
    i = int(np.searchsorted(sc["pose_ts"], t0))
    if i >= len(sc["pose_ts"]) or int(sc["pose_ts"][i]) != int(t0):
        raise ValueError(f"no exact pose row at anchor {t0}")


def place_windows(sc: dict):
    """Deterministic non-overlapping (t0_cam, t_ws) pairs in microseconds (one anchor, camera-snapped)."""
    base = max(int(sc["pose_ts"][0]), int(sc["cam_ts"][0])) + DT_US
    cam = sc["cam_ts"]
    out, w = [], 0
    while True:
        nominal = base + w * STRIDE_US
        w += 1
        t0_cam = int(cam[int(np.argmin(np.abs(cam - (nominal + ANCHOR_OFFSET_US))))])
        t_ws = t0_cam - ANCHOR_OFFSET_US
        t_end = t_ws + (N_POSES - 1) * DT_US
        if nominal + (N_POSES - 1) * DT_US > int(sc["pose_ts"][-1]):
            break
        if t_ws < int(sc["pose_ts"][0]) or t_end > int(sc["pose_ts"][-1]) or t_end > int(cam[-1]):
            break
        out.append((t0_cam, t_ws))
    return out


def clip_frames(sc: dict, t0: int):
    """Nearest CAM_FRONT index per clip timestamp t0 - 2.0 + i / 8 s, plus the max phase error (us)."""
    cam = sc["cam_ts"]
    want = t0 - CLIP_LEAD_US + np.round(np.arange(CLIP_FRAMES) * 1e6 / CLIP_FPS).astype(np.int64)
    idx = np.clip(np.searchsorted(cam, want), 1, len(cam) - 1)
    left = (want - cam[idx - 1]) < (cam[idx] - want)
    pick = np.where(left, idx - 1, idx)
    err = int(np.abs(cam[pick] - want).max())
    if len(np.unique(pick)) != CLIP_FRAMES:
        raise ValueError("duplicate clip frame (camera dropout)")
    if err > MAX_PHASE_US:
        raise ValueError(f"clip phase error {err / 1000:.1f} ms")
    return [int(i) for i in pick], err


def _write_csv(path: Path, rows: list, default_cols=("window_id",)) -> None:
    cols = list(rows[0]) if rows else list(default_cols)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


class NuScenesIndex(Builder):
    """The scene index (and the maintainer plan) the adapter reads; not a registered builder."""
    name = "nuscenes"
    set_name = "nuscenes"
    description = "nuScenes v1.0 val, 272 windows of 8.4 s on the official 150 val scenes"
    raw_source = "nuScenes v1.0-trainval metadata + CAM_FRONT JPEGs (nuscenes.org, CC BY-NC-SA 4.0)"
    access = "nuscenes.org account; metadata JSONs under meta_root; imagery via blobs=DIR (tarballs) or frames_root=DIR"
    OPTIONS = {
        "meta_root": "directory holding v1.0-trainval/ (scene.json, sample.json, sample_data.json, ego_pose.json, ...)",
        "frames_root": "directory holding samples/CAM_FRONT/*.jpg and sweeps/CAM_FRONT/*.jpg (extracted blobs)",
        "blobs": "directory of v1.0-trainval*_blobs.tgz; fetch extracts the wanted CAM_FRONT JPEGs into frames_root",
        "split": "val (default) or test",
        "scene_names": "override the vendored official scene list (one name per line)",
    }

    # ------------------------------------------------------------------ helpers
    @property
    def split(self) -> str:
        return str(self.opt("split", "val"))

    @property
    def index_path(self) -> Path:
        return self.work_dir / f"index_{self.split}.pkl"

    def scene_names(self) -> list:
        p = self.opt_path("scene_names") or data_file(f"nuscenes_{self.split}_scenes.txt")
        return sorted(read_lines(p))

    def _index(self) -> dict:
        if not self.index_path.exists():
            raise FileNotFoundError(f"{self.index_path} missing: run the index stage first")
        with open(self.index_path, "rb") as f:
            return pickle.load(f)

    # ------------------------------------------------------------------ stages
    def fetch(self) -> None:
        blobs = self.opt_path("blobs")
        frames_root = self.opt_path("frames_root")
        wanted_path = self.out_dir / "wanted_cam_front.txt"
        if blobs is None:
            self.log("fetch: download v1.0-trainval metadata + blobs from nuscenes.org; then either extract the "
                     "members in wanted_cam_front.txt (written by plan) into frames_root, or re-run fetch with "
                     "blobs=DIR to have this stage do it")
            return
        if not wanted_path.exists():
            raise FileNotFoundError("run the plan stage before fetch with blobs=DIR (it writes wanted_cam_front.txt)")
        if frames_root is None:
            raise ValueError("frames_root is required with blobs")
        wanted = set(read_lines(wanted_path))
        done = {w for w in wanted if (frames_root / w).exists()}
        self.log(f"fetch: {len(wanted)} wanted JPEGs, {len(done)} already extracted")
        for tgz in sorted(blobs.glob("*blobs*.tgz")) + sorted(blobs.glob("*blobs*.tar")):
            need = wanted - done
            if not need:
                break
            self.log(f"  streaming {tgz.name}")
            with tarfile.open(tgz, "r|*") as tf:
                for m in tf:
                    if m.name in need:
                        tf.extract(m, frames_root)
                        done.add(m.name)
        self.log(f"fetch: {len(done)}/{len(wanted)} extracted")

    def index(self) -> None:
        meta_root = self.opt_path("meta_root")
        if meta_root is None:
            raise ValueError("index needs meta_root=DIR")
        meta = meta_root / SPLIT_META[self.split]
        want_names = set(limited(self.scene_names(), self.limit))
        scenes = {s["token"]: s for s in _load_json(meta / "scene.json") if s["name"] in want_names}
        if len(scenes) != len(want_names):
            raise RuntimeError(f"{self.split}: {len(scenes)} scenes found for {len(want_names)} official names")
        self.log(f"index: {len(scenes)} scenes")
        sensors = {s["token"]: s["channel"] for s in _load_json(meta / "sensor.json")}
        cs = _load_json(meta / "calibrated_sensor.json")
        cs_channel = {c["token"]: sensors[c["sensor_token"]] for c in cs}
        cs_calib = {c["token"]: c for c in cs}
        sample_scene = {s["token"]: s["scene_token"] for s in _load_json(meta / "sample.json")}
        rows = {t: [] for t in scenes}
        n_seen = 0
        for r in _stream_json(meta / "sample_data.json"):
            n_seen += 1
            sc = sample_scene.get(r["sample_token"])
            if sc in rows:
                rows[sc].append((int(r["timestamp"]), r["ego_pose_token"], cs_channel[r["calibrated_sensor_token"]],
                                 r["filename"], r["calibrated_sensor_token"]))
        want_pose = {tok for v in rows.values() for (_, tok, _, _, _) in v}
        poses = {}
        n_pose_total = 0
        for p in _stream_json(meta / "ego_pose.json"):
            n_pose_total += 1
            if p["token"] in want_pose:
                poses[p["token"]] = (int(p["timestamp"]), p["translation"], p["rotation"])
        if len(poses) != len(want_pose):
            raise RuntimeError(f"{len(want_pose) - len(poses)} ego_pose rows missing")
        index = {"split": self.split, "n_sample_data_total": n_seen, "n_ego_pose_total": n_pose_total, "scenes": {}}
        max_off = 0
        for tok, s in scenes.items():
            rs = sorted(rows[tok])
            pose_ts, pos, quat, cam_ts, cam_files, cam_cs = [], [], [], [], [], []
            for ts, ptok, chan, fname, cstok in rs:
                pts, tr, ro = poses[ptok]
                pose_ts.append(pts); pos.append(tr); quat.append(ro)
                if chan == CAMERA:
                    cam_ts.append(ts); cam_files.append(fname); cam_cs.append(cstok)
                    max_off = max(max_off, abs(pts - ts))
            pose_ts = np.asarray(pose_ts, dtype=np.int64); pos = np.asarray(pos, dtype=np.float64)
            quat = np.asarray(quat, dtype=np.float64)
            order = np.argsort(pose_ts, kind="stable")
            pose_ts, pos, quat = pose_ts[order], pos[order], quat[order]
            keep = np.concatenate([[True], np.diff(pose_ts) > 0])
            cam_order = np.argsort(np.asarray(cam_ts, dtype=np.int64), kind="stable")
            index["scenes"][s["name"]] = {
                "scene_token": tok, "pose_ts": pose_ts[keep], "pose_pos": pos[keep],
                "pose_yaw": quat_yaw_wxyz(quat[keep]), "pose_quat": quat[keep],
                "cam_ts": np.asarray(cam_ts, dtype=np.int64)[cam_order], "cam_files": [cam_files[i] for i in cam_order],
                "cam_cs_token": cam_cs[cam_order[0]], "first_sample_data_ts": int(min(r[0] for r in rs))}
        index["max_pose_cam_offset_us"] = max_off
        index["calib"] = {sc["cam_cs_token"]: cs_calib[sc["cam_cs_token"]] for sc in index["scenes"].values()}
        with open(self.index_path, "wb") as f:
            pickle.dump(index, f, protocol=4)
        n_cam = sum(len(s["cam_ts"]) for s in index["scenes"].values())
        self.log(f"index: {n_cam:,} {CAMERA} rows, max |pose ts - cam ts| {max_off} us -> {self.index_path}")

    def plan(self) -> None:
        index = self._index()
        writer = WindowWriter(self.out_dir, clip_style="uuid", resume=False)
        window_ids, excluded, stats, wanted, skipped = [], [], [], [], []
        for name in sorted(index["scenes"]):
            sc = index["scenes"][name]
            placed = place_windows(sc)
            for (a, _), (b, w_b) in zip(placed, placed[1:]):
                if w_b < a - ANCHOR_OFFSET_US + (N_POSES - 1) * DT_US:
                    raise RuntimeError(f"{name}: windows overlap after camera snap")
            for wi, (t0_cam, t_ws) in enumerate(placed):
                try:
                    pos, yaw = window_poses(sc, t_ws)
                    anchor_pose(sc, t0_cam)
                    pick, phase_us = clip_frames(sc, t0_cam)
                except ValueError as e:
                    skipped.append(f"{name}:{wi}: {e}")
                    continue
                pos_w, yaw_w = rebase_to_window_start(pos, yaw)
                pose = np.concatenate([pos_w, yaw_to_quat(yaw_w)], axis=1)
                fut = pose[N_PAST:]
                disp = float(np.linalg.norm(fut[-1, :2] - pose[N_PAST - 1, :2]))
                path = float(np.linalg.norm(np.diff(fut[:, :2], axis=0), axis=1).sum())
                uuid = f"ns{self.split}:{name}:{t0_cam}"
                if disp < FROZEN_DISP_M:
                    excluded.append({"window_id": uuid, "reason": "frozen_pose", "disp_m": disp, "path_m": path})
                    continue
                window_ids.append(uuid)
                stats.append({"window_id": uuid, "scene": name, "window_idx": wi, "t_ws_us": t_ws, "t0_cam_us": t0_cam,
                              "clip_phase_err_us": phase_us, "disp_6p4s_m": disp, "path_6p4s_m": path,
                              "mean_speed_mps": path / (N_FUTURE * DT_US / 1e6), "moving": int(disp >= MOVING_DISP_M)})
                files = [sc["cam_files"][i] for i in pick]
                wanted += files + [sc["cam_files"][int(np.argmin(np.abs(sc["cam_ts"] - t0_cam)))]]
                writer.add_poses_only(uuid, wi, pose[:N_PAST], fut,
                                      extra={"scene": name, "t0_cam_us": int(t0_cam), "clip_frames": files})
        writer.flush()
        _write_csv(self.out_dir / "window_ids.csv", [{"window_id": w} for w in window_ids])
        _write_csv(self.out_dir / "excluded_windows.csv", excluded, ("window_id", "reason", "disp_m", "path_m"))
        _write_csv(self.out_dir / "window_stats.csv", stats)
        (self.out_dir / "wanted_cam_front.txt").write_text("\n".join(sorted(set(wanted))) + "\n")
        (self.out_dir / "skipped_windows.txt").write_text("\n".join(skipped) + "\n")
        self.log(f"plan: kept {len(stats)}, frozen-excluded {len(excluded)}, skipped {len(skipped)}, "
                 f"wanted JPEGs {len(set(wanted)):,}")
        self.mark("plan", windows=len(stats))


META = "meta"       # <raw>/meta/v1.0-trainval/*.json, extracted from the meta archive
FRAMES = "frames"   # <raw>/frames/{samples,sweeps}/CAM_FRONT/*.jpg, extracted from the blobs


class NuScenesSet(SetReader):
    """The published id carries scene, t0_cam_us and clip_frames. Poses come from the index through window_poses at
    t_ws = t0 - 1.9 s; the clip frames are re-picked with clip_frames and must equal the id's (tier A); the frames read
    are the id's."""

    def rows(self) -> list:
        return read_tsv(self.sources)

    def members(self) -> list:
        return [line.split(None, 1) for line in open(self.pin(".members.txt"))]

    def archives_needed(self, poses_only: bool = False) -> dict:
        """archive part -> its rows (blobs, blobs_camera), for every part holding a clip member, plus meta."""
        need = {"meta": [r for r in self.rows() if r["kind"] == "meta"]}
        for r in [] if poses_only else self.rows():
            if r["kind"] in ("blobs", "blobs_camera") and int(r["n_clip_members"]) > 0:
                need.setdefault(r["archive"].split("_blobs")[0], []).append(r)
        return need

    def fetch(self, poses_only: bool = False, kinds: str = "meta,blobs_camera", **opts) -> None:
        import urllib.request
        kinds = {"meta"} if poses_only else set(kinds.split(","))
        for part, rows in sorted(self.archives_needed(poses_only).items()):
            for r in rows:
                if r["kind"] not in kinds:
                    continue
                dst = self.raw / r["archive"]
                if dst.exists() and dst.stat().st_size == int(r["bytes"]):
                    continue
                say(f"fetch: {r['url']} ({int(r['bytes']) / 1e9:.1f} GB)")
                dst.parent.mkdir(parents=True, exist_ok=True)
                tmp = dst.with_name(dst.name + ".part")
                with urllib.request.urlopen(r["url"]) as src, open(tmp, "wb") as f:
                    for b in iter(lambda: src.read(1 << 24), b""):
                        f.write(b)
                os.replace(tmp, dst)

    def verify(self, poses_only: bool = False) -> dict:
        bad, touched = [], []
        for part, rows in sorted(self.archives_needed(poses_only).items()):
            present = [r for r in rows if (self.raw / r["archive"]).exists()]
            if not present:
                bad.append(f"missing {' or '.join(r['archive'] for r in rows)}")
                continue
            for r in present:   # every copy present is checked, not just the first
                p = self.raw / r["archive"]
                if p.stat().st_size != int(r["bytes"]):
                    bad.append(f"size {r['archive']}: {p.stat().st_size} != {r['bytes']}")
                    continue
                got = sha256_file(p)
                if got != r["sha256"]:
                    bad.append(f"sha256 {r['archive']}: {got} != {r['sha256']}")
                touched.append({"path": r["archive"], "bytes": int(r["bytes"]), "sha256": got})
        extracted = self.verify_extracted(poses_only)
        return {"archives": len(touched), "problems": bad + extracted["problems"], "touched": touched,
                "extracted": {k: v for k, v in extracted.items() if k != "problems"}}

    def verify_extracted(self, poses_only: bool = False) -> dict:
        """The meta JSONs under meta/ and the clip members under frames/, where already extracted."""
        bad, n_meta, n_frames = [], 0, 0
        for r in self.rows():
            if r["kind"] == "meta_member":
                p = self.raw / META / r["member"]
                if p.exists():
                    n_meta += 1
                    if p.stat().st_size != int(r["bytes"]) or sha256_file(p) != r["sha256"]:
                        bad.append(f"meta member {r['member']} differs from the pin")
        for want, rel in [] if poses_only else self.members():
            p = self.raw / FRAMES / rel.strip()
            if p.exists():
                n_frames += 1
                if sha256_file(p) != want:
                    bad.append(f"frame {rel.strip()} differs from nuscenes.members.txt")
        return {"meta_members": n_meta, "frame_members": n_frames, "problems": bad}

    def index_builder(self, work: Path) -> NuScenesIndex:
        return NuScenesIndex(work, meta_root=str(self.raw / META), frames_root=str(self.raw / FRAMES), blobs=str(self.raw))

    def extract(self, work: Path, clips: bool = True) -> None:
        """meta: the six JSONs the index reads; frames: the index's fetch stage over the blobs, with
        wanted_cam_front.txt = nuscenes.members.txt (the clip members only, not the anchors)."""
        meta_dir = self.raw / META
        want = [r["member"] for r in self.rows() if r["kind"] == "meta_member"]
        if not all((meta_dir / m).exists() for m in want):
            say("extracting the metadata JSONs")
            with tarfile.open(self.raw / "v1.0-trainval_meta.tgz", "r|*") as tf:
                for m in tf:
                    if m.name in want:
                        tf.extract(m, meta_dir)
        members = [rel.strip() for _, rel in self.members()]
        if not clips or all((self.raw / FRAMES / m).exists() for m in members):
            return
        b = self.index_builder(work)
        (b.out_dir / "wanted_cam_front.txt").write_text("\n".join(sorted(members)) + "\n")
        b.fetch()

    def open(self, work: Path, clips: bool = True) -> None:
        self.extract(work, clips)
        again = self.verify_extracted(not clips)
        if again["problems"]:
            raise SystemExit("after extraction: " + "; ".join(again["problems"][:5]))
        b = self.index_builder(work)
        if not b.index_path.exists():
            b.index()
        self.index = b._index()

    def window(self, row: dict):
        sc = self.index["scenes"][row["scene"]]
        t0 = int(row["t0_cam_us"])
        pos, yaw = window_poses(sc, t0 - ANCHOR_OFFSET_US)
        anchor_pose(sc, t0)
        pick, _ = clip_frames(sc, t0)
        files = [sc["cam_files"][i] for i in pick]
        pos_w, yaw_w = rebase_to_window_start(pos, yaw)
        pose = np.concatenate([pos_w, yaw_to_quat(yaw_w)], axis=1)
        return pose[:N_PAST], pose[N_PAST:], {"scene": row["scene"], "t0_cam_us": t0, "clip_frames": files}, files

    def frames(self, frame_ids) -> list:
        import cv2
        from ...presentation import present
        out = []
        for rel in frame_ids:
            img = cv2.imread(str(self.raw / FRAMES / rel), cv2.IMREAD_COLOR)
            if img is None:
                raise FileNotFoundError(rel)
            out.append(squash(present(img, self.presentation)))   # stretch_full, lens-matched first when asked
        return out


class NuScenes(WindowAdapter):
    name = "nuscenes"
    sets = ("nuscenes",)
    reader = NuScenesSet
    source = "nuScenes v1.0-trainval (nuscenes.org; archives as ids/nuscenes.sources.tsv lists them)"
    access = "a nuscenes.org account with the licence accepted; the metadata archive and the blob archives that hold a clip frame"
    licence = "CC BY-NC-SA 4.0 (nuScenes terms of use)"


__all__ = ["NuScenes", "NuScenesSet", "NuScenesIndex", "place_windows", "window_poses", "clip_frames"]
