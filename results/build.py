"""The published BADAS-3.0 numbers on public benchmarks, extracted from the pinned golden.json of each arm.

    python results/build.py --fetch                       download the golden.json of the three arms with a public dataset
                                                          repo (future_trajectory, ncap, dca) at the commits
                                                          benchmarks/*/harness/pins.json pin; the other arms are kept from
                                                          the committed JSON; write results/*.json and results/README.md
    python results/build.py --golden-dir DIR              every arm from local copies: DIR/<arm>/golden.json (arm: future_trajectory,
                                                          ncap or ncap_crash_avoidance, dca or dca_bench, ego_pose_2s,
                                                          ego_pose_full_video, ego_speed_v0, collision_risk); an arm without a
                                                          copy is kept from the committed JSON
    python results/build.py --check                       re-render README.md from the committed JSON and compare (offline)
    python results/build.py --check --golden-dir DIR      also re-extract the JSON from the goldens and compare

Only numbers, model names, set names and the identity of each source (HF repo, tag, commit, sha256 of golden.json) are copied:
the prose fields of the goldens stay in the dataset repos. Sets built from Nexar data that is not released are left out.
The ego-pose, speed and collision-risk goldens live in dataset repos that also hold third-party pixels, which stay
private: their source is recorded as the golden's version and sha256 only, and they are rebuilt from local copies.
Standard library only (huggingface_hub for --fetch)."""
import argparse
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
ARMS = ("future_trajectory", "ncap", "dca", "ego_pose_2s", "ego_pose_full_video", "ego_speed_v0", "collision_risk", "kitti_full")
PUBLIC_REPO_ARMS = ("future_trajectory", "ncap", "dca")         # pins.json names a public dataset repo
GOLDEN_DIRS = {"ncap": ("ncap", "ncap_crash_avoidance"), "dca": ("dca", "dca_bench"),   # --golden-dir names per arm
               "kitti_full": ("ego_pose_full_video",)}                                # KITTI drives: that golden's protocol
# Sets built from Nexar data that is not released: never extracted
INTERNAL_SETS = ("nexar_3d_recon", "nexar_manual_gt", "nexar-long", "long_tail_sliding")
EGO_ALIGN = ("none", "se3", "sim3")
SPEED_KEYS = ("n", "mae_mps", "median_ae_mps", "rmse_mps", "bias_mps", "median_rel_err", "within_10pct", "within_20pct",
              "pearson_r")
RISK_SETS = ("kaggle_single_window", "kaggle_sliding", "dad_sliding", "dota_sliding", "dada2000_sliding")
HORIZONS = ("1.0s", "3.0s", "4.0s", "5.0s", "6.4s")


def pins(arm):
    if arm not in PUBLIC_REPO_ARMS:
        return None
    p = json.load(open(os.path.join(ROOT, "benchmarks", arm, "harness", "pins.json")))
    if arm == "future_trajectory":
        b = p["public"]
    elif arm == "ncap":
        b = p["inputs"]["ledgers"]
    else:
        b = p["inputs"]
    return {"hf_repo": b["hf_repo"], "hf_tag": b["hf_tag"], "hf_dataset_commit": b["hf_dataset_commit"]}


def fetch(arm):
    from huggingface_hub import hf_hub_download
    s = pins(arm)
    return hf_hub_download(s["hf_repo"], "golden.json", repo_type="dataset", revision=s["hf_dataset_commit"])


def source(arm, path):
    sha = hashlib.sha256(open(path, "rb").read()).hexdigest()
    if arm in PUBLIC_REPO_ARMS:
        return {**pins(arm), "golden_sha256": sha}
    return {"benchmark": arm, "version": json.load(open(path)).get("version"), "golden_sha256": sha}


def _num(v):
    return round(float(v), 6)


def extract_trajectory(g):
    sets = {k: {"source": d["source"], "windows": d["windows"], "ground_truth": d["ground_truth"]}
            for k, d in g["datasets"].items() if d.get("public")}
    keep = [f"{m}_{h}" for m in ("minade6", "minfde6", "ade1", "fde1", "ade1_base", "fde1_base") for h in HORIZONS]
    models = {}
    for name, m in g["models"].items():
        cells = {}
        for s, c in m["results"].items():
            if s not in sets:
                continue
            cell = {"n_ok": int(c["n_ok"]), "metrics": {k: _num(c["metrics"][k]) for k in keep if k in c["metrics"]}}
            pub = c.get("hf") if isinstance(c.get("hf"), dict) else {}
            if pub.get("predictions"):
                cell["predictions"] = pub["predictions"]
                cell["predictions_sha256"] = pub.get("predictions_sha256")
            cells[s] = cell
        if cells:                      # rows scored on unreleased sets only are left out
            models[name] = cells
    return {"sets": sets, "models": models}


def extract_ncap(g):
    models = {}
    for name, m in g["models"].items():
        rows = {}
        for rig, c in m["results"].items():
            c = c[0] if isinstance(c, list) else c
            rows[rig] = {"cameras": c.get("cameras"), "sampling": c.get("sampling"),
                         "metrics": {k: _num(v) for k, v in sorted(c["metrics"].items())}}
        models[name] = rows
    return {"models": models}


def extract_dca(g):
    # DCA_SOURCE: the published row is the golden's (the hosted Nexar clips, the path of record). When the public-clip
    # path becomes the record, its golden.json replaces this one at the pins.json commit; the extract is unchanged.
    models = {}
    for name, m in g["models"].items():
        for s, c in m["results"].items():
            models[name] = {k: _num(v) for k, v in c.items()}
    return {"set": next(iter(next(iter(g["models"].values()))["results"])), "models": models}


def _sets(g, keys=("source", "windows", "ground_truth")):
    return {k: {f: d[f] for f in keys if f in d} for k, d in g["datasets"].items() if k not in INTERNAL_SETS}


def _rows(g, sets, cell):
    """{display name: {set: cell(c)}} over the public sets; `method` keeps the golden's key."""
    models = {}
    for key, m in g["models"].items():
        cells = {s: cell(c) for s, c in m["results"].items() if s in sets}
        if cells:
            models[m.get("config", {}).get("name") or key] = {"method": key, "results": cells}
    return models


def extract_ego(g):
    sets = _sets(g)

    def cell(c):
        return {"n": int(c["n_windows_scored"]), "ate_m": {a: {k: _num(v) for k, v in c["metrics"][a].items() if k != "n"}
                                                            for a in EGO_ALIGN if a in c["metrics"]}}
    return {"sets": sets, "models": _rows(g, sets, cell)}


KITTI_DRIVES = [f"{i:02d}" for i in range(1, 11)]          # the drives the published means are over (01-10)


def extract_kitti_full(g):
    """The BADAS rows of the golden's protocol.kitti_full_drives: "<t_rel> t_rel / <ATE> ATE (...)" -> numbers. The rows
    the golden marks "extern" (quoted from another method's release) are not ours and are left out."""
    import re
    rows = {}
    for method, v in g["protocol"]["kitti_full_drives"].items():
        if v.get("run") != "ok" or not method.startswith("badas:"):
            continue
        m = re.match(r"\s*([\d.]+) t_rel / ([\d.]+) ATE", v["value"])
        display = next((c.get("display") for c in g["models"].get(method, {}).get("results", {}).values() if c.get("display")), method)
        rows[display] = {"method": method, "t_rel_pct": _num(float(m.group(1))), "ate_m": _num(float(m.group(2)))}
    return {"drives": KITTI_DRIVES, "metric": "devkit t_rel (%) and ATE (m, no alignment), mean over the drives",
            "per_drive": None, "models": rows}


def extract_speed(g):
    sets = _sets(g)

    def cell(c):
        d = {k: (int(c["metrics"][k]) if k == "n" else _num(c["metrics"][k])) for k in SPEED_KEYS if k in c["metrics"]}
        if "k" in c:
            d["speed_factor"] = _num(c["k"])
        fw = c.get("on_fewshot_windows") or {}
        if "mae_mps" in fw:                   # the windows the few-shot row is scored on: one common set for every row
            d["n_fewshot_windows"] = int(fw["n"])
            d["mae_mps_fewshot_windows"] = _num(fw["mae_mps"])
        return d
    return {"sets": sets, "models": _rows(g, sets, cell)}


def extract_risk(g):
    sets = {k: {f: d[f] for f in ("title", "clips", "positives") if f in d} for k, d in g["datasets"].items() if k in RISK_SETS}

    def nums(d):
        return {k: _num(v) for k, v in d.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}

    models = {}
    for name, m in g["models"].items():
        cells = {s: {"n_total": int(c["n_total"]), "n_positive": int(c["n_positive"]), "metrics": nums(c["metrics"]),
                     "groups": {gr: nums(v) for gr, v in (c.get("groups") or {}).items()}}
                 for s, c in m["results"].items() if s in sets}
        if cells:
            models[name] = cells
    return {"sets": sets, "models": models}


EXTRACT = {"future_trajectory": extract_trajectory, "ncap": extract_ncap, "dca": extract_dca, "ego_pose_2s": extract_ego,
           "ego_pose_full_video": extract_ego, "ego_speed_v0": extract_speed, "collision_risk": extract_risk,
           "kitti_full": extract_kitti_full}
OUT = {"future_trajectory": "trajectory.json", "ncap": "ncap.json", "dca": "dca.json", "ego_pose_2s": "ego_pose_2s.json",
       "ego_pose_full_video": "ego_pose_full_video.json", "ego_speed_v0": "ego_speed_v0.json", "collision_risk": "risk.json",
       "kitti_full": "kitti_full.json"}


def golden_in(d, arm):
    for name in GOLDEN_DIRS.get(arm, (arm,)):
        p = os.path.join(d, name, "golden.json")
        if os.path.isfile(p):
            return p
    return None


# DCA: the two BADAS-3.0 rows are published from the public path (the Kaggle clips of nexar-ai/nexar_collision_prediction
# plus the metadata layer of badas3.eval.datasets.dca), recorded in benchmarks/dca/public/row.json; the golden's numbers
# for them, from the internal NRE clips, are kept beside as passes_internal_clips. Every other row is the golden's.
DCA_PUBLIC = os.path.join(ROOT, "benchmarks", "dca", "public", "row.json")
DCA_PUBLIC_ROWS = {"badas3 3.2.0": "BADAS-3.0 + K-way video, camera v0", "exp002": "BADAS-3.0 video, camera v0"}


# DCA twins (benchmarks/dca/twins/): every row scored on its incidents and on a hazard-free twin of each, the pair rule
# of the paper's Tables 4 and 5. The record is benchmarks/dca/twins/summary.json, a byte copy of the dataset repo's
# results/twins/summary.json at the pins.json commit (pins.json `twins.outputs` holds its sha256).
DCA_TWINS = os.path.join(ROOT, "benchmarks", "dca", "twins", "summary.json")
DCA_TWIN_ROWS = {"full_brake": "Full brake, 6 m/s^2", "recorded": "Recorded human driver",
                 "badas3_320": "BADAS-3.0 + K-way video, camera v0", "exp002": "BADAS-3.0 video, camera v0",
                 "alpamayo_r1_front": "Alpamayo R1 10B", "alpamayo2_super_front": "A2S 34B",
                 "alpamayo_15_front": "Alpamayo 1.5", "qwen_drive_sft_argmax": "Qwen-Drive sft",
                 "qwen_drive_rl_argmax": "Qwen-Drive rl", "simwam_sft_argmax": "SimWAM sft", "simwam_rl_argmax": "SimWAM rl"}
def apply_dca_twins(d):
    rec = json.load(open(DCA_TWINS))
    for key, name in DCA_TWIN_ROWS.items():
        r, m = rec["rows"][key], d["models"][name]
        # every model row is published from the public clips (incidents and twins); the golden's number, from the
        # internal clips the reconstructions were made from, is kept as passes_internal_clips
        if r["source"] != "control":
            m.setdefault("passes_internal_clips", m["passes"])
            for k in ("passes_min", "passes_max"):
                m.pop(k, None)
            m["passes"] = float(r["incident_pass"])
            if r["draws"] > 1:
                m["passes_min"], m["passes_max"] = float(r["incident_pass_min"]), float(r["incident_pass_max"])
        m.update({k: float(r[k]) for k in ("incident_pass_drivable", "twin_fp_rate", "pair_pass")})
    pins = json.load(open(os.path.join(ROOT, "benchmarks", "dca", "harness", "pins.json")))["twins"]
    d["twins"] = {"record": "benchmarks/dca/twins/", "summary_sha256": pins["outputs"]["summary.json"],
                  "n_incidents": rec["n_incidents"], "n_twins": rec["n_twins"], "prefix": pins["prefix"]}
    return d


def apply_dca_public(d):
    rec = json.load(open(DCA_PUBLIC))
    for key, name in DCA_PUBLIC_ROWS.items():
        m = d["models"][name]
        d["models"][name] = {"passes": float(rec["rows"][key]["passes"]), "clips": float(rec["rows"][key]["clips"]),
                             "passes_internal_clips": m["passes"]}
    d["public_path"] = {"record": "benchmarks/dca/public/", "ids": rec["ids"], "weights_revision": rec["revision"]}
    return d




def extract(golden_paths):
    """{arm: extract} for the arms with a golden path; the others from the committed JSON."""
    out = {}
    for arm in ARMS:
        p = golden_paths.get(arm)
        if p:
            out[arm] = {"source": source(arm, p), **EXTRACT[arm](json.load(open(p)))}
            if arm == "dca":                       # freshly extracted: the BADAS rows come from the public path
                out[arm] = apply_dca_twins(apply_dca_public(out[arm]))
        else:
            out[arm] = json.load(open(os.path.join(HERE, OUT[arm])))
    return out


def dumps(d):
    return json.dumps(d, indent=1, ensure_ascii=False, sort_keys=False) + "\n"


def _f(v, nd=3):
    return "–" if v is None else f"{v:.{nd}f}"


def _src(s):
    # the org nexar-ai is empiricearth since 2026-11-16: the pins and the JSON keep the name each dataset was released
    # under (it redirects); the page names the current one
    repo = s["hf_repo"].replace("nexar-ai/", "empiricearth/", 1)
    return f"`{repo}` at `{s['hf_tag']}` (commit `{s['hf_dataset_commit'][:8]}`), `golden.json` sha256 `{s['golden_sha256'][:16]}…`"


def render(data):
    t, n, d = data["future_trajectory"], data["ncap"], data["dca"]
    L = ["# Results", "",
         "The BADAS-3.0 numbers on public benchmarks, and how to reproduce each table. Every number below is generated by",
         "`results/build.py` from the `golden.json` of the benchmark's Hugging Face dataset repo, at the commit",
         "`benchmarks/<arm>/harness/pins.json` pins; the JSON files next to this page hold the full extract. Do not edit this",
         "page by hand: `python results/build.py --check` fails when it no longer matches the JSON.", "",
         "Rows other than BADAS-3.0 are external planners scored on the same windows; their numbers re-score from the",
         "shipped predictions, but their models are not re-run here.", ""]

    sets = list(t["sets"])
    L += ["## Future trajectory", "",
          f"Source: {_src(t['source'])}.", "",
          "Six candidate futures, 6.4 s at 10 Hz, from one 2 s front-camera window. minADE6 / minFDE6: the best of the six",
          "candidates, in metres. Speed source: *camera v0* is video only (the speed head); *few-shot v0* scales the speed head",
          "per camera from ten labelled windows; *sensor v0* integrates the candidates from the recorded speed at the anchor.", "",
          "The three external planners (A2S 34B, Alpamayo R1 10B, Alpamayo 1.5) ran gold-eval-644 at NVIDIA's fixed anchor",
          "(t0 = 5.1 s) on NVIDIA's multi-camera cut (six cameras for A2S 34B, four for the other two); their ground truth",
          "there is that cut's (`recut/README.md`).", "",
          "A dash: not scored at that horizon (Qwen-Drive predicts 5.0 s).", "",
          "| set | source | windows | ground truth |", "|---|---|---:|---|"]
    L += [f"| {s} | {v['source']} | {v['windows']} | {v['ground_truth']} |" for s, v in t["sets"].items()]
    for metric, title in (("minade6_6.4s", "minADE6 at 6.4 s (m)"), ("minfde6_6.4s", "minFDE6 at 6.4 s (m)"),
                          ("minade6_3.0s", "minADE6 at 3.0 s (m)")):
        L += ["", f"### {title}", "", "| model | " + " | ".join(sets) + " |", "|---|" + "---:|" * len(sets)]
        for name, cells in t["models"].items():
            vals = [_f(cells.get(s, {}).get("metrics", {}).get(metric)) for s in sets]
            bold = name.startswith("BADAS-3.0 + K-way")
            L.append(f"| {'**' + name + '**' if bold else name} | " + " | ".join(vals) + " |")
    L += ["", "### Top-1 (the selector's pick) at 6.4 s, K-way rows", "",
          "ADE / FDE of the candidate the K-way selector ranks first; *base* is the trajectory head's own ranking.", "",
          "| model | set | ADE | FDE | base ADE | base FDE |", "|---|---|---:|---:|---:|---:|"]
    for name, cells in t["models"].items():
        if not name.startswith("BADAS-3.0 + K-way"):
            continue
        for s in sets:
            m = cells.get(s, {}).get("metrics", {})
            if "ade1_6.4s" in m:
                L.append(f"| {name} | {s} | {_f(m['ade1_6.4s'])} | {_f(m.get('fde1_6.4s'))} | {_f(m.get('ade1_base_6.4s'))} | {_f(m.get('fde1_base_6.4s'))} |")
    L += ["", "Reproduce (`benchmarks/future_trajectory/README.md`):", "",
          "- **Level 1, re-score** (CPU, no weights): fetch the dataset repo, rebuild the ground truth of a set from upstream with",
          "  `recut.py`, and re-score every cell from the shipped predictions:", "",
          "  ```bash", "  python -m badas3.bench.fetch trajectory --local-dir <snapshot>",
          "  venv/bin/python benchmarks/future_trajectory/harness/rescore_check.py --hf <snapshot> --rebuilt rebuilt --sets av2-sensor,av2-tbv",
          "  ```", "",
          "- **Level 3, re-run the model** on clips you rebuilt (one GPU, about an hour for 24 cells), gated by the per-cell",
          "  deltas in `golden.json` `recut`. The deltas hold in the pinned environment (`harness/env/kway-venv.lock`); on another",
          "  PyTorch the bf16 numerics move near-tied selector picks and the top-1 cells drift by centimetres:", "",
          "  ```bash", "  benchmarks/future_trajectory/rerun/run.sh --python venv-kway/bin/python --bench <bench> --compare hf", "  ```", ""]

    L += ["## Euro NCAP crash avoidance", "", f"Source: {_src(n['source'])}.", "",
          "Scenario pairs played twice, with the hazard (crash twin) and without it (no-crash twin). Score: the protocol score at",
          "0.5 s and 0.25 s before the last-chance instant and at it; *mean* is the headline. FP: the share of no-crash twins on",
          "which the plan brakes harder than 3.5 m/s² over any 0.5 s.", "",
          "| model | rig | mean | lc −0.5 s | lc −0.25 s | lc 0 s | FP lc −0.5 / −0.25 / 0 |", "|---|---|---:|---:|---:|---:|---|"]
    rows = [(name, rig, r) for name, rigs in n["models"].items() for rig, r in rigs.items()]
    rows.sort(key=lambda x: -x[2]["metrics"].get("mean", 0))
    for name, rig, r in rows:
        m = r["metrics"]
        fp = " / ".join(f"{100 * m[k]:.1f}%" for k in ("fp_rate_lc-0.5", "fp_rate_lc-0.25", "fp_rate_lc0") if k in m)
        nm = f"**{name}**" if name.startswith("BADAS-3.0 + K-way") else name
        L.append(f"| {nm} | {rig} | {_f(m.get('mean'))} | {_f(m.get('score_lc-0.5'))} | {_f(m.get('score_lc-0.25'))} | {_f(m.get('score_lc0'))} | {fp} |")
    L += ["", "Reproduce (`benchmarks/ncap/README.md`): level 1 re-derives the tables from the shipped ledgers byte for byte (CPU,",
          "minutes); level 2 re-runs the model on the shipped frames; level 3 re-renders pairs in CARLA.", "",
          "```bash", "python -m badas3.bench.fetch ncap --meta-only",
          "bash benchmarks/ncap/harness/rederive.sh --hf <snapshot> --python <crashbench venv>/bin/python", "```", ""]

    L += ["## DCA-Bench", "", f"Source: {_src(d['source'])}.", "",
          "100 real dashcam collisions, each cut where a 6 m/s² brake along the recorded path still avoids the crash. The model",
          "commits one plan from the 2 s before the cut; the plan passes if its ego box stays 0.3 m clear of every reconstructed",
          "road user for 4 s. Rows with several draws give the mean and the range.", "",
          "Every model row is run from the public clips: the Kaggle test videos of `nexar-ai/nexar_collision_prediction` with",
          "the published metadata layer (`badas3/eval/datasets/ids/dca.kaggle.tsv`): the two BADAS-3.0 rows by `run --task dca`",
          "(record `benchmarks/dca/public/`), the seven external planners by `benchmarks/dca/external/` on inputs cut from the",
          "same clips. In brackets, the same model on the internal reconstruction clips the golden was made from.", ""]
    tw = d.get("twins")
    if tw:
        L += [f"Each incident is also paired with a hazard-free twin: a window of normal driving cut from the same clip before",
              f"the hazard is visible ({tw['n_twins']} of the 100 clips have one inside the public Kaggle clip;",
              "`benchmarks/dca/twins/`). A planner that always brakes passes almost every incident and fails the twins. Every",
              "plan's speed starts at the car's true speed at the cut. *Drivable*: the incident passes and the plan needs no",
              "more than 8.8 m/s² of braking. *Twin FP*: on the twin, more than 3.5 m/s² over any 0.5 s or more than 2.5 m",
              f"sideways. *Pairs*: drivable incident pass and no twin false positive, % of the {tw['n_twins']} pairs.", "",
              "| model | passes / 100 | drivable / 100 | twin FP (%) | pairs (%) |", "|---|---:|---:|---:|---:|"]
    else:
        L += ["| model | passes / 100 |", "|---|---:|"]
    key = (lambda x: -x[1]["pair_pass"]) if tw else (lambda x: -x[1]["passes"])
    for name, c in sorted(d["models"].items(), key=key):
        rng = f" ({c['passes_min']:g}–{c['passes_max']:g})" if "passes_min" in c else ""
        rng += f" [{c['passes_internal_clips']:g} internal clips]" if "passes_internal_clips" in c else ""
        nm = f"**{name}**" if name.startswith("BADAS-3.0 + K-way") else name
        twc = f" | {round(c['incident_pass_drivable'], 2):g} | {c['twin_fp_rate']:.1f} | {c['pair_pass']:.1f}" if tw else ""
        L.append(f"| {nm} | {round(c['passes'], 2):g}{rng}{twc} |")
    L += ["", "Reproduce (`benchmarks/dca/README.md`, `benchmarks/dca/twins/README.md`): the BADAS-3.0 rows from the public",
          "clips, incidents and twins (one GPU, minutes); level 1 re-derives the golden's five result files and the twins'",
          "selection and pair scores byte for byte (CPU, minutes).", "",
          "```bash", "python -m badas3.eval fetch dca --raw RAW --set dca",
          "python -m badas3.eval prepare dca --raw RAW --out OUT --set dca",
          "python -m badas3.eval prepare dca --raw RAW --out OUT --set dca_twins",
          "python -m badas3.eval run --task dca --root OUT/dca --out <dir> --revision 3.10.0 \\",
          "    --cb-python <crashbench venv>/bin/python",
          "python -m badas3.eval run --task dca --root OUT/dca_twins --out <twins dir> --revision 3.10.0 --stages dump",
          "<crashbench venv>/bin/python benchmarks/dca/twins/score_pairs.py --hf <snapshot> \\",
          "    --badas-incidents <dir>/plans --badas-twins <twins dir>/plans --out <pairs dir>",
          "bash benchmarks/dca/harness/rederive.sh --hf <snapshot> --python <crashbench venv>/bin/python", "```", ""]
    L += render_risk(data["collision_risk"]) + render_ego(data["ego_pose_2s"], data["ego_pose_full_video"])
    L += render_speed(data["ego_speed_v0"]) + render_kitti(data["kitti_full"])
    L += ["## Reproducing every table", "",
          "`python -m badas3.eval reproduce <arm>` chains fetch, verify, prepare, run, score and the comparison with these",
          "files, and prints a PASS / FAIL table per number (`docs/EVALUATION.md`). `--dry-run` prints the steps.", "",
          "```bash", "python -m badas3.eval reproduce --list",
          "python -m badas3.eval reproduce trajectory --raw RAW --work WORK --level rescore   # CPU, published predictions",
          "python -m badas3.eval reproduce risk --raw RAW --work WORK --level rerun          # one GPU, the model", "```", ""]
    return "\n".join(L)


def _src_private(s):
    return f"the `{s['benchmark']}` golden.json, version {s['version']}, sha256 `{s['golden_sha256'][:16]}…`"


def render_risk(r):
    sets = list(r["sets"])
    L = ["## Collision risk", "", f"Source: {_src_private(r['source'])}.", "",
         "Clip-level scores from 2 s windows (16 frames at 8 fps); the clip score is the maximum window probability (the",
         "single window on `kaggle_single_window`). AUC and AP at clip level; mAP@TTA: the Kaggle competition metric (mean AP",
         "over the three lead-time groups); mTTA: mean time to alert in seconds, at threshold 0.75. The external sets keep",
         "only the clips in which the recording vehicle is involved (Nexar's ego-centric re-annotation, `ids/risk/`).", "",
         "| set | clips | positives |", "|---|---:|---:|"]
    L += [f"| {s} | {v.get('clips', '–')} | {v.get('positives', '–')} |" for s, v in r["sets"].items()]
    for metric, title in (("auc_roc", "AUC"), ("ap", "AP")):
        L += ["", f"### {title}", "", "| model | " + " | ".join(sets) + " |", "|---|" + "---:|" * len(sets)]
        for name, cells in r["models"].items():
            vals = [_f(cells.get(s, {}).get("metrics", {}).get(metric), 4) for s in sets]
            L.append(f"| {'**' + name + '**' if name == 'BADAS-3.0' else name} | " + " | ".join(vals) + " |")
    k = [s for s in sets if s.startswith("kaggle")]
    t = [s for s in sets if not s.startswith("kaggle")]
    L += ["", "### mAP@TTA (Kaggle) and mTTA in seconds (external sets)", "",
          "| model | " + " | ".join(k + t) + " |", "|---|" + "---:|" * len(k + t)]
    for name, cells in r["models"].items():
        vals = [_f(cells.get(s, {}).get("metrics", {}).get("mean_ap"), 4) for s in k]
        vals += [_f(cells.get(s, {}).get("metrics", {}).get("mtta"), 2) for s in t]
        L.append(f"| {'**' + name + '**' if name == 'BADAS-3.0' else name} | " + " | ".join(vals) + " |")
    L += ["", "Reproduce: `python -m badas3.eval reproduce risk --raw RAW --work WORK --level rerun` (the four upstream",
          "datasets from their official sources, `docs/EVALUATION.md`).", ""]
    return L


def _ate_tables(d, title):
    sets = list(d["sets"])
    L = []
    for align, what in (("none", "no alignment"), ("se3", "after SE(3) alignment")):
        L += ["", f"### {title}: median ATE, {what} (m)", "", "| model | " + " | ".join(sets) + " |",
              "|---|" + "---:|" * len(sets)]
        for name, m in d["models"].items():
            vals = [_f(m["results"].get(s, {}).get("ate_m", {}).get(align, {}).get("median")) for s in sets]
            L.append(f"| {'**' + name + '**' if m['method'].startswith('badas:') else name} | " + " | ".join(vals) + " |")
    return L


def render_ego(e2, el):
    L = ["## Ego pose", "", f"Sources: {_src_private(e2['source'])}; {_src_private(el['source'])}.", "",
         "The camera's own path, recovered from video only: 2 s windows (16 frames at 8 fps) and 15 s segments. ATE: the",
         "RMS position error of the recovered path against ground truth, per window or segment, in metres; the table gives",
         "the median over the set. *no alignment*: as predicted, metric (the speed is the model's); *SE(3)*: after the best",
         "rigid alignment to the ground truth (Umeyama, scale 1). A dash: not scored on that set.", "",
         "| set | windows | ground truth |", "|---|---:|---|"]
    L += [f"| {s} | {v.get('windows', '–')} | {v.get('ground_truth', '')} |" for s, v in e2["sets"].items()]
    L += _ate_tables(e2, "2 s windows")
    L += ["", "| set (15 s) | segments | ground truth |", "|---|---:|---|"]
    L += [f"| {s} | {v.get('windows', '–')} | {v.get('ground_truth', '')} |" for s, v in el["sets"].items()]
    L += _ate_tables(el, "15 s segments")
    L += ["", "Reproduce: `python -m badas3.eval reproduce ego_pose_2s` / `ego_pose_full_video` (`docs/EVALUATION.md`)."]
    if "gold-eval-644" in e2["sets"]:   # the golden carries that column as aggregates: no per-window file ships, reproduce does not gate it
        L += ["The gold-eval-644 column is published as aggregates only: `results/predictions/ego` has no per-window file for it and",
              "`reproduce` does not gate it."]
    return L + [""]


def render_kitti(k):
    L = ["## KITTI full drives", "", f"Source: the KITTI protocol block of the ego_pose_full_video golden, version "
         f"{k['source']['version']}, sha256 `{k['source']['golden_sha256'][:12]}`.", "",
         f"Whole KITTI odometry drives {k['drives'][0]} to {k['drives'][-1]}, one pose per frame, scored with the KITTI devkit:",
         "t_rel (% of distance) and ATE (m, no alignment), the mean over the drives. The golden records the means only.", "",
         "| model | t_rel (%) | ATE (m) |", "|---|---:|---:|"]
    L += [f"| **{n}** | {_f(m['t_rel_pct'], 1)} | {_f(m['ate_m'], 0)} |" for n, m in k["models"].items()]
    L += ["", "Reproduce: `python -m badas3.eval reproduce kitti_full --level rerun` (`docs/EVALUATION.md`).", ""]
    return L


def render_speed(sp):
    sets = list(sp["sets"])
    L = ["## Speed v0", "", f"Source: {_src_private(sp['source'])}.", "",
         "The speed at the end of a 2 s window, from video only. MAE in m/s, every row on the same windows: the few-shot row",
         "calibrates one scale per camera on ten windows, and those windows are left out of every row. The MAE over all",
         "windows (`mae_mps` in `ego_speed_v0.json`, what `reproduce` gates) is next to it in the JSON.", "",
         "| model | " + " | ".join(sets) + " |", "|---|" + "---:|" * len(sets)]
    for name, m in sp["models"].items():
        vals = [_f(m["results"].get(s, {}).get("mae_mps_fewshot_windows", m["results"].get(s, {}).get("mae_mps"))) for s in sets]
        L.append(f"| {'**' + name + '**' if m['method'].startswith('badas:') else name} | " + " | ".join(vals) + " |")
    L += ["", "Reproduce: `python -m badas3.eval reproduce ego_speed_v0` (`docs/EVALUATION.md`).", ""]
    return L


def load_committed():
    return {arm: json.load(open(os.path.join(HERE, OUT[arm]))) for arm in ARMS}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fetch", action="store_true", help="download the pinned golden.json files of the public-repo arms")
    ap.add_argument("--golden-dir", help="local goldens: DIR/<arm>/golden.json")
    ap.add_argument("--check", action="store_true", help="compare instead of writing")
    a = ap.parse_args(argv)
    golden = None
    if a.fetch:
        golden = {arm: fetch(arm) for arm in PUBLIC_REPO_ARMS}
    elif a.golden_dir:
        golden = {arm: golden_in(a.golden_dir, arm) for arm in ARMS}
        golden = {k: v for k, v in golden.items() if v}
    if not a.check and golden is None:
        ap.error("give --fetch or --golden-dir (or --check)")
    data = extract(golden) if golden else load_committed()
    files = {OUT[arm]: dumps(data[arm]) for arm in ARMS if arm in golden} if golden else {}
    files["README.md"] = render(data)
    if a.check:
        bad = [f for f, txt in files.items() if not os.path.isfile(os.path.join(HERE, f))
               or open(os.path.join(HERE, f), encoding="utf-8").read() != txt]
        print("results/: " + ("up to date" if not bad else "differs: " + ", ".join(bad)))
        return 1 if bad else 0
    for f, txt in files.items():
        open(os.path.join(HERE, f), "w", encoding="utf-8").write(txt)
    print(f"wrote {', '.join(sorted(files))} in results/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
