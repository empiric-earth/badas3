# Re-derivation, 2026-09-23, from this repo and HF alone

Frozen record, superseded: the scorer is now 27 vendored files plus `MANIFEST.json`, and the pin is `v1.1-cvpr`. Clean-room run 1 (2026-10-12, level 1) re-derived the same six files byte for byte at `v1.1-cvpr`. The text below is what the 2026-09-23 run saw and is not edited.

`rederive.sh` with the scorer vendored under `upstream/` (fifteen files at the time, 27 now, from
the upstream scorer at `1a792395dc0e379ea21fcaa330e5d5b4985de39f`, checked against
`upstream/MANIFEST.json`); no checkout of that repo. The run was made in a fresh
directory on a Linux x86_64 box under `env -i`: a clone of this branch, a venv
built from `env/crashbench-venv.lock` on CPython 3.10.12, and an HF token, with
no AWS credentials and no other path on the machine reachable. The twelve ledgers
were downloaded from the HF mirror
(`nexar-ai/badas3-bench-ncap-crash-avoidance@v1.0.3-cvpr`, `results/<row>/score/`)
and checked against `results/s3_file_sha256.txt`. No GPU, 2m53s.

The earlier runs on 2026-09-23 (checkout of the upstream repository, ledgers from HF)
and 2026-09-22 (ledgers from S3) gave the same six files.

This record predates the current pin: the mirror tag it names, `v1.0.3-cvpr`, is
superseded by later tags up to `v1.1-cvpr`. The sha256s below still hold: clean-room
run 1 re-derived all six files at `v1.1-cvpr` and matched them (level 1, 6 of 6
byte-identical). This file is frozen rather than re-cut for each tag.

**Every file is byte-identical. Twelve rows at three offsets.**

| file | sha256 |
|---|---|
| `fixed_commit_lc0.5.csv` | `bcdda419a72fb2df` |
| `fixed_commit_lc0.5_family.json` | `f55ed2f695f63955` |
| `fixed_commit_lc0.25.csv` | `9777ad84ed42a8af` |
| `fixed_commit_lc0.25_family.json` | `52bd46322331481c` |
| `fixed_commit_lc0.csv` | `c127679b3c896f6d` |
| `fixed_commit_lc0_family.json` | `ccf0fbded985c804` |

The run is deterministic: separate runs on the box produced byte-identical
output, so the check tests the artefact and not the day it was made.

## What it took to get here

The first runs of this harness reproduced every number and no file. The shipped
CSVs and family JSONs had been assembled rather than written:

1. **They were not one run.** An upstream change appended the two 3cam150 rows to a table that
   already existed, so in all six files they sat after `simwam_sft` rather than
   in rank order — `badas3_3_2_0_3cam150` scores 0.403 at lc −0.5 s and belongs
   second.
2. **The CSV floats were written short**, 16 fractional digits where `to_csv`
   writes the full repr: `0.0014044943820224` against `0.0014044943820224719`.
   The widest gap that opened was 5 × 10⁻¹⁴ relative, in the 14th significant
   digit of numbers the arm quotes to three. No cell held a different result,
   and the family JSONs — same values, written by `json.dumps` — were identical
   value for value, which is what ruled out a numerical difference rather than a
   formatting one. Which writer produced the short form was never recorded, and
   no pandas from 1.5 to 2.3 reproduces it.

Patching the shipped files by hand would have defeated the point, so the fix went where the
artefact is made: an upstream change rewrote the six files as
one run of the scorer, and the shipped `results/` was re-copied from that
merge. `roster_table.csv` was regenerated upstream beside them, since it reads
these CSVs; its only change was the last digit of one mean per row.

`compare.py` prints both verdicts on every run. Nothing here is a tolerance: the
byte check is exact, and the value check is reported beside it so that a
difference in the 17th digit is never mistaken for a number that moved, nor a
number that moved for a rounding.
