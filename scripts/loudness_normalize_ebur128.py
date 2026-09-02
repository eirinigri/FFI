#!/usr/bin/env python3
"""
loudness_normalize_ebur128.py

Apply EBU R128 / ITU-R BS.1770 loudness normalisation to every clip BEFORE
feature extraction, to remove absolute-level differences (mic gain, channel,
codec/compression) that otherwise let eGeMAPS loudness/spectral functionals
encode recording context rather than vocal behaviour.

Per-clip and deterministic -- no cross-file statistics -- so it is safe to apply
identically to train / validation / testing / cp-calibration with no leakage.

Backends:
  "pyloudnorm" (default): in-Python BS.1770-4 integrated-loudness metering, gain
      to the target LUFS, with a sample-peak ceiling to avoid clipping.
  "ffmpeg": two-pass `loudnorm` filter (full EBU R128, true-peak limited).

Writes a loudness-normalised MIRROR of INPUT_ROOT (same sub-folder layout) plus
loudness_report.csv. The spread of the original LUFS column is itself the
diagnostic: a wide spread is the channel confound you are removing.

Requirements: pip install pyloudnorm soundfile numpy   (+ ffmpeg for that backend)
"""

import os
import sys
import csv
import json
import math
import argparse
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf

# ============================== CONFIG ====================================
INPUT_ROOT  = None  # set via CLI
OUTPUT_ROOT = None  # set via CLI
EXTS = (".wav",)

TARGET_LUFS       = -23.0      # EBU R128 reference integrated loudness
PEAK_CEILING_DBFS = -1.0       # post-gain peak ceiling (avoids clipping; ~ -1 dBTP)
BACKEND           = "pyloudnorm"   # "pyloudnorm" | "ffmpeg"
FORCE_MONO        = False       # downmix to mono before metering/writing
OUTPUT_SUBTYPE    = "PCM_16"    # output wav encoding (pyloudnorm backend)
OVERWRITE         = False
REPORT_CSV        = "loudness_report.csv"
# ==========================================================================


def iter_wavs(root):
    base = Path(root)
    if not base.exists():
        print(f"[error] input root missing: {root}", file=sys.stderr)
        sys.exit(1)
    for p in base.rglob("*"):
        if p.is_file() and p.suffix.lower() in EXTS:
            yield p


def dbfs(x):
    return 20.0 * math.log10(x) if x > 0 else float("-inf")


# ---------------------------- pyloudnorm ----------------------------------
def process_pyloudnorm(in_path, out_path):
    import pyloudnorm as pyln
    data, rate = sf.read(str(in_path))                # float64 in [-1, 1]
    if FORCE_MONO and data.ndim == 2:
        data = data.mean(axis=1)
    ch = 1 if data.ndim == 1 else data.shape[1]

    meter = pyln.Meter(rate)                           # ITU-R BS.1770-4
    in_lufs = meter.integrated_loudness(data)
    in_peak = float(np.max(np.abs(data))) if data.size else 0.0

    os.makedirs(out_path.parent, exist_ok=True)
    if not np.isfinite(in_lufs):                       # digital silence
        sf.write(str(out_path), data, rate, subtype=OUTPUT_SUBTYPE)
        return dict(status="silence_copied", in_lufs="", gain_db=0.0, out_lufs="",
                    in_peak_db=round(dbfs(in_peak), 2), out_peak_db=round(dbfs(in_peak), 2),
                    rate=rate, ch=ch)

    gain_db = TARGET_LUFS - in_lufs
    if dbfs(in_peak) + gain_db > PEAK_CEILING_DBFS:    # cap gain to avoid clipping
        gain_db = PEAK_CEILING_DBFS - dbfs(in_peak)

    out = data * (10.0 ** (gain_db / 20.0))
    out_peak = float(np.max(np.abs(out))) if out.size else 0.0
    sf.write(str(out_path), out, rate, subtype=OUTPUT_SUBTYPE)
    return dict(status="ok", in_lufs=round(in_lufs, 2), gain_db=round(gain_db, 2),
                out_lufs=round(in_lufs + gain_db, 2),      # gain shifts LUFS exactly
                in_peak_db=round(dbfs(in_peak), 2), out_peak_db=round(dbfs(out_peak), 2),
                rate=rate, ch=ch)


# ------------------------------ ffmpeg ------------------------------------
def _ffmpeg_measure(in_path):
    cmd = ["ffmpeg", "-hide_banner", "-i", str(in_path)]
    if FORCE_MONO:
        cmd += ["-ac", "1"]
    cmd += ["-af",
            f"loudnorm=I={TARGET_LUFS}:TP={PEAK_CEILING_DBFS}:LRA=11:print_format=json",
            "-f", "null", "-"]
    r = subprocess.run(cmd, capture_output=True, text=True)
    s = r.stderr
    start, end = s.rfind("{"), s.rfind("}")            # JSON block is at the tail
    if start == -1 or end == -1:
        raise RuntimeError("could not parse loudnorm JSON from ffmpeg output")
    return json.loads(s[start:end + 1])


def process_ffmpeg(in_path, out_path):
    info = sf.info(str(in_path))
    rate = info.samplerate
    m = _ffmpeg_measure(in_path)
    os.makedirs(out_path.parent, exist_ok=True)
    af = (f"loudnorm=I={TARGET_LUFS}:TP={PEAK_CEILING_DBFS}:LRA=11:"
          f"measured_I={m['input_i']}:measured_TP={m['input_tp']}:"
          f"measured_LRA={m['input_lra']}:measured_thresh={m['input_thresh']}:"
          f"offset={m['target_offset']}:linear=true")
    cmd = ["ffmpeg", "-hide_banner", "-y", "-i", str(in_path)]
    if FORCE_MONO:
        cmd += ["-ac", "1"]
    cmd += ["-af", af, "-ar", str(rate), str(out_path)]
    subprocess.run(cmd, capture_output=True, text=True, check=True)

    def f(x):
        try:
            return float(x)
        except (TypeError, ValueError):
            return ""
    return dict(status="ok", in_lufs=f(m.get("input_i")), gain_db="",
                out_lufs=f(m.get("output_i")), in_peak_db=f(m.get("input_tp")),
                out_peak_db=f(m.get("output_tp")), rate=rate,
                ch=1 if FORCE_MONO else info.channels)


def main():
    global INPUT_ROOT, OUTPUT_ROOT
    parser = argparse.ArgumentParser(description="EBU R128 loudness normalization")
    parser.add_argument("--input", required=True, help="Input root directory with WAV files")
    parser.add_argument("--output", required=True, help="Output root directory for normalized WAVs")
    args = parser.parse_args()
    INPUT_ROOT = args.input
    OUTPUT_ROOT = args.output

    process = process_ffmpeg if BACKEND == "ffmpeg" else process_pyloudnorm
    os.makedirs(OUTPUT_ROOT, exist_ok=True)

    rows, in_lufs_vals = [], []
    n_ok = n_skip = n_err = 0
    for in_path in iter_wavs(INPUT_ROOT):
        rel = in_path.relative_to(INPUT_ROOT)
        out_path = Path(OUTPUT_ROOT) / rel
        if out_path.exists() and not OVERWRITE:
            n_skip += 1
            continue
        try:
            res = process(in_path, out_path)
        except Exception as e:
            n_err += 1
            print(f"[error] {rel}: {e}", file=sys.stderr)
            rows.append({"relpath": str(rel), "status": f"error: {e}"})
            continue
        res["relpath"] = str(rel)
        rows.append(res)
        n_ok += 1
        if isinstance(res.get("in_lufs"), (int, float)):
            in_lufs_vals.append(float(res["in_lufs"]))

    cols = ["relpath", "status", "in_lufs", "gain_db", "out_lufs",
            "in_peak_db", "out_peak_db", "rate", "ch"]
    with open(Path(OUTPUT_ROOT) / REPORT_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, "") for c in cols})

    print(f"\nprocessed {n_ok}, skipped {n_skip}, errors {n_err} "
          f"(backend={BACKEND}, target={TARGET_LUFS} LUFS)")
    if in_lufs_vals:
        a = np.array(in_lufs_vals)
        print("original integrated loudness (LUFS) across clips "
              "-- wide spread = the channel confound being removed:")
        print(f"   min {a.min():.1f} | p25 {np.percentile(a, 25):.1f} | "
              f"median {np.median(a):.1f} | p75 {np.percentile(a, 75):.1f} | "
              f"max {a.max():.1f} | std {a.std():.1f}")
    print(f"report: {Path(OUTPUT_ROOT) / REPORT_CSV}")


if __name__ == "__main__":
    main()
