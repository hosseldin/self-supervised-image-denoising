"""Check C17's classical baselines or evaluate prepared SIDD test crops."""
import argparse
import csv
import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
from statistics import mean, median
import subprocess
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parent
M3 = ROOT / "C17/m3"
RESULTS = M3 / "results"
MANIFEST = RESULTS / "verification/manifest.csv"
METHODS = ("noisy", "bm3d", "nlm")


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def read(path: Path) -> dict:
    return json.loads(path.read_bytes())


def check(ok: bool, detail: str) -> None:
    if not ok:
        raise ValueError(detail)


def check_saved() -> list[dict]:
    old = read(ROOT / "results/test_results.json")
    print("M1 | reported SIDD test means (dB)")
    for method in METHODS:
        print(f"  {method:6} {old['results'][method]['psnr']:.4f}")
    print("M2 | saved SIDD validation runs", flush=True)
    for script in ("review_m2_baselines.py", "review_mennatalla_run.py"):
        subprocess.run([sys.executable, "-E", "-B", str(ROOT / "scripts" / script)],
                       cwd=ROOT, check=True)

    # The M2 checks above cover the split and scene leakage. Require the
    # exact same manifest before comparing the M3 test rows.
    manifest_hash = digest(MANIFEST)
    check(manifest_hash == digest(ROOT / "results/verification/manifest.csv"),
          "M3 has a different crop manifest")
    test = [r for r in rows(MANIFEST) if r["split"] == "test"]
    ids = [r["id"] for r in test]
    check(len(ids) == len(set(ids)) == old["n_test_crops"] == 156, "Test IDs")
    print("M3 | 156 SIDD test crops | saved means and median filter time")
    print("Method    PSNR (dB)     SSIM     seconds/crop")
    for method in METHODS:
        folder = RESULTS / f"test_{method}"
        protocol = read(folder / "protocol.json")
        summary = read(folder / "summary.json")
        records = rows(folder / "per_crop.csv")
        for meta in (protocol, summary):
            check(meta["method"] == method and meta["count"] == len(ids)
                  and meta["split"] == "test" and meta["scope"] == "full_split",
                  f"{method} metadata mismatch")
        check(protocol["status"] == "complete" and protocol["ids"] == ids
              and protocol["manifest_sha256"] == manifest_hash, f"{method} protocol")
        settings = protocol["filter_settings"]
        check(protocol["seed"] == old["seed"] == 681
              and settings["bm3d_sigma_psd"] == old["results"]["bm3d"]["sigma"]
              and settings["nlm_h"] == old["results"]["nlm"]["h"],
              f"{method} settings differ from M1")
        check([(r["id"], r["scene"]) for r in records] ==
              [(r["id"], r["scene"]) for r in test], f"{method} crop order")
        inputs = [(r["noisy_sha256"], r["clean_sha256"]) for r in records]
        if method == "noisy":
            reference = inputs
        else:
            check(inputs == reference, f"{method} used different images")
        for key in ("psnr_db", "ssim"):
            value = mean(float(r[key]) for r in records)
            check(abs(value - summary[key]) < 1e-10, f"{method} {key} mismatch")
        times = [float(r["seconds"]) for r in records]
        check(all(math.isfinite(t) and t >= 0 for t in times)
              and abs(median(times) - summary["median_seconds"]) < 1e-10,
              f"{method} timing mismatch")
        print(f"{method:8} {summary['psnr_db']:9.4f}   {summary['ssim']:.5f}   "
              f"{summary['median_seconds']:12.6f}")
    print("PASS | Saved classical results agree with the per-crop records.")
    return test


def evaluate(data: Path, output: Path, test: list[dict]) -> None:
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[var] = "2"
    # Use the M3 filters and the shared metric implementation from the repo.
    sys.path[:0] = [str(M3 / "src"), str(ROOT / "src")]
    from c17.baselines import denoise
    from c17.data import read_image, write_json
    from c17.metrics import score

    check(digest(data / "manifest.csv") == digest(MANIFEST), "Input manifest mismatch")
    expected = rows(RESULTS / "test_noisy/per_crop.csv")
    for crop, record in zip(test, expected[:len(test)], strict=True):
        for key in ("noisy", "clean"):
            check(digest(data / crop[key]) == record[key + "_sha256"],
                  f"Input mismatch for {crop['id']} ({key})")
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "config.json", {
        "split": "test", "count": len(test), "split_seed": 681,
        "methods": METHODS, "manifest_sha256": digest(MANIFEST),
        "settings": read(RESULTS / "test_bm3d/protocol.json")["filter_settings"],
        "python": sys.version, "device": "cpu", "requested_threads": 2,
        "versions": {name: version(name) for name in
                     ("numpy", "scipy", "scikit-image", "pillow", "bm3d", "bm4d")},
    })
    print(f"Fresh evaluation | test crop count = {len(test)}", flush=True)
    with (output / "per_crop.csv").open("x", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "method", "psnr_db", "ssim", "seconds"])
        for crop in test:
            noisy = read_image(data / crop["noisy"])
            clean = read_image(data / crop["clean"])
            for method in METHODS:
                start = perf_counter()
                result = denoise(noisy, method)
                seconds = perf_counter() - start
                psnr, ssim = score(result, clean)
                writer.writerow([crop["id"], method, psnr, ssim, seconds])
                print(f"{crop['id']} {method} {psnr:.4f} dB {ssim:.5f} SSIM", flush=True)
    measured = rows(output / "per_crop.csv")
    summaries = {}
    for method in METHODS:
        subset = [r for r in measured if r["method"] == method]
        summaries[method] = {
            "count": len(subset),
            "psnr_db": mean(float(r["psnr_db"]) for r in subset),
            "ssim": mean(float(r["ssim"]) for r in subset),
            "median_seconds": median(float(r["seconds"]) for r in subset),
        }
    write_json(output / "summary.json", summaries)
    print("Fresh scores saved in", output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, help="Prepared SIDD folder with manifest.csv")
    parser.add_argument("--output", type=Path, help="New output folder for fresh scores")
    parser.add_argument("--limit", type=int, help="Evaluate only the first N test crops")
    args = parser.parse_args()
    if bool(args.data) != bool(args.output) or (args.limit is not None and
            (not args.data or not 1 <= args.limit <= 156)):
        parser.error("Supply --data and --output together. Optional --limit must be 1 to 156.")
    test = check_saved()
    if args.data:
        out = args.output.resolve()
        for saved in (ROOT / "results", RESULTS, args.data.resolve()):
            check(not out.is_relative_to(saved), "Keep new outputs outside saved evidence and inputs")
        evaluate(args.data.resolve(), out, test[:args.limit])


if __name__ == "__main__":
    main()
