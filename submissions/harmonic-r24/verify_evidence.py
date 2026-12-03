"""Verify the submitted 200 runs without PyTorch, a GPU, or unpickling artifacts."""

import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
ARCHIVE = "v200-organizer-evidence.zip"
FIRST = "v200_conf_lift_71001"
N_TEST = 10_000


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def close(a, b):
    return math.isclose(a, b, rel_tol=0, abs_tol=1e-9)


def main():
    digest, name = (ROOT / "SHA256SUMS").read_text().split()
    require(name == ARCHIVE and sha((ROOT / ARCHIVE).read_bytes()) == digest, "archive digest mismatch")
    frozen = json.loads((ROOT / "VERIFY200_FREEZE.json").read_bytes())
    seeds = frozen["seeds"]
    require(seeds == list(range(71001, 71201)), "wrong frozen seeds")
    with (ROOT / "verification200.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    require([int(row["seed"]) for row in rows] == seeds, "wrong CSV seeds")
    summary = json.loads((ROOT / "verification200.json").read_bytes())
    totals, times = [], []
    both = 0
    with ZipFile(ROOT / ARCHIVE) as z:
        names = z.namelist()
        require(len(names) == len(set(names)), "duplicate archive members")
        attempts = {name.split("/")[1] for name in names if name.startswith("runs/")}
        require(attempts == {f"v200_conf_lift_{seed}" for seed in seeds}, "wrong archived attempts")
        for name in ("VERIFY200_FREEZE.json", "verification200.csv", "verification200.json", "RECIPE.md"):
            require(z.read(f"reference/{name}") == (ROOT / name).read_bytes(), f"copy mismatch: {name}")
        for path in (ROOT / "replay").rglob("*.py"):
            require(path.read_bytes() == z.read(path.relative_to(ROOT / "replay").as_posix()), f"source mismatch: {path.name}")
        for seed, row in zip(seeds, rows):
            attempt = f"v200_conf_lift_{seed}"
            prefix = f"runs/{attempt}/"
            read = lambda filename: z.read(prefix + filename)
            manifest_bytes = read("sha256.json")
            manifest = json.loads(manifest_bytes)
            receipt = json.loads(read("LOCAL_VERIFIED.json"))
            require(receipt["id"] == attempt and receipt["manifest_sha256"] == sha(manifest_bytes), f"receipt: {attempt}")
            expected = {"job.json", "result.json", "predictions.u8", "labels.u8", "checkpoint.pt", "test_scores.pt"}
            require(manifest.keys() == expected, f"manifest files: {attempt}")
            present = expected if attempt == FIRST else expected - {"checkpoint.pt", "test_scores.pt"}
            require({name[len(prefix):] for name in names if name.startswith(prefix)} == present | {"sha256.json", "LOCAL_VERIFIED.json"}, f"archived files: {attempt}")
            for filename in present:
                require(sha(read(filename)) == manifest[filename], f"file digest: {attempt}/{filename}")
            job, result = (json.loads(read(name)) for name in ("job.json", "result.json"))
            expected_job = dict(id=attempt, phase="score", loader="fast24to32", seed=seed,
                                head=frozen["head"], updates=frozen["steps"], lowres=frozen["lowres"],
                                lr_factor=frozen["lr_factor"], avg=frozen["average"],
                                calibrate_bn=frozen["calibrate_bn"])
            require(all(job[k] == v for k, v in expected_job.items()), f"config: {attempt}")
            require(result["id"] == attempt and result["status"] == "ok" and result["comparable"], f"status: {attempt}")
            preds, labels = read("predictions.u8"), read("labels.u8")
            require(len(preds) == len(labels) == result["n_test"] == N_TEST and max(preds) < 10 and max(labels) < 10, f"predictions/labels: {attempt}")
            require(manifest["labels.u8"] == summary["labels_sha256"], f"label identity: {attempt}")
            count = sum(p == y for p, y in zip(preds, labels))
            require(row["id"] == attempt and count == result["correct"] == int(row["correct"]), f"correct count: {attempt}")
            require(result["accuracy_pct"] == float(row["accuracy_pct"]) == count / 100, f"accuracy: {attempt}")
            require(manifest["predictions.u8"] == row["predictions_sha256"] and manifest["checkpoint.pt"] == row["checkpoint_sha256"], f"CSV digests: {attempt}")
            clocks = ("whiten_s", "train_s", "tta_s")
            elapsed = sum(result[field] for field in clocks)
            require(close(elapsed, result["scored_seconds"]) and close(elapsed, float(row["scored_s"])), f"time: {attempt}")
            require(all(result[field] == float(row[field]) for field in clocks), f"timing breakdown: {attempt}")
            require(result["epoch_rows"][-1]["step"] == frozen["steps"] and close(sum(e["train_seconds"] for e in result["epoch_rows"]), result["train_s"]), f"epoch ledger: {attempt}")
            totals.append(count)
            times.append(elapsed)
            both += count >= 9400 and elapsed < frozen["time_limit"]
    correct, n = sum(totals), len(seeds) * N_TEST
    accuracy, seconds = correct * 100 / n, mean(times)
    require(correct == summary["correct"] and n == summary["num_predictions"], "summary counts")
    require(close(accuracy, summary["accuracy_pct"]["mean"]) and close(seconds, summary["scored_seconds"]["mean"]), "summary means")
    require(both == summary["individual_both"] and sum(t < frozen["time_limit"] for t in times) == summary["individual_under_time"], "summary thresholds")
    print(f"{len(seeds)} runs: {correct:,}/{n:,} correct; {accuracy:.5f}% mean accuracy; {seconds:.8f} s mean scored time.")
    print(f"{both}/{len(seeds)} individually met both thresholds. All included artifacts verified.")


if __name__ == "__main__":
    main()
