"""Replay real inputs and explicit deterministic sensor interventions. No synthetic labels."""

import argparse, base64, io, json, resource, time, zipfile
from unittest.mock import patch
import numpy as np
from PIL import Image
from sklearn.metrics import f1_score
from app.audio import ROOT, levels
from app.contracts import Burst
from app.service import Service
from app.policy import fuse
from ml.train_audio import inventory, read_audio


def encoded(im):
    out = io.BytesIO()
    im.convert("RGB").save(out, "JPEG", quality=75)
    return base64.b64encode(out.getvalue()).decode()


def pcm(x):
    return base64.b64encode(
        (np.clip(x, -1, 1) * 32767).astype("<i2").tobytes()
    ).decode()


def run(archive, photo):
    service = Service()
    clean = Image.open(photo).convert("RGB")
    clean.thumbnail((320, 320))
    base = encoded(clean)
    black = encoded(Image.new("RGB", clean.size))
    rows = []
    results = {}
    with zipfile.ZipFile(archive) as z:
        files = inventory(z)
        keep = [r for r in files if r[3] == "test"]
        rng = np.random.default_rng(2026)
        samples = {
            k: [r for r in keep if r[1] == k][:20]
            for k in ("yes", "no", "stop", "unknown")
        }
        for condition in ("clean", "0dB white noise"):
            pred = []
            truth = []
            lat = []
            errors = []
            raw = []
            fault = []
            for key, group in samples.items():
                for r in group:
                    x = read_audio(z, r[0])
                    if condition != "clean":
                        x = np.clip(
                            x + rng.normal(0, np.sqrt(np.mean(x * x)), len(x)), -1, 1
                        )
                    rec = service.run(Burst(pcm=pcm(x)))
                    p = service.models["full"].predict(x)
                    guessed = max(p, key=p.get)
                    raw.append(guessed)
                    pred.append(rec.get("text", "unknown"))
                    truth.append(key)
                    lat.append(rec["server_ms"])
                    if key != "unknown":
                        errors.append(guessed != key)
                    fault.append(levels(x) < 0.35)
                    rows.append(
                        dict(
                            case=condition,
                            file=r[0],
                            truth=key,
                            raw=guessed,
                            state=rec["state"],
                            text=rec.get("text"),
                            ms=rec["server_ms"],
                            quality=levels(x),
                        )
                    )
            results[condition] = {
                "n": len(truth),
                "raw_macro_f1": f1_score(truth, raw, average="macro"),
                "decision_macro_f1": f1_score(truth, pred, average="macro"),
                "single_word_error_rate": np.mean(errors),
                "suggestions": sum(k != "unknown" for k in pred),
                "audio_fault_flags": sum(fault),
                "p95_ms": np.percentile(lat, 95),
            }
        # One fixed public photograph, repeated to test transport, fusion and fault paths.
        # These composites do not establish natural audiovisual accuracy.
        yes = read_audio(z, samples["yes"][0][0])
        no = read_audio(z, samples["no"][0][0])
        cases = [
            ("camera only", [base] * 6, None),
            ("audio only", [], yes),
            ("both", [base] * 6, yes),
            ("obstruction", [black] * 6, yes),
            ("dim", [encoded(clean.point(lambda v: v * 0.04))] * 6, None),
            ("temporary gap", [base] * 3 + [black] * 2 + [base], None),
            ("mismatch", [base] * 6, no),
            ("silence", [], np.zeros(16000)),
            ("all missing", [], None),
        ]
        table = []
        for name, images, x in cases:
            b = Burst(
                frames=[{"t": i * 80, "jpeg": v} for i, v in enumerate(images)],
                pcm=pcm(x) if x is not None else "",
            )
            for strategy in ("adaptive", "fixed"):
                # Fixed baseline runs each supplied specialist at full fidelity, even on degraded input.
                engines = (["camera"] if images else []) + (
                    ["full"] if x is not None else []
                )
                from contextlib import nullcontext

                with (
                    patch("app.service.choose", return_value=engines)
                    if strategy == "fixed"
                    else nullcontext()
                ):
                    rec = service.run(b)
                table.append(
                    {
                        "case": name,
                        "policy": strategy,
                        "route": rec["route"],
                        "text": rec.get("text"),
                        "state": rec["state"],
                        "score": rec["score"],
                        "server_ms": rec["server_ms"],
                        "reason": rec["reason"],
                        "events": rec["events"],
                        "inferred": sum(
                            r["kind"] == "inferred" for r in rec["tracking"]
                        ),
                        "recovery_error": [
                            r["recovery_error"]
                            for r in rec["tracking"]
                            if r.get("recovery_error") is not None
                        ],
                    }
                )
        results["replay"] = table
        times = {}
        for size in ("fast", "full"):
            wall = []
            cpu = time.process_time()
            for _ in range(150):
                t = time.perf_counter()
                service.models[size].predict(yes)
                wall.append(1000 * (time.perf_counter() - t))
            times[size] = {
                "p50_ms": np.median(wall),
                "p95_ms": np.percentile(wall, 95),
                "cpu_ms_per_call": 1000 * (time.process_time() - cpu) / len(wall),
            }
        results["model_timings"] = times
    results["process_peak_rss_kib_linux"] = resource.getrusage(
        resource.RUSAGE_SELF
    ).ru_maxrss
    results["explicit_conflict_contract"] = fuse(
        [("mic", {"yes": 0.94}, 0.9), ("camera", {"no": 0.89}, 0.91)]
    )
    results["weak_margin_contract"] = fuse(
        [("camera", {"no": 0.51, "yes": 0.49}, 0.95)]
    )
    a = results["clean"]["audio_fault_flags"]
    b = results["0dB white noise"]["audio_fault_flags"]
    results["noise_flag_f1"] = 2 * b / (2 * b + a + (80 - b)) if b else 0.0
    path = ROOT / "results"
    (path / "experiments.json").write_text(json.dumps(results, indent=2))
    (path / "audio-fault-trials.jsonl").write_text(
        "\n".join(json.dumps(row) for row in rows) + "\n"
    )
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
    groups = ["clean", "0dB white noise"]
    xx = np.arange(2)
    for j, k in enumerate(["raw_macro_f1", "decision_macro_f1"]):
        axes[0].bar(
            xx + j * 0.34,
            [results[g][k] for g in groups],
            0.32,
            label=["Full classifier", "After routing"][j],
            color=["#277560", "#c68237"][j],
        )
    axes[0].set(
        xticks=xx + 0.17,
        xticklabels=groups,
        ylim=(0, 1),
        ylabel="Macro F1",
        title="80 keyword clips per condition",
    )
    axes[0].legend()
    track = json.loads((path / "tracker.json").read_text())
    for k, label in [
        ("hold_error", "Hold last position"),
        ("predicted_error", "Damped velocity"),
    ]:
        axes[1].plot(
            [r["gap"] for r in track], [r[k] for r in track], "-o", label=label
        )
    axes[1].set(
        xticks=[1, 2, 3],
        xlabel="Hidden frames",
        ylabel="Mean normalized distance",
        title="Withheld hand positions · Libras",
    )
    axes[1].legend()
    fig.savefig(path / "evaluation.png", dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("speech")
    p.add_argument("thumb_photo")
    args = p.parse_args()
    run(args.speech, args.thumb_photo)
