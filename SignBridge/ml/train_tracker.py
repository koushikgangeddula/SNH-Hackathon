import io, json, sys, zipfile
import numpy as np
from app.audio import ROOT


def fit(archive):
    with zipfile.ZipFile(archive) as z:
        member = next(n for n in z.namelist() if n.endswith(".data"))
        table = np.loadtxt(io.BytesIO(z.read(member)), delimiter=",")
    tracks = table[:, :90].reshape(-1, 45, 2)
    # Class-stratified clip indices, deterministic; no claims about unseen people.
    idx = np.arange(len(tracks)) % 6
    cfg, report = {}, []
    for gap in (1, 2, 3):
        v = (tracks[:, 1:-gap] - tracks[:, : -gap - 1]) * gap
        delta = tracks[:, 1 + gap :] - tracks[:, 1:-gap]
        gain = float(
            np.clip(np.sum(v[idx > 1] * delta[idx > 1]) / np.sum(v[idx > 1] ** 2), 0, 1)
        )
        err = np.linalg.norm(delta - gain * v, axis=2)
        radius = float(np.quantile(err[idx == 1], 0.9))
        hold = np.linalg.norm(delta[idx == 0], axis=2)
        cfg[str(gap)] = {"gain": gain, "radius": radius}
        report.append(
            dict(
                gap=gap,
                hold_error=float(hold.mean()),
                predicted_error=float(err[idx == 0].mean()),
                coverage=float((err[idx == 0] <= radius).mean()),
                n=hold.size,
            )
        )
    (ROOT / "models/tracker.json").write_text(json.dumps(cfg, indent=2))
    (ROOT / "results/tracker.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    fit(sys.argv[1])
