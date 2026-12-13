"""save_result(): the only way experiments write into results/<owner>/<exp_id>/."""
import datetime
import json
import pathlib
import subprocess

ROOT = pathlib.Path(__file__).resolve().parents[3]


def save_result(owner, exp_id, metrics, config, figures=None, tables=None,
                caption="", finding="", source="synthetic"):
    out = ROOT / "results" / owner / exp_id
    out.mkdir(parents=True, exist_ok=True)
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                            text=True, cwd=ROOT).stdout.strip() or "nogit"
    stamp = datetime.datetime.now().isoformat(timespec="seconds")
    config = {**config, "git_commit": commit, "timestamp": stamp, "data_source": source}
    clean = {k: (int(v) if isinstance(v, bool) else v) for k, v in metrics.items()}
    (out / "metrics.json").write_text(json.dumps(clean, indent=2, default=float))
    (out / "config.json").write_text(json.dumps(config, indent=2, default=str))
    for name, fig in (figures or {}).items():
        fig.savefig(out / f"{name}.pdf", bbox_inches="tight")
        fig.savefig(out / f"{name}.png", dpi=200, bbox_inches="tight")
    for name, df in (tables or {}).items():
        df.to_csv(out / f"{name}.csv", index=False)
    (out / "caption.md").write_text(caption)
    (out / "README.md").write_text(f"# {exp_id}\n\nFinding: {finding}\n\nSource: {source}, commit {commit}\n")
    log = ROOT / "results" / owner / "RESULTS_LOG.md"
    with open(log, "a") as f:
        f.write(f"| {stamp} | {exp_id} | {source} | {commit} | {finding} |\n")
    return out
