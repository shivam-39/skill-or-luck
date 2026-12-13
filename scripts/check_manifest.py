"""List experiments whose folder, keys, or figure are missing. Never fails."""
import json
import pathlib

import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]
manifest = yaml.safe_load((ROOT / "results/manifest.yaml").read_text())["experiments"]

n_ok = 0
for exp_id, spec in manifest.items():
    d = ROOT / "results" / spec["owner"] / exp_id
    mf = d / "metrics.json"
    if not mf.exists():
        print(f"[MISSING] {spec['owner']}/{exp_id}: no results folder/metrics.json")
        continue
    m = json.loads(mf.read_text())
    src = json.loads((d / "config.json").read_text()).get("data_source", "?") \
        if (d / "config.json").exists() else "?"
    missing = [k for k in spec["keys"] if k not in m]
    fig = spec.get("figure")
    nofig = bool(fig) and not (d / f"{fig}.pdf").exists()
    status = "OK" if not missing and not nofig else "INCOMPLETE"
    if status == "OK":
        n_ok += 1
    extra = (f" missing keys {missing}" if missing else "") + (f" missing {fig}.pdf" if nofig else "")
    print(f"[{status}] {spec['owner']}/{exp_id} (source={src}){extra}")
print(f"{n_ok}/{len(manifest)} experiments complete")
