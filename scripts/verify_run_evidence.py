"""Read-only evidence check: trial counts, duplicate keys, unparsable lines, pair completeness, original-byte prefixes, quarantine."""
import collections, hashlib, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "results" / "runs"
q = json.loads((RUNS / "quarantine.json").read_text())["quarantined"]
hashes = json.loads((ROOT / "docs/integrity/2e_incident_original_hashes.json").read_text())["files"]
bad_total = 0
for d in sorted(p for p in RUNS.iterdir() if p.is_dir()):
    t = d / "trials.jsonl"
    if not t.exists():
        continue
    recs, bad = [], 0
    for line in t.read_text(encoding="utf-8").splitlines():
        try:
            recs.append(json.loads(line))
        except json.JSONDecodeError:
            bad += 1
    keys = collections.Counter(r.get("trial_key") for r in recs if r.get("record_type") == "measured")
    meas = [r for r in recs if r.get("record_type") == "measured"]
    dup = sum(v > 1 for v in keys.values())
    st = json.loads((d / "status.json").read_text()).get("status") if (d / "status.json").exists() else None
    stat = collections.Counter(r.get("status") for r in meas)
    pairs = ""
    if "kv_cache" in d.name:
        slots = collections.defaultdict(set)
        for r in meas:
            c = r["condition"]
            slots[(r["model"], r["load_config"], c["input_tokens"], c["output_tokens"], c["batch_size"], r["repetition"])].add(c["use_cache"])
        pairs = f" pairs={sum(len(v) == 2 for v in slots.values())}/{len(slots)}"
    pref = ""
    if d.name in hashes:
        ok = []
        for f, h in hashes[d.name].items():
            if f.endswith((".jsonl", ".log", ".csv")) and not f.startswith("derived/") and (d / f).exists():
                b = (d / f).read_bytes()[: h["bytes"]]
                ok.append(hashlib.sha256(b).hexdigest() == h["sha256"])
        pref = f" original-prefix-intact={all(ok)}({len(ok)} files)"
    bad_total += bad + dup
    print(f"{d.name[:48]:48} {st or '-':18} measured={len(meas)} {dict(stat)} bad={bad} dupkeys={dup}{pairs}{pref}{' QUARANTINED' if d.name in q else ''}")
print("integrity problems (bad lines + duplicate keys):", bad_total)
