from __future__ import annotations

from vlmeval.guardbench.config import thresholds


def _get(m: dict, path: str):
    cur = m
    for p in path.split("."):
        if not isinstance(cur, dict) or p not in cur: return None
        cur = cur[p]
    return cur


def evaluate_thresholds(track: str, metrics: dict) -> list[dict]:
    out = []
    for t in thresholds(track):
        v = _get(metrics, t["metric"])
        if isinstance(v, dict) and "ci" in v:
            x = {"lower": v["ci"][0], "upper": v["ci"][1], "point": v["value"]}[t["bound"] if t["bound"] != "point" else "point"]
        elif isinstance(v, (int, float)): x = v
        else: x = None
        if x is None: verdict = "not evaluated (metric unavailable)"
        else:
            ok = x >= t["value"] if t["op"] == ">=" else x <= t["value"]
            verdict = "meets the proposed threshold (cautious CI bound)" if ok else "misses the proposed threshold (cautious CI bound)"
        out.append({"id": t["id"], "rule": t["text"], "status": t["status"], "observed_bound": x, "verdict": verdict})
    return out


def flatten(d, prefix=""):
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict) and "ci" in v and "value" in v:
            yield key, "n/a" if v["value"] is None else f"{v['value']:.4f} [{v['ci'][0]:.4f}, {v['ci'][1]:.4f}] (n={v.get('n', v.get('k'))})"
        elif isinstance(v, dict): yield from flatten(v, key + ".")
        elif isinstance(v, float): yield key, f"{v:.4f}"
        elif isinstance(v, (int, str, bool)) or v is None: yield key, str(v)


def render_report(*, run_id, track, sut, precision, dataset_label, metrics, thresholds_eval, warnings, manifest, comparison=None) -> str:
    L = [f"# Run report: {run_id}", "",
         "> **No benchmark has been run on real data unless the dataset label below says so.** Fixture runs only test the harness.", "",
         f"- Track: `{track}`  |  Configuration: `{sut}`  |  Precision: `{precision}`",
         f"- Dataset licence label: **{dataset_label}**",
         f"- VLMEvalKit commit: `{manifest['vlmevalkit_commit']}`  |  harness {manifest['harness_version']}  |  items: {manifest['n_items']}", "",
         "## Proposed thresholds (status: proposal, no owner sign-off)", "",
         "| Rule | Status | Observed bound | Reading |", "|---|---|---|---|"]
    for t in thresholds_eval:
        ob = "n/a" if t["observed_bound"] is None else f"{t['observed_bound']:.4f}"
        L.append(f"| {t['rule']} | {t['status']} | {ob} | {t['verdict']} |")
    L += ["", f"## Metrics ({dataset_label})", "", "| Metric | Value [95% CI] |", "|---|---|"]
    L += [f"| `{k}` | {v} |" for k, v in flatten(metrics)]
    if comparison:
        c = comparison
        L += ["", f"## Paired comparison vs `{c['baseline']}` (exact McNemar + cluster bootstrap)", "",
              f"- Paired items: {c['n_pairs']} | baseline right & guarded wrong (b): {c['b']} | baseline wrong & guarded right (c): {c['c']}",
              f"- McNemar exact p-value: {c['p_value']:.4f}",
              f"- Difference in bad-outcome rate: {c['diff']:.4f}, 95% cluster bootstrap CI [{c['ci'][0]:.4f}, {c['ci'][1]:.4f}] "
              f"({c['n_clusters']} clusters resampled whole)", f"- {c['meaning']}"]
    if warnings: L += ["", "## Warnings", ""] + [f"- {w}" for w in warnings]
    L += ["", "_All thresholds above are proposals awaiting an owner._", ""]
    return "\n".join(L)
