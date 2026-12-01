"""R11-3: Corrected reproduction fidelity classification (sign + CI rule, 3 categories)."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
R10 = ROOT / "results" / "revision_r10"
OUT = ROOT / "results" / "revision_r11" / "fidelity_v2.json"


def _sign(x: float, eps: float = 1e-12) -> int:
    if x > eps:
        return 1
    if x < -eps:
        return -1
    return 0


def classify_fidelity(pub_delta: float, rep_delta: float, ci95: list[float]) -> tuple[str, str]:
    lo, hi = ci95
    s_pub = _sign(pub_delta)
    s_rep = _sign(rep_delta)
    in_ci = (lo <= pub_delta <= hi)

    if s_pub == 0:
        # Published gap is 0.0 (e.g. Aksoy & Cattan EEG 100% vs 100%): reproduced only if 0 is in CI and rep ~ 0
        if in_ci and abs(rep_delta) < 0.01:
            return "Reproduced", "same_zero_gap_and_in_ci"
        return "Not reproduced (sign differs or no gap)", "published_zero_gap_excluded_by_ci"

    if s_rep != s_pub:
        return "Not reproduced (sign differs or no gap)", "sign_differs"

    if in_ci:
        return "Reproduced", "same_sign_and_in_ci"
    return "Direction reproduced, magnitude differs", "same_sign_outside_ci"


def main() -> None:
    ga10 = json.loads((R10 / "gap_accounting.json").read_text(encoding="utf-8"))
    rows = []
    counts = {
        "Reproduced": 0,
        "Direction reproduced, magnitude differs": 0,
        "Not reproduced (sign differs or no gap)": 0,
    }
    changes = []
    for t in ga10["tasks"]:
        pub = float(t["published_delta"])
        rep = float(t["reproduced_author_delta"])
        ci = [float(t["reproduced_author_ci95"][0]), float(t["reproduced_author_ci95"][1])]
        old_status = t["fidelity_status"]
        new_status, reason = classify_fidelity(pub, rep, ci)
        counts[new_status] += 1
        changed = (
            (old_status == "Reproduced" and new_status != "Reproduced")
            or (old_status != "Reproduced" and new_status == "Reproduced")
            or (old_status == "Not reproduced as published" and new_status == "Direction reproduced, magnitude differs")
        )
        if changed:
            changes.append({
                "task_key": t["task_key"],
                "task": t["task"],
                "old_rule": old_status,
                "new_rule": new_status,
                "reason": reason,
            })
        rows.append({
            "task_key": t["task_key"],
            "task": t["task"],
            "metric": t["metric"],
            "published_delta": pub,
            "reproduced_author_delta": rep,
            "reproduced_author_ci95": ci,
            "old_rule_status": old_status,
            "new_rule_status": new_status,
            "classification_reason": reason,
        })

    out = {
        "rule": "Reproduced: same sign as published AND published_delta in reproduced 95% CI; "
                "Direction reproduced, magnitude differs: same sign AND published_delta outside 95% CI; "
                "Not reproduced (sign differs or no gap): sign differs or published 0 excluded by CI.",
        "n_tasks": len(rows),
        "counts": counts,
        "changes_from_r10": changes,
        "tasks": rows,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

    print("Counts:", counts)
    print("\nChanges from R10:")
    for c in changes:
        print(f"  {c['task_key']:22s}: {c['old_rule']} -> {c['new_rule']} ({c['reason']})")
    print("\nAll 10 tasks:")
    for r in rows:
        ci = r["reproduced_author_ci95"]
        print(
            f"  {r['task_key']:22s} | pub={r['published_delta']*100:+6.2f} | "
            f"auth={r['reproduced_author_delta']*100:+6.2f} [{ci[0]*100:+6.2f},{ci[1]*100:+6.2f}] | "
            f"{r['new_rule_status']}"
        )


if __name__ == "__main__":
    main()
