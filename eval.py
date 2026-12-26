"""Eval: does the Investigator name the files that the real fix changed? With and without the Critic."""
import json, pathlib

import multi


def score(predicted, actual):
    predicted, actual = set(predicted), set(actual)
    both = len(predicted & actual)
    return {"hit": int(both > 0), "precision": both / len(predicted) if predicted else 0,
            "recall": both / len(actual) if actual else 0}


def main():
    cases = json.loads(pathlib.Path(__file__).with_name("cases.json").read_text(encoding="utf-8"))
    if not cases:
        print("cases.json is empty; add real issue cases first.")
        return
    for critic in (True, False):
        rows = []
        print(f"\ncritic={critic}")
        for c in cases:
            multi.reset_budgets()
            try:
                data = multi.gh(f"/repos/{c['repo']}/issues/{c['issue']}")
                issue = {"title": data["title"], "body": (data["body"] or "")[:800]}
                pick = {"url": data["html_url"]}
                plan = multi.work_on(pick, issue, ref=c["base"], critic=critic)
            except Exception as e:
                print(f"  {c['repo']}#{c['issue']} failed: {e}")
                plan = None
            row = score(plan["files"] if plan else [], c["files"])
            rows.append(row)
            print(f"  {c['repo']}#{c['issue']}: hit={row['hit']} "
                  f"precision={row['precision']:.2f} recall={row['recall']:.2f}")
        summary = "  ".join(f"{k}={sum(r[k] for r in rows) / len(rows):.2f}" for k in rows[0])
        print(f"critic={critic}  cases={len(rows)}  {summary}")


if __name__ == "__main__":
    main()
