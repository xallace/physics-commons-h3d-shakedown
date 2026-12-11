#!/usr/bin/env python3
"""compare.py: run check.py on every baseline and record certificate and write
comparison.json and comparison.md.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def run_one(path: Path) -> dict:
    out = subprocess.check_output(
        [sys.executable, "-I", str(ROOT / "check.py"), str(path), "--quiet"],
        text=True,
    ).strip().splitlines()[-1]
    return json.loads(out)


def main():
    items = [
        ("Control (mu=0.00, 2-pot)", ROOT / "baseline" / "control_mu000.json"),
        ("mu=0.20 Elastic (rho=0)", ROOT / "baseline" / "elastic_zero_mu020.json"),
        ("mu=0.20 1D (rho_xx only)", ROOT / "baseline" / "rxx_only_mu020.json"),
        ("mu=0.20 2-pot (rho_xx+Phi)", ROOT / "baseline" / "no_psi_mu020.json"),
        ("mu=0.20 Record (3-pot)", ROOT / "record" / "record_mu020.json"),
        ("mu=0.22 Elastic (rho=0)", ROOT / "baseline" / "elastic_zero_mu022.json"),
        ("mu=0.22 1D (rho_xx only)", ROOT / "baseline" / "rxx_only_mu022.json"),
        ("mu=0.22 2-pot (rho_xx+Phi)", ROOT / "baseline" / "no_psi_mu022.json"),
        ("mu=0.22 Record (3-pot)", ROOT / "record" / "record_mu022.json"),
    ]
    rows = []
    for label, path in items:
        if not path.exists():
            continue
        v = run_one(path)
        v["label"] = label
        v["file"] = str(path.relative_to(ROOT)).replace("\\", "/")
        rows.append(v)
        # Also refresh clean BOM-free LF pinned verdicts for records:
        if path.name == "record_mu020.json":
            v_clean = {k: val for k, val in v.items() if k not in ("label", "file")}
            with open(ROOT / "record" / "verdict_mu020.json", "w", encoding="utf-8", newline="\n") as fv:
                fv.write(json.dumps(v_clean) + "\n")
        elif path.name == "record_mu022.json":
            v_clean = {k: val for k, val in v.items() if k not in ("label", "file")}
            with open(ROOT / "record" / "verdict_mu022.json", "w", encoding="utf-8", newline="\n") as fv:
                fv.write(json.dumps(v_clean) + "\n")
        print(f"{label:28s} | valid={v['valid']} | lam={v.get('lambda_pinned')} | worst={v.get('worst_kind')}@{v.get('worst_point')} | {v.get('seconds')}s", flush=True)

    with open(ROOT / "comparison.json", "w", encoding="utf-8", newline="\n") as f:
        json.dump(rows, f, indent=2)
        f.write("\n")

    lines = [
        "# Baseline and Record Comparison",
        "",
        "| Label | Instance | Modes | `lambda_pinned` | Stage 1 (grid) | Stage 2 (rim/mid) | Stage 3 (refined) | Worst point | UB ref | Time (s) |",
        "|---|---|---:|---:|---:|---:|---:|---|---:|---:|",
    ]
    for r in rows:
        wp = r.get("worst_point", {})
        wstr = f"{r.get('worst_kind')} ({wp.get('x')}, {wp.get('y')}, {wp.get('z')})"
        lines.append(
            f"| {r['label']} | `{r['instance']}` | {r['n_modes']} | **{r['lambda_pinned']:.6f}** | "
            f"{r['stage1_grid_lambda']:.6f} | {r['stage2_staggered_rim_lambda']:.6f} | "
            f"{r['stage3_refined_lambda']:.6f} | {wstr} | {r['upper_bound_ref']:.5f} | {r['seconds']:.2f} |"
        )
    lines.append("")
    with open(ROOT / "comparison.md", "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines))


if __name__ == "__main__":
    main()
