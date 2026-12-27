"""
evaluator.py - scores saved agent outputs against a withheld rule-based reference.

It never calls an LLM. It reads:
  * agent outputs   data/results/agent/<run-name>/case-XXX_r<k>.json
  * private key     data/results/agent/PRIVATE_case_key.csv   (opaque id -> true case_id)
  * labels          data/processed/training/derived_severity_labels.csv
                    (injected service, fault type, derived severity proxy)

The four dimensions
  1. Investigation target correctness  (affected service, fault-type hypothesis, vs locator)
  2. Evidence groundedness             (Evidence Support Rate, computed from the agent's own tool log)
  3. Severity assessment quality       (precision / recall / macro-F1 vs the severity proxy)
  4. Recommendation correctness        (actions vs the rule-based reference)

Policy: headline numbers use ALL records; an invalid or failed output counts as incorrect.
A "valid outputs only" column is printed next to it. Uncertainty is a bootstrap over the
30 scenarios (cluster bootstrap), because the 3 runs of one scenario are not independent.
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_recall_fscore_support

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_AGENT_DIR = PROJECT_ROOT / "data" / "results" / "agent"
DEFAULT_LABELS = PROJECT_ROOT / "data" / "processed" / "training" / "derived_severity_labels.csv"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "results" / "evaluation"

SEVERITY_ORDER = ["Low", "Medium", "High"]

# =====================================================================
# 1. REFERENCE RULES  --  DRAFT. Review with a practitioner, then freeze.
#    Do NOT edit after you have looked at agent results (see REFERENCE_FROZEN).
# =====================================================================
REFERENCE_VERSION = "ref_v1_draft"
REFERENCE_FROZEN = False          # set True once the rules are agreed; later edits then raise an error

# Dimension 4: actions that count as a correct fix for the injected fault.
ACCEPTABLE_FIX_ACTIONS = {
    "cpu": ["RAISE_CPU_LIMIT", "SCALE_OUT"],
    "mem": ["RAISE_MEMORY_LIMIT", "RESTART_SERVICE"],
    "disk": ["INVESTIGATE_DISK_IO"],
    "socket": ["CHECK_CONNECTION_POOL", "RESTART_SERVICE"],
    "delay": ["CHECK_NETWORK_PATH", "TUNE_TIMEOUT_RETRY"],
    "loss": ["CHECK_NETWORK_PATH", "TUNE_TIMEOUT_RETRY"],
}
# Severity rules (use the derived severity proxy): High must be escalated;
# ESCALATE_ONCALL is acceptable for Medium/High; MONITOR_ONLY only for Low.
ESCALATE = "ESCALATE_ONCALL"
MONITOR = "MONITOR_ONLY"

# Dimension 2: what kind of telemetry deviation a claim needs in order to be "supported".
# Signal families: cpu, mem, diskio, socket, latency, workload, error.
FAULT_FAMILIES = {
    "cpu": {"cpu", "latency"}, "mem": {"mem"}, "disk": {"diskio"},
    "socket": {"socket"}, "delay": {"latency"}, "loss": {"error"},
}
ACTION_FAMILIES = {                      # set = needs one of these; "any" = any deviation; "none" = citation only
    "SCALE_OUT": {"cpu", "latency", "workload"},
    "RAISE_CPU_LIMIT": {"cpu"},
    "RAISE_MEMORY_LIMIT": {"mem"},
    "RESTART_SERVICE": "any",
    "INVESTIGATE_DISK_IO": {"diskio"},
    "CHECK_CONNECTION_POOL": {"socket"},
    "CHECK_NETWORK_PATH": {"latency", "error"},
    "TUNE_TIMEOUT_RETRY": {"latency", "error"},
    ESCALATE: "none",
    MONITOR: "none",
}
METRIC_FAMILY = {"cpu": "cpu", "mem": "mem", "diskio": "diskio", "socket": "socket",
                 "latency-50": "latency", "latency-90": "latency", "workload": "workload"}
SUPPORT_Z = 3.0                          # |z| needed for a metric to count as deviating


def rules_fingerprint():
    payload = {"version": REFERENCE_VERSION, "fix": ACCEPTABLE_FIX_ACTIONS,
               "fault_families": FAULT_FAMILIES, "action_families": ACTION_FAMILIES,
               "support_z": SUPPORT_Z}
    text = json.dumps(payload, sort_keys=True, default=lambda o: sorted(o))
    return hashlib.md5(text.encode()).hexdigest()


def guard_reference_integrity(output_dir):
    """Refuses to continue if frozen rules were changed after an earlier evaluation."""
    path = Path(output_dir) / "reference_fingerprint.json"
    current = {"version": REFERENCE_VERSION, "md5": rules_fingerprint(), "frozen": REFERENCE_FROZEN}
    if path.exists():
        previous = json.loads(path.read_text(encoding="utf-8"))
        if previous["md5"] != current["md5"]:
            if previous.get("frozen"):
                raise RuntimeError("Reference rules changed after being frozen "
                                   f"({previous['version']} -> {REFERENCE_VERSION}). Restore them or start a new study.")
            print("[WARNING!!] reference rules changed since the last evaluation (they were not frozen)")
    path.write_text(json.dumps(current, indent=2), encoding="utf-8")
    if not REFERENCE_FROZEN:
        print("[WARNING!!] reference rules are still a DRAFT (REFERENCE_FROZEN = False)")
    return current


def build_reference(labels):
    rows = []
    for r in labels.itertuples():
        fix = ACCEPTABLE_FIX_ACTIONS[r.fault_type]
        extra = [ESCALATE] if r.severity in ("Medium", "High") else [MONITOR]
        rows.append({
            "case_id": r.case_id, "scenario": r.scenario, "service": r.service,
            "fault_type": r.fault_type, "proxy_severity": r.severity,
            "expected_families": "|".join(sorted(FAULT_FAMILIES[r.fault_type])),
            "acceptable_fix_actions": "|".join(fix),
            "required_actions": ESCALATE if r.severity == "High" else "",
            "acceptable_actions": "|".join(fix + extra),
            "reference_version": REFERENCE_VERSION,
        })
    return pd.DataFrame(rows).set_index("case_id")


# =====================================================================
# 2. READING THE AGENT'S EVIDENCE (dimension 2 helpers)
# =====================================================================
def _max_abs(*values):
    vals = [abs(v) for v in values if v is not None]
    return max(vals) if vals else 0.0


def observed_families(tool, result, z=SUPPORT_Z):
    """Signal families that a tool result shows as deviating."""
    families = set()
    if not isinstance(result, dict) or "error" in result:
        return families

    def metric(name, zmean, peak):
        family = METRIC_FAMILY.get(str(name))
        if family and _max_abs(zmean, peak) >= z:
            families.add(family)

    if tool == "get_service_overview":
        for m in result.get("metrics_ranked_by_abs_zscore") or []:
            metric(m.get("metric"), m.get("zscore_mean"), m.get("peak_zscore"))
    elif tool == "get_metric_summary":
        metric(result.get("metric"), result.get("zscore_mean"), result.get("peak_zscore"))
    elif tool == "get_trace_summary":
        if any(_max_abs(op.get("zscore_mean")) >= z for op in result.get("latency_by_operation") or []):
            families.add("latency")
        if any((e.get("incident_errors") or 0) > (e.get("baseline_errors") or 0)
               for e in result.get("error_counts_by_operation") or []):
            families.add("error")
    elif tool == "get_log_summary":
        if any(c.get("category") == "error" and (c.get("incident_count") or 0) > (c.get("baseline_count") or 0)
               for c in result.get("counts_by_category") or []) or result.get("error_messages_that_increased"):
            families.add("error")
    return families


def ev0_families(evidence):
    """Families named by SHAP signals that supported the predicted severity (weak evidence)."""
    families = set()
    for s in (evidence or {}).get("shap_signals", []):
        if s.get("effect") != "supports predicted severity":
            continue
        kind, _, name = str(s.get("signal", "")).partition(":")
        if kind == "metric" and name in METRIC_FAMILY:
            families.add(METRIC_FAMILY[name])
        elif kind == "trace_latency":
            families.add("latency")
        elif kind in ("trace_error", "log") and (kind == "trace_error" or name == "error"):
            families.add("error")
    return families


def claim_support(service, requirement, evidence_ids, tools_by_id, ev0_service, ev0_fams):
    """Returns (citations_valid, supported_by_tools, supported_with_ev0)."""
    ids = list(evidence_ids)
    valid = bool(ids) and all(i == "EV0" or i in tools_by_id for i in ids)
    tool_fams = set()
    for i in ids:
        call = tools_by_id.get(i)
        if call and str(call["arguments"].get("service", "")).strip().lower() == service:
            tool_fams |= observed_families(call["tool"], call["result"])
    with_ev0 = tool_fams | (ev0_fams if service == ev0_service else set())

    def meets(fams):
        if requirement == "none":
            return valid
        if requirement == "any":
            return valid and bool(fams)
        return valid and bool(fams & requirement)

    return valid, meets(tool_fams), meets(with_ev0)


# =====================================================================
# 3. SCORING ONE RECORD
# =====================================================================
def extract_json(text):
    text = (text or "").strip()
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        raise ValueError("no JSON")
    return json.loads(text[start:end + 1])


def stated_severity(rec):
    """Severity the model wrote itself (the saved report is overwritten with the classifier's)."""
    try:
        value = extract_json(rec.get("raw_final_text"))["severity"]
        return value if value in SEVERITY_ORDER else "invalid"
    except (ValueError, KeyError, TypeError, json.JSONDecodeError):
        return "invalid"


def score_record(rec, ref):
    report = rec.get("report") if rec.get("status") == "ok" else None
    evidence = rec.get("evidence_package") or {}
    locator = evidence.get("locator") or {}
    tools_by_id = {t["evidence_id"]: t for t in rec.get("tool_calls", [])}
    truth_service, truth_fault, proxy = ref["service"], ref["fault_type"], ref["proxy_severity"]

    row = {"opaque_id": rec.get("opaque_id"), "repeat": rec.get("repeat"), "scenario": ref["scenario"],
           "true_service": truth_service, "true_fault": truth_fault, "proxy_severity": proxy,
           "status": rec.get("status"), "valid_output": report is not None,
           "n_tool_calls": rec.get("n_tool_calls", 0),
           "classifier_severity": rec.get("classifier_severity"),
           "agent_severity": stated_severity(rec) if rec.get("raw_final_text") else "invalid",
           "locator_service": locator.get("predicted_service")}
    row["severity_kept"] = row["agent_severity"] == row["classifier_severity"]
    row["locator_correct"] = (locator.get("predicted_service") == truth_service) if locator else np.nan

    # ---- dimension 1: investigation target ----
    services = (report or {}).get("affected_services", [])
    hyps = (report or {}).get("hypotheses", [])
    row["agent_top1"] = services[0] if services else None
    row["top1_correct"] = bool(services) and services[0] == truth_service
    row["top3_hit"] = truth_service in services[:3]
    row["hyp_service_correct"] = bool(hyps) and hyps[0]["service"] == truth_service
    row["hyp_fault_correct"] = bool(hyps) and hyps[0]["fault_type"] == truth_fault
    if report is None:
        row["vs_locator"] = "no_output"
    elif locator:
        was, now = bool(row["locator_correct"]), row["top1_correct"]
        row["vs_locator"] = ("kept_right" if was and now else "broke" if was else
                             "fixed" if now else "kept_wrong" if row["agent_top1"] == locator.get("predicted_service")
                             else "changed_still_wrong")
    else:
        row["vs_locator"] = "no_locator"

    # ---- dimension 2: evidence groundedness ----
    ev0_fams = ev0_families(evidence)
    ev0_service = locator.get("predicted_service")
    claims = []
    unknown = 0
    for h in hyps:
        if h["fault_type"] == "unknown":
            unknown += 1
            continue
        claims.append((h["service"], FAULT_FAMILIES[h["fault_type"]], h["evidence_ids"]))
    recs = (report or {}).get("recommendations", [])
    for r in recs:
        claims.append((r["target_service"], ACTION_FAMILIES[r["action"]], r["evidence_ids"]))
    results = [claim_support(s, req, ids, tools_by_id, ev0_service, ev0_fams) for s, req, ids in claims]
    row.update({"n_claims": len(results), "n_unknown_hypotheses": unknown,
                "n_claims_valid_citations": sum(r[0] for r in results),
                "n_supported_strict": sum(r[1] for r in results),
                "n_supported_with_ev0": sum(r[2] for r in results)})

    # ---- dimension 4: recommendations vs reference ----
    fix = set(ref["acceptable_fix_actions"].split("|"))
    correct, fix_hit, escalated, monitor_violation = 0, False, False, False
    for r in recs:
        action, target = r["action"], r["target_service"]
        if action == ESCALATE:
            escalated = True
            ok = proxy in ("Medium", "High")
        elif action == MONITOR:
            ok = proxy == "Low"
            monitor_violation |= proxy != "Low"
        else:
            ok = action in fix and target == truth_service
            fix_hit |= ok
        correct += ok
    required_met = escalated or proxy != "High"
    row.update({"rec_n": len(recs), "rec_n_correct": correct, "fix_hit": fix_hit,
                "required_met": required_met, "monitor_violation": monitor_violation,
                "rec_fully_correct": bool(report) and fix_hit and required_met and not monitor_violation})
    return row


# =====================================================================
# 4. AGGREGATION AND BOOTSTRAP
# =====================================================================
def _ratio(a, b):
    return float(a / b) if b else float("nan")


def macro_scores(y_true, y_pred):
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, labels=SEVERITY_ORDER,
                                                 average="macro", zero_division=0)
    return float(p), float(r), float(f)


def aggregate(df):
    if df.empty:
        return {}
    p, r, f = macro_scores(df["proxy_severity"], df["agent_severity"])
    classifier = df[df["classifier_severity"].notna()]
    high = df[df["proxy_severity"] == "High"]
    return {
        "n_records": int(len(df)), "n_scenarios": int(df["scenario"].nunique()),
        "valid_output_rate": float(df["valid_output"].mean()),
        "mean_tool_calls": float(df["n_tool_calls"].mean()),
        # 1 target
        "top1_accuracy": float(df["top1_correct"].mean()),
        "top3_hit_rate": float(df["top3_hit"].mean()),
        "hypothesis_service_accuracy": float(df["hyp_service_correct"].mean()),
        "hypothesis_fault_accuracy": float(df["hyp_fault_correct"].mean()),
        "locator_top1_accuracy": float(df["locator_correct"].mean(skipna=True)),
        # 2 groundedness
        "esr_strict": _ratio(df["n_supported_strict"].sum(), df["n_claims"].sum()),
        "esr_with_ev0": _ratio(df["n_supported_with_ev0"].sum(), df["n_claims"].sum()),
        "citation_validity_rate": _ratio(df["n_claims_valid_citations"].sum(), df["n_claims"].sum()),
        "unknown_hypotheses": int(df["n_unknown_hypotheses"].sum()),
        # 3 severity
        "severity_precision_macro": p, "severity_recall_macro": r, "severity_f1_macro": f,
        "severity_fidelity_to_classifier": float(df["severity_kept"].mean()),
        "classifier_severity_f1_macro": macro_scores(classifier["proxy_severity"], classifier["classifier_severity"])[2]
        if len(classifier) else float("nan"),
        # 4 recommendations
        "rec_precision": _ratio(df["rec_n_correct"].sum(), df["rec_n"].sum()),
        "fix_hit_rate": float(df["fix_hit"].mean()),
        "required_action_rate_high": float(high["required_met"].mean()) if len(high) else float("nan"),
        "monitor_violation_rate": float(df["monitor_violation"].mean()),
        "rec_fully_correct_rate": float(df["rec_fully_correct"].mean()),
    }


BOOTSTRAP_STATS = {
    "top1_accuracy": lambda d: d["top1_correct"].mean(),
    "esr_strict": lambda d: _ratio(d["n_supported_strict"].sum(), d["n_claims"].sum()),
    "severity_f1_macro": lambda d: macro_scores(d["proxy_severity"], d["agent_severity"])[2],
    "rec_precision": lambda d: _ratio(d["rec_n_correct"].sum(), d["rec_n"].sum()),
    "rec_fully_correct_rate": lambda d: d["rec_fully_correct"].mean(),
}


def cluster_bootstrap(df, repetitions, seed):
    """95% percentile intervals, resampling whole scenarios."""
    groups = {s: np.array(ix) for s, ix in df.reset_index(drop=True).groupby("scenario").indices.items()}
    keys = list(groups)
    base = df.reset_index(drop=True)
    rng = np.random.default_rng(seed)
    draws = {name: [] for name in BOOTSTRAP_STATS}
    for _ in range(repetitions):
        picks = rng.integers(0, len(keys), len(keys))
        sample = base.iloc[np.concatenate([groups[keys[i]] for i in picks])]
        for name, fn in BOOTSTRAP_STATS.items():
            draws[name].append(fn(sample))
    out = {}
    for name, values in draws.items():
        values = np.array(values, dtype=float)
        values = values[~np.isnan(values)]
        out[name] = {"point": float(BOOTSTRAP_STATS[name](base)),
                     "ci95_low": float(np.percentile(values, 2.5)) if len(values) else float("nan"),
                     "ci95_high": float(np.percentile(values, 97.5)) if len(values) else float("nan")}
    return out


def breakdown(df, column):
    rows = []
    for value, part in df.groupby(column):
        rows.append({column: value, "n": len(part), "top1_accuracy": part["top1_correct"].mean(),
                     "esr_strict": _ratio(part["n_supported_strict"].sum(), part["n_claims"].sum()),
                     "rec_precision": _ratio(part["rec_n_correct"].sum(), part["rec_n"].sum()),
                     "rec_fully_correct_rate": part["rec_fully_correct"].mean()})
    return pd.DataFrame(rows)


# =====================================================================
# 5. ORCHESTRATION
# =====================================================================
def load_records(run_dir, key):
    records = []
    for path in sorted(Path(run_dir).glob("case-*_r*.json")):
        rec = json.loads(path.read_text(encoding="utf-8"))
        rec["case_id"] = key[rec["opaque_id"]]
        records.append(rec)
    return records


def run(args):
    started = time.time()
    agent_dir, run_dir = Path(args.agent_dir), Path(args.agent_dir) / args.run_name
    output_dir = Path(args.output_dir) / args.run_name
    output_dir.mkdir(parents=True, exist_ok=True)
    guard_reference_integrity(Path(args.output_dir))

    key_frame = pd.read_csv(agent_dir / "PRIVATE_case_key.csv")
    key = dict(zip(key_frame["opaque_id"], key_frame["case_id"]))
    labels = pd.read_csv(args.labels, dtype={"run_number": "string"})
    reference = build_reference(labels)
    reference.to_csv(output_dir / "reference_decision_set.csv")

    records = load_records(run_dir, key)
    if not records:
        raise RuntimeError(f"no agent outputs found in {run_dir}")
    rows = []
    for rec in records:
        row = score_record(rec, reference.loc[rec["case_id"]])
        row["case_id"] = rec["case_id"]
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(output_dir / "per_case_metrics.csv", index=False)

    summary = {"all_records": aggregate(df), "valid_outputs_only": aggregate(df[df["valid_output"]]),
               "bootstrap_95ci_all_records": cluster_bootstrap(df, args.bootstrap, args.seed),
               "coverage": {"cases_evaluated": int(df["case_id"].nunique()), "cases_total": int(len(reference)),
                            "records": int(len(df))},
               "vs_locator": df["vs_locator"].value_counts().to_dict(),
               "reference": {"version": REFERENCE_VERSION, "frozen": REFERENCE_FROZEN,
                             "md5": rules_fingerprint()},
               "policy": "failed or invalid outputs count as incorrect in all_records",
               "model": records[0].get("model"), "config": records[0].get("config")}
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    breakdown(df, "true_service").to_csv(output_dir / "by_service.csv", index=False)
    breakdown(df, "true_fault").to_csv(output_dir / "by_fault.csv", index=False)
    pd.crosstab(df["proxy_severity"], df["agent_severity"]).to_csv(output_dir / "severity_confusion.csv")

    pd.set_option("display.width", 200)
    table = pd.DataFrame({"all_records": summary["all_records"], "valid_only": summary["valid_outputs_only"]})
    print(f"\n========== EVALUATION: {args.run_name} ==========")
    print(table.round(3).to_string())
    print("\n95% CI (bootstrap over scenarios):")
    for name, v in summary["bootstrap_95ci_all_records"].items():
        print(f"  {name:24s} {v['point']:.3f}  [{v['ci95_low']:.3f}, {v['ci95_high']:.3f}]")
    print("\nAgent vs locator service:", summary["vs_locator"])
    if summary["coverage"]["cases_evaluated"] < summary["coverage"]["cases_total"]:
        print(f"[NOTE] only {summary['coverage']['cases_evaluated']} of {summary['coverage']['cases_total']} cases evaluated")
    print(f"\nResults: {output_dir}  ({time.time() - started:.0f}s)")


def parse_arguments():
    p = argparse.ArgumentParser(description="Score saved agent outputs against the reference rules")
    p.add_argument("--run-name", required=True, help="sub-folder under the agent output dir, e.g. qwen3.5-9b")
    p.add_argument("--agent-dir", default=str(DEFAULT_AGENT_DIR))
    p.add_argument("--labels", default=str(DEFAULT_LABELS))
    p.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    p.add_argument("--bootstrap", type=int, default=1000)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


if __name__ == "__main__":
    run(parse_arguments())