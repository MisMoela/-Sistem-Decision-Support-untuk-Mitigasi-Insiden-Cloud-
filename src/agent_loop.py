"""
agent_loop.py - single LLM agent for human-in-the-loop incident decision support.

For every case the agent receives an evidence package (EV0) built from the
classifier and explainer outputs, may call read-only observability tools, and
returns a structured report. It never reclassifies severity and never executes
remediation. Results are written to disk; evaluator.py scores them later.

What the agent can and cannot see
  can    : opaque case id, predicted severity + mean class probabilities,
           aggregated TreeSHAP signals, the service the stage-1 locator
           predicted (+ its confidence), and telemetry through the tools
  cannot : y_true, scenario name, injected service / fault type, true case_id,
           file paths. y_true is never loaded into this process (explainer
           column is dropped on read; classifier file is read with usecols).

Private file for the evaluator: <output-dir>/PRIVATE_case_key.csv
(opaque_id -> true case_id). Never show it to the agent.

Requires: pandas, numpy, openai (only for the live model call).
Works with any OpenAI-compatible endpoint (Ollama, Gemini, DeepSeek, ...).
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd


# =====================================================================
# 1. CONFIGURATION
# =====================================================================
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
DEFAULT_EXPLAINER_DIR = PROJECT_ROOT / "data" / "results" / "explainer"
DEFAULT_CLASSIFIER_DIR = PROJECT_ROOT / "data" / "results" / "classifier"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "results" / "agent"

PROMPT_VERSION = "agent_v1"
SEVERITY_ORDER = ["Low", "Medium", "High"]
STATISTICS = ("baseline_mean", "incident_max", "delta_mean", "zscore_max", "zscore_mean")
ZSCORE_CAP = 100.0          # same cap as preprocessing.py
ANOMALY_ZSCORE = 3.0        # |z| above this counts as "anomalous" for onset time
MAX_TOOL_CHARS = 3000       # tool output is truncated beyond this
FAULT_TYPES = ["cpu", "mem", "disk", "socket", "delay", "loss", "unknown"]

# Controlled action vocabulary. Descriptions are neutral on purpose: they say
# what an action IS, never which fault it is "correct" for. The fault -> action
# rules live only in the withheld reference set used by evaluator.py.
ACTIONS = {
    "SCALE_OUT": "Add replicas of the target service to spread load.",
    "RAISE_CPU_LIMIT": "Increase the CPU request/limit of the target service.",
    "RAISE_MEMORY_LIMIT": "Increase the memory request/limit of the target service.",
    "RESTART_SERVICE": "Restart the pods of the target service.",
    "INVESTIGATE_DISK_IO": "Inspect disk I/O usage and storage health of the target service.",
    "CHECK_CONNECTION_POOL": "Inspect open sockets, connection pool limits and leaks of the target service.",
    "CHECK_NETWORK_PATH": "Inspect the network path, latency and packet loss between the target service and its peers.",
    "TUNE_TIMEOUT_RETRY": "Review timeout and retry settings of the callers of the target service.",
    "ESCALATE_ONCALL": "Page the on-call engineer.",
    "MONITOR_ONLY": "Keep monitoring; no action now.",
}

# JSON schema of the final report (also used as response_format and validator).
REPORT_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["severity", "affected_services", "hypotheses", "recommendations", "limitations"],
    "properties": {
        "severity": {"type": "string", "enum": SEVERITY_ORDER},
        "affected_services": {
            "type": "array", "minItems": 1, "maxItems": 3, "items": {"type": "string"},
        },
        "hypotheses": {
            "type": "array", "minItems": 1, "maxItems": 3,
            "items": {
                "type": "object", "additionalProperties": False,
                "required": ["service", "fault_type", "confidence", "statement", "evidence_ids"],
                "properties": {
                    "service": {"type": "string"},
                    "fault_type": {"type": "string", "enum": FAULT_TYPES},
                    "confidence": {"type": "string", "enum": ["low", "medium", "high"]},
                    "statement": {"type": "string"},
                    "evidence_ids": {"type": "array", "minItems": 1, "items": {"type": "string"}},
                },
            },
        },
        "recommendations": {
            "type": "array", "minItems": 1, "maxItems": 4,
            "items": {
                "type": "object", "additionalProperties": False,
                "required": ["action", "target_service", "rationale", "evidence_ids"],
                "properties": {
                    "action": {"type": "string", "enum": list(ACTIONS)},
                    "target_service": {"type": "string"},
                    "rationale": {"type": "string"},
                    "evidence_ids": {"type": "array", "minItems": 1, "items": {"type": "string"}},
                },
            },
        },
        "limitations": {"type": "string"},
    },
}

SYSTEM_PROMPT = """You are an incident decision-support assistant for SRE/DevOps engineers operating a microservice application (Online Boutique on Kubernetes).
An alert fired at time 0. You can inspect 5 minutes before (baseline) and 5 minutes after (incident) at 15-second resolution.

You are given evidence EV0 from an ML pipeline: a predicted severity, class probabilities, aggregated TreeSHAP signals that drove the severity prediction, and the service the pipeline believes is affected.

Rules:
1. Never change the severity. Copy it into the report exactly as given in EV0.
2. You advise a human engineer. Never claim that you executed anything.
3. The predicted service may be wrong. Verify it with the tools: scan other services, and follow the call graph when a service may look affected only because of a dependency.
4. Every hypothesis and recommendation must cite evidence_ids: "EV0" or the ids ("T1", "T2", ...) returned by your tool calls. Cite only evidence that supports the claim.
5. Use at most {max_steps} tool-calling rounds. Scan with get_service_overview before drilling down.
6. A recommendation's action must be one of:
{action_list}
7. If the evidence is weak or contradictory, say so in limitations, lower the confidence, or use fault_type "unknown".
8. SHAP signals explain the severity class only. They do not tell you why the pipeline picked a service. SHAP signals marked scope "predicted_service" were measured on that predicted service."""

FINAL_INSTRUCTION = """Stop investigating and write the final report now.
Reply with ONE JSON object only (no markdown, no commentary) that follows this JSON schema:
{schema}
Constraints: "severity" must be "{severity}". Service names must be written exactly as the tools return them. Cite only evidence ids that exist."""


# =====================================================================
# 2. OUTPUT VALIDATION (small JSON-schema subset, no extra dependency)
# =====================================================================
def validate_schema(value, schema, path="report"):
    """Returns a list of error strings; empty list = valid."""
    errors = []
    kind = schema.get("type")
    if kind == "object":
        if not isinstance(value, dict):
            return [f"{path}: expected object"]
        for key in schema.get("required", []):
            if key not in value:
                errors.append(f"{path}.{key}: missing")
        props = schema.get("properties", {})
        if schema.get("additionalProperties") is False:
            errors += [f"{path}.{k}: unexpected field" for k in value if k not in props]
        for key, sub in props.items():
            if key in value:
                errors += validate_schema(value[key], sub, f"{path}.{key}")
    elif kind == "array":
        if not isinstance(value, list):
            return [f"{path}: expected array"]
        if len(value) < schema.get("minItems", 0):
            errors.append(f"{path}: needs at least {schema['minItems']} item(s)")
        if len(value) > schema.get("maxItems", 10**9):
            errors.append(f"{path}: at most {schema['maxItems']} item(s)")
        for i, item in enumerate(value):
            errors += validate_schema(item, schema["items"], f"{path}[{i}]")
    elif kind == "string":
        if not isinstance(value, str):
            return [f"{path}: expected string"]
        if "enum" in schema and value not in schema["enum"]:
            errors.append(f"{path}: '{value}' not in {schema['enum']}")
    return errors


def extract_json(text):
    """Pulls the first JSON object out of a model reply (handles code fences)."""
    text = (text or "").strip()
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        raise ValueError("no JSON object in reply")
    return json.loads(text[start:end + 1])


def parse_report(text):
    """Returns (report_dict or None, error message or None)."""
    try:
        report = extract_json(text)
    except (ValueError, json.JSONDecodeError) as error:
        return None, f"invalid JSON: {error}"
    errors = validate_schema(report, REPORT_SCHEMA)
    return (report, None) if not errors else (None, "; ".join(errors[:6]))


# =====================================================================
# 3. TELEMETRY TOOLS (read-only, bound to ONE case)
# =====================================================================
def _r(x, digits=4):
    """Round to significant digits; NaN / inf / None -> None (valid JSON)."""
    if x is None:
        return None
    try:
        if pd.isna(x) or np.isinf(x):
            return None
    except TypeError:
        return None
    return float(f"{float(x):.{digits}g}")


class SharedData:
    """Files shared by all cases, loaded once."""

    def __init__(self, processed_dir):
        processed_dir = Path(processed_dir)
        self.manifest = pd.read_csv(
            processed_dir / "cleaned_timeseries_manifest.csv", dtype={"run_number": "string"}
        ).set_index("case_id")
        self.harmonization = pd.read_csv(
            processed_dir / "column_harmonization_map.csv",
            usecols=["case_id", "service", "template", "category", "baseline_sum", "incident_sum"],
        )
        graph_path = processed_dir / "service_call_graph.csv"
        volume_path = processed_dir / "service_call_volume_by_case.csv"
        self.graph = pd.read_csv(graph_path) if graph_path.exists() else None
        self.volume = pd.read_csv(volume_path) if volume_path.exists() else None


class CaseTools:
    """Tool implementations for a single case. The model never passes a case id."""

    def __init__(self, shared, case_id):
        self.shared = shared
        self.case_id = case_id
        path = Path(shared.manifest.loc[case_id, "cleaned_path"])
        self.df = pd.read_csv(path if path.is_absolute() else PROJECT_ROOT / path)
        self.base = self.df["window_type"].eq("baseline")
        self.inc = ~self.base
        self.services = sorted({
            c[len("metric__"):].rsplit("_", 1)[0]
            for c in self.df.columns if c.startswith("metric__")
        })

    # ---- helpers ----------------------------------------------------
    def _service_error(self, service):
        if service in self.services:
            return None
        return {"error": f"unknown service '{service}'", "available_services": self.services}

    def _stats(self, column):
        s = self.df[column].astype(float)
        b, i = s[self.base], s[self.inc]
        b_mean, b_std = b.mean(), b.std(ddof=0)
        eps = 1e-9 * max(1.0, abs(b_mean)) if pd.notna(b_mean) else 0.0
        constant = bool(pd.notna(b_std) and b_std <= eps)

        def z(value):
            if pd.isna(value) or pd.isna(b_mean) or pd.isna(b_std):
                return None
            if constant:
                delta = value - b_mean
                return 0.0 if abs(delta) <= eps else (ZSCORE_CAP if delta > 0 else -ZSCORE_CAP)
            return float(np.clip((value - b_mean) / b_std, -ZSCORE_CAP, ZSCORE_CAP))

        i_mean, i_max, i_min = i.mean(), i.max(), i.min()
        peak_candidates = [v for v in (z(i_max), z(i_min)) if v is not None]
        onset = None
        if not constant and pd.notna(b_std) and b_std > 0:
            deviation = (i - b_mean).abs() / b_std
            hits = deviation[deviation.gt(ANOMALY_ZSCORE)].index
            if len(hits):
                onset = int(self.df.loc[hits, "relative_start_seconds"].min())
        return {
            "baseline_mean": _r(b_mean), "baseline_std": _r(b_std),
            "incident_mean": _r(i_mean), "incident_max": _r(i_max), "incident_min": _r(i_min),
            "change_pct": _r((i_mean - b_mean) / abs(b_mean) * 100) if b_mean else None,
            "zscore_mean": _r(z(i_mean), 3),
            "peak_zscore": _r(max(peak_candidates, key=abs), 3) if peak_candidates else None,
            "onset_seconds_after_alert": onset,
            "baseline_constant": constant,
        }

    @staticmethod
    def _rank_key(stats):
        return abs(stats["zscore_mean"] or 0.0)

    # ---- tools ------------------------------------------------------
    def list_services(self):
        return {"services": self.services,
                "note": "z-scores compare the incident window with the 5-minute baseline; capped at +-100."}

    def get_service_overview(self, service):
        service = str(service).strip().lower()
        if (error := self._service_error(service)):
            return error
        rows = []
        for column in self.df.columns:
            if column.startswith("metric__") and column[len("metric__"):].rsplit("_", 1)[0] == service:
                stats = self._stats(column)
                rows.append({"metric": column.rsplit("_", 1)[1], **{k: stats[k] for k in (
                    "baseline_mean", "incident_mean", "change_pct", "zscore_mean",
                    "peak_zscore", "onset_seconds_after_alert")}, "_k": self._rank_key(stats)})
        rows.sort(key=lambda r: r["_k"], reverse=True)
        for row in rows:
            row.pop("_k")
        return {"service": service, "metrics_ranked_by_abs_zscore": rows[:6], "metrics_total": len(rows)}

    def get_metric_summary(self, service, metric):
        service, metric = str(service).strip().lower(), str(metric).strip().lower()
        if (error := self._service_error(service)):
            return error
        column = f"metric__{service}_{metric}"
        if column not in self.df.columns:
            available = [c.rsplit("_", 1)[1] for c in self.df.columns
                         if c.startswith("metric__") and c[len("metric__"):].rsplit("_", 1)[0] == service]
            return {"error": f"metric '{metric}' not found for {service}", "available_metrics": available}
        return {"service": service, "metric": metric, **self._stats(column)}

    def get_log_summary(self, service):
        service = str(service).strip().lower()
        if (error := self._service_error(service)):
            return error
        categories = []
        for column in self.df.columns:
            if column.startswith(f"log__{service}__"):
                b, i = self.df.loc[self.base, column].sum(), self.df.loc[self.inc, column].sum()
                categories.append({"category": column.rsplit("__", 1)[1],
                                   "baseline_count": _r(b), "incident_count": _r(i)})
        rows = self.shared.harmonization
        rows = rows[(rows["case_id"] == self.case_id) & (rows["service"] == service)]
        new = rows[(rows["baseline_sum"].fillna(0) == 0) & (rows["incident_sum"].fillna(0) > 0)]
        err = rows[(rows["category"] == "error") & (rows["incident_sum"].fillna(0) > rows["baseline_sum"].fillna(0))]

        def show(frame):
            frame = frame.sort_values("incident_sum", ascending=False).head(4)
            return [{"template": str(t)[:140], "category": c, "incident_count": _r(n)}
                    for t, c, n in zip(frame["template"], frame["category"], frame["incident_sum"])]

        if not categories:
            return {"service": service, "note": "no log data for this service"}
        return {"service": service, "counts_by_category": categories,
                "new_messages_not_seen_in_baseline": show(new),
                "error_messages_that_increased": show(err)}

    def get_trace_summary(self, service):
        service = str(service).strip().lower()
        if (error := self._service_error(service)):
            return error
        latency, errors = [], []
        for column in self.df.columns:
            if column.startswith(f"trace_latency__{service}_"):
                stats = self._stats(column)
                latency.append({"operation": column.split("__", 1)[1][len(service) + 1:],
                                "baseline_mean": stats["baseline_mean"], "incident_mean": stats["incident_mean"],
                                "change_pct": stats["change_pct"], "zscore_mean": stats["zscore_mean"],
                                "onset_seconds_after_alert": stats["onset_seconds_after_alert"],
                                "_k": self._rank_key(stats)})
            elif column.startswith(f"trace_error__{service}_"):
                b, i = self.df.loc[self.base, column].sum(), self.df.loc[self.inc, column].sum()
                if b or i:
                    errors.append({"operation": column.split("__", 1)[1][len(service) + 1:],
                                   "baseline_errors": _r(b), "incident_errors": _r(i), "_k": float(i)})
        if not latency and not errors:
            return {"service": service, "note": "no trace data for this service"}
        latency.sort(key=lambda r: r["_k"], reverse=True)
        errors.sort(key=lambda r: r["_k"], reverse=True)
        for row in latency + errors:
            row.pop("_k")
        return {"service": service, "latency_by_operation": latency[:5], "error_counts_by_operation": errors[:5]}

    def get_call_graph(self, service):
        service = str(service).strip().lower()
        if (error := self._service_error(service)):
            return error
        if self.shared.volume is None or self.shared.graph is None:
            return {"error": "call graph data is not available"}
        graph, volume = self.shared.graph, self.shared.volume
        result = {
            "service": service,
            "static_callers": sorted(graph.loc[graph["callee"] == service, "caller"].unique().tolist()),
            "static_callees": sorted(graph.loc[graph["caller"] == service, "callee"].unique().tolist()),
        }
        v = volume[(volume["case_id"] == self.case_id)
                   & ((volume["caller"] == service) | (volume["callee"] == service))].copy()
        if v.empty:
            result["note"] = "no calls observed for this service in the observation window"
            return result
        base, inc = v["baseline_calls"].astype(float), v["incident_calls"].astype(float)
        v["_change"] = (inc - base).abs()
        v = v.sort_values("_change", ascending=False).head(8)
        result["edges_with_largest_call_volume_change"] = [
            {"caller": r.caller, "callee": r.callee, "baseline_calls": int(r.baseline_calls),
             "incident_calls": int(r.incident_calls),
             "change_pct": _r((r.incident_calls - r.baseline_calls) / r.baseline_calls * 100)
             if r.baseline_calls else None}
            for r in v.itertuples()
        ]
        return result


TOOL_MODALITY = {
    "list_services": None,
    "get_service_overview": "metric",
    "get_metric_summary": "metric",
    "get_log_summary": "log",
    "get_trace_summary": "trace",
    "get_call_graph": "graph",
}


def _tool(name, description, properties=None, required=None):
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": properties or {}, "required": required or []},
    }}


_SERVICE = {"service": {"type": "string", "description": "Service name as returned by list_services."}}
TOOL_DEFINITIONS = {
    "list_services": _tool("list_services", "List services that have telemetry for this incident."),
    "get_service_overview": _tool(
        "get_service_overview",
        "Rank one service's metrics by how much they deviate from the baseline. Best first step per service.",
        _SERVICE, ["service"]),
    "get_metric_summary": _tool(
        "get_metric_summary",
        "Baseline vs incident statistics for one metric (cpu, mem, diskio, socket, latency-50, latency-90, workload).",
        {**_SERVICE, "metric": {"type": "string"}}, ["service", "metric"]),
    "get_log_summary": _tool(
        "get_log_summary", "Log message counts by category, new messages and increased error messages for a service.",
        _SERVICE, ["service"]),
    "get_trace_summary": _tool(
        "get_trace_summary", "Trace latency and error counts per operation of a service.", _SERVICE, ["service"]),
    "get_call_graph": _tool(
        "get_call_graph", "Who calls the service / whom it calls, and call-volume changes on those edges.",
        _SERVICE, ["service"]),
}


def active_tool_definitions(modalities):
    return [d for name, d in TOOL_DEFINITIONS.items()
            if TOOL_MODALITY[name] is None or TOOL_MODALITY[name] in modalities]


def execute_tool(tools, name, raw_arguments, allowed_names):
    """Runs one tool call; never raises (errors are returned to the model)."""
    if name not in allowed_names:
        return {"error": f"unknown tool '{name}'", "available_tools": sorted(allowed_names)}, {}
    try:
        arguments = json.loads(raw_arguments) if raw_arguments else {}
        if not isinstance(arguments, dict):
            raise ValueError("arguments must be a JSON object")
        return getattr(tools, name)(**arguments), arguments
    except Exception as error:  # noqa: BLE001 - reported back to the model
        return {"error": f"{type(error).__name__}: {error}"}, {}


def serialize_tool_result(result):
    text = json.dumps(result, ensure_ascii=False, default=str)
    if len(text) > MAX_TOOL_CHARS:
        text = text[:MAX_TOOL_CHARS] + ' ... [truncated]"}'
    return text


# =====================================================================
# 4. EVIDENCE PACKAGE (EV0): classifier + aggregated TreeSHAP
# =====================================================================
def parse_feature(name):
    """feature name -> (modality, signal label, scope, statistic)"""
    stat = next((s for s in STATISTICS if name.endswith("__" + s)), None)
    if stat is None and name.endswith("__new_template_count"):
        stat = "new_template_count"
    source = name[: -(len(stat) + 2)] if stat else name
    head = source.split("__", 1)[0]
    modality = {"self": "metric", "metric": "metric", "self_log": "log", "log": "log",
                "self_trace_latency": "trace", "self_trace_error": "trace",
                "trace_latency": "trace", "trace_error": "trace",
                "svc": "service_context"}.get(head, head)
    label = (source.replace("self__", "metric:", 1)
             .replace("self_log__", "log:", 1)
             .replace("self_trace_latency__max", "trace_latency:max_over_operations", 1)
             .replace("self_trace_error__max", "trace_error:max_over_operations", 1)
             .replace("svc__", "service_context:", 1))
    scope = "predicted_service" if head.startswith("self") else "as_named_in_signal"
    return modality, label, scope, stat or "value"


def aggregate_signals(rows, max_signals=8):
    """Collapses correlated statistics of one signal into a single entry."""
    groups = {}
    for r in rows.itertuples():
        modality, label, scope, stat = parse_feature(r.feature)
        g = groups.setdefault(label, {"signal": label, "modality": modality, "scope": scope,
                                      "abs": 0.0, "net": 0.0, "best_abs": -1.0})
        g["abs"] += abs(r.shap_mean)
        g["net"] += r.shap_mean
        if abs(r.shap_mean) > g["best_abs"]:
            g["best_abs"], g["best_stat"], g["best_value"] = abs(r.shap_mean), stat, r.feature_value
    out = []
    for g in sorted(groups.values(), key=lambda x: x["abs"], reverse=True)[:max_signals]:
        out.append({"signal": g["signal"], "modality": g["modality"], "scope": g["scope"],
                    "shap_abs_sum": _r(g["abs"]),
                    "effect": "supports predicted severity" if g["net"] > 0 else "argues against predicted severity",
                    "strongest_statistic": g["best_stat"], "value": _r(g["best_value"])})
    return out


def build_evidence(top_rows, probabilities, config):
    severity = str(top_rows["y_pred"].iloc[0])
    probs = {label: _r(probabilities[f"proba_{label}"], 3) for label in SEVERITY_ORDER}
    evidence = {
        "evidence_id": "EV0",
        "classifier": {
            "model": f"Random Forest ({config})",
            "predicted_severity": severity,
            "class_probabilities_mean_over_cv_models": probs,
            "probabilities_agree_with_severity": max(probs, key=probs.get) == severity,
        },
        "shap_signals": aggregate_signals(top_rows),
        "notes": [
            "SHAP is averaged over cross-validation models that never saw this case.",
            "Only the top-k features per case were available; signals are aggregated per signal, not per statistic.",
        ],
    }
    if "service_predicted" in top_rows.columns:
        first = top_rows.iloc[0]
        evidence["locator"] = {
            "predicted_service": str(first["service_predicted"]),
            "confidence": _r(first["locator_confidence"], 3),
            "flagged_reliable": bool(first["penjelasan_andal"]),
            "note": "Stage-1 guess of the affected service. It may be wrong; verify with tools.",
        }
    return evidence


# =====================================================================
# 5. THE AGENT LOOP
# =====================================================================
def make_client(args):
    from openai import OpenAI  # imported lazily so the file can be tested without it
    import os
    return OpenAI(base_url=args.base_url, api_key=os.environ.get("AGENT_API_KEY", "ollama"), timeout=900)


def chat(client, args, messages, repeat, tools=None, response_format=None):
    kwargs = dict(model=args.model, messages=messages, temperature=args.temperature,
                  seed=args.seed + repeat, max_tokens=args.max_output_tokens)
    if tools:
        kwargs["tools"] = tools
    if response_format:
        kwargs["response_format"] = response_format
    if args.extra_body:
        kwargs["extra_body"] = json.loads(args.extra_body)
    return client.chat.completions.create(**kwargs)


def add_usage(usage, response):
    if getattr(response, "usage", None):
        usage["prompt_tokens"] += getattr(response.usage, "prompt_tokens", 0) or 0
        usage["completion_tokens"] += getattr(response.usage, "completion_tokens", 0) or 0


def request_final_report(client, args, messages, severity, repeat, usage):
    """Final answer without tools. Tries schema-constrained output, then plain JSON, then one repair."""
    messages = messages + [{"role": "user", "content": FINAL_INSTRUCTION.format(
        schema=json.dumps(REPORT_SCHEMA), severity=severity)}]
    formats = [
        {"type": "json_schema", "json_schema": {"name": "agent_report", "schema": REPORT_SCHEMA}},
        {"type": "json_object"},
        None,
    ]
    last_text, last_error = "", "no attempt succeeded"
    for response_format in formats:
        try:
            response = chat(client, args, messages, repeat, response_format=response_format)
        except Exception as error:  # noqa: BLE001 - endpoint may not support this format
            last_error = f"{type(error).__name__}: {error}"
            continue
        add_usage(usage, response)
        text = response.choices[0].message.content or ""
        report, error = parse_report(text)
        if report:
            return report, text, None
        # one repair attempt, same format
        repair = messages + [{"role": "assistant", "content": text},
                             {"role": "user", "content": f"That reply is invalid: {error}. Reply with the corrected JSON object only."}]
        try:
            response = chat(client, args, repair, repeat, response_format=response_format)
            add_usage(usage, response)
            text = response.choices[0].message.content or ""
            report, error = parse_report(text)
            if report:
                return report, text, None
        except Exception as exc:  # noqa: BLE001
            error = f"{type(exc).__name__}: {exc}"
        last_text, last_error = text, error
        break  # the endpoint answered; do not keep trying other formats
    return None, last_text, last_error


def run_case(client, args, evidence, tools, repeat):
    severity = evidence["classifier"]["predicted_severity"]
    tool_defs = active_tool_definitions(args.tool_modalities)
    allowed = {d["function"]["name"] for d in tool_defs}
    system = SYSTEM_PROMPT.format(
        max_steps=args.max_steps,
        action_list="\n".join(f"   - {name}: {text}" for name, text in ACTIONS.items()))
    messages = [{"role": "system", "content": system},
                {"role": "user", "content": json.dumps({"EV0": evidence}, ensure_ascii=False)}]
    usage = {"prompt_tokens": 0, "completion_tokens": 0}
    tool_log, budget_exhausted = [], True

    for _ in range(args.max_steps):
        response = chat(client, args, messages, repeat, tools=tool_defs)
        add_usage(usage, response)
        message = response.choices[0].message
        calls = message.tool_calls or []
        if not calls:
            messages.append({"role": "assistant", "content": message.content or ""})
            budget_exhausted = False
            break
        messages.append({"role": "assistant", "content": message.content or "", "tool_calls": [
            {"id": c.id, "type": "function",
             "function": {"name": c.function.name, "arguments": c.function.arguments}} for c in calls]})
        for call in calls:
            evidence_id = f"T{len(tool_log) + 1}"
            result, arguments = execute_tool(tools, call.function.name, call.function.arguments, allowed)
            result = {"evidence_id": evidence_id, **result}
            tool_log.append({"evidence_id": evidence_id, "tool": call.function.name,
                             "arguments": arguments, "result": result})
            messages.append({"role": "tool", "tool_call_id": call.id, "content": serialize_tool_result(result)})

    report, raw_text, error = request_final_report(client, args, messages, severity, repeat, usage)
    record = {"status": "ok" if report else "invalid_output", "error": error, "raw_final_text": raw_text,
              "report": None, "tool_calls": tool_log, "n_tool_calls": len(tool_log),
              "tool_budget_exhausted": budget_exhausted, "usage": usage,
              "classifier_severity": severity}
    if report:
        record["agent_changed_severity"] = report["severity"] != severity
        report["severity"] = severity                       # the agent must not reclassify
        report["affected_services"] = [s.strip().lower() for s in report["affected_services"]]
        for item in report["hypotheses"]:
            item["service"] = item["service"].strip().lower()
        for item in report["recommendations"]:
            item["target_service"] = item["target_service"].strip().lower()
        valid_ids = {"EV0"} | {t["evidence_id"] for t in tool_log}
        cited = [e for item in report["hypotheses"] + report["recommendations"] for e in item["evidence_ids"]]
        record["invalid_citations"] = sorted(set(cited) - valid_ids)
        record["report"] = report
    return record


# =====================================================================
# 6. ORCHESTRATION
# =====================================================================
def load_agent_inputs(explainer_dir, classifier_dir, config):
    top = pd.read_csv(Path(explainer_dir) / f"shap_top_features_{config}.csv")
    top = top.drop(columns=["y_true"], errors="ignore")      # ground truth never enters this process
    oof = pd.read_csv(Path(classifier_dir) / f"oof_predictions_{config}.csv",
                      usecols=["case_id"] + [f"proba_{c}" for c in SEVERITY_ORDER])
    return top, oof.groupby("case_id").mean()


def load_or_create_case_key(output_dir, case_ids, seed):
    path = Path(output_dir) / "PRIVATE_case_key.csv"
    if path.exists():
        key = pd.read_csv(path)
        if set(key["case_id"]) != set(case_ids):
            raise RuntimeError(f"{path} does not match the current case list; remove it to rebuild")
        return dict(zip(key["case_id"], key["opaque_id"]))
    order = np.random.default_rng(seed).permutation(len(case_ids))
    mapping = {case_ids[i]: f"case-{rank:03d}" for rank, i in enumerate(order)}
    pd.DataFrame({"opaque_id": list(mapping.values()), "case_id": list(mapping)}).to_csv(path, index=False)
    return mapping


def run(args):
    started = time.time()
    output_dir = Path(args.output_dir)
    run_name = args.run_name or args.model.replace(":", "-").replace("/", "-")
    run_dir = output_dir / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    top, mean_proba = load_agent_inputs(args.explainer_dir, args.classifier_dir, args.config)
    case_ids = sorted(top["case_id"].unique())
    opaque = load_or_create_case_key(output_dir, case_ids, args.seed)

    selected = [c for c in case_ids if not args.only or c in args.only]
    selected = sorted(selected, key=lambda c: opaque[c])[: args.limit or None]
    print(f"[Agent] {len(selected)} case(s), model {args.model}, config {args.config}, run '{run_name}'")

    shared = SharedData(args.processed_dir)
    client = make_client(args) if not args.dry_run else None
    prompt_hash = hashlib.md5((SYSTEM_PROMPT + FINAL_INSTRUCTION + json.dumps(REPORT_SCHEMA)).encode()).hexdigest()
    with (run_dir / "run_config.json").open("w", encoding="utf-8") as file:
        json.dump({"generated_at_utc": pd.Timestamp.now(tz="UTC").isoformat(), "prompt_version": PROMPT_VERSION,
                   "prompt_md5": prompt_hash, "actions": list(ACTIONS), **{
                       k: v for k, v in vars(args).items() if k not in {"only"}}}, file, indent=2, default=str)

    statuses = []
    for number, case_id in enumerate(selected, start=1):
        evidence = build_evidence(top[top["case_id"] == case_id], mean_proba.loc[case_id], args.config)
        if args.dry_run:
            print(json.dumps(evidence, indent=2))
            continue
        tools = CaseTools(shared, case_id)
        for repeat in range(args.repeats):
            path = run_dir / f"{opaque[case_id]}_r{repeat}.json"
            if path.exists() and not args.force:
                statuses.append("skipped")
                continue
            began = time.time()
            try:
                record = run_case(client, args, evidence, tools, repeat)
            except Exception as error:  # noqa: BLE001 - keep the batch going
                record = {"status": "error", "error": f"{type(error).__name__}: {error}", "report": None,
                          "tool_calls": [], "n_tool_calls": 0}
            record.update({"opaque_id": opaque[case_id], "repeat": repeat, "model": args.model,
                           "config": args.config, "evidence_package": evidence,
                           "elapsed_seconds": round(time.time() - began, 1)})
            path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
            statuses.append(record["status"])
            print(f"[{number}/{len(selected)}] {opaque[case_id]} r{repeat}: {record['status']}, "
                  f"{record['n_tool_calls']} tool call(s), {record['elapsed_seconds']}s")

    if statuses:
        print("\n========== SUMMARY ==========")
        print(pd.Series(statuses).value_counts().to_string())
    print(f"Results: {run_dir}  ({time.time() - started:.0f}s)")


def parse_arguments():
    p = argparse.ArgumentParser(description="Single LLM agent for incident decision support")
    p.add_argument("--config", default="E0rel", help="classifier/explainer configuration to read")
    p.add_argument("--model", default="qwen3.5:9b")
    p.add_argument("--base-url", default="http://localhost:11434/v1", help="OpenAI-compatible endpoint")
    p.add_argument("--run-name", default=None, help="output sub-folder (default: model name)")
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-steps", type=int, default=8, help="max tool-calling rounds")
    p.add_argument("--max-output-tokens", type=int, default=2048)
    p.add_argument("--tool-modalities", nargs="+", default=["metric", "log", "trace", "graph"],
                   choices=["metric", "log", "trace", "graph"])
    p.add_argument("--extra-body", default=None,
                   help='JSON passed to the endpoint, e.g. \'{"think": false}\' (check your server docs)')
    p.add_argument("--limit", type=int, default=0, help="only the first N cases (opaque order)")
    p.add_argument("--only", nargs="*", default=None, help="true case_ids, for debugging")
    p.add_argument("--force", action="store_true", help="overwrite existing outputs")
    p.add_argument("--dry-run", action="store_true", help="print the evidence packages and exit")
    p.add_argument("--processed-dir", default=str(DEFAULT_PROCESSED_DIR))
    p.add_argument("--explainer-dir", default=str(DEFAULT_EXPLAINER_DIR))
    p.add_argument("--classifier-dir", default=str(DEFAULT_CLASSIFIER_DIR))
    p.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    return p.parse_args()


if __name__ == "__main__":
    run(parse_arguments())