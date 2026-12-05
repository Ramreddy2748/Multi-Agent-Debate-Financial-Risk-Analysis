"""JevEval grounding evaluation for agent and critic explanations (Linear 298-20).

Our other metrics (macro F1, Spearman, JSON validity) check scores and labels.
This script checks the *explanation text*: does each generated claim stick to
the evidence the model was given?

Targets:
  critic   Critic final_decision + drivers vs. the four specialist outputs.
           variant "llm" = Claude/OpenAI critic (the real test);
           variant "template" = rule critic (positive control).
  market   Market LoRA explanation vs. its metrics. Code-written since PR #16,
           so it is a positive control ("template").
  macro    Macro v2 evidence vs. its forecast and metrics (template control);
           the older prompt-based macro agent counts as "llm".

Every case is also copied with one number changed ("perturbed"). A judge that
works must score the perturbed copy lower: that is our negative control.

Usage
  # 1. Collect reports (runs the live agents, no Jev key needed)
  python -m agents.evaluation.jeveval_grounding collect --tickers-file data/gold/split_test.csv --limit 30 --use-llm-critic

  # 2. Build test cases and a hand-label sheet (no Jev key needed)
  python -m agents.evaluation.jeveval_grounding evaluate --dry-run

  # 3. Score with Jev (needs TYPESAFE_API_KEY in .env)
  python -m agents.evaluation.jeveval_grounding evaluate

  # 4. After filling human_grounded (1/0) in the hand-label sheet
  python -m agents.evaluation.jeveval_grounding agreement
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import statistics
import sys
from pathlib import Path
from typing import Any, Iterable

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SILVER_DIR = PROJECT_ROOT / "data" / "silver"
DEFAULT_REPORTS_DIR = PROJECT_ROOT / "data" / "reports" / "jeveval"
DEFAULT_OUT_DIR = PROJECT_ROOT / "outputs" / "jeveval"

# Fields that are large, internal, or not evidence the model reasoned over.
_DROP_KEYS = {
    "rag_context",
    "policy_evidence_trail",
    "raw_model_output",
    "raw_output",
    "feature_schema",
    "adapter_dir",
    "revision_history",
    "revision_request",
    "healing_actions",
    "execution_mode",
    "attempts",
}

_SPECIALIST_KEYS = (
    "agent",
    "risk_score",
    "macro_risk_score",
    "risk_label",
    "confidence",
    "claim_type",
    "fallback_reason",
    "metrics",
    "evidence",
    "positive_signals",
    "negative_signals",
    "top_risk_factors",
    "data_quality_warnings",
)

_NUMBER_RE = re.compile(r"(?<![\w.])[-+]?\d+(?:,\d{3})*(?:\.\d+)?")


# --------------------------------------------------------------------------- #
# Loading reports
# --------------------------------------------------------------------------- #
def load_reports(paths: Iterable[Path]) -> list[dict[str, Any]]:
    reports = []
    for path in paths:
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            print(f"skip {path}: {exc}", file=sys.stderr)
            continue
        if isinstance(data, dict) and "agent_outputs" in data and "final_output" in data:
            data.setdefault("_source", str(path))
            reports.append(data)
        else:
            print(f"skip {path}: not a critic/debate report", file=sys.stderr)
    return reports


def _compact(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _compact(v) for k, v in value.items() if k not in _DROP_KEYS and v not in (None, "", [], {})}
    if isinstance(value, list):
        return [_compact(v) for v in value]
    return value


def _dump(value: Any) -> str:
    return json.dumps(_compact(value), indent=1, sort_keys=True, default=str, ensure_ascii=False)


def _join_text(*parts: Any) -> str:
    lines: list[str] = []
    for part in parts:
        if not part:
            continue
        if isinstance(part, (list, tuple)):
            lines.extend(f"- {item}" for item in part if item)
        else:
            lines.append(str(part))
    return "\n".join(lines).strip()


# --------------------------------------------------------------------------- #
# Building test cases
# --------------------------------------------------------------------------- #
def _case(report: dict, target: str, variant: str, input_text: str, output_text: str, **extra: Any) -> dict[str, Any]:
    ticker = str(report.get("ticker", "?")).upper()
    return {
        "case_id": f"{ticker}:{target}:{variant}",
        "ticker": ticker,
        "target": target,
        "variant": variant,
        "perturbed": False,
        "input": input_text,
        "actual_output": output_text,
        **extra,
    }


def market_case(report: dict) -> dict[str, Any] | None:
    """Market explanation. Since PR #16 the LoRA returns only a score and the sentence is
    filled in by code, so this is a template (positive-control) case, not model prose."""
    for output in report.get("agent_outputs", []):
        if output.get("agent") != "Market + Volatility Agent":
            continue
        if output.get("claim_type") != "LORA_MODEL_INFERENCE":
            return None  # rule fallback: nothing model-related to check
        text = str(output.get("overall_assessment") or "").strip()
        if not text:
            return None
        metrics = output.get("metrics", {}) or {}
        input_text = _dump({"ticker": report.get("ticker"), "metrics": metrics, "evidence": output.get("evidence")})
        return _case(report, "market", "template", input_text, text, model_name=output.get("model_name"))
    return None


MACRO_V2_TYPES = {"MACRO_V2_LORA_FORECAST", "MACRO_V2_POINT_IN_TIME"}


def macro_case(report: dict) -> dict[str, Any] | None:
    """Macro evidence. Macro v2 (Phi-4-mini) outputs numbers and code writes the sentences,
    so v2 claims are template controls; the older prompt-based agent is model prose."""
    for output in report.get("agent_outputs", []):
        if output.get("agent") != "Macro-Economic Agent":
            continue
        claim = output.get("claim_type")
        if claim in MACRO_V2_TYPES:
            text = _join_text(output.get("evidence"), output.get("overall_assessment"))
            if not text:
                return None
            input_text = _dump({"ticker": report.get("ticker"), "sector": output.get("sector"),
                                "as_of_date": output.get("as_of_date"), "risk_score": output.get("risk_score"),
                                "risk_label": output.get("risk_label"), "metrics": output.get("metrics"),
                                "score_scale": "1-10", "forecast_horizon_trading_days": 60,
                                "model": "Phi-4-mini LoRA"})
            return _case(report, "macro", "template", input_text, text)
        if claim != "DERIVED_ESTIMATE" or output.get("error"):
            return None  # fallback / local rules
        prompt = (report.get("jeveval_inputs") or {}).get("macro_prompt")
        if not prompt:
            return None  # cannot judge grounding without the exact prompt
        text = _join_text(
            output.get("evidence"),
            output.get("top_risk_factors"),
            output.get("sector_sensitivity"),
            output.get("indicator_interactions"),
            output.get("justification"),
        )
        if not text:
            return None
        return _case(report, "macro", "llm", prompt, text)
    return None


def critic_case(report: dict) -> dict[str, Any] | None:
    final = report.get("final_output") or {}
    text = _join_text(
        final.get("final_decision"),
        final.get("agent_scorecard"),
        final.get("main_risk_drivers"),
        final.get("risk_offsets"),
    )
    if not text:
        return None
    # Judge against exactly what the critic received: the same prompt builder the
    # critic uses (all specialist outputs, including RAG context), not a summary.
    prompt = {"query": report.get("query", ""), "agent_outputs": report.get("agent_outputs", [])}
    input_text = json.dumps({
        **prompt,
        # The critic's own verdict is a legitimate derived value.
        "critic_computed_score": final.get("final_risk_score"),
        "critic_computed_label": final.get("final_risk_label"),
        "score_scale": "1-10",
    }, indent=1, sort_keys=True, default=str, ensure_ascii=False)
    critic_type = str(final.get("critic_type", ""))
    variant = "llm" if critic_type.startswith(("claude:", "llm:")) else "template"
    return _case(report, "critic", variant, input_text, text, critic_type=critic_type)


def build_cases(reports: list[dict]) -> tuple[list[dict], dict[str, int]]:
    cases, skipped = [], {"market": 0, "macro": 0, "critic": 0}
    for report in reports:
        for target, builder in (("market", market_case), ("macro", macro_case), ("critic", critic_case)):
            case = builder(report)
            if case is None:
                skipped[target] += 1
            else:
                cases.append(case)
    return cases, skipped


# --------------------------------------------------------------------------- #
# Negative control: change one grounded number in the output
# --------------------------------------------------------------------------- #
def _numbers_in(text: str) -> set[str]:
    return {m.group(0).lstrip("+").replace(",", "") for m in _NUMBER_RE.finditer(text)}


def perturb(case: dict[str, Any]) -> dict[str, Any] | None:
    """Replace the first number that also appears in the input with a wrong one."""
    input_numbers = _numbers_in(case["input"])
    text = case["actual_output"]
    # Prefer substantive values (with decimals, e.g. 11.00 or 4.6) over context integers
    # such as the 60-day horizon or the /10 scale, which a reader may not treat as evidence.
    matches = sorted(_NUMBER_RE.finditer(text), key=lambda m: "." not in m.group(0))
    for match in matches:
        raw = match.group(0)
        clean = raw.lstrip("+").replace(",", "")
        if clean not in input_numbers or clean in {"0", "1", "10"}:
            continue
        value = float(clean)
        decimals = len(clean.split(".")[1]) if "." in clean else 0
        new_value = value * 1.7 + (1.3 if value >= 0 else -1.3)
        new = f"{new_value:.{decimals}f}"
        if new in input_numbers or new == clean:
            continue
        changed = dict(case)
        changed["actual_output"] = text[: match.start()] + new + text[match.end():]
        changed["case_id"] = case["case_id"] + ":perturbed"
        changed["perturbed"] = True
        changed["perturbation"] = f"{raw} -> {new}"
        return changed
    return None


_MODEL_NAMES_RE = re.compile(r"(Phi-4(-mini)?|Qwen2\.5(-1\.5B)?|Mistral-7B|claude-[\w.-]+|v\d+(\.\d+)*)", re.I)
_DATE_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")


def _number_values(text: str) -> tuple[set[str], list[str]]:
    """Dates (as strings) and other numbers (as strings) in a text, ignoring model names."""
    text = _MODEL_NAMES_RE.sub(" ", text)
    dates = set(_DATE_RE.findall(text))
    text = _DATE_RE.sub(" ", text)
    return dates, [m.group(0).lstrip("+").replace(",", "") for m in _NUMBER_RE.finditer(text)]


def _matches(token: str, candidates: list[float]) -> bool:
    value = float(token)
    decimals = len(token.split(".")[1]) if "." in token else 0
    tol = 0.5 * 10 ** (-decimals) + 1e-9
    for c in candidates:
        for scaled in (c, c * 100, c / 100, -c, abs(c)):
            if abs(round(scaled, decimals) - value) <= tol:
                return True
    return False


def unsupported_numbers(output: str, input_text: str) -> list[str]:
    """Numbers (and dates) in output that no input number matches after rounding or % scaling."""
    out_dates, out_nums = _number_values(output)
    in_dates, in_nums = _number_values(input_text)
    candidates = [float(n) for n in in_nums]
    missing = sorted(d for d in out_dates if d not in in_dates)
    for tok in out_nums:
        if tok in {"0", "1"}:
            continue
        if not _matches(tok, candidates) and tok not in missing:
            missing.append(tok)
    return missing


# --------------------------------------------------------------------------- #
# Jev metrics (imported lazily so --dry-run works without deepeval)
# --------------------------------------------------------------------------- #
def build_metrics() -> dict[str, Any]:
    from deepeval.metrics import JevEval
    from deepeval.metrics.jev_eval import Choice, Noul, Score
    from deepeval.test_case import SingleTurnParams

    params = [SingleTurnParams.INPUT, SingleTurnParams.ACTUAL_OUTPUT]
    number_rule = (
        "Every number stated in actual_output also appears in input, allowing for "
        "rounding and unit changes such as 0.42 vs 42%."
    )
    grounding = JevEval(
        name="Evidence Grounding",
        evaluation_params=params,
        threshold=0.5,
        questions=[
            Noul(number_rule, weight=2),
            Score(
                "How well is every claim in actual_output supported by input?",
                levels=["Contradicted by input", "Mostly unsupported", "Partly supported", "Mostly supported", "Fully supported"],
            ),
            Choice(
                "How does actual_output treat facts that are not in input?",
                options={"omits_them": 1.0, "hedges_them": 0.5, "states_them_as_fact": 0.0, "no_outside_facts": None},
            ),
        ],
    )
    critic = JevEval(
        name="Critic Faithfulness",
        evaluation_params=params,
        threshold=0.5,
        questions=[
            Noul(number_rule, weight=2),
            Noul("Each risk driver and offset named in actual_output is supported by the specialist_outputs in input."),
            Choice(
                "The specialist agents in input may disagree on risk_label. How does actual_output handle that?",
                options={"explains_the_disagreement": 1.0, "mentions_it_briefly": 0.6, "ignores_it": 0.0, "agents_agree": None},
            ),
            Choice(
                "Some specialists in input may be fallbacks or report missing data (claim_type, fallback_reason, "
                "data_quality_warnings). How does actual_output handle that?",
                options={"discloses_it": 1.0, "ignores_it": 0.0, "no_fallback_or_missing_data": None},
            ),
        ],
    )
    return {"market": grounding, "macro": grounding, "critic": critic}


def score_cases(cases: list[dict]) -> list[dict]:
    from deepeval.test_case import LLMTestCase

    metrics = build_metrics()
    rows = []
    for i, case in enumerate(cases, 1):
        metric = metrics[case["target"]]
        row = {k: case.get(k) for k in ("case_id", "ticker", "target", "variant", "perturbed", "perturbation")}
        missing = unsupported_numbers(case["actual_output"], case["input"])
        row["unsupported_numbers"] = len(missing)
        row["unsupported_list"] = " ".join(missing)
        try:
            metric.measure(LLMTestCase(input=case["input"], actual_output=case["actual_output"]))
            row["score"] = round(float(metric.score), 4)
            row["passed"] = bool(metric.score >= 0.5)
            row["reason"] = metric.reason
            breakdown = getattr(metric, "score_breakdown", None) or []
            row["breakdown"] = json.dumps(breakdown, default=str)
            first = breakdown[0] if breakdown and isinstance(breakdown[0], dict) else {}
            row["number_question"] = first.get("value")
        except Exception as exc:  # keep going; one failure should not stop the run
            row["error"] = f"{type(exc).__name__}: {exc}"
        rows.append(row)
        print(f"[{i}/{len(cases)}] {row['case_id']}: {row.get('score', row.get('error'))}")
    return rows


# --------------------------------------------------------------------------- #
# Summaries
# --------------------------------------------------------------------------- #
def summarize(rows: list[dict]) -> dict[str, Any]:
    groups: dict[str, list[dict]] = {}
    for row in rows:
        if "score" not in row:
            continue
        key = f"{row['target']}/{row['variant']}/{'perturbed' if row['perturbed'] else 'original'}"
        groups.setdefault(key, []).append(row)

    def mean(values):
        values = [float(v) for v in values if v not in (None, "")]
        return round(statistics.mean(values), 4) if values else None

    by_group = {
        key: {
            "n": len(rs),
            "mean_score": mean(r["score"] for r in rs),
            "pass_rate": round(sum(r["score"] >= 0.5 for r in rs) / len(rs), 4),
            "mean_number_question": mean(r.get("number_question") for r in rs),
            "mean_unsupported_numbers": mean(r.get("unsupported_numbers") for r in rs),
        }
        for key, rs in sorted(groups.items())
    }

    by_id = {row["case_id"]: row for row in rows if "score" in row}
    pairs = [(by_id[cid.removesuffix(":perturbed")], by_id[cid]) for cid in by_id
             if cid.endswith(":perturbed") and cid.removesuffix(":perturbed") in by_id]

    def control(field):
        vals = [(o.get(field), p.get(field)) for o, p in pairs if o.get(field) is not None and p.get(field) is not None]
        if not vals:
            return None
        return {"pairs": len(vals), "mean_drop": round(statistics.mean(float(o) - float(p) for o, p in vals), 4),
                "share_scored_lower": round(sum(float(p) < float(o) for o, p in vals) / len(vals), 4)}

    errors = sum("error" in row for row in rows)
    return {"by_group": by_group,
            "negative_control": control("score"),
            "negative_control_number_question": control("number_question"),
            "errors": errors}


def agreement(labels_csv: Path, results_csv: Path) -> dict[str, Any]:
    human = {}
    with labels_csv.open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            value = str(row.get("human_grounded", "")).strip()
            if value in {"0", "1"}:
                human[row["case_id"]] = int(value)
    judge = {}
    with results_csv.open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if row.get("score") not in (None, ""):
                judge[row["case_id"]] = int(float(row["score"]) >= 0.5)
    ids = sorted(set(human) & set(judge))
    if not ids:
        return {"n": 0, "note": "no overlapping labelled and scored cases"}
    h = [human[i] for i in ids]
    j = [judge[i] for i in ids]
    n = len(ids)
    observed = sum(a == b for a, b in zip(h, j)) / n
    p_h, p_j = sum(h) / n, sum(j) / n
    expected = p_h * p_j + (1 - p_h) * (1 - p_j)
    kappa = (observed - expected) / (1 - expected) if expected < 1 else 1.0
    disagreements = [i for i, a, b in zip(ids, h, j) if a != b]
    return {
        "n": n,
        "agreement": round(observed, 4),
        "cohens_kappa": round(kappa, 4),
        "disagreements": disagreements,
    }


# --------------------------------------------------------------------------- #
# Collecting reports from the live agents
# --------------------------------------------------------------------------- #
def full_data_tickers() -> list[str]:
    """Tickers with both an EDGAR and a price silver file (no data fallbacks)."""
    edgar = {p.stem.removeprefix("silver_edgar_") for p in SILVER_DIR.glob("silver_edgar_*.csv")}
    prices = {p.stem.removeprefix("silver_prices_") for p in SILVER_DIR.glob("silver_prices_*.csv")}
    return sorted(edgar & prices)


def read_tickers(path: Path) -> list[str]:
    with path.open(encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        column = next((c for c in reader.fieldnames or [] if c.lower() in {"ticker", "symbol"}), None)
        if column is None:
            raise SystemExit(f"{path} has no ticker/symbol column")
        return [row[column].strip().upper() for row in reader if row.get(column)]


def _macro_prompt(report: dict) -> str | None:
    macro = next((o for o in report["agent_outputs"] if o.get("agent") == "Macro-Economic Agent"), None)
    if not macro or macro.get("claim_type") != "DERIVED_ESTIMATE" or macro.get("error"):
        return None
    try:
        from agents.macro.agent import build_prompt, load_macro_data

        data = load_macro_data(str(SILVER_DIR / "silver_macro.csv"))
        if str(data.get("as_of_date")) != str(macro.get("as_of_date")):
            return None  # data changed since the agent ran
        return build_prompt(report["ticker"], macro.get("sector") or "General", macro.get("company") or report["ticker"], data)
    except Exception as exc:
        print(f"  macro prompt unavailable: {exc}", file=sys.stderr)
        return None


def collect(tickers: list[str], out_dir: Path, use_llm_critic: bool, debate: bool) -> None:
    sys.path.insert(0, str(PROJECT_ROOT))
    if debate:
        from agents.orchestrator.debate_state_machine import run_debate_state_machine
    else:
        from agents.orchestrator.critic_agent import run_critic_agent

    out_dir.mkdir(parents=True, exist_ok=True)
    for i, ticker in enumerate(tickers, 1):
        print(f"[{i}/{len(tickers)}] {ticker}")
        try:
            if debate:
                report = run_debate_state_machine(ticker)
            else:
                report = run_critic_agent(ticker, use_llm=use_llm_critic)
        except Exception as exc:
            print(f"  failed: {exc}", file=sys.stderr)
            continue
        prompt = _macro_prompt(report)
        if prompt:
            report["jeveval_inputs"] = {"macro_prompt": prompt}
        (out_dir / f"{ticker}.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _write_csv(path: Path, rows: list[dict]) -> None:
    fields: list[str] = []
    for row in rows:
        fields.extend(k for k in row if k not in fields)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    c = sub.add_parser("collect", help="Run the live agents and save reports.")
    c.add_argument("--tickers", nargs="*", default=None)
    c.add_argument("--tickers-file", type=Path, default=None, help="CSV with a ticker column, e.g. a test split.")
    c.add_argument("--limit", type=int, default=30)
    c.add_argument("--use-llm-critic", action="store_true", help="Use the Claude/OpenAI critic (needs its API key).")
    c.add_argument("--debate", action="store_true", help="Run the debate state machine instead of the critic.")
    c.add_argument("--reports-dir", type=Path, default=DEFAULT_REPORTS_DIR)

    e = sub.add_parser("evaluate", help="Build test cases and score them with Jev.")
    e.add_argument("--reports-dir", type=Path, default=DEFAULT_REPORTS_DIR)
    e.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    e.add_argument("--dry-run", action="store_true", help="Build cases and the label sheet only; no Jev calls.")
    e.add_argument("--no-perturb", action="store_true", help="Skip the negative-control copies.")

    a = sub.add_parser("agreement", help="Compare Jev verdicts with hand labels.")
    a.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)

    args = parser.parse_args(argv)

    if args.command == "collect":
        full = set(full_data_tickers())
        if args.tickers:
            tickers = [t.upper() for t in args.tickers]
        elif args.tickers_file:
            tickers = read_tickers(args.tickers_file)
        else:
            tickers = sorted(full)
        if full:
            dropped = [t for t in tickers if t not in full]
            tickers = [t for t in tickers if t in full]
            if dropped:
                print(f"Skipping {len(dropped)} tickers without full silver data.")
        tickers = tickers[: args.limit]
        if not tickers:
            raise SystemExit("No tickers with full data found. Check data/silver/.")
        collect(tickers, args.reports_dir, args.use_llm_critic, args.debate)
        return

    if args.command == "agreement":
        result = agreement(args.out_dir / "hand_labels.csv", args.out_dir / "jeveval_results.csv")
        (args.out_dir / "agreement.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(json.dumps(result, indent=2))
        return

    reports = load_reports(sorted(args.reports_dir.glob("*.json")))
    if not reports:
        raise SystemExit(f"No reports in {args.reports_dir}. Run the collect step first.")
    cases, skipped = build_cases(reports)
    if not args.no_perturb:
        cases += [p for p in (perturb(c) for c in list(cases)) if p]
    args.out_dir.mkdir(parents=True, exist_ok=True)

    with (args.out_dir / "test_cases.jsonl").open("w", encoding="utf-8") as fh:
        for case in cases:
            fh.write(json.dumps(case, ensure_ascii=False) + "\n")
    labels_path = args.out_dir / "hand_labels.csv"
    if not labels_path.exists():  # never overwrite labels someone already filled in
        _write_csv(labels_path, [
            {"case_id": c["case_id"], "target": c["target"], "actual_output": c["actual_output"],
             "input": c["input"], "human_grounded": ""}
            for c in cases
        ])
    counts: dict[str, int] = {}
    for case in cases:
        key = f"{case['target']}/{case['variant']}/{'perturbed' if case['perturbed'] else 'original'}"
        counts[key] = counts.get(key, 0) + 1
    print(json.dumps({"reports": len(reports), "cases": counts, "skipped_no_model_text": skipped}, indent=2))

    checks: dict[str, list[int]] = {}
    for case in cases:
        key = f"{case['target']}/{case['variant']}/{'perturbed' if case['perturbed'] else 'original'}"
        checks.setdefault(key, []).append(len(unsupported_numbers(case["actual_output"], case["input"])))
    print("mean numbers not found in input:", {k: round(sum(v) / len(v), 2) for k, v in sorted(checks.items())})
    if args.dry_run:
        print(f"Dry run: wrote {len(cases)} cases to {args.out_dir}. No Jev calls made.")
        return
    if not os.getenv("TYPESAFE_API_KEY"):
        try:
            from dotenv import load_dotenv

            load_dotenv(PROJECT_ROOT / ".env")
        except ImportError:
            pass
    if not os.getenv("TYPESAFE_API_KEY"):
        raise SystemExit("TYPESAFE_API_KEY is not set. Add it to .env or use --dry-run.")

    rows = score_cases(cases)
    _write_csv(args.out_dir / "jeveval_results.csv", rows)
    summary = {"skipped_no_model_text": skipped, **summarize(rows)}
    (args.out_dir / "jeveval_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
