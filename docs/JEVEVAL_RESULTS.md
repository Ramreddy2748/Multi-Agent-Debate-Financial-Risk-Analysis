# JevEval grounding evaluation — results (Linear 298-20)

**Question:** do the critic's explanations state only numbers that are in the evidence it was given?

**Setup (4 December 2026):** first 30 companies with full Silver data; critic run twice per company —
Claude critic (`claude-sonnet-5-5`, `CRITIC_MAX_TOKENS=4000`) and the rule-based template critic.
Macro v2 (Phi-4-mini) evidence sentences are scored as a second template control. Every case is also
copied with one value changed (negative control). Judge: DeepEval `JevEval` with TypeSafe `jev-latest`.
Independent check: a text-based count of output numbers that no input number matches after rounding,
unit or percent conversion.

Script: `agents/evaluation/jeveval_grounding.py` (collect → evaluate → agreement).

## Results (240 cases, 0 errors)

| Output | Jev overall | Jev number question | Numbers not found in evidence (text check) |
|---|---|---|---|
| Template critic (positive control) | 0.754 | 0.749 | 0.0 |
| Template critic, one value changed | 0.444 | 0.053 | 1.0 |
| **Claude critic** | **0.710** | **0.435** | **2.87 per answer** |
| Claude critic, one value changed | 0.622 | 0.260 | 3.80 |
| Macro v2 template (control) | 0.548–0.554 | 0.764–0.772 | 0.0 |
| Macro v2, one value changed | 0.426–0.437 | 0.566–0.588 | 1.0 |

**Negative control:** the changed copy scored lower than its original in 60 / 60 template pairs
(mean drop 0.213 overall, 0.440 on the number question) and 59 / 60 Claude-run pairs (mean drop 0.105
overall; number question lower in 57 / 60, mean drop 0.187).

## Validation against hand labels (20 cases)

20 critic outputs (10 Claude, 5 Claude with a changed value, 5 template) were labelled grounded (1)
or not (0) by a team member with a written rubric and AI-assisted review: 9 grounded, 11 not.

| Checker | Agreement | Cohen's κ | Disagreements |
|---|---|---|---|
| Jev number question ≥ 0.5 | 80% | 0.59 | A, AAPL, ACGL, ABNB |
| Text check (0 flagged numbers) | 80% | 0.58 | A, AAPL, ACGL, ADI |

Both checkers are conservative: they flagged some correct derivations (unit conversions such as
$1.79B from 1,789 million, confidence-weighted averages, partial dates). Jev missed one case of
invented weights (ABNB).

## Findings

1. **The Claude critic chooses its own agent weights.** Its arithmetic is correct when shown
   (e.g. (1.95·0.78 + 3.89·0.80 + 1.8·0.68) / 2.26 = 2.59), but in 5 of 10 labelled answers it
   applied weights that are not in its evidence (e.g. 0.45 / 0.35 / 0.20) and differ by company.
   **Fix:** pass the project weights (0.35 / 0.25 / 0.25 / 0.15) and label thresholds in the critic prompt.
2. **`CRITIC_MAX_TOKENS=900` silently disables the Claude critic.** With `claude-sonnet-5-5` the
   JSON answer was cut off or empty, so every verdict fell back to the template. 4000 works.
3. **Macro v2 score and label disagree** for Materials (6.5), Energy (6.4) and Consumer
   Discretionary (6.6): labelled MODERATE although the project thresholds give HIGH above 6.0.

## Reproduce

```bash
pip install -r requirements-eval.txt            # TYPESAFE_API_KEY and ANTHROPIC_API_KEY in .env
python -m agents.evaluation.jeveval_grounding collect --limit 30 --use-llm-critic --reports-dir data/reports/jeveval_claude
python -m agents.evaluation.jeveval_grounding collect --limit 30 --reports-dir data/reports/jeveval_template
python -m agents.evaluation.jeveval_grounding evaluate --reports-dir data/reports/jeveval_claude --out-dir outputs/jeveval_claude
python -m agents.evaluation.jeveval_grounding evaluate --reports-dir data/reports/jeveval_template --out-dir outputs/jeveval_template
```
