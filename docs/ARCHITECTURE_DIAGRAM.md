# Financial Risk Multi-Agent Architecture

This diagram represents the current end-to-end system. It distinguishes raw
data, processed features, specialist inference, reliability controls, and the
customer-facing application.

```mermaid
flowchart LR
    %% External data sources
    subgraph SOURCES[External Data Sources]
        Y[Yahoo Finance\nOHLCV and price history]
        S[SEC EDGAR\ncompany facts and filings]
        F[FRED API\nmacro observations]
        N[NewsAPI\nfinancial headlines]
    end

    %% Medallion data platform
    subgraph DATA[Medallion Data Platform]
        B[Bronze\nimmutable raw CSV/JSON\nsource snapshots]
        CL[Silver Cleaning and Validation\nstandardized dates, schemas,\nduplicates, missing values]
        SI[Silver\nclean CSV and Parquet\nvalidated agent inputs]
        G[Gold Feature and Risk Layer\ncompany features, risk scores,\nfreshness and priority metadata]
    end

    Y --> B
    S --> B
    F --> B
    N --> B
    B --> CL --> SI --> G

    %% Retrieval and knowledge
    subgraph KNOWLEDGE[Evidence and RAG]
        VR[Vector Retrieval\nticker-filtered Silver/Gold evidence]
        FT[Financial Terms RAG\ndefinitions, formulas, thresholds,\npriority rules]
    end

    SI --> VR
    G --> VR
    FT --> RAG[Agent-specific RAG Context]
    VR --> RAG

    %% Agents
    subgraph AGENTS[Specialist Agents]
        FD[Fundamental Agent\nFine-tuned FinBERT\nSEC evidence]
        MV[Market and Volatility Agent\nMistral 7B LoRA candidate\nQwen LoRA active configuration\nrule fallback]
        SA[Sentiment Agent\nProsusAI FinBERT\nNewsAPI headlines\nVADER/no-news fallback]
        MA[Macro Agent\nPhi-4-mini Macro v2 LoRA\nFRED rule fallback]
    end

    RAG --> FD
    RAG --> MV
    RAG --> SA
    RAG --> MA
    SI --> FD
    SI --> MV
    SI --> SA
    SI --> MA
    G --> FD
    G --> MV
    G --> SA
    G --> MA

    %% Reliability and debate
    subgraph CONTROL[Reliability and Debate Control]
        SH[Self-Healing\ninvalid output, timeout,\nlow confidence, missing evidence\nmaximum one retry]
        DC[Contradiction Detection\nlabel disagreement, score spread,\nfreshness and fallback checks]
        RV[Self-Revision\nreassessment request with evidence\nmaximum two rounds]
        CR[Critic / Orchestrator\nClaude when configured\nlocal weighted fallback]
        PG[Review Guardrails\nconfidence cap, policy A-H evidence,\nreview_required decision]
    end

    FD --> SH
    MV --> SH
    SA --> SH
    MA --> SH
    SH --> DC
    DC --> RV
    RV --> CR
    DC --> CR
    CR --> PG

    %% Serving layer
    subgraph APP[Application and Operations]
        API[FastAPI\nverdict, debate, compare,\nprices, monitoring, /docs]
        UI[Risk Console Frontend\nquestion input, scorecards,\ncharts, contradictions, evidence]
        ART[Artifacts\nJSON verdicts, PDFs, reports,\ntraining and evaluation metrics]
        MON[Monitoring and Lineage\nMLflow/local JSONL\nlatency, confidence, retries]
    end

    PG --> API
    API --> UI
    PG --> ART
    PG --> MON
    API --> MON

    classDef source fill:#e8f1ff,stroke:#2563eb,color:#172554
    classDef data fill:#e8f8f5,stroke:#0f766e,color:#134e4a
    classDef rag fill:#f5edff,stroke:#7c3aed,color:#3b0764
    classDef agent fill:#fff4df,stroke:#d97706,color:#78350f
    classDef control fill:#ffe8e8,stroke:#dc2626,color:#7f1d1d
    classDef app fill:#edf2f7,stroke:#334155,color:#0f172a

    class Y,S,F,N source
    class B,CL,SI,G data
    class VR,FT,RAG rag
    class FD,MV,SA,MA agent
    class SH,DC,RV,CR,PG control
    class API,UI,ART,MON app
```

## Runtime Sequence

1. Yahoo Finance, SEC EDGAR, FRED, and NewsAPI data are captured in Bronze.
2. Cleaning and validation produce Silver CSV and Parquet inputs.
3. Gold features, risk fields, freshness, and priority metadata are generated.
4. Ticker-specific evidence and curated financial rules are retrieved through
   RAG.
5. The four specialist agents produce structured scores, labels, confidence,
   and evidence.
6. Self-healing retries malformed, unavailable, or low-confidence outputs once.
7. Contradictions are detected and affected agents receive bounded revision
   requests for up to two rounds.
8. The critic synthesizes the final verdict and review guardrails are applied.
9. FastAPI serves the verdict to the Risk Console and stores JSON/PDF/report
   artifacts plus monitoring metadata.

## Model Configuration Note

The architecture supports the trained Mistral 7B market adapter, but the active
model is controlled by `.env`. The production diagram should be read together
with the runtime configuration:

```env
MARKET_LORA_BASE_MODEL=...
MARKET_LORA_ADAPTER_DIR=...
MARKET_LORA_REMOTE_URL=...
```

When the remote Qwen endpoint is configured, the market agent uses that
endpoint. When it is cleared and the base model/adapter point to Mistral, the
local Mistral adapter is used. Both paths preserve the same structured output
contract and rule-based fallback.

## Trust Boundaries

- External APIs are untrusted inputs and may be stale, rate-limited, or
  incomplete.
- Bronze is immutable and is never used as silently cleaned evidence.
- Specialist outputs must include structured fields and evidence.
- RAG retrieval is ticker-filtered before it reaches an agent.
- Low confidence, missing news, stale data, fallback claims, and unresolved
  contradictions remain visible to the user.
- The application provides research guidance, not personal financial advice.
