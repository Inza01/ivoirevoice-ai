# Technical debt tracker

| ID | Priority | Area | Evidence | Next action |
|---|---:|---|---|---|
| TD-001 | Medium | UI | Gradio 6 deprecation warnings in tests | migrate launch and event parameters in a dedicated change |
| TD-003 | Low | Observability | no local logs/metrics query stack | define minimum structured events before deployment |
| TD-004 | Medium | Training | pilot workflow is a large module | split only after characterization tests cover orchestration |
| TD-005 | High | Governance | source-code license not selected | obtain owner decision before broader reuse |
| TD-007 | High | Web security | the local upload path now sniffs and deletes audio, but authentication, authorization, rate limits and abuse controls remain absent | complete public-runtime threat model and controls before Internet exposure |
| TD-008 | Medium | Accessibility | jsdom checks semantics but cannot prove browser contrast, reflow or full keyboard behavior | add Playwright plus browser axe, zoom, reduced-motion and keyboard journeys |
| TD-009 | High | Translation evidence | the reproducible FLORES baseline is not independent Ivorian evidence; Phase 2D now provides governed ingestion and review but contains zero admitted real pairs | run a licensed French–Ivorian-Dioula manual translation campaign, obtain independent review, then freeze splits |
| TD-010 | High | Translation licensing | selected NLLB baseline is CC-BY-NC-4.0 and documented for research, not production | obtain legal/product approval or select and re-evaluate a production-compatible provider |
| TD-011 | Medium | Translation runtime | timeout cancels waiting but cannot terminate a running Python inference thread; locking is process-local | introduce one application-level bounded worker queue with cooperative cancellation before multi-user deployment |
| TD-012 | High | Parallel-data licensing | promising public resources remain gated, variety-ambiguous, corpus-specific or rights-unclear | obtain written terms and Ivorian-variety validation before changing any source from quarantined/lead to admitted |

Debt is not fixed by hiding it. Close an item only when the validating evidence
lands in the same change, and update `QUALITY.md` when the score changes.

## Closed

- **TD-006 — final-holdout evidence:** closed by the one-time evaluation of the
  frozen refit. Only the reviewed aggregate result is published in
  `reports/final_holdout_metrics.json`; the terminal receipt prevents a second
  access.
- **TD-002 — real ASR API boundary:** closed by the versioned model/language
  discovery and secure synchronous transcription adapter over
  `TranscriptionService`. The legacy Dummy routes remain only for compatibility.
