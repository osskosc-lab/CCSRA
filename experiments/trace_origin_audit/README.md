# CCSRA v0.4.5 TRACE-ORIGIN-AUDIT

This preregistered synthetic audit asks a narrow question: whether the source-ID
trace found in v0.4.4 follows the source's frozen functional label or the
high-dimensional code explicitly injected into the environment.

The inherited v0.4.3 result remains frozen: canonical functional CKA geometry
did **not** survive into the environmental state. No alternative functional
metric is used to rescue that result.

## Execution

1. Run the tests before scientific execution.
2. Commit the implementation and protocol, then pass that exact commit as
   `--execution-freeze-sha`.
3. Run the independent validator.
4. Finalize the report and manifest only when both audits pass.

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:. python -m unittest discover -s experiments/trace_origin_audit/tests -v
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:. python experiments/trace_origin_audit/src/trace_origin_audit.py --execution-freeze-sha <commit>
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:. python experiments/trace_origin_audit/validate_results.py
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:. python experiments/trace_origin_audit/src/trace_origin_audit.py --finalize
```

The phase-2 primary endpoint is `Delta_CODE = Acc_C - Acc_F`, with the source
identity—not cells, replicates, or windows—as the bootstrap unit. A common-code
above-chance result triggers `STOP_INFORMATION_LEAKAGE`.
