# Sprint 01 review

- Sprint period ran December 7–20, 2026.
- The project owner recorded the review date as December 23, 2026.

The sprint goal was to establish a reliable, reproducible, automatically tested engineering foundation for Version 1. Both planned issues met the Definition of Done and closed on December 17, 2026. [Project board](https://github.com/users/camiel1/projects/1) · [Project roadmap](../../PROJECT_ROADMAP.md)

## Delivered work

| Issue | Planned points | Delivered points | Outcome | Pull request |
| --- | ---: | ---: | --- | --- |
| [#2 · Offline regression coverage](https://github.com/camiel1/nearshore-surf-forecast/issues/2) | 5 | 5 | Added four offline tests covering NDBC text parsing, unit conversion, and the baseline forecast from the bundled sample. | [#10](https://github.com/camiel1/nearshore-surf-forecast/pull/10) |
| [#3 · Reproducible setup and CI](https://github.com/camiel1/nearshore-surf-forecast/issues/3) | 3 | 3 | Documented Python 3.11 and dependency bounds, fixed both hourly aliases, separated sample regeneration from the Quickstart, and added GitHub Actions CI. | [#11](https://github.com/camiel1/nearshore-surf-forecast/pull/11) |
| **Total** | **8** | **8** | **0 points carried over.** | |

PR #9 established the project management guide and issue and pull request templates. It was supporting infrastructure outside the two estimated Sprint 01 tickets and is excluded from sprint velocity. [PR #9](https://github.com/camiel1/nearshore-surf-forecast/pull/9)

Epic 01 has completed **2 of 7 issues** and **8 of 27 estimated points**. The first observed sprint velocity was **8 points**. A single sprint gives one observation and is insufficient to establish an average for capacity planning. [Epic 01 milestone](https://github.com/camiel1/nearshore-surf-forecast/milestone/1)

## Verification and limitations

- The push to `main` at `737c5969dfc6be1a229d105707a38c26358a41a2` completed successfully on Ubuntu 24.04 with CPython 3.11.18. Package installation succeeded, then the separate offline test step passed all five regression tests in 0.99 seconds. [Main workflow run](https://github.com/camiel1/nearshore-surf-forecast/actions/runs/50151816737)
- The regression suite covers deterministic NDBC text fixtures, unit conversion, the bundled sample's flat six-hour baseline forecast, and hourly UTC sample generation. Local smoke checks exercised the Streamlit sample path and the NDBC CLI with a substituted response. The existing Streamlit `use_container_width` deprecation was non-blocking. [Verification in PR #11](https://github.com/camiel1/nearshore-surf-forecast/pull/11)
- Verification covers software behavior on fixtures and the synthetic sample. Live NOAA availability and broader observation conditions were outside the offline checks. Forecast accuracy for breaking surf at Bolsa Chica remains unvalidated against independent measurements. [Architecture](../ARCHITECTURE.md) · [Decision log](../DECISIONS.md)

## Retrospective

- **What went well.** Well-defined tickets made the work easy to plan and verify. The workflow between project planning, Codex implementation, independent pull request review, and Codex follow-up gave each activity a clear owner.
- **Friction.** Switching between chats and development environments took some effort. Keeping implementation and independent review separate remained valuable.
- **Learning.** The project owner developed a stronger practical understanding of Git workflows and practiced Python independently between tickets. Deterministic fixtures made failures easier to reproduce, and the same test command worked locally and in CI.
- **Improvement.** Use the six-field handoff at the end of meaningful development activities. Name the next workspace and action, and state the return condition and destination so the recipient knows when and where to send the result. [Workspace handoffs](../PROJECT_MANAGEMENT.md#workspace-handoffs)

## Sprint 02 priorities

1. Confirm readiness for the Version 1 observation input contract, then prioritize it first. Its prerequisite, issue #2, is complete. [Issue #4 · 5 points](https://github.com/camiel1/nearshore-surf-forecast/issues/4)
2. Prioritize saved-observation selection by station and freshness after issue #4 meets the Definition of Done. [Issue #5 · 3 points](https://github.com/camiel1/nearshore-surf-forecast/issues/5)

Review available capacity during the holiday period before committing to both tickets. Their combined estimate is 8 points, and Sprint 01 provides one velocity observation. [Project board](https://github.com/users/camiel1/projects/1)
