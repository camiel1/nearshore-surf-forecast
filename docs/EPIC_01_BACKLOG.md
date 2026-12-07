# Epic 01 proposed GitHub issues

Stabilize the Version 1 app and CLI before adding providers or changing models. These titles and criteria are drafts for review. The IDs identify local proposals. Dependencies indicate implementation order.

## Suggested implementation order

1. I01-01 captures existing behavior.
2. I01-02 adds repeatable setup and GitHub Actions CI. It can proceed independently of I01-03 after I01-01.
3. I01-04 and I01-05 build on the input contract in I01-03.
4. I01-06 collects the tested preparation and forecast paths into shared code.
5. I01-07 finishes presentation and verifies the normal workflows.

### I01-01 — Establish offline regression coverage for Version 1

**Dependencies** · None within Epic 01.

**Acceptance criteria**

- A documented command runs a small offline suite using the bundled sample and deterministic NDBC-text fixtures. The proposed runner is pytest, tracked as a development-only dependency when this issue is implemented. [Testing framework decision](DECISIONS.md#d07-propose-pytest-for-epic-01)
- Tests cover a standard NDBC header with units and `MM`, a supported short-year fixture without minutes, unit conversion, and the Version 1 baseline on valid sample inputs.
- The baseline test checks that forecast values are constant across its hourly horizon and that history and forecast rows are distinguishable. Known bugs are documented with reproducing inputs so later fixes can assert the corrected behavior.

### I01-02 — Make the Version 1 setup reproducible and add GitHub Actions CI

**Dependencies** · I01-01.

**Acceptance criteria**

- Document the tested Python version and dependency installation procedure. Record compatible dependency versions or bounds, with a rationale for the approach.
- Both hourly date ranges use a supported frequency alias. The sample generator and the forecast date range are exercised in the supported environment without the uppercase alias warning.
- The quickstart demonstrates the app with the bundled CSV without regenerating it. A separate command explains how to regenerate it intentionally.
- GitHub Actions runs the documented offline regression suite on pull requests and on pushes to `main`. A failed test fails the workflow. [GitHub Actions workflow triggers](https://docs.github.com/en/actions/reference/workflows-and-actions/events-that-trigger-workflows)
- The test suite uses local fixtures or substituted responses. It runs without external API calls, credentials, or repository secrets.

### I01-03 — Define and enforce the Version 1 observation input contract

**Dependencies** · I01-01.

**Acceptance criteria**

- Required wave inputs and optional fields such as wind and period are documented. Empty, malformed, header-only, and invalid-time data produce an explicit outcome. Missing wind does not prevent a wave forecast, while missing wave height produces a clear unavailable result.
- Shared normalization produces sorted, timezone-aware UTC observations and handles duplicate timestamps by a documented deterministic rule. Tests cover missing columns, invalid dates, duplicate times, and legacy saved CSVs.
- Ingestion and loading handle parser failures without publishing or selecting unusable snapshots. A failed write cannot replace or expose a partially written usable snapshot. File handling tests use temporary directories.

### I01-04 — Select saved observations by station and freshness

**Dependencies** · I01-03.

**Acceptance criteria**

- Given a station, candidates are ranked by parsed snapshot time within that station. An older snapshot for a higher-sorting station ID cannot replace the selected station's data. The single-station default and multi-station behavior are documented.
- Evaluate usable observation age separately from file retrieval or snapshot age. Skip unusable snapshots and define what Auto and explicit raw mode do when no usable fresh input is available.
- Tests use a fixed clock and cover two stations, an empty or corrupt latest file, a fresh file with stale measurements, and offline sample fallback.

### I01-05 — Make period filling and forecast timing causal

**Dependencies** · I01-03.

**Acceptance criteria**

- Dominant period, average period, and carried period have identifiable provenance. Carry uses only earlier available inputs within a documented maximum gap. A regression fixture shows that adding a later observation cannot change an earlier issue-time result.
- Issue time, valid time, and the last source observation used have distinct meanings and timezone-aware values. Keep retrieval time separate for acquired inputs when known. Forecast valid times follow issue time at the documented hourly intervals, and fallback values keep their actual observation times.
- Cover trailing gaps, irregular measurement spacing, height-only fallback, and no usable height. Document how the EMA weights observations and any remaining cadence limitations. Preserve the flat forecast as the baseline.

### I01-06 — Share tested preparation and forecasting between callers

**Dependencies** · I01-03, I01-04, I01-05.

**Acceptance criteria**

- The app and direct baseline callers use the same preparation and forecast logic. Each app forecast computes the required features once, with the dashboard consuming the resulting values.
- Preserve the documented CLI and Streamlit launch paths, bundled sample, and established public interfaces where compatible with the corrected behavior. Document intentional changes.
- Keep this refactor focused on Version 1. Regression tests distinguish intended fixes from structural changes.

### I01-07 — Surface data age, method, and limitations in Streamlit

**Dependencies** · I01-02, I01-04, I01-05, I01-06.

**Acceptance criteria**

- The app shows the source and the age or timestamp of displayed readings, identifies sample and stale-data states, and handles unavailable fields without crashing. It distinguishes offshore Hs from the surf-face proxy.
- Period labels identify average and carried values, and forecast labels identify the height-only fallback and EMA projection. The UI communicates when there is insufficient data for a forecast.
- Verify the normal Streamlit entry point against the bundled sample and representative missing or stale data using an offline automated smoke test where supported by the chosen environment. Record any manual check needed for chart presentation.
