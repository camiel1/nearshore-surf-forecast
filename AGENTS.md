# Working on nearshore-surf-forecast

## Scope and references

- Build toward a scientifically defensible surf forecast for Bolsa Chica State Beach, California. The repository also serves as a learning project in Python, software engineering, data engineering, scientific computing, and machine learning.
- Use [the roadmap](PROJECT_ROADMAP.md), [architecture](docs/ARCHITECTURE.md), and [decision log](docs/DECISIONS.md) to place work in context. The experimental blueprint is an external reference. A local copy, if available, is untracked. Verify its claims before relying on them and obtain explicit authorization for any sanitized copy before publishing it.
- Preserve the working Version 1 Streamlit app and NDBC command-line entry point during stabilization. Keep changes scoped to the active issue and record intentional behavior changes.

## Python and architecture

- Favor small, readable functions and explicit inputs. Reuse existing code when it fits. Add abstractions and dependencies when they solve a demonstrated problem.
- Use type hints for public interfaces and meaningful docstrings for units, timestamp semantics, assumptions, and failure behavior. Name physical quantities and units explicitly.
- Keep source retrieval and parsing, normalization and features, wave physics, forecasting, evaluation, and presentation separate. Keep scientific calculations testable with in-memory inputs. The dashboard should call shared logic and handle presentation.
- Keep the setup portable. Document any new dependency and why it is needed. Keep credentials and environment-specific configuration out of the repository.

## Data and scientific integrity

- Use timezone-aware UTC internally. Distinguish observation time, retrieval time, forecast issue time, and forecast valid time. Convert to local time when presenting it. Use forecast inputs available at issue time and chronological splits for evaluation.
- Preserve source identity, coverage, units, missing-value semantics, and quality information. Verify station and product identifiers, coordinates, sampling, direction conventions, and physical assumptions against primary sources. Preserve the original convention when normalizing directions.
- Distinguish offshore significant wave height, nearshore significant wave height, and breaking-wave face height in schemas, charts, and scores. Label estimated quantities and fallback methods. Treat CDIP MOP as a modeled nearshore reference. Score claims about measured breaking surf against independent observations for that target.
- Keep forecast verification records in durable storage with issue and valid times, model and source identity, quantity, units, and point location or station. Caches are appropriate for disposable retrieval and computation.

## Tests and documentation

- Establish regression tests before major refactoring. Prefer small, deterministic fixtures, a fixed clock when relevant, and offline tests. Keep live endpoint checks opt-in. Add a focused regression test for each corrected bug and exercise the normal entry point when behavior changes there.
- Cover missing and stale observations, duplicate times, timezone boundaries, and no-look-ahead behavior where applicable. Preserve the bundled sample as an offline smoke path.
- Update setup or usage docs when commands change. Record consequential decisions and open questions in the decision log. Cite primary sources for scientific assumptions and make limitations visible where users see results.

## Git and learning

- Inspect the working tree first and preserve existing work. Use focused branches and review the diff before proposing a commit. Ask for approval before committing, pushing, merging, or creating remote issues.
- Explain the problem, the design tradeoff, and how the verification exercises the change. Use a small concrete example when a concept such as temporal leakage is easier to understand with data. Identify assumptions and remaining questions in the handoff.
