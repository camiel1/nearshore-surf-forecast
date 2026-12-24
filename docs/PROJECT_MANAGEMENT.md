# Project management

Use a two-week cycle to deliver verified changes to the Bolsa Chica surf forecast and record what you learned. Keep planning on the board and the details of each change with its issue and pull request.

## Sources of truth

| Record | What it governs |
| --- | --- |
| [GitHub Project](https://github.com/users/camiel1/projects/1) | Authoritative planning board for backlog order, status, priority, estimates, and sprint assignments. |
| [GitHub Issues](https://github.com/camiel1/nearshore-surf-forecast/issues) | Authoritative requirements for individual work items, including scope, prerequisites, and acceptance criteria. |
| [Project roadmap](../PROJECT_ROADMAP.md) | Authoritative epic roadmap and the outcomes and sequencing for each epic. |
| [GitHub milestones](https://github.com/camiel1/nearshore-surf-forecast/milestones) | Epic or release completion boundaries that group the issues needed to finish that body of work. |

Check for an existing issue before proposing a new one. Record changes to requirements or dependencies in the issue, then adjust planning fields on the board. Use the architecture and decision log to record project-wide context. [Architecture](ARCHITECTURE.md) · [Decision log](DECISIONS.md)

## Readiness and status

### Definition of Ready

- The objective and scope are clear.
- Acceptance criteria are testable.
- Dependencies are satisfied.
- An initial estimate is assigned.
- Learning objectives are identified.
- The verification approach is understood.

### Status transitions

| Status | When to use it |
| --- | --- |
| Backlog | The issue needs refinement or has an unsatisfied prerequisite. Record the blocker and keep any sprint assignment provisional. |
| Ready | The issue meets the Definition of Ready and can be picked up. |
| In Progress | Work has started on the active development ticket. If a prerequisite becomes unsatisfied, record what is blocked and return the issue to Backlog. |
| In Review | The pull request and verification evidence are ready for human review. Return to In Progress when revisions are needed. |
| Done | The issue meets the Definition of Done. Check the board after the issue is closed. |

Work on one development ticket at a time. Finish the active ticket through review or record why it is blocked before starting another. Sprint assignment records the plan and does not make a dependency-blocked issue Ready.

### Definition of Done

- Acceptance criteria are satisfied.
- The implementation has been reviewed.
- Relevant automated tests pass.
- Documentation is updated where necessary.
- Scientific assumptions and limitations are documented where applicable.
- The project owner understands the significant implementation decisions.
- The pull request is approved and merged.

## Branches, pull requests, and approval

1. Inspect the working tree and preserve unrelated changes. Start a focused branch from current `main`. Use a short descriptive name, such as `test/2-offline-regression` or `docs/project-management`.
2. Keep the change scoped to the issue. Establish relevant regression coverage before major refactoring. Record significant decisions and their rationale as the work proceeds.
3. Review the complete diff and run the relevant checks before asking the project owner for approval to commit and push. Get approval before creating a pull request, merging, or creating remote issues. A tool's permissions grant access, while the project owner's approval authorizes the action.
4. Target `main` and use the pull request template. Link the issue and report actual verification results, including relevant checks you could not run. Use a closing keyword such as `Closes #2` only when the PR fully satisfies that issue. For partial work, reference the issue by number without a closing keyword. [GitHub issue linking](https://docs.github.com/en/issues/tracking-your-work-with-issues/using-issues/linking-a-pull-request-to-an-issue)
5. Before approving a merge, the project owner reviews the outcome, verification evidence, and significant decisions. Explain what changed, why it changed, and how the checks support it. Follow the repository working guidelines for Git and scientific integrity. [Working guidelines](../AGENTS.md)

## Workspace handoffs

| Workspace | Responsibilities |
| --- | --- |
| NOAA Project Management | Plan sprints, select tickets, prepare implementation prompts, and verify completion against acceptance criteria and the Definition of Done. |
| Codex / VS Code | Implement changes, run local tests, manage branches, and carry out approved repository changes. |
| NOAA Code Review | Independently review pull requests before merge approval. |
| NOAA Python Learning | Practice Python through independent exercises tied to completed tickets. |

Use specialist chats only when a task needs focused expertise. Follow the existing approval requirements and Definition of Done at every handoff.

End each meaningful development activity with a handoff that records all six fields.

| Field | What to record |
| --- | --- |
| Current ticket or activity | The issue, pull request, or activity being handed off. |
| Status | Work completed, verification results, and any blockers or approvals pending. |
| Next workspace | Where the next action should happen. |
| Next action | The concrete action to take there. |
| Return condition | The outcome or decision that triggers the return. |
| Return destination | The workspace that receives the result. |

## Sprint cadence

Plan in two-week iterations. Use provisional Fibonacci estimates of **1, 2, 3, 5, 8, or 13 points** to compare effort, complexity, and uncertainty. Revisit estimates as the work becomes clearer. Use completed sprints to learn the team's velocity before using it for capacity forecasts.

- **Planning.** Set one sprint goal, check readiness and dependency order, and assign issues against available capacity. Record the selected issues and their point total at the start of the sprint. That total is the baseline for reporting committed points. Estimates and sprint assignments remain provisional. Update the board as work changes and record significant changes for the review.
- **Review.** At the end of the sprint, show delivered functionality and its verification evidence. Count completed points for work that met the Definition of Done. Identify carryover and explain why it remains open. Link issues and pull requests instead of repeating their details.
- **Retrospective.** Note what helped, what slowed progress, and one practical adjustment to try next sprint. Record technical lessons and agree on the next priorities.

### Sprint history

After a sprint concludes, save a short review in `docs/sprints/sprint-NNN.md`. Use the zero-padded sprint number, such as `sprint-001.md` for Sprint 01. Create the file when there is a completed review to record.

Include the sprint goal and dates, planned and delivered work, committed and completed points, carryover and reasons, verification evidence, technical lessons, retrospective observations, and next sprint priorities. Link the relevant issues and pull requests so a reader can trace the work and evidence.

## Public portfolio

Keep public issues, board notes, sprint reviews, and pull requests factual and professional. Label planned work, ongoing experiments, and verified results clearly. For material AI assistance, summarize the contribution and explain how it was reviewed or verified. Keep personal information, employer-owned materials, credentials, private AI conversations, and the external experimental blueprint out of public project material.
