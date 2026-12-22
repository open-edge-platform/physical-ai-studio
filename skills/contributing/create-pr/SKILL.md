---
name: create-pr
description: Drafts concise, diagram- and pseudocode-driven pull request descriptions and opens or updates GitHub PRs in Physical AI Studio. Use when creating a PR, rewriting a PR body, or running gh pr create or gh pr edit. DO NOT USE FOR cutting versioned releases or writing release notes (use prepare-release).
license: Apache-2.0
---

# Creating a Pull Request

A PR description explains the **concept, contract, and non-CI evidence** so reviewers grasp the change before opening the diff. Treat `.github/pull_request_template.md` as the single source of truth for section headings, and follow `docs/development/coding-standards.md` for active, concise prose.

## Workflow

1. **Inspect the branch delta.** Check the target base branch, commits, and diff summary (`git status`, `git log <base>..HEAD --oneline`, `git diff <base>...HEAD --stat`). Confirm the PR title uses Conventional Commits (`feat`, `fix`, `docs`, `refactor`, `test`, `chore`, `ci`, `perf`, `revert`) as enforced by `.github/workflows/pr-title.yml`.
   - Done when: target repository, base branch, scope, and Conventional Commit title are confirmed.
2. **Audit the diff for minimality.** Review `git diff <base>...HEAD` hunk-by-hunk (ideally in a fresh review context to avoid sunk-cost bias) before drafting the PR body. For each changed file and hunk, ask whether reverting it still satisfies the goal and focused tests — if so, prune it:
   - Remove drive-by reformatting, reordered imports/functions, or docstring/type-hint sweeps on untouched code.
   - Remove single-use helper abstractions, speculative flags, defensive fallback branches for impossible states, and comments that only narrate _what_ the code does.
   - Check for accidental edits to lockfiles, generated artifacts (such as `application/ui/src/api/openapi-spec.json`), or unrelated tests; move unrelated fixes to `## Follow-ups` instead of keeping them in the diff.
   - Done when: every remaining hunk serves the stated goal, its focused tests, or cleanup of code made obsolete by the change.
3. **Read `.github/pull_request_template.md` and size the description.** Match structure to the scope rather than filling every section mechanically:
   - **Small fix or chore** — `## Goal` plus an optional short before/after snippet. Omit `## Concept`, `## Verification & Regressions`, and `## Follow-ups` when they add no new information.
   - **Feature, refactor, or architecture change** — `## Goal`, `## Concept` (ASCII diagram and/or, for code changes, pseudocode or minimal API/CLI snippets), `## Verification & Regressions` (only when non-CI evidence or gaps exist), and `## Follow-ups` when work continues in subsequent PRs.
   - Read `references/examples.md` to calibrate density, diagram style, and length.
   - Done when: every kept section carries distinct signal and unused sections are deleted (no `N/A` placeholders).
4. **Explain the concept, not the file list.** Replace diff narration with the mental model, picking only the representations that add distinct signal (do not repeat the same flow in both a diagram and pseudocode):
   - Draw an **ASCII diagram** (`text` code fence) for module boundaries, ownership, or data flow (renders identically in GitHub web, `gh pr view`, and terminal diffs). Reach for Mermaid only when sequence or state-machine semantics need it.
   - For code, API, or CLI changes, show core behavior with **pseudocode**, a **minimal usage snippet**, or a **before/after** comparison in a language-tagged fence (`python`, `ts`, `bash`) rather than `text` so GitHub syntax-highlights control flow and comments. Skip pseudocode on pure docs/policy PRs or when the diagram already explains the change.
   - Capture non-obvious invariants or tradeoffs as single-line bullets.
   - Done when: a reviewer understands the architecture and public contract before opening the Files Changed tab.
5. **Report only non-CI evidence in `## Verification & Regressions`.** GitHub Checks already own lint, formatting, type-checking, builds, and standard unit tests — omit CI pass/fail tables and test checklists. Include only:
   - **Performance, memory, accuracy, or numerical parity deltas** (before vs. after, tolerances, hardware/accelerator).
   - **Opt-in, hardware-specific, or manual runs** (CUDA/XPU runs, opt-in E2E flags, UI screenshots/recordings).
   - **Explicit gaps** — paths, platforms, or edge cases intentionally unverified in this PR.
   - Delete the entire section when GitHub CI covers everything.
   - Done when: every item in the section is either a measured non-CI result or an explicit untested gap.
6. **Create or update the PR.** Confirm the target repository and base branch when multiple remotes exist (`origin` vs. `fork`), push the branch if needed, and run `gh pr create` or `gh pr edit` using a clean body file or quoted heredoc. Never force-push shared branches or bypass required review/CI gates.
   - Done when: the PR exists with clean Markdown and zero leftover `<!-- ... -->` template comments.

## Required checks

Account for every item before running `gh pr create` or `gh pr edit`:

- **Conventional Commit title** — matches `.github/workflows/pr-title.yml`.
- **Minimal blast radius** — every hunk in `git diff <base>...HEAD` serves the goal, its focused tests, or dead-code removal from the change; unrelated cleanups are reverted or deferred to `## Follow-ups`.
- **Point first** — `## Goal` states the problem and chosen approach in 1–3 sentences (include explicit non-goals when scope boundaries matter).
- **Visual and compact** — non-trivial changes explain flow or contracts with an ASCII diagram (`text` fence) and/or language-tagged pseudocode or snippets (`python`, `ts`, `bash`) — whichever adds distinct signal — instead of multi-paragraph prose or file-by-file changelogs.
- **Zero CI duplication** — no pass/fail tables or checklists echoing `prek`, `ruff`, `mypy`, `pytest`, or build checks already reported by GitHub Checks.
- **Honest gaps** — untested hardware, opt-in suites, or deferred paths are called out explicitly.
- **Clean output** — unused headings and HTML `<!-- ... -->` template comments are stripped.

## References

- `references/examples.md` — calibrated small-fix and feature/architecture PR description examples.
