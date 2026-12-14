# Contributing

Read this guide before making changes and follow the requirements that apply to your work.

## Development setup

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
git config --local core.hooksPath .githooks
```

## Code standards

- Limit source, test, and script files to 500 physical lines including comments and blanks.
- Keep changes focused and split large files by responsibility.
- Search existing code, helpers, configuration, and tests before implementing changes.
- Reuse or extend existing logic, avoid redundant abstractions, and prefer composition or functions over new mixins.
- Call the implementation directly when a wrapper only forwards its arguments.
  Keep wrappers that provide a public API, translate errors, or let subclasses change behavior.
- Keep configuration and validation, simulation, latency estimation, and export in their own modules.
- Keep functions focused, name them descriptively, and pass only the inputs they need.
- Use keywords for easily confused arguments and separate orchestration from computation.
- Compute stable configuration values once and keep state changes explicit.
- Review functions over 100 lines for responsibilities that can be tested independently.
- Validate inputs at module boundaries with existing error types.
- Preserve determinism with explicit seeds and local random streams.
- Test behavior changes, including boundary and failure cases.
- Document changes to command-line arguments, configuration, and result semantics.

### Python imports

Put static imports at the top after any module docstring and `__future__` imports, before constants and initialization.
Separate standard library, third-party, project, and relative imports with blank lines.
Use absolute imports across packages and allow explicit relative imports within a package.
Import from the defining module or an explicit public API.
Declare intentional re-exports with `__all__` or a same-name alias.
Use a module-level `if TYPE_CHECKING:` block for names needed only by static type checkers.

Load configured plugins dynamically.
Defer imports only for optional dependencies, required initialization order, or measured startup costs.
Explain exceptions locally and resolve import cycles at module boundaries.
Never use `importlib` to bypass an import check.
Preserve public imports and test affected optional features with and without their dependencies.

## Checks

Run the following checks from the repository root before submitting a code change.
The [pre-commit hook](.githooks/pre-commit) checks a temporary copy of the staged sources so unstaged edits cannot hide a violation.
The [GitHub Actions workflow](.github/workflows/quality.yml) runs the same quality checks and the test suite on pushes and pull requests.

```bash
python -m scripts.quality
python -m unittest discover \
  -s tests \
  -t .
git diff --check
```

The [checker](scripts/quality/__main__.py) reads tool versions, source patterns, and thresholds from [pyproject.toml](pyproject.toml).
It checks Python in `TokenSim/`, `tests/`, `scripts/`, `examples/`, and `benchmark.py`, including new files in the working tree.
The file limit also applies to shell scripts in `scripts/`.
Run `python -m scripts.quality --review` to show review items and documented exceptions.
Use `python -m scripts.quality --json` for a summary and findings with a path, line, code, severity, and message.
An error or a failed tool returns a nonzero exit status.

| Rule | Check | Outcome |
| --- | --- | --- |
| BLACK, I001 | Black formatting and Ruff import sorting | Error |
| E402, PLC0415, TID252 | Late imports, local imports without an approved reason, and parent-relative imports | Error |
| F401, F403, F821, F823 | Unused imports, wildcard imports, undefined names, and references before assignment | Error |
| TS100, TS101 | Syntax errors and files over 500 physical lines | Error |
| TS102 | Named imports through a module that only imports the name without explicitly exporting it | Error |
| TS103 | Cycles among unconditional top-level project imports | Error |
| TS104 | Literal module names passed to dynamic import functions | Error |
| TS105 | Type checking blocks after definitions or before remaining runtime imports | Error |
| TS201, TS202 | Functions over 100 lines and classes with a `Mixin` suffix | Review |
| TS203 | Functions that return a local import or the result of a single call with unchanged arguments | Review |

For a deferred import, put a reason directly above the import group and mark each import with `# noqa: PLC0415`.
The checker ignores other lint suppressions.
Use `optional` for packages listed in `optional-imports`, `initialization` for required project initialization order, or `startup` with a measured cost in milliseconds or seconds.
Import packages required by a standalone script at module scope, even when the simulator can run without them.
For example, the GPU collectors import PyTorch at the top of each module.
Avoid helpers that only return the imported module.

```python
def pack_event(event):
    # deferred optional: Only binary traces need the trace extra.
    import msgpack  # noqa: PLC0415

    return msgpack.packb(event, use_bin_type=True)
```

Before committing, sort imports and apply the pinned Black formatter to the files you changed.
For example, to format the benchmark entry point, run the following commands.

```bash
python -m ruff check --select I001 --fix benchmark.py
python -m black benchmark.py
```

Review each flagged function for independent responsibilities and each mixin for a simpler alternative using composition.
`python -m pytest` runs the same tests.
Tests use small deterministic inputs and do not assert historical throughput values.
For documentation-only changes, check sentence layout, prohibited expressions, links and any edited examples.
Review the diff to confirm that it contains the intended changes and preserves unrelated work.

Keep a regression at the layer where its outcome can be observed.
Use the shared fixtures in `tests/support/` or `tests/protocol/support/` to build small deterministic scenarios.
For focused runs, select the directories for attention/FFN execution, cache and storage, operator data, workloads, or tracing:

```bash
python -m pytest tests/protocol tests/kv tests/operator_data tests/workload tests/trace
```

## Changes that affect simulated results

Simulations are deterministic for a given input and seed.
For changes intended to preserve results, such as refactoring or performance work, compare the result JSON and, for AgentX replays, the `replay/*.jsonl` logs of equivalent runs.
These outputs should match except for fields reporting the time taken to execute the simulation.
For changes intended to alter results, describe the expected effect and measured difference in the pull request.

## Operator data

Operator packages live in `data/operator_data/<device>/<backend>`.
Import AIConfigurator measurements with the operator-data CLI as described in [docs/reference/operator-latency.md](docs/reference/operator-latency.md), or collect your own with [scripts/collect](scripts/collect/README.md).
Keep each package's `generation_meta.yaml` because it records the source, version and operations included in each measurement.
Validate a package before committing it.

```bash
tokensim-operator-data validate data/operator_data/h100_sxm/vllm
```

## Documentation standards

These requirements apply to all project documentation, including Markdown files, configuration examples and contributor guidance.
Write project guidance in English, and preserve the established language and section structure of other documents unless a change is requested.

- Put each complete prose sentence on its own line and do not wrap a sentence to meet a column limit.
- Use headings, tables, formulas and code blocks in their appropriate formats.
- Put each configuration argument or field on its own line, and use `\` to continue multi-line shell commands.
- Describe behavior, conditions and results directly with specific subjects and verbs.
- Expand abbreviations at their first use and explain what technical terms refer to in the current context.
- Split long sentences into complete sentences that each express a clear idea.
- Preserve technical meaning, configuration values, numerical data, formulas, links and anchors when polishing text.
- Support factual corrections with implementation code or original data.
- Check sentence layout, prohibited expressions and `git diff --check` after editing.
- Check shell syntax and compare JSON/YAML values when changing examples.

### Prohibited wording

Do not use the following expressions or equivalent wording as narrative framing, promotional claims, transitions or conclusions.
Apply these restrictions to equivalent expressions in any language.
Quoted catalog entries document the rules, and code identifiers or necessary technical descriptions must retain their precise meanings.

| Category | Prohibited expressions |
| --- | --- |
| Claims of objectivity or sincerity | "no hype, no hate"; "neither bragging nor flattery"; "let's call it as it is"; "sticking to the facts"; "objectively speaking"; "in all fairness"; "to be honest"; "to give a fair assessment"; "I'm not bragging"; "honestly"; "don't scroll away"; "read this carefully to the end"; "this really isn't an ad" |
| Promises of complete or effortless understanding | "master it inside out"; "explain every aspect"; "make it completely clear"; "understand it completely"; "one article explains everything"; "one explanation covers everything"; "fully figure it out"; "never again"; "understand instantly"; "understand it in one article"; "this is all you need to read"; "the most comprehensive"; "cover absolutely everything"; "see through it all"; "get it all figured out"; "hold your hand through it"; "let me say this first" |
| Emotional labels without concrete information | "grounded"; "quiet confidence from being grounded"; "standing on solid ground"; "I only understood later"; "the sooner you understand, the better"; "underlying logic"; "cognitive awakening"; "broadening your mindset"; "truly capable people"; "set yourself apart"; "packed with actionable insights"; "from the bottom of my heart"; "my sincere advice"; "pure actionable insights" |
| Canned transitions and endings | "first"; "second"; "finally"; "next up"; "key takeaway"; "highlight this"; "to summarize"; "at the end of the day"; "all in all"; "it is worth mentioning"; "now here is the question"; "have you ever wondered"; "to put it bluntly"; "did you know"; "it has to be said"; "no gimmicks"; "only sharing what's most real" |
| Filler and formulaic comparisons | "not only ... but also ..."; "rather than X, choose Y"; "actually"; "in fact"; "to some extent"; "in a sense"; "it should be noted"; "it is worth emphasizing" |
| Business and self-improvement jargon | "empower"; "break through an impasse"; "underlying logic"; "leap to a new level"; "elevate"; "transform"; "dimensionality-reduction attack"; "overtake on the curve"; "upgrade your cognition"; "higher-dimensional perspective"; "close the loop"; "actionable lever"; "end-to-end chain"; "ecological niche"; "sense of value" |

### Prohibited sentence patterns

Do not use the following sentence patterns or close variants.

| Prohibited pattern | Direct wording |
| --- | --- |
| "Not X, but Y." | Describe the required behavior directly. |
| "Before X; now Y." | State the current behavior and give necessary historical facts without a stock comparison. |
| "Remember, what really matters is ..." | State the requirement without a lecturing introduction. |
| "It is worth noting that ..." | State the fact directly. |
| "In short", "in conclusion" or "at the end of the day" as a closing. | End when the useful information is complete. |
| "In this age of X, every one of us ..." | Describe the specific system or situation. |
| Any sentence beginning with "Let us" or "Let's". | Name the action or responsible component. |
| "Not only X, but also Y." | List the relevant properties directly. |
| "Rather than X, choose Y." | State the recommended action and its reason. |

### Terms requiring a specific reason

Use "depth", "involution", "resonance", "disruption", "race track" or "competitive arena", "moat", "postmortem review", "accumulation", "deliberate practice" and "growth mindset" only when their precise meaning is clear and the context requires them.
Avoid using them as vague emotional labels or promotional metaphors.

## License

By contributing you agree that your contributions are licensed under the Apache License 2.0 (see [LICENSE](LICENSE)).
