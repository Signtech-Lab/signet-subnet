# Contributing

This repository decides who gets paid. A change here can move emissions, reject
an honest miner, or quietly stop enforcing something the documentation promises,
so the bar is about evidence rather than ceremony.

## The one rule

**A claim in prose must be checkable in code.** The thresholds published in
`docs/` and `README.md` are asserted against `signet/common/constants.py` and the
settings defaults in `signet/submission/settings.py` by
`tests/unit/test_docs_consistency.py`, and every `signet` command and flag the
docs use is checked by `tests/unit/test_cli.py`. If you change a constant or a
default, the tests tell you which document still disagrees. If you add a rule, add the assertion: a
number a miner reads before spending a week of compute is not decoration.

## Before you open a PR

```bash
make test           # the full suite
ruff check .        # lint
```

CI runs both.

## What review looks for

- **Does a test fail without the change?** For a bugfix, write the failing test
  first and say in the PR what it printed before and after. Several defects in
  this repository survived earlier audits because a test asserted something
  weaker than it appeared to.
- **Is the new code on the path that actually runs?** `build_manifest` once had
  a default that rejected every submission, and no test caught it because
  nothing called it: the script miners used had its own copy. Prefer wiring a
  new component into the pipeline over adding a second way to do the same thing.
- **What happens when it fails?** Silent fallbacks are the recurring bug class
  here: a missing key defaulting to `""`, a count defaulting to `0`, a `None`
  stringified into `"None"` and scored. Fail loudly, and attribute the failure
  to whoever actually caused it: a validator's broken GPU must never be charged
  to a miner.
- **Does it change what miners are paid?** Then it is a spec change: bump
  `__spec_version__`, and write the `CHANGELOG.md` entry explaining what breaks.

## Mechanism changes

Anything touching the gates, the clip score, the copy and past-winner rules, the
winner or the weight vector needs a test for each way the change could be gamed,
beside the existing ones in `tests/unit/test_evaluation.py` and
`tests/unit/test_evaluation_round.py`. A mechanism without such a test is an
assumption.

## Style

Match the file you are editing. Comments explain *why*, especially where the
obvious implementation is wrong; the repository is deliberately heavy on
rationale, because the reason a tie margin is 0.05 is not recoverable from the
number.

## Reporting a vulnerability

Not here. See [SECURITY.md](SECURITY.md): issues that let someone earn a score
they did not, or read a round's evaluation data, are fixed before they are
described.
