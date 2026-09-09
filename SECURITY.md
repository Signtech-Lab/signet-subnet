# Security policy

## What is in scope

The sandbox is this subnet's trust boundary. Submissions are code written by
anonymous parties, and validators execute them on their own hardware; the
guarantees that make that acceptable are the interesting attack surface:

- **Sandbox escape** — anything a submission can do outside its sandbox:
  reaching the network from a namespace that has no interface, writing outside
  its output directory, reading any part of the host that is meant to be absent
  from the sandbox root, or escalating past the dropped capabilities. The host's
  own filesystem is the sharpest case: the held-out clips and the certified
  references are on it, and a submission that reads them scores perfectly with
  every gate passing.
- **Scoring integrity** — anything that lets a submission obtain a score it did
  not earn: reading held-out references, influencing the derangement, exceeding
  the VRAM budget other validators enforce, defeating the determinism fixture, or
  making the runner import its code in place of a runtime module.
- **Validator compromise** — anything that lets a submission, a manifest, or a
  round record execute code or exhaust resources on a validator host.
- **Emission manipulation** — anything that pays a submission more than the
  published curve, or that lets one party suppress another's score.

Consensus disagreements, weight-setting disputes and Bittensor-layer issues are
not this repository's, though we will help route them.

## Reporting

Email **Signc000@outlook.com** with what you found, how to reproduce it, and
what it gets an attacker. Please do not open a public issue for anything in the
categories above.

There is no bounty programme. What we commit to is a reply within 72 hours, and
telling you plainly whether we consider it a vulnerability and what we intend to
do — including if the answer is that we will not fix it.

## Disclosure

An issue that lets a submission steal emissions or compromise a validator is
fixed before it is described. Expect a fix, a spec bump if the mechanism
changed, and a `CHANGELOG.md` entry that says what was wrong — the rules a miner
competes under are public, and a silent mechanism change is worse for the
network than an embarrassing entry.

Credit is given unless you ask otherwise.
