# Security policy

## What is in scope

Miners submit weights only, and validators run them with the network's own code,
so no miner code runs on a validator. The interesting attack surface is what
handles untrusted input, and what decides who is paid:

- **Weights files**: anything a crafted `model.safetensors` can do beyond being
  scored: code execution or resource exhaustion in the header parser or the
  loader, a file that passes the API's checks and fails a validator's (or the
  reverse), or one that makes a validator abstain.
- **Evaluation data**: anything that reveals a round's clips or references
  before they are released, or lets the API, a validator or a third party
  substitute different clips after the commitment, or makes a validator accept
  a bundle, release record or settings record that is not signed by the API's
  hotkey.
- **Scoring integrity**: anything that earns a score a model did not earn:
  evading the duplicate or past-winner rules, defeating the clip or
  model gates, making the network's code charge a validator fault to a miner (or
  a miner's failure to the validator), or making validators disagree on a winner.
- **The submission API**: paying less than the fee, reusing a payment, writing
  outside one's own upload slot, obtaining a receipt for bytes that were not
  checked, or acting for a hotkey without its signature.
- **Emission manipulation**: anything that sends weight to a UID other than the
  round's winner and the owner's `BURN_UID`, or that lets one party suppress
  another's score.

Consensus disagreements, weight-setting disputes and Bittensor-layer issues are
not this repository's, though we will help route them.

## Reporting

Email **admin@signtech.ai** with what you found, how to reproduce it, and
what it gets an attacker. Please do not open a public issue for anything in the
categories above.

There is no bounty programme. What we commit to is a reply within 72 hours, and
telling you plainly whether we consider it a vulnerability and what we intend to
do: including if the answer is that we will not fix it.

## Disclosure

An issue that lets someone take emissions they did not earn, read evaluation
data early, or compromise a validator is fixed before it is described. Expect a
fix, a spec bump if the mechanism changed, and a `CHANGELOG.md` entry that says
what was wrong: the rules a miner competes under are public, and a silent
mechanism change is worse for the network than an embarrassing entry.

Credit is given unless you ask otherwise.
