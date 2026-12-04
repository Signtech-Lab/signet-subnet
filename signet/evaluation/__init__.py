"""Round evaluation: run every model of a round on its clips, score them, pick one winner.

* ``text``      cleaning a translation and the per-clip gates
* ``scores``    chrF, the per-clip score and a model's score
* ``metricx``   MetricX-24, loaded once per round (needs torch and transformers)
* ``weights``   reading weights files: layout, non-finite values, content hashes
* ``inference`` the architecture runtimes and the per-model time limit
* ``winner``    the model gate, the winner and the weight vector with the burn
* ``round``     all of the above over one synced round, written to ``result.json``

The constants live in ``signet.common.constants`` under "Round evaluation and
scoring".
"""
