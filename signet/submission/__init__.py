"""Submitting a model to the subnet's API: the rules both sides apply.

A submission is one file, ``model.safetensors``, holding the weights of an
architecture the network already runs. There is no code in it, no config and no
tokenizer: those belong to the architecture and are supplied by the network,
so the only thing a miner can change is numbers.

The flow, end to end:

1. The miner checks the file locally (``signet miner check``) against the
   architecture's published tensor spec and the round's limits.
2. The miner pays the round's submission fee: Signet alpha moved to the owner's
   fee hotkey and transferred to the owner's fee coldkey, in one finalized
   extrinsic signed by the coldkey that owns the mining hotkey.
3. The miner asks the API for upload access with a request signed by the mining
   hotkey, naming the file's SHA-256 and the payment. The API verifies the
   payment from chain events and returns a credential that can write exactly one
   object key.
4. The miner uploads, then tells the API the upload is complete. The API copies
   the object somewhere the miner cannot write, re-checks the header, hashes the
   bytes and issues a receipt signed by its own hotkey.

Everything here is pure and light so that the API server and the miner CLI run
the same checks. Nothing in this package imports bittensor, boto3 or torch at
module load; the few functions that need them import them when called.
"""
