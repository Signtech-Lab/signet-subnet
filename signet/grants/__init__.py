"""Upload grants: how a miner gets write access without anyone issuing a key.

A submission is uploaded to the subnet's store, which the project operates. That
left one manual step in an otherwise automatic pipeline: somebody had to create
R2 credentials for each miner by hand and send them out of band. It does not
scale, it is a standing secret in a chat log, and a bucket-scoped key lets its
holder overwrite another miner's prefix.

This package removes it. The mechanism is Teutonic's (Bittensor subnet 3), with
one simplification their design does not need and ours does.

    miner                       chain                    grant service
      |                           |                            |
      |-- commit request -------->|                            |
      |   (an X25519 public key)  |<-- read commitments --------|
      |                           |                            |
      |                                          mint a scoped, expiring
      |                                          credential; seal it to
      |                                          the committed key
      |                                                        |
      |<---------- public bucket: grants/<hotkey>.json --------|
      |   (ciphertext only the miner can open)                 |

Two properties make it work without a service a miner has to authenticate to:

* **The chain is the request channel.** A commitment is an extrinsic signed by
  the hotkey, and the chain records which hotkey made it, so the request is
  already authenticated. Teutonic also signs the payload; ours does not need to,
  because we read the commitment from the chain's own hotkey-keyed map rather
  than from a relayed event.
* **The mailbox needs no authentication.** The grant is sealed to a public key
  only the requester holds the secret for, so it can be published in the same
  bucket everything else is read from. There is nothing to guard.

What that buys: no endpoint to run, no inbound port, no credential in a chat
log, and a grant that is scoped to one prefix and expires on its own.
"""

from signet.grants.protocol import (
    GRANT_MAGIC,
    Grant,
    GrantError,
    GrantRequest,
    open_grant,
    seal_grant,
)

__all__ = [
    "GRANT_MAGIC",
    "Grant",
    "GrantError",
    "GrantRequest",
    "open_grant",
    "seal_grant",
]
