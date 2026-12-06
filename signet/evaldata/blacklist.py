"""The owner's coldkey blacklist, as it applies to one round.

The owner can bar a coldkey from the subnet on the dashboard's owner page.
While a coldkey is listed the API grants none of its hotkeys an upload (so its
miners do not pay a fee for nothing), and validators do not evaluate a model
whose receipt names it: the model is ruled out with the reason
``blacklisted`` and cannot win.

Validators must agree on who is barred, so with a round's models the API sends
one list (``signet-coldkey-blacklist/1``): every coldkey listed at the moment
the round's models became final, signed by the API hotkey. A coldkey added or
removed after that moment changes the next round, not this one, so validators
that sync a round at different times still rule out the same models.
"""

from __future__ import annotations

from signet.common.hashing import canonical_json

BLACKLIST_FORMAT = "signet-coldkey-blacklist/1"
#: The reason a blacklisted model is ruled out with (the code before the colon).
BLACKLISTED = "blacklisted"
#: Most coldkeys one list may hold; far more than a subnet has miners.
MAX_COLDKEYS = 4096

_KEYS = {"format", "round_id", "as_of", "coldkeys"}


class BlacklistError(ValueError):
    """A blacklist that is not exactly what it should be."""


def blacklist_message(body: dict) -> bytes:
    """The exact bytes a blacklist signature covers."""
    if not isinstance(body, dict) or body.get("format") != BLACKLIST_FORMAT:
        raise BlacklistError(f"a blacklist's format must be {BLACKLIST_FORMAT!r}")
    return canonical_json(body)


def sign_blacklist(body: dict, keypair) -> str:
    return "0x" + bytes(keypair.sign(blacklist_message(body))).hex()


def check_blacklist(signed: object, round_id: int, signer_ss58: str) -> dict:
    """The blacklist sent with round ``round_id``'s models, verified.

    ``signer_ss58`` is the API hotkey the operator configured, never one taken
    from the response.
    """
    from signet.common.chain import verify_signature

    if not isinstance(signed, dict) or not isinstance(signed.get("body"), dict):
        raise BlacklistError(f"round {round_id}: the API sent no signed coldkey blacklist; "
                             "wait for the API to be upgraded")
    body, signature = signed["body"], signed.get("signature")
    if set(body) != _KEYS:
        raise BlacklistError(f"a blacklist has exactly the keys {sorted(_KEYS)}")
    try:
        good = (isinstance(signature, str) and signature.startswith("0x") and verify_signature(
            signer_ss58, blacklist_message(body), bytes.fromhex(signature[2:])))
    except ValueError:
        good = False
    if not good:
        raise BlacklistError(f"round {round_id}: the blacklist is not signed by {signer_ss58}")
    if body["round_id"] != round_id:
        raise BlacklistError(f"the blacklist is round {body['round_id']}'s, not {round_id}'s")
    coldkeys = body["coldkeys"]
    if not isinstance(coldkeys, list) or len(coldkeys) > MAX_COLDKEYS:
        raise BlacklistError(f"coldkeys must be a list of at most {MAX_COLDKEYS}")
    if not all(isinstance(c, str) and 0 < len(c) <= 64 for c in coldkeys):
        raise BlacklistError("each blacklisted coldkey is an SS58 address")
    if coldkeys != sorted(set(coldkeys)):
        raise BlacklistError("blacklisted coldkeys are listed once each, sorted")
    return body
