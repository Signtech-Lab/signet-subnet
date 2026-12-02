"""The submission rules the miner CLI and the API share.

Everything here is pure: no chain, no store, no network. The point of sharing one
implementation is that a miner who checks locally and the API that checks the
upload reach the same verdict on the same bytes, so the tests pin that verdict.
"""

from __future__ import annotations

import json
import math
import struct
from datetime import date, datetime, timedelta, timezone

import pytest

from signet.submission import protocol as P
from signet.submission.architecture import (
    ArchitectureSpec,
    SpecError,
    compare,
    load_spec_file,
    published_specs,
    spec_from_layout,
    write_spec,
)
from signet.submission.checks import Limits, check_layout
from signet.submission.payment import (
    PaymentError,
    PaymentRef,
    check_fee,
    find_fee_transfer,
    normalize_event,
)
from signet.submission.rounds import round_at, round_by_id
from signet.submission.safetensors import (
    DTYPE_SIZES,
    MAX_HEADER_BYTES,
    SafetensorsError,
    parse_layout,
    read_layout,
)
from signet.submission.settings import (
    NOTICE_SECONDS,
    SettingsError,
    SubmissionSettings,
)

# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

TENSORS = {
    "encoder.proj.weight": ("F32", (8, 4)),
    "encoder.proj.bias": ("F32", (8,)),
    "decoder.embed.weight": ("BF16", (16, 8)),
}


def safetensors_bytes(tensors=TENSORS, *, metadata=None, header_override=None,
                      trailing=b"") -> bytes:
    header: dict = {}
    data = b""
    for name, (dtype, shape) in tensors.items():
        size = math.prod(shape) * DTYPE_SIZES[dtype]
        header[name] = {"dtype": dtype, "shape": list(shape),
                        "data_offsets": [len(data), len(data) + size]}
        data += bytes(size)
    if metadata is not None:
        header["__metadata__"] = metadata
    raw = header_override if header_override is not None else json.dumps(header).encode()
    raw += b" " * ((8 - len(raw) % 8) % 8)  # padding the reference writer also emits
    return struct.pack("<Q", len(raw)) + raw + data + trailing


def parse(blob: bytes):
    (length,) = struct.unpack("<Q", blob[:8])
    return parse_layout(blob[:8], blob[8:8 + length], len(blob))


def settings_doc(**changes) -> dict:
    doc = {
        "submissions_open": True,
        "fee_alpha_rao": 2_000_000_000,
        "fee_hotkey": "5DAoDtMxVqtMu2Nd5E7QhPEGXDMgrySvE1b3rRT5ARDhfNNK",
        "fee_coldkey": "5HEQxtx6v1NK9WW51N1XXsadZMoBRxsDbRSuScT5K6ChibnM",
        "architectures": ["tiny-v1"],
        "allowed_dtypes": ["F32", "F16", "BF16"],
        "max_model_bytes": 1 << 30,
        "max_parameters": 10_000,
        "eval_time_limit_seconds": 3600,
        "payment_max_age_seconds": 7200,
        "upload_credential_ttl_seconds": 6 * 3600,
        "complete_grace_seconds": 1800,
    }
    doc.update(changes)
    return doc


# ---------------------------------------------------------------------------
# safetensors
# ---------------------------------------------------------------------------

class TestSafetensorsHeader:
    def test_a_well_formed_file_parses(self, tmp_path):
        path = tmp_path / "model.safetensors"
        path.write_bytes(safetensors_bytes(metadata={"format": "pt"}))
        layout = read_layout(path)
        assert layout.parameters == 8 * 4 + 8 + 16 * 8
        assert layout.dtypes == {"F32", "BF16"}
        assert layout.metadata == {"format": "pt"}
        assert [t.name for t in layout.tensors] == sorted(TENSORS)

    def test_trailing_bytes_are_refused(self):
        """Bytes no tensor accounts for are where a payload would hide."""
        with pytest.raises(SafetensorsError, match="cover"):
            parse(safetensors_bytes(trailing=b"\x00" * 16))

    def test_a_gap_between_tensors_is_refused(self):
        header = {
            "a": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]},
            "b": {"dtype": "F32", "shape": [2], "data_offsets": [12, 20]},
        }
        blob = safetensors_bytes(header_override=json.dumps(header).encode())
        blob += bytes(20)
        with pytest.raises(SafetensorsError, match="gap"):
            parse(blob)

    def test_overlapping_tensors_are_refused(self):
        header = {
            "a": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]},
            "b": {"dtype": "F32", "shape": [2], "data_offsets": [4, 12]},
        }
        blob = safetensors_bytes(header_override=json.dumps(header).encode()) + bytes(12)
        with pytest.raises(SafetensorsError, match="overlap"):
            parse(blob)

    def test_a_duplicate_key_is_refused(self):
        """Two parsers that resolve a repeated key differently disagree about
        which tensor the file holds."""
        raw = (b'{"a": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]},'
               b' "a": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}')
        with pytest.raises(SafetensorsError, match="repeats"):
            parse(safetensors_bytes(header_override=raw) + bytes(4))

    def test_nan_and_infinity_are_not_json(self):
        raw = b'{"__metadata__": {"x": NaN}}'
        with pytest.raises(SafetensorsError, match="non-JSON"):
            parse(safetensors_bytes(header_override=raw))

    def test_offsets_must_match_shape_and_dtype(self):
        header = {"a": {"dtype": "F16", "shape": [4], "data_offsets": [0, 16]}}
        with pytest.raises(SafetensorsError, match="needs 8 bytes"):
            parse(safetensors_bytes(header_override=json.dumps(header).encode()) + bytes(16))

    def test_unknown_dtype_and_bad_shapes_are_refused(self):
        for entry in (
            {"dtype": "F128", "shape": [1], "data_offsets": [0, 16]},
            {"dtype": "F32", "shape": [True], "data_offsets": [0, 4]},
            {"dtype": "F32", "shape": [1.0], "data_offsets": [0, 4]},
            {"dtype": "F32", "shape": [-1], "data_offsets": [0, 4]},
            {"dtype": "F32", "shape": [1], "data_offsets": [0, 4], "extra": 1},
        ):
            raw = json.dumps({"a": entry}).encode()
            with pytest.raises(SafetensorsError):
                parse(safetensors_bytes(header_override=raw) + bytes(16))

    def test_metadata_must_be_strings(self):
        with pytest.raises(SafetensorsError, match="metadata"):
            parse(safetensors_bytes(metadata={"step": 3}))

    def test_header_length_is_bounded(self):
        blob = struct.pack("<Q", MAX_HEADER_BYTES + 1) + b"{}"
        with pytest.raises(SafetensorsError, match="exceeds"):
            parse_layout(blob[:8], b"", 10 ** 12)
        with pytest.raises(SafetensorsError, match="past the end"):
            parse_layout(struct.pack("<Q", 100), b"", 50)

    def test_the_header_hash_identifies_the_header(self):
        a = parse(safetensors_bytes())
        b = parse(safetensors_bytes(metadata={"x": "y"}))
        assert a.header_sha256 != b.header_sha256


# ---------------------------------------------------------------------------
# architecture specs
# ---------------------------------------------------------------------------

class TestArchitectureSpec:
    def spec(self) -> ArchitectureSpec:
        return spec_from_layout("tiny-v1", "test", parse(safetensors_bytes()))

    def test_a_checkpoint_matches_the_spec_it_defines(self):
        assert compare(parse(safetensors_bytes()), self.spec()) == []

    def test_dtype_is_not_part_of_the_spec(self):
        halved = {name: ("F16", shape) for name, (_, shape) in TENSORS.items()}
        assert compare(parse(safetensors_bytes(halved)), self.spec()) == []

    def test_every_difference_is_reported(self):
        changed = dict(TENSORS)
        del changed["encoder.proj.bias"]
        changed["encoder.proj.weight"] = ("F32", (4, 8))
        changed["adapter.weight"] = ("F32", (2,))
        problems = compare(parse(safetensors_bytes(changed)), self.spec())
        assert any("missing tensor encoder.proj.bias" in p for p in problems)
        assert any("unexpected tensor adapter.weight" in p for p in problems)
        assert any("encoder.proj.weight: shape [4, 8]" in p for p in problems)

    def test_the_digest_is_stable_and_round_trips(self, tmp_path):
        spec = self.spec()
        path = write_spec(spec, tmp_path)
        again = load_spec_file(path)
        assert again == spec and again.sha256 == spec.sha256
        assert published_specs(tmp_path) == {"tiny-v1": spec}

    def test_a_spec_file_must_be_named_for_its_id(self, tmp_path):
        path = write_spec(self.spec(), tmp_path)
        path.rename(tmp_path / "other-v1.json")
        with pytest.raises(SpecError, match="holds the spec"):
            load_spec_file(tmp_path / "other-v1.json")

    def test_malformed_specs_are_refused(self):
        good = self.spec().to_dict()
        for bad in (
            {**good, "format": "signet-architecture/0"},
            {**good, "id": "Bad Id"},
            {**good, "tensors": {}},
            {**good, "tensors": {"a": [1, -1]}},
            {**good, "extra": 1},
        ):
            with pytest.raises(SpecError):
                ArchitectureSpec.from_dict(bad)

    def test_the_package_ships_only_valid_specs(self):
        for spec_id, spec in published_specs().items():
            assert spec.id == spec_id and spec.tensors


class TestAdmissionChecks:
    def limits(self, **changes) -> Limits:
        base = {"allowed_dtypes": frozenset({"F32", "BF16"}), "max_model_bytes": 1 << 20,
                "max_parameters": 10_000}
        base.update(changes)
        return Limits(**base)

    def spec(self):
        return spec_from_layout("tiny-v1", "test", parse(safetensors_bytes()))

    def test_a_matching_file_passes(self):
        assert check_layout(parse(safetensors_bytes()), self.spec(), self.limits()) == []

    def test_each_limit_produces_its_own_code(self):
        layout = parse(safetensors_bytes())
        codes = {f.code for f in check_layout(layout, self.spec(), self.limits(
            allowed_dtypes=frozenset({"F32"}), max_model_bytes=100, max_parameters=10))}
        assert codes == {P.R_DTYPE, P.R_TOO_LARGE, P.R_TOO_MANY_PARAMETERS}

    def test_a_different_architecture_is_its_own_code(self):
        other = {"x": ("F32", (2,))}
        codes = {f.code for f in check_layout(parse(safetensors_bytes(other)), self.spec(),
                                              self.limits())}
        assert codes == {P.R_ARCHITECTURE}


# ---------------------------------------------------------------------------
# settings
# ---------------------------------------------------------------------------

class TestSettings:
    def test_a_complete_document_parses_and_round_trips(self):
        settings = SubmissionSettings.from_dict(settings_doc())
        assert SubmissionSettings.from_dict(settings.to_dict()) == settings
        assert settings.fee_alpha == 2.0

    def test_missing_and_unknown_fields_are_named(self):
        doc = settings_doc()
        del doc["fee_hotkey"]
        doc["fee_hotkeys"] = []
        with pytest.raises(SettingsError, match=r"missing fields \['fee_hotkey'\].*unknown"):
            SubmissionSettings.from_dict(doc)

    def test_bounds_and_types_are_enforced(self):
        for change in (
            {"fee_alpha_rao": 0},
            {"fee_alpha_rao": True},
            {"max_model_bytes": 10},
            {"upload_credential_ttl_seconds": 8 * 86400},
            {"fee_coldkey": "not-an-address"},
            {"allowed_dtypes": ["I8"]},
            {"allowed_dtypes": []},
            {"architectures": ["tiny-v1", "tiny-v1"]},
            {"submissions_open": "yes"},
        ):
            with pytest.raises(SettingsError):
                SubmissionSettings.from_dict(settings_doc(**change))

    def test_intake_cannot_be_open_with_nothing_to_accept(self):
        with pytest.raises(SettingsError, match="no architecture"):
            SubmissionSettings.from_dict(settings_doc(architectures=[]))
        assert SubmissionSettings.from_dict(settings_doc(architectures=[], submissions_open=False))

    def test_only_the_intake_switch_skips_the_notice(self):
        current = SubmissionSettings.from_dict(settings_doc())
        closed = SubmissionSettings.from_dict(settings_doc(submissions_open=False))
        dearer = SubmissionSettings.from_dict(settings_doc(fee_alpha_rao=3_000_000_000))
        assert not closed.needs_notice(current)
        assert dearer.needs_notice(current)
        assert not dearer.needs_notice(None), "the first version has nothing to give notice of"
        assert NOTICE_SECONDS == 3600


# ---------------------------------------------------------------------------
# rounds
# ---------------------------------------------------------------------------

class TestRounds:
    GENESIS = date(2027, 1, 1)

    def test_round_one_is_the_genesis_day(self):
        first = round_by_id(self.GENESIS, 1)
        assert first.opens_at == datetime(2027, 1, 1, tzinfo=timezone.utc)
        assert first.closes_at - first.opens_at == timedelta(days=1)

    def test_midnight_belongs_to_the_round_it_opens(self):
        midnight = datetime(2027, 1, 3, tzinfo=timezone.utc)
        assert round_at(self.GENESIS, midnight).id == 3
        assert round_at(self.GENESIS, midnight - timedelta(microseconds=1)).id == 2

    def test_nothing_is_open_before_genesis(self):
        assert round_at(self.GENESIS, datetime(2026, 12, 31, 23, 59, tzinfo=timezone.utc)) is None

    def test_a_naive_time_is_refused(self):
        with pytest.raises(ValueError):
            round_at(self.GENESIS, datetime(2027, 1, 2))


# ---------------------------------------------------------------------------
# payments
# ---------------------------------------------------------------------------

#: A real same-subnet transfer_stake on finney: block 9,634,350, extrinsic 11,
#: subnet 93. Attribute values exactly as the v11 SDK decoded them.
PAYER = "5DkwvmX3HT35CqbUdQBmrHQkkMSTmZtPMjifoehBsKgtVkD9"
FEE_CK = "5HEQxtx6v1NK9WW51N1XXsadZMoBRxsDbRSuScT5K6ChibnM"
FEE_HK = "5DAoDtMxVqtMu2Nd5E7QhPEGXDMgrySvE1b3rRT5ARDhfNNK"
ALPHA, TAO, NETUID, INDEX = 3_924_230_769, 55_622_355, 93, 11


def event(module, name, attributes, index=INDEX, nested=True):
    if nested:
        return {"extrinsic_idx": index,
                "event": {"module_id": module, "event_id": name, "attributes": attributes}}
    return {"phase": {"ApplyExtrinsic": index}, "module_id": module, "event_id": name,
            "attributes": attributes}


def transfer_events(*, payer=PAYER, alpha=ALPHA, netuid=NETUID, index=INDEX, nested=True,
                    success=True):
    return [
        event("Balances", "Withdraw", {"who": payer, "amount": 1}, index, nested),
        event("SubtensorModule", "StakeRemoved", (payer, FEE_HK, TAO, alpha, netuid, 0), index, nested),
        event("SubtensorModule", "StakeAdded", (FEE_CK, FEE_HK, TAO, alpha, netuid, 0), index, nested),
        event("SubtensorModule", "StakeTransferred", (payer, FEE_CK, FEE_HK, netuid, netuid, TAO),
              index, nested),
        event("System", "ExtrinsicSuccess" if success else "ExtrinsicFailed", {}, index, nested),
    ]


def find(events, index=INDEX):
    return find_fee_transfer(events, index, netuid=NETUID, fee_hotkey=FEE_HK, fee_coldkey=FEE_CK)


class TestPaymentEvents:
    def test_the_real_transfer_reads_as_its_alpha_not_its_tao(self):
        """StakeTransferred's last field is the TAO value; reading it as alpha
        would undercharge by the subnet's price."""
        found = find(transfer_events())
        assert (found.payer_coldkey, found.alpha_rao, found.tao_rao) == (PAYER, ALPHA, TAO)

    def test_both_event_shapes_read_the_same(self):
        assert find(transfer_events(nested=False)) == find(transfer_events())

    def test_a_move_before_the_transfer_is_not_counted(self):
        """The batch moves the alpha onto the fee hotkey first. That StakeAdded
        is still the miner's own stake and must not count as paid."""
        move = [
            event("SubtensorModule", "StakeRemoved", (PAYER, "5Other", TAO, ALPHA, NETUID, 0)),
            event("SubtensorModule", "StakeAdded", (PAYER, FEE_HK, TAO, ALPHA, NETUID, 0)),
            event("SubtensorModule", "StakeMoved", (PAYER, "5Other", NETUID, FEE_HK, NETUID, TAO)),
        ]
        found = find(move + transfer_events())
        assert found.alpha_rao == ALPHA and found.transfers == 1

    def test_a_failed_extrinsic_pays_nothing(self):
        with pytest.raises(PaymentError) as raised:
            find(transfer_events(success=False))
        assert raised.value.code == "extrinsic_failed"

    def test_only_the_named_extrinsic_counts(self):
        with pytest.raises(PaymentError) as raised:
            find(transfer_events(index=4), index=INDEX)
        assert raised.value.code == "no_such_extrinsic"

    def test_a_transfer_elsewhere_is_not_a_payment(self):
        with pytest.raises(PaymentError) as raised:
            find(transfer_events(netuid=NETUID + 1))
        assert raised.value.code == "no_fee_transfer"

    def test_staking_to_the_fee_hotkey_without_transferring_is_not_a_payment(self):
        """add_stake leaves the miner owning the alpha; only a transfer pays."""
        events = [
            event("SubtensorModule", "StakeAdded", (PAYER, FEE_HK, TAO, ALPHA, NETUID, 0)),
            event("System", "ExtrinsicSuccess", {}),
        ]
        with pytest.raises(PaymentError) as raised:
            find(events)
        assert raised.value.code == "no_fee_transfer"

    def test_several_transfers_in_one_extrinsic_add_up(self):
        events = transfer_events()[:-1] + transfer_events(alpha=5)[1:]
        assert find(events).alpha_rao == ALPHA + 5

    def test_transfers_from_two_coldkeys_are_refused(self):
        events = transfer_events()[:-1] + transfer_events(payer="5SomeoneElse")[1:]
        with pytest.raises(PaymentError) as raised:
            find(events)
        assert raised.value.code == "mixed_payers"

    def test_the_payer_must_own_the_hotkey_and_cover_the_fee(self):
        found = find(transfer_events())
        check_fee(found, payer_coldkey=PAYER, fee_alpha_rao=ALPHA)
        with pytest.raises(PaymentError, match="belongs to") as wrong:
            check_fee(found, payer_coldkey=FEE_CK, fee_alpha_rao=1)
        assert wrong.value.code == "wrong_payer"
        with pytest.raises(PaymentError) as short:
            check_fee(found, payer_coldkey=PAYER, fee_alpha_rao=ALPHA + 1)
        assert short.value.code == "underpaid"

    def test_an_event_with_named_attributes_keeps_their_order(self):
        named = event("SubtensorModule", "StakeAdded",
                      {"coldkey": FEE_CK, "hotkey": FEE_HK, "tao": 1, "alpha": 2, "netuid": 3})
        assert normalize_event(named).attributes == (FEE_CK, FEE_HK, 1, 2, 3)

    def test_payment_references_are_strict(self):
        good = {"block_number": 9634350, "block_hash": "0x" + "AB" * 32, "extrinsic_index": 11}
        ref = PaymentRef.from_dict(good)
        assert ref.block_hash == "0x" + "ab" * 32, "hashes are compared lowercase"
        for bad in ({**good, "block_hash": "ab" * 32}, {**good, "extrinsic_index": -1},
                    {**good, "block_number": True}, {**good, "extra": 1}):
            with pytest.raises(PaymentError):
                PaymentRef.from_dict(bad)


# ---------------------------------------------------------------------------
# protocol
# ---------------------------------------------------------------------------

class TestProtocol:
    def request(self) -> P.UploadRequest:
        return P.UploadRequest(
            round_id=3, architecture="tiny-v1", weights_sha256="ab" * 32, size_bytes=1024,
            payment=PaymentRef(9634350, "0x" + "cd" * 32, 11),
        )

    def test_an_upload_request_round_trips_through_its_body(self):
        request = self.request()
        assert P.UploadRequest.from_dict(P.parse_body(request.body())) == request

    def test_the_body_is_canonical(self):
        """The client hashes the bytes it sends and the server hashes the bytes it
        received; a serialiser that reordered keys would break every signature."""
        body = self.request().body()
        assert body == json.dumps(json.loads(body), sort_keys=True, separators=(",", ":")).encode()

    def test_requests_are_strict(self):
        good = self.request().to_dict()
        for bad in ({**good, "weights_sha256": "AB" * 32}, {**good, "size_bytes": 0},
                    {**good, "round_id": "3"}, {**good, "files": []},
                    {k: v for k, v in good.items() if k != "payment"}):
            with pytest.raises(P.ProtocolError):
                P.UploadRequest.from_dict(bad)

    def test_keys_are_scoped_to_round_and_hotkey(self):
        assert P.upload_key(7, "5Hot") == "uploads/000007/5Hot/model.safetensors"
        assert P.frozen_key(7, "5Hot") == "frozen/000007/5Hot/model.safetensors"
        assert P.upload_key(7, "5Hot") != P.frozen_key(7, "5Hot")

    def test_a_receipt_verifies_only_for_its_signer_and_body(self):
        pytest.importorskip("bittensor")
        from signet.common.chain import keypair_from_secret

        api = keypair_from_secret("//Signet-Test-API")
        body = {"format": P.RECEIPT_FORMAT, "round_id": 3, "hotkey": "5Hot",
                "status": P.ACCEPTED, "weights_sha256": "ab" * 32}
        signature = P.sign_receipt(body, api)
        assert P.verify_receipt(body, signature, api.ss58_address)
        assert not P.verify_receipt({**body, "status": P.REJECTED}, signature, api.ss58_address)
        other = keypair_from_secret("//Someone-Else")
        assert not P.verify_receipt(body, signature, other.ss58_address)
        assert not P.verify_receipt(body, "deadbeef", api.ss58_address)
