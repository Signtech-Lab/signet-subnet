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
    find_fee_burn,
    normalize_event,
)
from signet.submission.rounds import genesis_start, parse_genesis, round_at, round_by_id
from signet.submission.safetensors import (
    DTYPE_SIZES,
    MAX_HEADER_BYTES,
    SafetensorsError,
    parse_layout,
    read_layout,
)
from signet.submission.settings import (
    DEFAULTS,
    EVAL_DEFAULTS,
    FIELD_HELP,
    NOTICE_SECONDS,
    SCORING_DEFAULTS,
    SETTINGS_FORMAT,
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
        "architectures": ["tiny-v1"],
        "allowed_dtypes": ["F32", "F16", "BF16"],
        "max_model_bytes": 1 << 30,
        "max_parameters": 10_000,
        "eval_time_limit_seconds": 3600,
        "payment_max_age_seconds": 7200,
        "upload_credential_ttl_seconds": 6 * 3600,
        "complete_grace_seconds": 1800,
    }
    doc.update({k: v for k, v in DEFAULTS.items() if k not in doc})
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

    @pytest.mark.parametrize("raw", [
        # An integer too long for int() (ValueError in json), deep nesting
        # (RecursionError), and a dtype that is not even hashable (TypeError).
        b'{"a":{"dtype":"F32","shape":[' + b"1" * 5000 + b'],"data_offsets":[0,4]}}',
        b'{"a":' + b"[" * 100_000 + b"]" * 100_000 + b"}",
        b'{"a":{"dtype":[],"shape":[1],"data_offsets":[0,4]}}',
    ], ids=["huge-int", "deep-nesting", "list-dtype"])
    def test_hostile_json_is_a_bad_header_not_a_crash(self, raw):
        with pytest.raises(SafetensorsError):
            parse(safetensors_bytes(header_override=raw) + bytes(16))

    def test_a_string_that_is_not_unicode_is_refused(self):
        # json accepts a lone surrogate escape; the reference loader does not.
        raw = b'{"__metadata__":{"format":"\\ud800"},"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}'
        with pytest.raises(SafetensorsError, match="Unicode"):
            parse(safetensors_bytes(header_override=raw) + bytes(4))

    def test_metadata_is_bounded(self):
        parse(safetensors_bytes(metadata={"format": "pt"}))
        with pytest.raises(SafetensorsError, match="metadata"):
            parse(safetensors_bytes(metadata={"x": "y" * 5000}))

    def test_fp8_is_not_an_allowed_dtype(self):
        from signet.submission.safetensors import FLOAT_DTYPES

        assert {"F64", "F32", "F16", "BF16"} == FLOAT_DTYPES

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
    def test_scoring_fields_are_settings_with_bounds(self):
        settings = SubmissionSettings.from_dict(settings_doc(burn_rate=0.25, tie_epsilon=0))
        assert settings.burn_rate == 0.25 and settings.tie_epsilon == 0.0
        assert settings.scoring()["burn_rate"] == 0.25
        for bad in ({"burn_rate": 1.5}, {"burn_rate": True}, {"burn_rate": float("nan")},
                    {"max_translation_bytes": 10}, {"score_weight_metricx": "0.7"}):
            with pytest.raises(SettingsError):
                SubmissionSettings.from_dict(settings_doc(**bad))
        assert set(FIELD_HELP) == set(SubmissionSettings.__dataclass_fields__)

    def test_a_version_stored_before_scoring_settings_reads_with_the_defaults(self):
        old = {k: v for k, v in settings_doc().items() if k not in DEFAULTS
               or k == "eval_time_limit_seconds"}
        old.update(fee_hotkey=FEE_HK, fee_coldkey=FEE_CK)
        settings = SubmissionSettings.from_dict({"format": "signet-settings/1", **old})
        assert settings.burn_rate == SCORING_DEFAULTS["burn_rate"]
        assert settings.to_dict()["format"] == SETTINGS_FORMAT
        assert "fee_hotkey" not in settings.to_dict()
        with pytest.raises(SettingsError, match="format"):
            SubmissionSettings.from_dict({"format": "signet-settings/1", **settings_doc()})

    def test_a_transfer_era_version_drops_its_fee_account_and_defaults_the_rest(self):
        """/2 paid the fee to an owner account; the fee is burned now, and every
        field added since reads at its default."""
        doc = {k: v for k, v in settings_doc().items() if k not in EVAL_DEFAULTS
               and k not in ("grounding_distractors", "burn_uid", "metricx_files_sha256")}
        doc.update(format="signet-settings/2", fee_hotkey=FEE_HK, fee_coldkey=FEE_CK)
        settings = SubmissionSettings.from_dict(doc)
        assert settings.grounding_distractors == SCORING_DEFAULTS["grounding_distractors"]
        assert settings.eval_data_delay_seconds == EVAL_DEFAULTS["eval_data_delay_seconds"]
        assert settings.metricx_files_sha256 == SCORING_DEFAULTS["metricx_files_sha256"]
        assert set(settings.to_dict()) == set(DEFAULTS) | {"format", "submissions_open",
                                                           "fee_alpha_rao", "architectures",
                                                           "allowed_dtypes", "max_model_bytes",
                                                           "max_parameters",
                                                           "payment_max_age_seconds",
                                                           "upload_credential_ttl_seconds",
                                                           "complete_grace_seconds"}

    def test_the_current_format_names_every_field_and_no_fee_account(self):
        doc = settings_doc()
        del doc["grounding_distractors"]
        with pytest.raises(SettingsError, match="missing fields"):
            SubmissionSettings.from_dict(doc)
        with pytest.raises(SettingsError, match=r"unknown fields \['fee_hotkey'\]"):
            SubmissionSettings.from_dict(settings_doc(fee_hotkey=FEE_HK))
        with pytest.raises(SettingsError):
            SubmissionSettings.from_dict(settings_doc(grounding_distractors=11))

    def test_a_complete_document_parses_and_round_trips(self):
        settings = SubmissionSettings.from_dict(settings_doc())
        assert SubmissionSettings.from_dict(settings.to_dict()) == settings
        assert settings.fee_alpha == 2.0
        assert set(FIELD_HELP) == set(SubmissionSettings.__dataclass_fields__)

    def test_scoring_and_evaluation_data_views(self):
        settings = SubmissionSettings.from_dict(settings_doc(eval_void_after_seconds=7200))
        assert set(settings.scoring()) == set(SCORING_DEFAULTS)
        assert set(settings.evaluation_data()) == set(EVAL_DEFAULTS)
        assert settings.evaluation_data()["eval_void_after_seconds"] == 7200

    def test_missing_and_unknown_fields_are_named(self):
        doc = settings_doc()
        del doc["max_parameters"]
        doc["max_paramters"] = 1
        with pytest.raises(SettingsError, match=r"missing fields \['max_parameters'\].*unknown"):
            SubmissionSettings.from_dict(doc)

    def test_the_translation_limit_can_be_raised_as_far_as_metricx_has_room(self):
        from signet.submission.settings import check_scoring, metricx_room

        assert (metricx_room(384), metricx_room(512), metricx_room(1013)) == (592, 784, 1536)
        roomy = SubmissionSettings.from_dict(settings_doc(max_translation_bytes=1013))
        assert roomy.max_translation_bytes == 1013              # fits the default 1536 tokens
        with pytest.raises(SettingsError, match="metricx_max_input_tokens of at least 1537"):
            SubmissionSettings.from_dict(settings_doc(max_translation_bytes=1014))
        with pytest.raises(SettingsError, match="metricx_max_input_tokens of at least"):
            check_scoring({**SubmissionSettings.from_dict(settings_doc()).scoring(),
                           "max_translation_bytes": 1500})
        longest = SubmissionSettings.from_dict(settings_doc(max_translation_bytes=2048,
                                                            metricx_max_input_tokens=3088))
        assert check_scoring(longest.scoring())["max_translation_bytes"] == 2048
        with pytest.raises(SettingsError, match="outside"):
            SubmissionSettings.from_dict(settings_doc(max_translation_bytes=2049,
                                                      metricx_max_input_tokens=4096))

    def test_the_model_reads_two_minutes_of_video(self):
        from signet.model.config import FPS, MAX_FRAMES

        assert MAX_FRAMES / FPS == 120.0

    def test_bounds_and_types_are_enforced(self):
        pins = {"model.safetensors": "ab" * 32}
        for change in (
            {"fee_alpha_rao": 0},
            {"fee_alpha_rao": True},
            {"max_model_bytes": 10},
            {"upload_credential_ttl_seconds": 8 * 86400},
            {"allowed_dtypes": ["I8"]},
            {"allowed_dtypes": []},
            {"architectures": ["tiny-v1", "tiny-v1"]},
            {"submissions_open": "yes"},
            {"eval_require_commitment": 1},
            {"unicode_version": "15"},
            {"metricx_checkpoint": "not a repo"},
            {"metricx_files_sha256": {"config.json": "ab" * 32}},
            {"metricx_files_sha256": {**pins, "../x": "ab" * 32}},
            {"metricx_files_sha256": {"model.safetensors": "AB" * 32}},
            {"eval_void_after_seconds": 0},
            {"eval_prepare_lead_seconds": 86400},
            {"max_abs_weight": 0.5},
            {"burn_uid": -1},
            {"chrf_beta": 0},
        ):
            with pytest.raises(SettingsError):
                SubmissionSettings.from_dict(settings_doc(**change))
        settings = SubmissionSettings.from_dict(settings_doc(metricx_files_sha256=pins))
        assert settings.metricx_files_sha256 == pins

    def test_fields_that_depend_on_each_other_are_checked_together(self):
        with pytest.raises(SettingsError, match="complete_grace_seconds="):
            SubmissionSettings.from_dict(settings_doc(complete_grace_seconds=6 * 3600))
        with pytest.raises(SettingsError):
            SubmissionSettings.from_dict(settings_doc(gate_min_ratio=3.0, gate_max_ratio=2.0))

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

    def test_a_date_genesis_opens_round_one_at_midnight_utc(self):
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

    def test_a_genesis_can_be_any_minute_and_every_round_keeps_its_time_of_day(self):
        genesis = datetime(2027, 1, 1, 14, 30, tzinfo=timezone.utc)
        assert round_by_id(genesis, 1).opens_at == genesis
        third = round_by_id(genesis, 3)
        assert (third.opens_at, third.closes_at) == (datetime(2027, 1, 3, 14, 30, tzinfo=timezone.utc),
                                                     datetime(2027, 1, 4, 14, 30, tzinfo=timezone.utc))
        assert round_at(genesis, genesis - timedelta(microseconds=1)) is None
        assert round_at(genesis, genesis).id == 1
        assert round_at(genesis, datetime(2027, 1, 3, 14, 29, tzinfo=timezone.utc)).id == 2
        assert round_at(genesis, datetime(2027, 1, 3, 14, 30, tzinfo=timezone.utc)).id == 3

    def test_a_genesis_in_another_timezone_is_the_same_instant(self):
        here = datetime(2027, 1, 1, 23, 0, tzinfo=timezone(timedelta(hours=9)))
        assert genesis_start(here) == datetime(2027, 1, 1, 14, 0, tzinfo=timezone.utc)
        assert round_by_id(here, 2).opens_at == datetime(2027, 1, 2, 14, 0, tzinfo=timezone.utc)

    def test_a_bare_date_is_midnight_utc(self):
        assert genesis_start(self.GENESIS) == datetime(2027, 1, 1, tzinfo=timezone.utc)
        assert parse_genesis("2027-01-01") == datetime(2027, 1, 1, tzinfo=timezone.utc)

    @pytest.mark.parametrize("text", ["2027-01-01T14:30Z", "2027-01-01T14:30:00Z",
                                      "2027-01-01T14:30:00+00:00", "2027-01-01T23:30:00+09:00",
                                      "2027-01-01 14:30", " 2027-01-01T14:30Z "])
    def test_a_genesis_is_read_from_text(self, text):
        assert parse_genesis(text) == datetime(2027, 1, 1, 14, 30, tzinfo=timezone.utc)

    @pytest.mark.parametrize("text", ["2027-01-01T14:30:05Z", "2027-01-01T14:30:00.5Z",
                                      "tomorrow", "2027-13-01", ""])
    def test_a_genesis_off_the_minute_or_unreadable_is_refused(self, text):
        with pytest.raises(ValueError):
            parse_genesis(text)

    def test_a_naive_genesis_datetime_is_refused(self):
        with pytest.raises(ValueError):
            round_by_id(datetime(2027, 1, 1, 14, 0), 1)


# ---------------------------------------------------------------------------
# payments
# ---------------------------------------------------------------------------

#: Accounts and amounts from a real finney extrinsic (block 9,634,350,
#: extrinsic 11, subnet 93), reused for the burn events below.
PAYER = "5DkwvmX3HT35CqbUdQBmrHQkkMSTmZtPMjifoehBsKgtVkD9"
FEE_CK = "5HEQxtx6v1NK9WW51N1XXsadZMoBRxsDbRSuScT5K6ChibnM"
FEE_HK = "5DAoDtMxVqtMu2Nd5E7QhPEGXDMgrySvE1b3rRT5ARDhfNNK"
MINER_HK = "5DAoDtMxVqtMu2Nd5E7QhPEGXDMgrySvE1b3rRT5ARDhfNNK"
ALPHA, TAO, NETUID, INDEX = 3_924_230_769, 55_622_355, 93, 11


def event(module, name, attributes, index=INDEX, nested=True):
    if nested:
        return {"extrinsic_idx": index,
                "event": {"module_id": module, "event_id": name, "attributes": attributes}}
    return {"phase": {"ApplyExtrinsic": index}, "module_id": module, "event_id": name,
            "attributes": attributes}


def burn_events(*, payer=PAYER, alpha=ALPHA, netuid=NETUID, index=INDEX, nested=True,
                success=True):
    """``burn_alpha`` as the runtime reports it: AlphaBurned(coldkey, hotkey,
    amount, subnet_id) inside the extrinsic's events."""
    return [
        event("Balances", "Withdraw", {"who": payer, "amount": 1}, index, nested),
        event("SubtensorModule", "AlphaBurned", (payer, MINER_HK, alpha, netuid), index, nested),
        event("System", "ExtrinsicSuccess" if success else "ExtrinsicFailed", {}, index, nested),
    ]


def find(events, index=INDEX):
    return find_fee_burn(events, index, netuid=NETUID)


class TestPaymentEvents:
    def test_a_burn_reads_as_its_payer_and_amount(self):
        found = find(burn_events())
        assert (found.payer_coldkey, found.alpha_rao, found.burns) == (PAYER, ALPHA, 1)

    def test_both_event_shapes_read_the_same(self):
        assert find(burn_events(nested=False)) == find(burn_events())

    def test_named_attributes_read_in_declaration_order(self):
        named = [event("SubtensorModule", "AlphaBurned",
                       {"coldkey": PAYER, "hotkey": MINER_HK, "amount": ALPHA,
                        "subnet_id": NETUID}),
                 event("System", "ExtrinsicSuccess", {})]
        assert find(named).alpha_rao == ALPHA

    def test_a_failed_extrinsic_pays_nothing(self):
        with pytest.raises(PaymentError) as raised:
            find(burn_events(success=False))
        assert raised.value.code == "extrinsic_failed"

    def test_only_the_named_extrinsic_counts(self):
        with pytest.raises(PaymentError) as raised:
            find(burn_events(index=4), index=INDEX)
        assert raised.value.code == "no_such_extrinsic"

    def test_a_burn_on_another_subnet_is_not_a_payment(self):
        with pytest.raises(PaymentError) as raised:
            find(burn_events(netuid=NETUID + 1))
        assert raised.value.code == "no_fee_burn"

    def test_moving_transferring_or_recycling_is_not_a_burn(self):
        """Stake that moved, changed owner or went back to the subnet's issuance
        was not burned: only AlphaBurned pays."""
        events = [
            event("SubtensorModule", "StakeAdded", (FEE_CK, FEE_HK, TAO, ALPHA, NETUID, 0)),
            event("SubtensorModule", "StakeTransferred", (PAYER, FEE_CK, FEE_HK, NETUID, NETUID,
                                                          TAO)),
            event("SubtensorModule", "AlphaRecycled", (PAYER, MINER_HK, ALPHA, NETUID)),
            event("System", "ExtrinsicSuccess", {}),
        ]
        with pytest.raises(PaymentError) as raised:
            find(events)
        assert raised.value.code == "no_fee_burn"

    def test_several_burns_in_one_extrinsic_add_up(self):
        events = burn_events()[:-1] + burn_events(alpha=5)[1:]
        assert find(events).alpha_rao == ALPHA + 5

    def test_burns_from_two_coldkeys_are_refused(self):
        events = burn_events()[:-1] + burn_events(payer="5SomeoneElse")[1:]
        with pytest.raises(PaymentError) as raised:
            find(events)
        assert raised.value.code == "mixed_payers"

    def test_the_payer_must_own_the_hotkey_and_cover_the_fee(self):
        found = find(burn_events())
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
