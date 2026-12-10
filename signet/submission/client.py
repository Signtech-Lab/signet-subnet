"""A small client for the submission API.

Public reads are plain GETs. Anything that acts for a hotkey is signed with
``btauth/1`` by that hotkey and bound to the API's own hotkey as receiver, which
the client learns from ``/info`` (or is given, to pin it).
"""

from __future__ import annotations

import json
from typing import Any

from signet.common.http import USER_AGENT
from signet.submission import protocol as P

#: Where the subnet's API lives. Overridden by ``--api-url`` or SIGNET_API_URL.
DEFAULT_API_URL = "https://signtech.ai"

#: The hotkey that API signs with. A client of DEFAULT_API_URL given no hotkey
#: of its own pins this one, so receipts and decisions are checked against the
#: owner's key, never against whatever key the server it reached reports.
#: Overridden by ``--api-hotkey`` or SIGNET_API_HOTKEY.
DEFAULT_API_HOTKEY = "5HZ45995yADsdTEpCiFBZtaFdv3kEgSP4ytZGs9qXgfrbVm5"


#: The code of an ApiError raised when the API could not be reached at all
#: (connection refused, timeout, TLS failure): status 0, retryable.
UNREACHABLE = "unreachable"


class ApiError(RuntimeError):
    """The API refused a request, or could not be reached (``UNREACHABLE``).
    ``code`` is its machine-readable reason."""

    def __init__(self, status: int, code: str, detail: str):
        super().__init__(f"{code}: {detail}" if detail else code)
        self.status = status
        self.code = code
        self.detail = detail


class ApiClient:
    def __init__(
        self,
        base_url: str,
        *,
        signer: Any = None,
        api_hotkey: str | None = None,
        timeout: float = 60.0,
        transport: Any = None,
    ):
        import httpx

        self.base_url = base_url.rstrip("/")
        self.signer = signer
        if api_hotkey is None and self.base_url == DEFAULT_API_URL:
            api_hotkey = DEFAULT_API_HOTKEY
        self._api_hotkey = api_hotkey
        self._http = httpx.Client(
            base_url=self.base_url, timeout=timeout, transport=transport,
            headers={"User-Agent": USER_AGENT}, follow_redirects=False,
        )

    def close(self) -> None:
        self._http.close()

    def __enter__(self) -> ApiClient:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # -- plumbing ---------------------------------------------------------

    def _decode(self, response) -> Any:
        try:
            payload = response.json()
        except ValueError:
            payload = None
        if response.status_code >= 400:
            if isinstance(payload, dict):
                code = str(payload.get("error") or f"http_{response.status_code}")
                detail = payload.get("detail")
                detail = detail if isinstance(detail, str) else json.dumps(detail)
            else:
                code, detail = f"http_{response.status_code}", response.text[:300]
            raise ApiError(response.status_code, code, detail or "")
        if not isinstance(payload, dict):
            raise ApiError(response.status_code, "bad_response",
                           "the API did not return a JSON object")
        return payload

    def _send(self, method: str, path: str, **options) -> Any:
        import httpx

        try:
            response = self._http.request(method, path, **options)
        except httpx.HTTPError as exc:
            # A network failure is an answer like any other to the callers: they
            # retry or abstain on ApiError, and must never die of a timeout.
            raise ApiError(0, UNREACHABLE, f"{type(exc).__name__}: {exc}"[:300]) from None
        return self._decode(response)

    def _get(self, path: str) -> Any:
        return self._send("GET", path)

    @property
    def api_hotkey(self) -> str:
        if self._api_hotkey is None:
            self._api_hotkey = str(self.info()["api_hotkey"])
        return self._api_hotkey

    def _signed(self, method: str, path: str, body: bytes = b"") -> Any:
        if self.signer is None:
            raise RuntimeError("this request must be signed, and no hotkey was given")
        from signet.common.chain import sign_request

        headers = sign_request(
            self.signer, method=method, path=path, body=body, receiver=self.api_hotkey,
        )
        if body:
            headers["Content-Type"] = "application/json"
        return self._send(method, path, content=body, headers=headers)

    # -- public -----------------------------------------------------------

    def info(self) -> dict:
        info = self._get(P.PATH_INFO)
        if self._api_hotkey is not None and info.get("api_hotkey") != self._api_hotkey:
            raise ApiError(0, "api_hotkey_mismatch",
                           f"the API reports hotkey {info.get('api_hotkey')}, "
                           f"you pinned {self._api_hotkey}")
        return info

    def settings(self) -> dict:
        return self._get(P.PATH_SETTINGS)

    def round_settings(self, round_id: int) -> dict:
        return self._get(P.path_round_settings(round_id))

    def architecture(self, arch_id: str) -> dict:
        return self._get(P.path_architecture(arch_id))

    def round_current(self) -> dict:
        return self._get(P.PATH_ROUND_CURRENT)

    def rounds(self) -> dict:
        return self._get(P.PATH_RESULTS_ROUNDS)

    def winner_model(self, round_id: int) -> dict:
        return self._get(P.path_winner_model(round_id))

    # -- signed -----------------------------------------------------------

    def eligibility(self) -> dict:
        return self._signed("GET", P.PATH_ELIGIBILITY)

    def my_submission(self, round_id: int) -> dict:
        return self._signed("GET", P.path_my_submission(round_id))

    def request_upload(self, request: P.UploadRequest) -> dict:
        return self._signed("POST", P.PATH_UPLOADS, request.body())

    def complete(self, request: P.CompleteRequest) -> dict:
        return self._signed("POST", P.PATH_UPLOADS_COMPLETE, request.body())

    def post_settings(self, body: dict) -> dict:
        from signet.common.hashing import canonical_json

        return self._signed("POST", P.PATH_ADMIN_SETTINGS, canonical_json(body))
