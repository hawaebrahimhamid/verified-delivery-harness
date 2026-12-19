import math

import pytest

from app.policies.release import (
    ReleaseValidationError,
    validate_change_factory_response,
    validate_change_release_payload,
    validate_factory_release_response,
    validate_internal_release_payload,
    validate_mark_build_complete_payload,
    validate_order_product_consistency,
    validate_release_payload,
)


def _valid_release(**overrides):
    data = {
        "product_id": "prod-001",
        "version": "1.0.0",
        "repo_url": "https://git.example.com/org/prod-001",
        "commit_sha": "a1b2c3d",
        "image_digest": f"sha256:{'a1b2c3d4' * 8}",
    }
    data.update(overrides)
    return data


def test_validate_release_payload_accepts_minimal_and_full_payload():
    minimal = _valid_release()
    cleaned_minimal = validate_release_payload(minimal)
    assert cleaned_minimal == minimal
    assert cleaned_minimal is not minimal

    full = _valid_release(
        commit_sha="0123456789abcdef" * 4,
        image_digest=f"sha256:{'ABCDEF0123456789' * 4}",
        webhook_url="https://harness.example.com/webhooks/prod-001",
        endpoints={"api": "https://prod.example.com/api"},
        notes="Deployed cleanly.",
    )
    cleaned_full = validate_release_payload(full)
    assert cleaned_full == full
    # Detached copy check
    full["endpoints"]["api"] = "https://mutated.example.com"
    assert cleaned_full["endpoints"]["api"] == "https://prod.example.com/api"


def test_validate_release_payload_preserves_optional_field_omission():
    with_nones = _valid_release(webhook_url=None, endpoints=None, notes=None)
    cleaned = validate_release_payload(with_nones)
    assert set(cleaned.keys()) == {
        "product_id",
        "version",
        "repo_url",
        "commit_sha",
        "image_digest",
    }


@pytest.mark.parametrize(
    "missing_key",
    ["product_id", "version", "repo_url", "commit_sha", "image_digest"],
)
def test_validate_release_payload_rejects_missing_required_keys(missing_key):
    payload = _valid_release()
    del payload[missing_key]
    with pytest.raises(ReleaseValidationError):
        validate_release_payload(payload)


def test_validate_release_payload_rejects_unexpected_keys():
    payload = _valid_release(extra_field="unexpected")
    with pytest.raises(ReleaseValidationError):
        validate_release_payload(payload)


def test_validate_release_payload_rejects_order_and_product_mismatch():
    payload = _valid_release(product_id="prod-001")
    order = {"order_id": "order-001", "product_id": "prod-999"}

    with pytest.raises(ReleaseValidationError):
        validate_order_product_consistency("order-001", payload, order=order)

    with pytest.raises(ReleaseValidationError):
        validate_release_payload(
            payload,
            order_id="order-001",
            order=order,
        )

    with pytest.raises(ReleaseValidationError):
        validate_release_payload(payload, expected_product_id="prod-999")

    with pytest.raises(ReleaseValidationError):
        validate_order_product_consistency(
            "order-002",
            payload,
            order={"order_id": "order-001", "product_id": "prod-001"},
        )


@pytest.mark.parametrize(
    "bad_sha",
    [None, "", "   ", "123456", "a" * 65, "g123456", "a1b2c3_", 1234567],
)
def test_validate_release_payload_rejects_invalid_commit_sha(bad_sha):
    with pytest.raises(ReleaseValidationError):
        validate_release_payload(_valid_release(commit_sha=bad_sha))


@pytest.mark.parametrize(
    "bad_digest",
    [
        None,
        "",
        "   ",
        "deadbeef",
        "sha256:deadbeef",
        f"sha512:{'a' * 64}",
        f"SHA256:{'a' * 64}",
        'a' * 64,
        f"sha256:{'a' * 63}",
        f"sha256:{'a' * 65}",
        f"sha256:{'z' * 64}",
    ],
)
def test_validate_release_payload_rejects_invalid_image_digest(bad_digest):
    with pytest.raises(ReleaseValidationError):
        validate_release_payload(_valid_release(image_digest=bad_digest))


@pytest.mark.parametrize(
    "bad_url",
    [
        None,
        "",
        "   ",
        "ftp://example.com/repo",
        "/relative/path",
        "https://",
        "https://bad host/path",
        "https://user:pass@example.com/repo",
        "https://example.com/repo\n",
        " https://example.com/repo ",
    ],
)
def test_validate_release_payload_rejects_invalid_repo_and_webhook_urls(
    bad_url,
):
    with pytest.raises(ReleaseValidationError):
        validate_release_payload(_valid_release(repo_url=bad_url))

    if bad_url is not None:
        with pytest.raises(ReleaseValidationError):
            validate_release_payload(_valid_release(webhook_url=bad_url))


@pytest.mark.parametrize(
    "bad_endpoints",
    [
        "https://prod.example.com",
        123,
        {"timeout": math.nan},
        {"timeout": math.inf},
        {"fn": object()},
    ],
)
def test_validate_release_payload_rejects_invalid_or_non_json_values(
    bad_endpoints,
):
    with pytest.raises(ReleaseValidationError):
        validate_release_payload(_valid_release(endpoints=bad_endpoints))


@pytest.mark.parametrize(
    "secret_patch",
    [
        {"factory_token": "ftok"},
        {"app_token": "atok"},
        {"webhook_secret": "wsec"},
        {"inbound_secret": "isec"},
        {"model_gateway": "gw"},
        {"endpoints": {"auth": {"api_key": "k"}}},
        {"endpoints": [{"nested": {"oauth_client_secret": "sec"}}]},
    ],
)
def test_validate_release_payload_rejects_forbidden_secret_keys(secret_patch):
    with pytest.raises(ReleaseValidationError):
        validate_release_payload(_valid_release(**secret_patch))


def test_validate_factory_release_response_valid_and_invalid_cases():
    valid = {
        "order_id": "order-001",
        "product_id": "prod-001",
        "version": "1.0.0",
        "seq": 5,
        "repeat": False,
    }
    validated = validate_factory_release_response(
        valid,
        expected_order_id="order-001",
        expected_product_id="prod-001",
        expected_version="1.0.0",
    )
    assert validated == valid

    for bad_seq in (True, False, None, "5", 5.0):
        bad = dict(valid, seq=bad_seq)
        with pytest.raises(ReleaseValidationError):
            validate_factory_release_response(
                bad,
                expected_order_id="order-001",
                expected_product_id="prod-001",
                expected_version="1.0.0",
            )

    for bad_repeat in (None, 0, 1, "false"):
        bad = dict(valid, repeat=bad_repeat)
        with pytest.raises(ReleaseValidationError):
            validate_factory_release_response(
                bad,
                expected_order_id="order-001",
                expected_product_id="prod-001",
                expected_version="1.0.0",
            )

    for key, wrong in (
        ("order_id", "order-other"),
        ("product_id", "prod-other"),
        ("version", "2.0.0"),
    ):
        bad = dict(valid, **{key: wrong})
        with pytest.raises(ReleaseValidationError):
            validate_factory_release_response(
                bad,
                expected_order_id="order-001",
                expected_product_id="prod-001",
                expected_version="1.0.0",
            )


def test_validate_change_release_payload_accepts_minimal_and_full_payload():
    minimal = {
        "product_id": "prod-001",
        "version": "2.0.0",
        "commit_sha": "abcdef12",
    }
    cleaned = validate_change_release_payload(
        minimal,
        expected_product_id="prod-001",
        order_id="order-chg-1",
        parent_live_version="1.0.0",
    )
    assert cleaned == minimal
    assert cleaned is not minimal

    without_commit = {
        "product_id": "prod-001",
        "version": "2.0.0",
    }
    cleaned_no_commit = validate_change_release_payload(
        without_commit,
        expected_product_id="prod-001",
        order_id="order-chg-1",
        parent_live_version="1.0.0",
    )
    assert cleaned_no_commit == without_commit

    version_only_outbound = validate_change_release_payload(
        {"version": "2.0.0"},
        parent_live_version="1.0.0",
        require_product_id=False,
    )
    assert version_only_outbound == {"version": "2.0.0"}

    full = {
        **minimal,
        "repo_url": "https://git.example.com/org/prod-001",
        "image_digest": f"sha256:{'b2c3d4e5' * 8}",
        "webhook_url": "https://hooks.example.com/prod-001",
        "endpoints": {"api": "https://api.example.com/v2"},
        "notes": "Added export endpoint",
    }
    cleaned_full = validate_change_release_payload(
        full,
        expected_product_id="prod-001",
        order_id="order-chg-1",
        parent_live_version="1.0.0",
    )
    assert cleaned_full == full


def test_validate_change_release_payload_rejects_same_version_or_secrets_or_bad_fields():
    base = {
        "product_id": "prod-001",
        "version": "1.0.0",
        "commit_sha": "abcdef12",
    }
    with pytest.raises(ReleaseValidationError):
        validate_change_release_payload(
            base,
            parent_live_version="1.0.0",
        )

    with pytest.raises(ReleaseValidationError):
        validate_change_release_payload(
            {
                "product_id": "prod-001",
                "version": "2.0.0",
                "commit_sha": "not-hex",
            }
        )

    with pytest.raises(ReleaseValidationError):
        validate_change_release_payload(
            {
                "product_id": "prod-001",
                "version": "2.0.0",
                "commit_sha": "abcdef12",
                "endpoints": {"api_key": "secret"},
            }
        )


def test_validate_change_factory_response_requires_official_contract_and_rejects_failures():
    valid = {
        "order_id": "order-chg-1",
        "version": "2.0.0",
        "seq": 9,
    }
    validated = validate_change_factory_response(
        valid,
        expected_order_id="order-chg-1",
        expected_version="2.0.0",
    )
    assert validated == valid

    # Also accepts optional repeat boolean without requiring it
    with_repeat = {**valid, "repeat": True}
    assert (
        validate_change_factory_response(
            with_repeat,
            expected_order_id="order-chg-1",
            expected_version="2.0.0",
        )
        == with_repeat
    )

    for bad_seq in (True, False, None, "9", 9.0):
        with pytest.raises(ReleaseValidationError):
            validate_change_factory_response(
                {**valid, "seq": bad_seq},
                expected_order_id="order-chg-1",
                expected_version="2.0.0",
            )

    for bad_key, bad_val in (
        ("order_id", "order-other"),
        ("order_id", ""),
        ("version", "1.0.0"),
        ("version", " "),
        ("repeat", "yes"),
    ):
        with pytest.raises(ReleaseValidationError):
            validate_change_factory_response(
                {**valid, bad_key: bad_val},
                expected_order_id="order-chg-1",
                expected_version="2.0.0",
            )

    for failure_fields in (
        {"ok": False},
        {"accepted": False},
        {"error": "change rejected"},
        {"status": "rejected"},
        {"status": "failed"},
    ):
        with pytest.raises(ReleaseValidationError):
            validate_change_factory_response(
                {**valid, **failure_fields},
                expected_order_id="order-chg-1",
                expected_version="2.0.0",
            )


def test_validate_mark_build_complete_payload_version_only_and_individual_optionals():
    # Official Week 2 contract: version only, without fabricating optional fields.
    version_only = validate_mark_build_complete_payload(
        {"version": "1.0.0"},
        expected_product_id="prod-001",
        order_id="order-001",
        order={"order_id": "order-001", "product_id": "prod-001"},
    )
    assert version_only == {"version": "1.0.0"}

    # Optional None values are omitted rather than invented or kept.
    stripped = validate_mark_build_complete_payload(
        {
            "version": "1.0.0",
            "product_id": None,
            "repo_url": None,
            "commit_sha": None,
            "image_digest": None,
            "webhook_url": None,
            "endpoints": None,
            "notes": None,
        }
    )
    assert stripped == {"version": "1.0.0"}

    # Each optional field works individually when supplied cleanly.
    optional_cases = [
        ("product_id", "prod-001"),
        ("repo_url", "https://git.example.com/org/prod-001"),
        ("commit_sha", "a1b2c3d"),
        ("image_digest", f"sha256:{'a1b2c3d4' * 8}"),
        ("webhook_url", "https://harness.example.com/webhooks/order-001"),
        ("endpoints", {"api": "https://prod.example.com/api"}),
        ("notes", "Local verified delivery."),
    ]
    for key, val in optional_cases:
        cleaned = validate_mark_build_complete_payload(
            {"version": "1.0.0", key: val},
            expected_product_id="prod-001",
            order_id="order-001",
            order={"order_id": "order-001", "product_id": "prod-001"},
        )
        assert cleaned == {"version": "1.0.0", key: val}


@pytest.mark.parametrize(
    "bad_patch",
    [
        {"product_id": ""},
        {"product_id": "prod-wrong"},
        {"repo_url": "ftp://example.com/repo"},
        {"commit_sha": "not-hex"},
        {"image_digest": "sha256:short"},
        {"webhook_url": "/relative"},
        {"endpoints": "not-mapping-or-list"},
        {"notes": 123},
        {"unexpected_key": "value"},
        {"endpoints": {"api_key": "secret"}},
    ],
)
def test_validate_mark_build_complete_payload_rejects_malformed_optionals(bad_patch):
    payload = {"version": "1.0.0", **bad_patch}
    with pytest.raises(ReleaseValidationError):
        validate_mark_build_complete_payload(
            payload,
            expected_product_id="prod-001",
            order_id="order-001",
            order={"order_id": "order-001", "product_id": "prod-001"},
        )


def test_validate_internal_release_payload_requires_product_and_version_only():
    with pytest.raises(ReleaseValidationError):
        validate_internal_release_payload({"version": "1.0.0"})

    minimal_internal = validate_internal_release_payload(
        {"product_id": "prod-001", "version": "1.0.0"},
        expected_product_id="prod-001",
        order_id="order-001",
        order={"order_id": "order-001", "product_id": "prod-001"},
    )
    assert minimal_internal == {"product_id": "prod-001", "version": "1.0.0"}

    with_sha = validate_internal_release_payload(
        {"product_id": "prod-001", "version": "1.0.0", "commit_sha": "a1b2c3d"}
    )
    assert with_sha == {
        "product_id": "prod-001",
        "version": "1.0.0",
        "commit_sha": "a1b2c3d",
    }
