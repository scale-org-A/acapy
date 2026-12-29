"""Tests for DID document loading used by JSON-LD proofs."""

import asyncio
import concurrent.futures
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from pyld import jsonld

from acapy_agent.resolver.default.key import KeyDIDResolver
from acapy_agent.resolver.did_resolver import DIDResolver
from acapy_agent.resolver.tests import DOC
from acapy_agent.resolver.tests.test_did_resolver import MockResolver
from acapy_agent.utils.testing import create_test_profile
from acapy_agent.vc.ld_proofs import (
    CredentialIssuancePurpose,
    Ed25519Signature2018,
    WalletKeyPair,
    sign,
    verify,
)
from acapy_agent.vc.ld_proofs.document_loader import (
    DEFAULT_DOCUMENT_LOADER_TIMEOUT,
    DocumentLoader,
)
from acapy_agent.vc.ld_proofs.error import LinkedDataProofException
from acapy_agent.vc.ld_proofs.pyld_util import run_sync
from acapy_agent.vc.tests.document_loader import custom_document_loader
from acapy_agent.wallet.base import BaseWallet
from acapy_agent.wallet.key_type import ED25519


@pytest.mark.asyncio
async def test_versioned_verification_method_can_be_framed():
    """A versioned verification method id must match the historical document."""
    profile = await create_test_profile()
    mock = MockResolver(
        ["example"],
        DOC,
        supports_resolution_options=True,
    )
    profile.context.injector.bind_instance(DIDResolver, DIDResolver([mock]))
    loader = DocumentLoader(profile)

    verification_method = "did:example:1234abcd?versionId=1-abc#4"
    loaded = await loader.load_document(verification_method, {})

    assert mock.last_resolution_options == {"versionId": "1-abc"}
    assert loaded["documentUrl"] == verification_method
    assert loaded["document"]["verificationMethod"][0]["id"] == verification_method

    framed = await run_sync(
        jsonld.frame,
        verification_method,
        {
            "@context": "https://w3id.org/security/v2",
            "@embed": "@always",
            "id": verification_method,
        },
        options={"documentLoader": loader, "base": None},
    )
    assert framed["id"] == verification_method
    assert framed["type"] == "RsaVerificationKey2018"


@pytest.mark.asyncio
async def test_unversioned_did_url_keeps_plain_document_ids():
    profile = await create_test_profile()
    mock = MockResolver(["example"], DOC)
    profile.context.injector.bind_instance(DIDResolver, DIDResolver([mock]))
    loader = DocumentLoader(profile)

    loaded = await loader.load_document("did:example:1234abcd#4", {})

    assert loaded["documentUrl"] == "did:example:1234abcd"
    assert loaded["document"]["id"] == "did:example:1234abcd"
    assert loaded["document"]["verificationMethod"][0]["id"] == "did:example:1234abcd#4"


class _VersionedExampleResolver(MockResolver):
    """Return the historical document only when a version option is present."""

    def __init__(self, historical: dict, current: dict):
        super().__init__(
            ["example"],
            current,
            supports_resolution_options=True,
        )
        self.historical = historical
        self.current = current

    async def _resolve(self, profile, did, accept, *, resolution_options=None):
        self.last_resolution_options = resolution_options
        if resolution_options:
            return self.historical
        return self.current


def _example_document(did: str, key_id: str, public_key_base58: str) -> dict:
    verification_method = {
        "id": f"{did}#{key_id}",
        "type": "Ed25519VerificationKey2018",
        "controller": did,
        "publicKeyBase58": public_key_base58,
    }
    return {
        "@context": "https://www.w3.org/ns/did/v1",
        "id": did,
        "verificationMethod": [verification_method],
        "assertionMethod": [verification_method["id"]],
    }


@pytest.mark.asyncio
async def test_credential_signed_with_rotated_out_key_verifies():
    """A plain issuer still verifies when the proof names a rotated-out key version."""
    profile = await create_test_profile()
    did = "did:example:rotated"
    async with profile.session() as session:
        wallet = session.inject(BaseWallet)
        old_key = await wallet.create_signing_key(
            key_type=ED25519, seed="testseed000000000000000000000001"
        )
        new_key = await wallet.create_signing_key(
            key_type=ED25519, seed="testseed000000000000000000000002"
        )

    historical = _example_document(did, "key-1", old_key.verkey)
    current = _example_document(did, "key-2", new_key.verkey)
    profile.context.injector.bind_instance(
        DIDResolver, DIDResolver([_VersionedExampleResolver(historical, current)])
    )
    did_loader = DocumentLoader(profile)

    def loader(url: str, options: dict):
        if url.startswith("did:"):
            return did_loader(url, options)
        return custom_document_loader(url, options)

    verification_method = f"{did}?versionId=1#key-1"
    suite = Ed25519Signature2018(
        verification_method=verification_method,
        key_pair=WalletKeyPair(
            profile=profile,
            key_type=ED25519,
            public_key_base58=old_key.verkey,
        ),
    )
    credential = {
        "@context": [
            "https://www.w3.org/2018/credentials/v1",
            {
                "ex": "https://example.org/test#",
                "test": "ex:test",
            },
        ],
        "type": ["VerifiableCredential"],
        "issuer": did,
        "issuanceDate": "2020-01-01T00:00:00Z",
        "credentialSubject": {"id": "did:example:subject"},
    }
    signed = await sign(
        document=credential,
        suite=suite,
        purpose=CredentialIssuancePurpose(),
        document_loader=loader,
    )
    assert signed["proof"]["verificationMethod"] == verification_method
    assert signed["issuer"] == did

    verify_suite = Ed25519Signature2018(
        key_pair=WalletKeyPair(profile=profile, key_type=ED25519)
    )
    result = await verify(
        document=signed,
        suites=[verify_suite],
        purpose=CredentialIssuancePurpose(),
        document_loader=loader,
    )
    assert result.verified, result.errors

    wrong_issuer = dict(signed)
    wrong_issuer["issuer"] = "did:example:someone-else"
    rejected = await verify(
        document=wrong_issuer,
        suites=[verify_suite],
        purpose=CredentialIssuancePurpose(),
        document_loader=loader,
    )
    assert not rejected.verified


@pytest.fixture
async def profile():
    profile = await create_test_profile()
    profile.context.injector.bind_instance(DIDResolver, DIDResolver([KeyDIDResolver()]))
    yield profile


class TestDocumentLoader:
    async def test_http_fetch_is_async_and_yields(self, profile):
        """HTTP fetches should be async and yield control to the event loop."""
        loader = DocumentLoader(profile)

        background_ran = False

        async def mock_load_http(url, options):
            await asyncio.sleep(0)
            nonlocal background_ran
            return {
                "contentType": "application/ld+json",
                "contextUrl": None,
                "documentUrl": url,
                "document": {"background_ran": background_ran},
            }

        async def background():
            nonlocal background_ran
            background_ran = True

        loader._load_http_document = mock_load_http

        task = asyncio.create_task(background())
        result = await loader.load_document("https://example.com/context", {})
        await task

        assert result["documentUrl"] == "https://example.com/context"
        assert result["document"]["background_ran"] is True

    async def test_load_http_document_awaits_downloader(self, profile):
        """_load_http_document should await the async downloader."""
        loader = DocumentLoader(profile)

        with patch.object(
            loader,
            "requests_loader",
            new=AsyncMock(
                return_value={
                    "contentType": "application/ld+json",
                    "contextUrl": None,
                    "documentUrl": "https://example.com/context",
                    "document": {},
                }
            ),
        ) as mock_loader:
            result = await loader._load_http_document("https://example.com/context", {})

        mock_loader.assert_awaited_once_with("https://example.com/context", {})
        assert result["documentUrl"] == "https://example.com/context"

    async def test_did_fetch_is_async(self, profile):
        """DID documents should still be resolved asynchronously."""
        loader = DocumentLoader(profile)

        with patch.object(
            loader.resolver,
            "resolve",
            new=AsyncMock(return_value={"id": "did:key:z6MkqRY"}),
        ) as mock_resolve:
            result = await loader.load_document("did:key:z6MkqRY", {})

        mock_resolve.assert_awaited_once()
        assert result["documentUrl"] == "did:key:z6MkqRY"

    async def test_timeout_setting_is_read_from_profile(self, profile):
        profile.settings["document_loader.timeout"] = 5
        loader = DocumentLoader(profile)
        assert loader._timeout == 5

    async def test_default_timeout_is_used_when_not_configured(self, profile):
        loader = DocumentLoader(profile)
        assert loader._timeout == DEFAULT_DOCUMENT_LOADER_TIMEOUT

    async def test_call_passes_timeout_to_run_coroutine_threadsafe_result(self, profile):
        profile.settings["document_loader.timeout"] = 0.01
        loader = DocumentLoader(profile)
        loader._event_loop = MagicMock()
        loader._event_loop.is_running.return_value = True
        loader.load_document = MagicMock(return_value=MagicMock())

        mock_future = MagicMock()
        mock_future.result.side_effect = concurrent.futures.TimeoutError

        with patch(
            "acapy_agent.vc.ld_proofs.document_loader.asyncio.run_coroutine_threadsafe",
            return_value=mock_future,
        ):
            with pytest.raises(LinkedDataProofException):
                loader("did:key:z6MkqRY", {})

        mock_future.result.assert_called_once_with(timeout=0.01)
