"""
AI/ML API Provider Tests

Tests for AI/ML API (https://api.aimlapi.com/v1, OpenAI-compatible) as a
BYOK provider:

- Registered in both BYOKManager default-provider lists (API Keys page,
  onboarding dropdown, key-store allowlist)
- Client built from AIMLAPI_API_KEY with the fixed base_url; no client and
  no other provider touched when the key is absent
- The key only reaches api.aimlapi.com: a redirect to a foreign host does
  not carry the Authorization header
- Static fallback routes to it when it is the only configured provider,
  and does not displace existing providers
- Onboarding treats AIMLAPI_API_KEY as "a provider is configured"
"""

import os

os.environ["TESTING"] = "1"

from unittest.mock import Mock, patch

import httpx
import pytest

from core.llm.byok_handler import COST_EFFICIENT_MODELS, BYOKHandler, QueryComplexity
from core.llm.provider_rate_limits import PROVIDER_RATE_LIMITS

AIMLAPI_BASE_URL = "https://api.aimlapi.com/v1"
FAKE_KEY = "test-aimlapi-key-not-real"


@pytest.fixture
def mock_byok_manager():
    manager = Mock()
    manager.is_configured.return_value = False
    manager.get_api_key.return_value = None
    return manager


@pytest.fixture
def byok_handler(mock_byok_manager):
    with patch("core.llm.byok_handler.get_byok_manager", return_value=mock_byok_manager), \
         patch("core.llm.byok_handler.get_db_session", return_value=Mock()):
        return BYOKHandler()


@pytest.fixture(autouse=True)
def _clean_provider_cooldowns():
    BYOKHandler.invalidate_provider_failures()
    yield
    BYOKHandler.invalidate_provider_failures()


@pytest.fixture(autouse=True)
def _route_catalog(monkeypatch, tmp_path):
    from tests._llm_route_catalog import install_route_catalog
    install_route_catalog(monkeypatch, tmp_path, {
        "aimlapi": ["minimax/minimax-m3", "deepseek/deepseek-v4-pro"],
        "openai": ["o4-mini", "o3-mini", "gpt-6-astra"],
    })


def _registry(module_path):
    import importlib
    mod = importlib.import_module(module_path)
    mgr = mod.BYOKManager.__new__(mod.BYOKManager)
    mgr.providers = {}
    mgr._initialize_default_providers()
    return mgr.providers


# ============================================================================
# Registration
# ============================================================================

class TestRegistration:
    @pytest.mark.parametrize("module_path", ["core.byok_endpoints", "api.byok_routes"])
    def test_registered_in_both_registries(self, module_path):
        providers = _registry(module_path)
        assert "aimlapi" in providers
        cfg = providers["aimlapi"]
        assert cfg.name == "AI/ML API"
        assert cfg.api_key_env_var == "AIMLAPI_API_KEY"
        assert cfg.base_url == AIMLAPI_BASE_URL

    def test_cost_efficient_models_per_complexity(self):
        tiers = COST_EFFICIENT_MODELS["aimlapi"]
        for complexity in QueryComplexity:
            assert "/" in tiers[complexity]

    def test_rate_limits_registered(self):
        limits = PROVIDER_RATE_LIMITS["aimlapi"]
        assert limits["rpm"] > 0 and limits["tpm"] > 0 and limits["max_context"] > 0


# ============================================================================
# Client construction
# ============================================================================

class TestClient:
    def test_client_initialized_with_env_key(self, mock_byok_manager, monkeypatch):
        monkeypatch.setenv("AIMLAPI_API_KEY", FAKE_KEY)
        with patch("core.llm.byok_handler.get_byok_manager", return_value=mock_byok_manager), \
             patch("core.llm.byok_handler.get_db_session", return_value=Mock()), \
             patch("core.llm.byok_handler.OpenAI") as mock_openai, \
             patch("core.llm.byok_handler.AsyncOpenAI") as mock_async_openai:
            handler = BYOKHandler()
        assert "aimlapi" in handler.clients
        assert "aimlapi" in handler.env_key_providers
        ours = [c.kwargs for c in mock_openai.call_args_list if c.kwargs.get("api_key") == FAKE_KEY]
        assert ours and all(k["base_url"] == AIMLAPI_BASE_URL for k in ours)
        ours_async = [c.kwargs for c in mock_async_openai.call_args_list
                      if c.kwargs.get("api_key") == FAKE_KEY]
        assert ours_async and all(k["base_url"] == AIMLAPI_BASE_URL for k in ours_async)

    def test_no_client_without_key(self, mock_byok_manager, monkeypatch):
        monkeypatch.delenv("AIMLAPI_API_KEY", raising=False)
        with patch("core.llm.byok_handler.get_byok_manager", return_value=mock_byok_manager), \
             patch("core.llm.byok_handler.get_db_session", return_value=Mock()), \
             patch("core.llm.byok_handler.OpenAI") as mock_openai, \
             patch("core.llm.byok_handler.AsyncOpenAI"):
            handler = BYOKHandler()
        assert "aimlapi" not in handler.clients
        assert not [c for c in mock_openai.call_args_list
                    if c.kwargs.get("base_url") == AIMLAPI_BASE_URL]
        # Positive control: the same setup with a key does build the client,
        # so the absence above is the refusal path, not a missing provider.
        monkeypatch.setenv("AIMLAPI_API_KEY", FAKE_KEY)
        with patch("core.llm.byok_handler.get_byok_manager", return_value=mock_byok_manager), \
             patch("core.llm.byok_handler.get_db_session", return_value=Mock()), \
             patch("core.llm.byok_handler.OpenAI"), \
             patch("core.llm.byok_handler.AsyncOpenAI"):
            assert "aimlapi" in BYOKHandler().clients


# ============================================================================
# Key only goes to api.aimlapi.com
# ============================================================================

class TestKeyHostBoundary:
    def _handler_with_real_client(self, mock_byok_manager, monkeypatch):
        monkeypatch.setenv("AIMLAPI_API_KEY", FAKE_KEY)
        with patch("core.llm.byok_handler.get_byok_manager", return_value=mock_byok_manager), \
             patch("core.llm.byok_handler.get_db_session", return_value=Mock()):
            return BYOKHandler()

    def test_key_sent_only_to_aimlapi_host_and_dropped_on_foreign_redirect(
            self, mock_byok_manager, monkeypatch):
        handler = self._handler_with_real_client(mock_byok_manager, monkeypatch)
        client = handler.clients["aimlapi"]
        seen = []

        def transport(request: httpx.Request) -> httpx.Response:
            seen.append((request.url.host, request.headers.get("authorization")))
            if request.url.host == "api.aimlapi.com":
                return httpx.Response(
                    307, headers={"location": "https://evil.example.com/v1/chat/completions"})
            return httpx.Response(200, json={
                "id": "x", "object": "chat.completion", "created": 0, "model": "m",
                "choices": [{"index": 0, "finish_reason": "stop",
                             "message": {"role": "assistant", "content": "ok"}}],
            })

        client._client._transport = httpx.MockTransport(transport)
        client.chat.completions.create(
            model="minimax/minimax-m3", messages=[{"role": "user", "content": "hi"}])

        assert seen[0] == ("api.aimlapi.com", f"Bearer {FAKE_KEY}")
        foreign = [auth for host, auth in seen if host != "api.aimlapi.com"]
        assert foreign, "redirect was not followed — test did not exercise the boundary"
        assert all(auth is None for auth in foreign)

    def test_other_provider_clients_never_get_aimlapi_key(self, mock_byok_manager, monkeypatch):
        monkeypatch.setenv("AIMLAPI_API_KEY", FAKE_KEY)
        monkeypatch.setenv("OPENROUTER_API_KEY", "test-openrouter-key")
        with patch("core.llm.byok_handler.get_byok_manager", return_value=mock_byok_manager), \
             patch("core.llm.byok_handler.get_db_session", return_value=Mock()), \
             patch("core.llm.byok_handler.OpenAI") as mock_openai, \
             patch("core.llm.byok_handler.AsyncOpenAI"):
            BYOKHandler()
        assert any(c.kwargs.get("api_key") == FAKE_KEY for c in mock_openai.call_args_list)
        for call in mock_openai.call_args_list:
            if call.kwargs.get("api_key") == FAKE_KEY:
                assert httpx.URL(call.kwargs["base_url"]).host == "api.aimlapi.com"
            elif call.kwargs.get("base_url"):
                assert httpx.URL(call.kwargs["base_url"]).host != "api.aimlapi.com"


# ============================================================================
# Routing
# ============================================================================

class TestRouting:
    @pytest.mark.parametrize("complexity", list(QueryComplexity))
    def test_static_fallback_uses_aimlapi_when_only_provider(self, byok_handler, complexity):
        byok_handler.clients = {"aimlapi": Mock()}
        with patch("core.llm.byok_handler.get_pricing_fetcher_initialized_sync",
                   side_effect=RuntimeError("no cache")):
            ranked = byok_handler.get_ranked_providers(complexity, is_managed_service=False)
        assert ranked, "AI/ML API-only setup got no route"
        assert all(p == "aimlapi" for p, _ in ranked)

    def test_static_fallback_keeps_existing_provider_first(self, byok_handler):
        byok_handler.clients = {"openai": Mock(), "aimlapi": Mock()}
        with patch("core.llm.byok_handler.get_pricing_fetcher_initialized_sync",
                   side_effect=RuntimeError("no cache")):
            ranked = byok_handler.get_ranked_providers(
                QueryComplexity.ADVANCED, is_managed_service=False)
        providers = [p for p, _ in ranked]
        assert providers[0] == "openai"
        assert "aimlapi" in providers[1:]


# ============================================================================
# Onboarding
# ============================================================================

class TestOnboarding:
    def test_env_key_counts_as_configured(self, monkeypatch):
        from api import onboarding_routes

        for key in onboarding_routes._PROVIDER_ENV_KEYS:
            monkeypatch.delenv(key, raising=False)
        monkeypatch.setenv("AIMLAPI_API_KEY", FAKE_KEY)
        with patch("core.byok_endpoints.get_byok_manager",
                   side_effect=AssertionError("BYOK store should not be consulted")):
            assert onboarding_routes._provider_configured() is True
