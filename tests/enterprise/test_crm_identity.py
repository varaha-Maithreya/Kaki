"""CrmAgentClient: the caller as JWT attributes next to the integration principal."""
import jwt
import pytest

from enterprise.crm.client import CrmAgentClient, clean_attributes

SECRET = "bridge-secret-at-least-32-bytes-long-xxxxxxxx"


def claims(client):
    token = client._headers()["Authorization"].split()[1]
    return jwt.decode(token, SECRET, algorithms=["HS256"], audience="crm-agent", issuer="crm-app")


def test_without_attributes_the_token_is_what_it_always_was(monkeypatch):
    monkeypatch.delenv("CRM_ATTRIBUTES_CLAIM", raising=False)
    c = claims(CrmAgentClient(secret=SECRET, user_id="kaki-web", name="Kaki"))
    assert c["sub"] == "kaki-web" and c["name"] == "Kaki" and c["email"] == "kaki@local"
    assert set(c) == {"iss", "aud", "iat", "nbf", "exp", "sub", "email", "name"}


def test_attributes_ride_in_their_own_claim_and_the_name_is_configurable(monkeypatch):
    monkeypatch.delenv("CRM_ATTRIBUTES_CLAIM", raising=False)
    attrs = {"channel": "kaki", "contact_email": "a@b.co"}
    c = claims(CrmAgentClient(secret=SECRET, user_id="kaki-bridge", attributes=attrs))
    assert c["sub"] == "kaki-bridge" and c["attributes"] == attrs
    monkeypatch.setenv("CRM_ATTRIBUTES_CLAIM", "ctx")
    c = claims(CrmAgentClient(secret=SECRET, attributes=attrs))
    assert c["ctx"] == attrs and "attributes" not in c
    assert claims(CrmAgentClient(secret=SECRET, attributes=attrs, attributes_claim="who"))["who"] == attrs


@pytest.mark.parametrize("claim", ["sub", "aud", "iss", "exp", "email", "name", "nbf", "iat"])
def test_the_attribute_claim_cannot_overwrite_a_registered_or_principal_claim(claim):
    with pytest.raises(ValueError):
        CrmAgentClient(secret=SECRET, attributes={"a": "b"}, attributes_claim=claim)


def test_attributes_are_cleaned_to_the_shape_eve_expects():
    from enterprise.crm.client import clean_attributes
    out = clean_attributes({"a": "x", "b": ["y", "", None], "c": "", "d": None, "e": "tab\there\nnewline" + "z" * 400,
                            "f": 5, "g": ["one", "two"]})
    assert out["a"] == "x" and out["b"] == "y" and "c" not in out and "d" not in out
    assert "\n" not in out["e"] and "\t" not in out["e"] and len(out["e"]) <= 200
    assert out["f"] == "5" and out["g"] == ["one", "two"]


def test_caller_attributes_carry_only_what_the_integrator_gave(people_env):
    from enterprise.crm.identity import caller_attributes
    p = people_env.people.resolve(contact={"customer_id": "C-9", "email": "x@y.io", "phone": "+14155550123",
                                           "name": "Priya"})
    assert caller_attributes(p) == {"channel": "kaki", "contact_ref": p.id, "contact_id": "C-9",
                                    "contact_email": "x@y.io", "contact_phone": "+14155550123",
                                    "contact_name": "Priya"}
    bare = people_env.people.resolve(contact={"email": "bob@example.com"})
    assert caller_attributes(bare) == {"channel": "kaki", "contact_ref": bare.id, "contact_email": "bob@example.com"}


def test_crm_provider_is_a_whole_brain_that_never_claims_tools():
    from core import llm
    from core.llm import LLMConfig
    assert llm.is_whole_brain("crm") and "crm" not in llm.CHAT_PROVIDERS
    assert not llm.supports_tools(LLMConfig(provider="crm"))
