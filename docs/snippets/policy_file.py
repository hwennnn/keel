"""Load the example policy file and show what it grants."""

from pathlib import Path

# region load
from keel import Policy

policy = Policy.from_file(Path(__file__).with_name("policy.json"))
print("spend cap:", policy.spend_cap, "account cap:", policy.account_cap)
print("tools:", sorted(policy.tools))
print("trial tools:", sorted(policy.tenant_tools["trial"]))
print("tenant caps:", dict(policy.tenant_caps))
# endregion
