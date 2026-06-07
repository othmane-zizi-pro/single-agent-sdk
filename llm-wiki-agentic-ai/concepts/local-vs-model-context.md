---
tags: [concept, core, state, privacy]
updated: 2026-06-03
---
# Local context vs model context

The SDK lets your runtime pass **local context** to tools via `RunContextWrapper`. That
context is for **application code only** — DB clients, the authenticated user, tenant
settings, the logger, feature flags. **The model never sees it** [SDK 32]. The model sees
only conversation history, instructions, retrieval, and tool results.

```python
@dataclass
class UserInfo:
    name: str
    uid: int

@function_tool
async def fetch_user_age(wrapper: RunContextWrapper[UserInfo]) -> str:
    return f"The user {wrapper.context.name} is 47 years old."

agent = Agent[UserInfo](name="Assistant", tools=[fetch_user_age])
```

## The boundary sentence [SDK 34]
> If the model needs to **reason over** it → model context. If only **code** needs it →
> local context.

"That one boundary prevents most of the privacy bugs and a fair number of debugging
nightmares." It also aligns with [Intro 50] / [DRL 153]: never give the model raw
credentials or authority it shouldn't hold; secrets are runtime config, not prompt text.

## Our use
`AdvisingContext` (student profile, loaded fixtures handles, logger, run id) rides in local
context. The model reasons about *which courses to discuss*; it never sees the raw profile —
tools read the profile and return only the facts needed ("you've completed INSY 661").
This is also our privacy story for the McGill student record.

Related: [[typed-tools]] · [[runner-and-state]] · [[guardrails]]
