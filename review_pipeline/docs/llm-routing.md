# LLM routing: a LiteLLM data plane and an MCP control plane

*Design proposal. Nothing in `infra/` has been changed — this describes what would change, what
it deletes, and what it costs.*

## The problem, stated concretely

`infra/clients.py` is 483 lines, of which **269 (56%) are vendor plumbing**:

| what | where | lines |
| --- | --- | ---: |
| `build_llm_client` | `clients.py:31-45` | 15 |
| `_VENDOR_PRESETS` + `_VENDOR_ALIASES` | `clients.py:58-92` | 35 |
| `resolve_vendor` | `clients.py:95-107` | 13 |
| `agent_sdk_target` | `clients.py:110-166` | 57 |
| `setup_analysis_client` | `clients.py:169-227` | 59 |
| `_apply_thinking` | `clients.py:245-257` | 13 |
| `_thinking_requested` | `clients.py:260-267` | 8 |
| `llm_chat` | `clients.py:270-338` | 69 |

All of it encodes knowledge that a routing library already has, and it encodes it at the wrong
granularity. Three symptoms:

1. **Adding a vendor is a code edit in three places.** A preset in `_VENDOR_PRESETS`, an alias in
   `_VENDOR_ALIASES`, and — if it reasons differently — a branch in `_apply_thinking`. The
   endpoint and model end up hard-coded (`"https://api.openai.com/v1"`, `"gpt-4o"` at
   `clients.py:75-76`), which is why `OPENAI_API_KEY` and `GPT4_MODEL` can sit in `config.py`
   unread while `--vendor gpt` sends the DeepSeek key to OpenAI.
2. **Reasoning is decided per *provider*, not per *model*.** `LLM_THINKING_PROVIDERS` says
   "deepseek supports thinking", so `_apply_thinking` sends
   `extra_body={"thinking": {"type": "enabled"}}` to every DeepSeek model. LiteLLM knows this at
   model granularity — verified on the installed 1.81.5:

   ```
   supports_reasoning("deepseek/deepseek-chat")      False
   supports_reasoning("deepseek/deepseek-reasoner")  True
   supports_reasoning("openai/gpt-5")                True
   ```

3. **There are two independent routing systems.** `LLM_*` routes the OpenAI-compatible stages;
   `SCORE_AGENT_*` separately routes Stage 9b's Claude Agent SDK over an Anthropic-compatible
   endpoint. They share no table, so a vendor added to one is invisible to the other.

## Where MCP fits, and where it does not

**MCP is not a completions transport.** It exposes tools, resources and prompts *to* a model; it
has no chat-completions primitive to route a call through. Putting pipeline LLM calls behind MCP
would add a hop, lose streaming and token accounting, and invert the direction of the protocol.
So MCP is deliberately kept off the request path.

What MCP is right for here is the **control plane**: the routing table is exactly the kind of
state an agent should be able to read and change. And the repo already runs an in-process MCP
server — `scorer.py:171-191` builds one per run to expose `submit_score` — so the pattern is
established rather than new.

```
       control plane (MCP)                    data plane (LiteLLM)
  ┌───────────────────────────┐        ┌──────────────────────────────┐
  │ list_vendors              │        │ LLMVendor.chat()             │
  │ describe_route(stage)     │ reads  │   → litellm.completion(...)  │
  │ add_vendor(...)           │ ─────► │                              │
  │ set_stage_route(...)      │ writes │ one OpenAI-shaped response   │
  │ check_vendor(alias)       │        │ for every vendor             │
  └───────────────────────────┘        └──────────────────────────────┘
              ▲                                      ▲
     Claude Code / an agent                 every pipeline stage
                          └──── vendors.yaml ────┘
                            (one table, one truth)
```

## One table, one place to add a vendor

`review_pipeline/infra/vendors.yaml` — the only file touched when a vendor is added. The
`model_list` shape is LiteLLM's own (verified against `litellm.types.router.Deployment` /
`LiteLLM_Params`), so the same file drives the SDK router *and* the proxy if it is ever run.

```yaml
model_list:
  - model_name: deepseek                       # the alias stages and env vars refer to
    litellm_params:
      model: deepseek/deepseek-v4-pro          # provider is part of the model string
      api_key: os.environ/DEEPSEEK_API_KEY
      rpm: 500
  - model_name: deepseek-reasoner
    litellm_params: {model: deepseek/deepseek-reasoner, api_key: os.environ/DEEPSEEK_API_KEY}
  - model_name: gpt
    litellm_params: {model: openai/gpt-5, api_key: os.environ/OPENAI_API_KEY}
  - model_name: claude
    litellm_params: {model: anthropic/claude-sonnet-4-6, api_key: os.environ/ANTHROPIC_API_KEY}
  - model_name: kimi
    litellm_params: {model: moonshot/kimi-k3, api_key: os.environ/MOONSHOT_API_KEY}
  - model_name: local                          # vLLM / Ollama / LM Studio
    litellm_params:
      model: hosted_vllm/Qwen/Qwen3-32B
      api_base: http://localhost:8000/v1
      api_key: none

router_settings:
  num_retries: 3
  timeout: 600
  fallbacks: [{gpt: [deepseek]}]               # a vendor outage degrades instead of failing

stage_routes:                                  # our key, read by routing.py — not by litellm
  default: deepseek
  review: deepseek-reasoner                    # the stage that benefits from reasoning
  score: claude
```

Adding a vendor is now **one YAML entry and zero Python**. The endpoint is data, and the provider
lives inside the model string, so `LLM_PROVIDER` has nothing left to do.

## `infra/routing.py` — the whole data plane

```python
"""Vendor aliases → LiteLLM parameters. The only module that knows a vendor exists."""
from __future__ import annotations

import functools
import os
from pathlib import Path

import yaml

TABLE = Path(__file__).parent / "vendors.yaml"


@functools.lru_cache(maxsize=1)
def table() -> dict:
    """The routing table with ``os.environ/NAME`` indirections resolved."""
    raw = yaml.safe_load(TABLE.read_text())
    for entry in raw["model_list"]:
        entry["litellm_params"] = {k: _deref(v) for k, v in entry["litellm_params"].items()}
    return raw


def _deref(value):
    if isinstance(value, str) and value.startswith("os.environ/"):
        return os.getenv(value.split("/", 1)[1], "")
    return value


def params_for(alias: str) -> dict:
    """The ``litellm_params`` for one alias. Raises on an unknown name, so a typo fails loudly."""
    for entry in table()["model_list"]:
        if entry["model_name"] == alias:
            return dict(entry["litellm_params"])
    known = ", ".join(e["model_name"] for e in table()["model_list"])
    raise ValueError(f"Unknown vendor {alias!r}. vendors.yaml declares: {known}.")


def route_for(stage: str) -> str:
    """Which alias a stage uses. Env beats the table, per-stage beats global."""
    routes = table().get("stage_routes", {})
    return (
        os.getenv(f"LLM_{stage.upper()}_VENDOR")
        or os.getenv("LLM_VENDOR")
        or routes.get(stage)
        or routes.get("default", "deepseek")
    )
```

That is the entire replacement for `_VENDOR_PRESETS`, `_VENDOR_ALIASES`, `resolve_vendor`,
`build_llm_client` and the `LLM_<STAGE>_{PROVIDER,API_KEY,BASE_URL,MODEL}` fan-out.

## `LLMVendor` keeps its shape, loses its body

**The call sites do not change at all.** Every stage already goes through
`ctx.vendor("review").chat(...)` (`base.py:53`), and `litellm.completion` returns an
OpenAI-shaped `ModelResponse` — `response.choices[0].message.tool_calls` still works, so
`get_tool_call()` and all six stages are untouched. The blast radius is inside `clients.py`.

```python
@dataclass(frozen=True)
class LLMVendor:
    """One routed LLM target, named by its alias in vendors.yaml."""

    alias: str

    @classmethod
    def for_stage(cls, stage: str) -> "LLMVendor":
        return cls(routing.route_for(stage))

    @property
    def params(self) -> dict:
        return routing.params_for(self.alias)

    @property
    def model(self) -> str:
        return self.params["model"]

    def describe(self) -> str:
        """Unchanged signature — experiments/ record this in every run.json."""
        return f"{self.alias}:{self.model}"

    def chat(self, system, user, max_tokens, tools=None, tool_choice="auto",
             thinking=True, max_retries=3):
        import litellm  # deferred: 1.6s to import, and --help must stay instant

        litellm.drop_params = True   # an unsupported param is dropped, not raised
        call = dict(
            **self.params,
            messages=[{"role": "system", "content": system},
                      {"role": "user", "content": user}],
            max_tokens=max_tokens,
            num_retries=self.params.pop("num_retries", 3),
            **({"tools": tools, "tool_choice": tool_choice} if tools else {}),
            **self._reasoning(thinking),
        )
        return _with_tool_call_retry(call, tools, max_retries)

    def _reasoning(self, thinking: bool) -> dict:
        """Ask for reasoning only where the *model* — not the provider — supports it."""
        import litellm

        mode = os.getenv("LLM_THINKING", "auto").strip().lower()
        if not thinking or mode == "off":
            return {}
        if mode == "on" or litellm.supports_reasoning(model=self.model):
            return {"reasoning_effort": os.getenv("LLM_REASONING_EFFORT", "medium")}
        return {}
```

`_with_tool_call_retry` keeps the one piece of `llm_chat` that is *pipeline* logic rather than
vendor logic: retrying when a model answers without calling the tool it was given
(`clients.py:320-338`). Transport retries move to LiteLLM's `num_retries`; the two are different
failures and both are worth keeping.

### What the reasoning rewrite actually buys

| today | with LiteLLM |
| --- | --- |
| `LLM_THINKING_PROVIDERS={deepseek,openai}`, hand-maintained | `litellm.supports_reasoning(model=…)`, per model |
| `_apply_thinking` branches on `provider == "deepseek"` | `reasoning_effort` normalized to each vendor's dialect |
| a new vendor either errors on the param or silently ignores it | `drop_params=True` drops what the model does not accept |
| `reasoning_effort="medium"` hard-coded (`clients.py:254`) | `LLM_REASONING_EFFORT`, per stage if wanted |

## The MCP control plane

`review_pipeline/infra/mcp_server.py`, on the official `mcp` SDK (1.25.0, already installed):

```python
"""Read and change the LLM routing table from an agent."""
from mcp.server.fastmcp import FastMCP

from review_pipeline.infra import routing

mcp = FastMCP("review-routing")


@mcp.resource("routing://table")
def routing_table() -> str:
    """Every vendor and every stage route, with credentials redacted."""
    ...


@mcp.tool()
def describe_route(stage: str) -> dict:
    """What stage `stage` will actually call: alias, model, endpoint, reasoning."""
    alias = routing.route_for(stage)
    params = routing.params_for(alias) | {"api_key": "…"}
    return {"stage": stage, "alias": alias, **params,
            "reasoning": LLMVendor(alias)._reasoning(True)}


@mcp.tool()
def add_vendor(alias: str, model: str, api_key_env: str, api_base: str | None = None) -> dict:
    """Append a vendor to vendors.yaml. Refuses to overwrite an existing alias."""


@mcp.tool()
def set_stage_route(stage: str, alias: str) -> dict:
    """Point one stage at a different vendor, persisted to vendors.yaml."""


@mcp.tool()
def check_vendor(alias: str) -> dict:
    """One 1-token completion: does this alias authenticate and answer? Costs ~nothing."""
```

Two ways to run it, both already precedented in this repo:

- **stdio server registered in `.mcp.json`**, so Claude Code can inspect and edit routing during a
  session — "which model wrote run `cr-22`?", "route the review stage at the local vLLM and
  re-run one paper".
- **in-process via `create_sdk_mcp_server`**, the same call `scorer.py:191` already makes, so
  Stage 9b's dimension agents could report the route they ran on into their own provenance.

The control plane is worth building *because* the data plane is one table: `add_vendor` is a
YAML append, not a code generator.

## Optional: the proxy, and why it is the real prize

`litellm --config review_pipeline/infra/vendors.yaml --port 4000` serves the same table as an HTTP
backend. The installed package has both interfaces (`litellm/anthropic_interface/`,
`litellm.anthropic_messages`, and `/v1/messages` in the proxy), which is what makes this
interesting here:

**one proxy speaks both transports the project uses.**

- pipeline stages → `POST /v1/chat/completions`
- Stage 9b's Claude Agent SDK → `ANTHROPIC_BASE_URL=http://localhost:4000`, `POST /v1/messages`

That collapses `agent_sdk_target` (57 lines, plus `SCORE_AGENT_BASE_URL`, `SCORE_AGENT_API_KEY`,
`DEEPSEEK_AGENT_MODEL` and the hard-coded `/anthropic` suffix) into pointing one env var at the
proxy. It also fixes a limitation stated in `CLAUDE.md`: `SCORE_MAX_BUDGET_USD` is *"only enforced
on the Anthropic vendor, since the CLI needs model pricing"*. The proxy carries its own pricing
table — `deepseek/deepseek-v4-pro` is in `litellm.model_cost`, verified — so per-key budgets,
rate limits, response caching across a batch, and one request log for provenance apply to **every**
vendor, not just Anthropic.

Cost: one more process to run, and results now depend on a service being up. Reasonable staging is
SDK-only first, proxy when Stage 9b spend or cross-paper caching justifies it.

## What gets deleted

| deleted | replaced by |
| --- | --- |
| `build_llm_client`, `_VENDOR_PRESETS`, `_VENDOR_ALIASES`, `resolve_vendor` | `routing.params_for` |
| `_apply_thinking`, `_thinking_requested` | `litellm.supports_reasoning` + `drop_params` |
| most of `llm_chat` | `litellm.completion` + the tool-call retry |
| most of `agent_sdk_target` | the proxy, or one preset row |
| `config.LLM_PROVIDER`, `LLM_THINKING_PROVIDERS`, `LLM_{API_KEY,BASE_URL,MODEL}`, `LLM_<STAGE>_*` ×5, `KIMI_*`, `GPT4_MODEL`, `OPENAI_API_KEY` | `vendors.yaml` + `LLM_VENDOR` / `LLM_<STAGE>_VENDOR` |

Roughly **269 lines out of `clients.py` and ~40 out of `config.py`**, for ~120 lines of
`routing.py` + ~90 of `mcp_server.py`.

## Costs and risks, stated plainly

- **`import litellm` costs 1.57s** — almost exactly the tokenizer import just removed from
  `config.py`. It must be imported *inside* `chat()`, not at module scope, or the cleanup is
  undone. Same pattern as the PDF backend in `modules/shared/pdf2md.py`.
- **LiteLLM is a large, fast-moving dependency.** Pin it (`litellm==1.81.5`) and treat a bump as
  a change that needs a smoke run, not a lockfile detail.
- **`drop_params=True` silently drops** what a model does not accept. That is the point, but it
  should log at debug so a silently-dropped `reasoning_effort` is discoverable.
- **Cached results are not invalidated by a routing change.** `StageCache` keys on paper + stage,
  not on model, so switching a stage's vendor and re-running reuses the old vendor's output
  unless `--force-rerun` is passed. Worth adding the alias to the cache key in the same change.
- **Provenance must not regress.** `experiments/` records `vendor.describe()` in every `run.json`;
  keeping that method (and its format) is what keeps old runs comparable to new ones.

## Migration, in four independently shippable steps

1. **`routing.py` + `vendors.yaml`, nothing wired.** Add both, plus a test that every alias
   resolves and every `stage_routes` target exists. No behaviour change.
2. **`LLMVendor.chat` moves to `litellm.completion`.** Call sites untouched; `describe()` keeps its
   format. Verify one paper end-to-end against a cached run — same stages, same shapes.
3. **Delete the dead plumbing** — presets, aliases, `_apply_thinking`, `build_llm_client` — and
   collapse the `LLM_*` block in `config.py` to `LLM_VENDOR` / `LLM_<STAGE>_VENDOR`.
4. **`mcp_server.py`**, registered in `.mcp.json`. The proxy is a separate decision, taken when
   Stage 9b budget enforcement or batch caching is worth a second process.
