## python_v0.1.87 (2026-12-04)

### BREAKING CHANGE

- The A2A adapter now uses a2a-sdk 1.x.
The a2a types in the public API are the 1.x protobuf ones: A2AAgent's agent_card, the a2a fields of
A2AServerMetadata, A2AAgentOutput.event and A2AAgentUpdateEvent.value (now a StreamResponse instead
of a (task, update) tuple). A2AServerMetadata.queue_manager is ignored. The agent card is no longer
served at /.well-known/agent.json (use /.well-known/agent-card.json). Trajectory text contents are
sent as text parts. Set enable_v0_3_compat=False to serve the 1.0 protocol only.
- The AgentStack integration has been removed.
Removed Python modules: beeai_framework.adapters.agentstack (AgentStackAgent, AgentStackServer,
AgentStackChatModel, AgentstackEmbeddingModel, AgentStackVectorStore, AgentStackContext, ...) and
the deprecated beeai_framework.adapters.beeai_platform aliases. Removed extras: [agentstack],
[beeai-platform] (and the agentstack-sdk dependency). Removed backend provider: "agentstack"
(aliases "agent-stack"), so ChatModel.from_name("agentstack:...") no longer resolves.
Removed TypeScript module: beeai-framework/adapters/agentstack (AgentStackAgent).
Migration: expose agents with A2AServer (beeai_framework.adapters.a2a, install
'beeai-framework[a2a]') instead of AgentStackServer, and consume remote agents with A2AAgent
(Python and TypeScript) or ACPAgent instead of AgentStackAgent. Use a regular backend provider
(e.g. OpenAI-compatible) instead of the AgentStack LLM/embedding proxies.

### Bug Fixes

- **adapters**: make DeepSeek tool calling work in thinking mode (#2071)
- **backend**: read OLLAMA_BASE_URL in the Python Ollama models (#2057)
- **internals**: accept look-around in JSON Schema patterns (#2064)
- **internals**: accept boolean JSON Schema subschemas (#2065)
- **internals**: keep required nullable JSON Schema properties required (#2040)
- **internals**: let optional anyOf/oneOf properties be omitted (#2067)
- **tools**: allow extra keys when additionalProperties is an empty schema (#2080)
- **tools**: mark referenced OpenAPI parameters as required (#2044)
- **langchain**: batch embed_documents like aembed_documents (#2077)
- **adapters**: flatten assistant content parts in OpenAI chat completions server (#2047)
- **adapters**: keep tool progress out of the Responses conversation memory (#2052)
- **backend**: replace withdrawn watsonx default chat model (#2076)
- **memory**: keep tool calls with their results in Python SlidingMemory (#2041)
- **middleware**: reset StreamToolCallMiddleware state per model call (#2078)
- **agents**: keep requirements after a text reply that is not a final answer (#2054)
- **agents**: count only consecutive identical tool calls as a strike in Python (#2050)
- **agents**: drop earlier tool results when a parallel call is a cycle (#2066)
- **agents**: honor zero total retries (#2046)
- **tools**: ignore trailing slash in code interpreter URL (#2073)
- **tools**: keep an explicit zero retry factor (#2039)
- **tools**: read and write files as UTF-8 in LocalFileBackend (#2069)
- **middleware**: scope StreamToolCallMiddleware to the run it is bound to (#2029)
- **backend**: key the ChatModel cache on the response_format schema (#2031)
- **internals**: stop HTML-escaping values in Python PromptTemplate (#2033)
- **agents**: match cloned tools in requirements that target a tool instance (#2035)
- **emitter**: skip listeners removed earlier in the same dispatch (#2022)
- **internals**: keep the id and role when cloning a message (#2024)
- **adapters**: replace the retired Groq default model in Python (#2036)
- **tools**: recover MCP tools after server restarts (#2000)
- **adapters**: apply model-level parameters in TransformersChatModel (#1999)
- **tools**: support self-referencing component schemas in OpenAPITool (#2012)
- **agents**: keep the whole final tool exchange in memory after parallel calls (#1952)
- **adapters**: avoid forced tool_choice for Claude on Bedrock and Vertex AI (#1998)
- **tools**: resolve a referenced request body in OpenAPITool (#2008)
- **tools**: keep OpenAPI parameter descriptions in OpenAPITool input schema (#2006)
- **backend**: emit singleton enums for Gemini guided tool names (#2015)
- **adapters**: keep the stop sequences set on the wrapped LangChain model (#2016)
- **tools**: return GrepTool matches when ripgrep cannot read some paths (#2004)
- **tools**: default OpenMeteoTool end_date to start_date (#2002)
- **tools**: skip directories when listing local Python files (#2018)
- **adapters**: avoid forced tool_choice on Claude models that reject it (#1979)
- **adapters**: don't send the implicit temperature=0 to Claude models without sampling params (#1991)
- **adapters**: use the model-level stop_sequences in LangChainChatModel when a call sets none (#1980)
- **internals**: alias JSON Schema properties Pydantic can't use as field names (#1953)
- **tools**: raise ToolError when OpenAPITool gets a non-2xx response (#1951)
- **adapters**: strip trailing slash from the watsonx Orchestrate instance_url (#1961)
- **adapters**: read AZURE_API_HEADERS in the Azure OpenAI chat model (#1960)
- **internals**: preserve constraints on anyOf branches (#1958)
- **memory**: 跳过空消息批次的摘要请求 (#1976)
- **memory**: 完整删除从当前历史筛选出的消息 (#1977)
- **tools**: apply Path Item parameters in OpenAPITool (#1966)
- **internals**: support self-referencing JSON schemas (#1970)
- **python**: honor OLLAMA_API_HEADERS in OllamaEmbeddingModel (#1926)
- **langchain**: read model_id from the wrapped model's model attribute (#1928)
- **internals**: honor timeout in run_sync (#1892)
- **internals**: preserve abort dispatch during listener cleanup (#1894)
- **tools**: exclude injected context from inferred input schema (#1895)
- **adapters**: show the tool input in default confirmation prompts (#1932)
- **agents**: keep plain-text final answers that contain braces (#1935)
- **serializer**: serialize tuples as JSON arrays (#1937)
- **agents**: rebind ConditionalRequirement to replaced tools (#1938)
- **ollama**: strip trailing slash from base URL before appending /v1 (#1919)
- **langchain**: report finish_reason from OpenAI and Anthropic response metadata (#1920)
- **memory**: evict a tool call together with its results in SlidingMemory (#1917)
- **adapters**: accept replayed output_text items in the Responses server (#1918)
- **python**: don't send the implicit temperature=0 to Claude on Bedrock and Vertex AI next to top_p or reasoning_effort (#1921)
- **internals**: apply JSON Schema keywords only to the types they constrain (#1933)
- **memory**: count tool calls and tool results in TokenMemory (#1900)
- **memory**: preserve sliding history when eviction fails (#1911)

### Features

- **infra**: support Python 3.14 (#1842)
- **adapters**: migrate the A2A adapter to a2a-sdk 1.x (#1927)
- **adapters**: add NVIDIA NIM chat provider (#1908)
- **tools**: support MCP Python SDK 2.x (#1828)
- **adapters**: remove the AgentStack integration (#1870)

## python_v0.1.86 (2026-11-02)

### BREAKING CHANGE

- `beeai-framework[transformers]` (and `[all]`) no longer installs torch, peft or
outlines. Users of TransformersChatModel must install them separately, e.g. the PyTorch build for
their hardware followed by `pip install "beeai-framework[transformers]" peft outlines`.

### Bug Fixes

- **adapters**: report cached token usage in the LangChain chat adapter (#1906)
- **internals**: accept any value for a JSON Schema property without a type (#1903)
- **memory**: include tool calls and results in the SummarizeMemory prompt (#1902)
- **tools**: keep MCP image and audio payloads out of the model text (#1901)
- **deps**: install torch, peft and outlines with the transformers extra (#1905)
- **tools**: route OpenAPITool parameters by their location (#1885)
- **deps**: install llama-index-core with the all extra (#1897)
- **tools**: send OpenAPITool JSON request bodies as JSON (#1882)
- **adapters**: keep chat model options when cloning LiteLLM and LangChain models (#1890)
- **internals**: keep falsy defaults in JSONSchemaModel (#1883)
- **python**: keep a whitespace-only last line buffered in LinePrefixParser (#1884)
- **python**: don't send the implicit temperature=0 to Anthropic next to top_p or reasoning_effort (#1878)
- **tools**: omit unset optional query parameters in OpenAPITool (#1873)
- **internals**: treat a JSON Schema type list as a union (#1872)
- **adapters**: price cached prompt tokens at the cache rate (#1874)
- **adapters**: parse OpenAI chat messages by their role (#1868)
- **emitter**: forward descendant run events to parent contexts (#1867)
- **tools**: preserve false and zero JSON results (#1866)
- **adapters**: support OpenAI permission round trips (#1743)
- **internals**: release abort signal listeners when runs finish (#1844)
- **adapters**: replace retired default models in the Python Anthropic, Gemini and Vertex AI chat models (#1857)
- **emitter**: let child emitters be collected while the parent lives (#1820)
- **deps**: update brotli for CVE-2026-111497 (#1851)
- **deps**: pin litellm to 1.89.7 (#1848)
- **deps**: update Python dependencies with security advisories (#1846)
- **deps**: stop installing torch with the transformers extra (#1845)
- **adapters**: mark the required MCP prompt arguments correctly (#1836)
- **adapters**: deliver the canceled status to A2A streaming subscribers (#1831)
- **deps**: keep agentstack installs on MCP 1.x (#1830)
- **memory**: roll back failed TokenMemory.add() across Python and TypeScript (#1819)
- **agents**: prevent infinite loop when max_iterations is 0 (#1821)
- **adapters**: close the remaining cancellation gaps in the A2A server (#1811)
- stop PromptTemplate.fork customizers from mutating the original (#1817)
- **memory**: enforce token budget after TokenMemory sync (#1802)
- **agents**: isolate ReActAgent clones from original state (#1795)
- **adapters**: preserve memory when cloning AgentStackAgent (#1804)
- **tools**: kill POSIX shell process groups on cancellation and timeout (#1803)
- **adapters**: cancel only the requested task in the A2A server (#1794)
- **litellm**: forward stop_sequences to the provider as stop (#1791)
- **tools**: honor the country in OpenMeteoTool geocoding (#1800)
- **tools**: make GrepTool's context_lines return the surrounding lines (#1799)
- **adapters**: preserve parameters and memory when cloning A2AAgent (#1797)
- **tools/mcp**: increment session refs on MCPTool.clone() (#1792)
- **internals**: forward-compat fixes for Python 3.14 (#1801)
- **workflows**: honor the per-run start option (#1782)
- **tools**: reap shell subprocesses on cancellation (#1784)
- **middleware**: add StreamToolCallMiddleware.destroy() and skip unused emitters (#1778)
- **agents**: release per-run emitters in RequirementAgent (#1769)
- **agents**: enforce only_before in ConditionalRequirement (#1775)
- **tools**: prevent path traversal in LocalPythonStorage (#1734)
- **tools**: prevent SSRF and base URL override in OpenAPITool (#1748)
- **tools**: discover all MCP tool pages (#1728)
- **adapters**: make the ACP adapter work with acp-sdk 1.0 and uvicorn 0.37 (#1739)
- **memory**: keep the full summary text when the chat model streams (#1727)
- **tools**: preserve validated nested arguments in decorated functions (#1741)

### Features

- **adapters**: default MiniMax text models to M3.1 Flash (#1815)
- **backend**: add FallbackChatModel (#1806)
- **examples**: add ACGS tool-call middleware example (#1862)
- **adapters**: deprecate the AgentStack integration (#1864)
- **examples**: add on-demand skill loader tool example (#1840)
- **adapters**: add MiniMax regional (CN) endpoint selection (#1576)
- **adapters**: forward execution limits in the serve adapters (#1737)

## python_v0.1.85 (2026-09-28)

### Bug Fixes

- **tools**: generate typed schemas for keyword-only parameters (#1721)
- propagate Python stream errors and cancellation (#1711)
- **adapters**: preserve LangChain image content (#1715)
- **adapters**: apply LiteLLM proxy response cost reported via _hidden_params (#1699)
- **tools**: preserve cache and middleware when cloning file and shell tools (#1706)
- **internals**: carry the abort state through AbortController.clone (#1704)
- **backend**: copy the caller's settings dict instead of aliasing it (#1701)
- **agents**: render the task template so backstory reaches the model (#1700)
- **internals**: avoid blocking the event loop during confirmation (#1705)
- **agents**: clone independent tool instances in LiteAgent and RequirementAgent (#1696)
- **tools**: stop reporting a full result set as truncated in GlobTool (#1692)
- **cache**: isolate sliding cache clones (#1683)
- **deps**: resolve torch from PyPI on Apple Silicon and bump off 2.7.1 (#1673)
- **emitter**: clean up child pipe listeners on destroy to prevent memory leak (#1670)
- **tools**: stop reporting a full result set as truncated in GrepTool (#1668)
- **internals**: apply the default retry backoff factor when the config leaves it unset (#1667)
- **tools**: parse a YAML OpenAPI schema with yaml.safe_load, not yaml.parse (#1666)
- **internals**: register the two field validators the decorator order disabled (#1664)
- **backend**: keep cached token counts when merging chunks (#1663)
- **internals**: restore default I/O in new contexts (#1662)
- **internals**: prevent extra AbortError after handled tool failures (#1659)
- **tools**: isolate grep subprocess stdin (#1661)
- **tools**: preserve leading-hyphen grep patterns (#1660)
- **backend**: add default 600s request timeout for LiteLLM chat model (#1647)
- **adapters**: use constant-time API key comparison and anchored Bearer strip (#1656)

### Features

- **adapters**: configure AgentStack execution limits (#1685)
- **agents**: show a self-contained preflight requirement (#1644)
- add HOL Guard tool middleware (#1610)

## python_v0.1.84 (2026-09-15)

### Bug Fixes

- **agents**: use union instead of intersection for ConditionalRequirement target validation (#1649)
- **adapters**: add support for the new MCP 1.30 settings (#1652)
- **emitter**: honour listener priority for sync callbacks (#1628)
- **adapters**: default VertexAI allow_prompt_caching to False (#1626)
- **adapters**: expose LiteLLM proxy response cost (#1615)
- **internals**: serialize nested dictionary values (#1602)
- **examples**: migrate basics_colab and agents_colab notebooks from granite3.3 to granite4.1:8b (#1540)

### Features

- **tools**: add recoverable timeout option for tool runs (#1640)
- **python**: add evaluation framework (DeepEval + Ragas) (#1453)
- **adapters**: report ReAct tool calls to WatsonX Orchestrate (#1613)

## python_v0.1.83 (2026-08-19)

### Bug Fixes

- **emitter**: keep an unset group_id unset when cloning (#1582)
- **adapters**: support Responses API text content parts (#1591)
- **adapters**: add default for `max_request_body_size` field added in mcp 1.29.0 (#1573)
- **emitter**: propagate errors from emitter (#1579)

### Features

- **adapters**: propagate error context through `_meta` on MCP tool errors (#1577)
- **adapters**: add streaming support to WatsonxOrchestrateAgent (#1505)

## python_v0.1.82 (2026-07-24)

### Bug Fixes

- **emitter**: off() with a compiled regex should only remove the matching listener (#1566)
- **emitter**: match compiled regex anywhere in the event path (#1557)
- **cache**: clear cache entry on ChatModelToolCallError (#1555)
- **adapters**: raise a clear error for Groq embeddings (unsupported by Groq API) (#1536)
- **adapters**: default OpenAIServer to loopback and warn on unauthenticated bind (#1516) (#1531)
- **adapters**: inline a2a data: URIs as base64 (#1508)
- **memory**: enforce token capacity in TokenMemory (#1506)
- **python**: resolve pyrefly and ruff errors in merged tests (#1522)
- **internals**: return after removing item in remove_by_reference (#1509)
- **adapters**: use valid Bedrock default model ID instead of Groq alias (#1518)
- use Python join syntax in SandboxTool error reporting (#1486)
- **deps**: bump vulnerable Python dependencies (#1471) (#1511)
- raise ValueError instead of returning it in to_any_model (#1482)
- **tools**: address small Python and TypeScript polish issues (#1485)

### Features

- **tools**: add Xquik search tool (#1550)
- upgrade MiniMax default model to M3 (with Python/TypeScript provider) (#1416)
- allow to set `reasoning_effort` and capture reasoning content (#1447)

## python_v0.1.81 (2026-05-28)

### Bug Fixes

- deps resolution
- watsonx models
- **python**: ignore empty tool messages (#1455)
- preserve LiteLLM text with tool calls (#1450)

### Features

- **tools**: allow changing backend for DuckDuckGo Search Tool
- add python 3.14 support (#1449)

## python_v0.1.80 (2026-05-05)

### Bug Fixes

- MCP output types, requirement target extraction (#1435)
- restrict Python version to <3.14 in PEP 621 metadata (#1433)
- deep copy PromptTemplate config to prevent shared mutable state across agents (#1419)

### Features

- **serve**: add Zed ACP adapter for exposing agents over stdio (#1428)
- **mcp**: make exclude_none configurable in MCPTool parameters (#1429)
- validate class names in dynamic adapters (#1408)

## python_v0.1.79 (2026-03-24)

- update dependencies

## python_v0.1.78 (2026-02-26)

- update dependencies

## python_v0.1.77 (2026-02-11)

### Features

- extend VectorStore parameters
- update agentstack-sdk (#1405)

## python_v0.1.76 (2026-01-20)

### Features

- **backend**: auto recover from malformed tool calls and empty responses (#1388)
- **adapters**: add Agent Stack RAG capabilities (AgentStackVectorStore, AgentstackEmbeddingModel) (#1384)

## python_v0.1.75 (2026-01-08)

### Bug Fixes

- **agents**: propagate events after malformed calls fix (#1381)
- **adapters**: correctly propagate AgentStackChatModel settings (#1379)

## python_v0.1.74 (2025-12-22)

### Bug Fixes

- **adapters**: fix remote AgentStack server connection (#1360)

### Features

- performance improvements
- **backend**: add allow_prompt_caching flag to the ChatModel class (#1368)
- **agents**: add LiteAgent (#1355)

## python_v0.1.73 (2025-12-11)

### Bug Fixes

- **adapters**: disable top-level union operators support for Bedrock

### Features

- **agents**: deprecate tool calling agent (#1354)
- **adapters**: reflect changes in AgentStackChatModel (#1350)
- import TypedDict from typing_extensions
- add security middleware examples (#1299)

## python_v0.1.72 (2025-12-04)

### Bug Fixes

- **agents**: handle prompt caching edge cases for RequirementAgent with Bedrock
- **adapters**: update AgentStack Form Extension (#1344)

### Features

- **agents**: add cost and token usage info (#1334)
- **adapters**: allow passing API Key for Bedrock (#1345)

## python_v0.1.71 (2025-12-03)

### Bug Fixes

- use beeai_log_level variable (#1332)

### Features

- **agents**: apply prompt caching strategy to RequirementAgent (#1340)
- **adapters**: update agentstack sdk
- **adapters**: add default parameters for AgentStackAgent factory method (#1336)
- **adapters**: add option to disable a2a streaming (#1330)

## python_v0.1.70 (2025-11-26)

### Bug Fixes

- **adapters**: langchain text_splitter types and refactor (#1327)

### Features

- **adapters**: improve error handling for Groq

## python_v0.1.69 (2025-11-25)

### Bug Fixes

- **adapters**: propagate changes to AgentStack Chat Model (#1308)

### Features

- switch from llama-index to llama-index-core
- **adapters**: make default exports lazy AgentStack
- **adapters**: make default exports lazy A2A
- **adapters**: add health-check support (#1235)
- add io_confirm for human in the loop (#1306)
- **agents**: rewrite RequirementAgent (#1317)
- **adapters**: make AgentStack client optional (#1325)
- **adapters**: make some imports for AgentStack lazy (#1316)
- **adapters**: propagate agent stack client (#1315)
- **adapters**: add qwen and deepseek providers (#1281)
- bump ddgs

## python_v0.1.68 (2025-11-19)

### Bug Fixes

- **backend**: improve cloning and add tests (#1311)

### Features

- **backend**: handle streamed tool calls without ID (#1312)

## python_v0.1.67 (2025-11-18)

### Bug Fixes

- broken caching

### Features

- **backend**: auto repair produced json
- **agents**: add reason to a rule when using Requirements (#1289)
- **backend**: auto fix malformed tool calls (#1291)
- **tools**: remove next_step from the ThinkTool (#1303)
- **middlewares**: add custom message formatter to the GlobalTrajectoryMiddleware (#1287)

## python_v0.1.66 (2025-11-11)

### Bug Fixes

- **backend**: extract content from the last corrupted chat output chunk

### Features

- **tools**: add method to create OpenAPITool from URL (#1284)
- **tools**: redefine cloning (#1283)
- **backend**: handle incomplete Unicode chunks while streaming (#1279)

## python_v0.1.65 (2025-11-06)

### Bug Fixes

- **adapters**: agent card url can be provided in agent's metadata (#1276)

### Features

- **adapters**: add nested trajectory support for AgentStack (#1273)
- **agent**: improve typing for ConditionalRequirement

## python_v0.1.64 (2025-11-05)

### Bug Fixes

- **tools**: correctly clone the HandoffTool
- **tools**: correctly clone the HandoffTool

### Features

- **adapters**: add host parameter for A2A (#1269)
- **tools**: sanitize name attribute in the HandoffTool
- **agents**: propagate memory to the context in ReactAgent
- **tools**: improve error handling in HandoffTool
- **middlewares**: emit events from GlobalTrajectoryMiddleware (#1272)
- **middlewares**: propagate updates from StreamToolCallMiddleware without streaming

## python_v0.1.62 (2025-11-03)

### Bug Fixes

- relax version of cachetools dependency
- **adapters**: prevent importing extra dependencies when using OpenAI Chat Model (#1263)

### Features

- **adapters**: filter agents by state (#1258)
- **adapters**: support exposing PromptTemplate in the MCP Server (#1260)
- **adapters**: add aserve method for MCP Server

## python_v0.1.61 (2025-10-30)

### Features

- rename BeeAIPlatform to AgentStack (#1256)
- **adapters**: add default tools settings for the platform agents (#1223)

## python_v0.1.60 (2025-10-29)

### Bug Fixes

- **adapter**: Fix context in BeeAIPlatformAgent (#1247)

### Features

- **backend**: auto retry on empty/malformed response (#1253)
- **serve**: enable streamable-http for MCPServer (#1251)
- **tools**: add smart parsing for MCP Tool Output (#1250)
- **adapters**: handle device identification in Transformers
- **tools**: handle commas in location name in the OpenMeteo tool
- improve error context serialization
- **adapters**: propagate strict tool call parsing config for LangChain
- **backend**: handle double-escaped tool calls (#1241)

## python_v0.1.59 (2025-10-27)

### Bug Fixes

- **adapters**: add missing meta property for A2A/BeeAI Platform Agents (#1243)
- **adapters**: handle missing messages in BeeAIPlatform (#1237)
- parse streamed tool calls with stream_stable=True
- **adapters**: correct decorator order in ChatToolFunctionDefinition (#1234)

### Features

- **adapters**: update BeeAI SDK (#1231)

## python_v0.1.58 (2025-10-23)

### Bug Fixes

- **serve**: properly serialize a tool output when using MCP (#1219)
- **adapters**: properly handle BeeAIPlatform LLM provider
- **adapters**: handle unsupported JSON Schema keywords (#1216)

### Features

- **adapters**: propagate provider specific parameters in BeeAIPlatformChatModel (#1225)
- **adapters**: add OpenAI Chat Completion / Responses serve module (#1182)
- **adapters**: add new parameters to A2A Agent (#1224)
- **backend**: add more excluded JSON Schema keywords to Groq

## python_v0.1.57 (2025-10-20)

### Bug Fixes

- **emitter**: class method reference matching (#1209)
- **agents**: requirement tool visibility regression (#1204)
- **emitter**: handle cleanups when cloning (#1211)

### Features

- **adapters**: add A2A server context (#1207)

## python_v0.1.56 (2025-10-14)

### Bug Fixes

- **backend**: remove property decorator from computed_field (#1191)
- **agents**: prevent duplications of tokens while streaming an answer (#1188)

### Features

- **adapters**: add tool choice mapping to all providers in the platform (#1185)
- **adapters**: update clone method in LangChainChatModel (#1189)

## python_v0.1.55 (2025-10-09)

### Bug Fixes

- **backend**: properly propagate file content type
- **adapters**: set default timeout for A2A Client (#1184)
- update uvicorn version (#1180)

### Features

- **agents**: stream final answer in the RequirementAgent (#1178)
- **agents**: propagate retry parameters to the LLM in the RequirementAgent
- support more message content types (#1150)

## python_v0.1.53 (2025-10-03)

### Bug Fixes

- **internals**: handle conversion of more complex schemas (#1168)

### Features

- **adapters**: add dynamic registration of BeeAI Platform extensions (#1162)
- **emitter**: allow to set priorities for listeners (#1170)
- **adapters**: add tools metadata to BeeAIPlatformServer (#1166)

## python_v0.1.52 (2025-10-01)

### Bug Fixes

- **internals**: fix serialization of lists/sets
- **internals**: fix serialization of lists/sets (#1161)
- **tools**: adjust typings for MCPTool to accept streamablehttp_client
- **backend**: prevent propagating internal parameters to the request

### Features

- **tools**: allow HandoffTool to accept any runnable (#1158)

## python_v0.1.51 (2025-09-30)

### Bug Fixes

- **adapters**: correctly propagate Google VertexAI parameters (#1146)

### Features

- **adapters**: add Transformers ChatModel support (#1087)
- **backend**: add validate_response_format flag for structured outputs in ChatModel (#1156)
- **agents**: make RequirementAgent stable (#1143)
- **adapters**: add serve factories for Runnables (#1139)

## python_v0.1.50 (2025-09-26)

### Bug Fixes

- temporary pin uvicorn version (#1141)
- **tools**: fix MCP tool hanging when server not running (#1137)

### Features

- **agents**: updates to RequirementAgent (#1128)
- **adapters**: update A2AServer and events (#1130)
- **tools**: flatten outputs from the MCP servers (#1138)

## python_v0.1.49 (2025-09-22)

### Features

- convert `ChatModel` into `Runnable` (#1111)

**Migration Guide**

The `ChatModel` class has undergone significant refactoring to implement the `Runnable` interface, requiring changes to how you interact with chat models.

Key Changes:

- `ChatModel` now extends `Runnable[ChatModelOutput]` instead of being a standalone class.
- The `ChatModel.create()` method has been renamed to `ChatModel.run()`. Keyword arguments are defined in `ChatModelOptions` typed dictionary.
- The `ChatModel.create_structure()` method has been collapsed into `ChatModel.run()`, and it now supports streaming.
- Method signatures have changed to align with the runnable pattern.


**Before**

```python
from beeai_framework.adapters.ollama import OllamaChatModel
from beeai_framework.backend import UserMessage

llm = OllamaChatModel("llama3.1")

# Old create method with keyword arguments
response = await llm.create(
    messages=[UserMessage("Hello")],
    tools=None,
    tool_choice=None,
    stream=False,
    max_tokens=1000,
    temperature=0.7
)
```

**After**

```python
from beeai_framework.adapters.ollama import OllamaChatModel
from beeai_framework.backend import UserMessage

llm = OllamaChatModel("llama3.1")

# New run method with positional messages argument
response = await llm.run(
    [UserMessage("Hello")],  # First positional argument
    tools=None,
    tool_choice=None,
    stream=False,
    max_tokens=1000,
    temperature=0.7
)
```

#### Structured Generation Changes

**Before**

```python
class PersonModel(BaseModel):
    name: str
    age: int

response = await llm.create_structure(
    messages=[UserMessage("Generate a person profile")],
    schema=PersonModel
)
person = PersonModel.model_validate(response.output_structured)
print(response.name, person.age)
```

**After**

```python
class PersonModel(BaseModel):
    name: str
    age: int

response = await llm.run(
    [UserMessage("Generate structured data")],
    response_format=PersonModel
)
person = response.output_structured
print(response.name, person.age)
```

IMPORTANT: If `response_format` is a Pydantic model, the `output_structured` will be the instance of it. Previously there was no such step.  


## python_v0.1.48 (2025-09-22)

### Bug Fixes

- **backend**: correctly serialize response_format (#1121)
- **adapters**: handle unknown providers in BeeAIPlatformChatModel

### Features

- **adapters**: handle form cancellation in BeeAIPlatformServer (#1118)

## python_v0.1.47 (2025-09-19)

### Bug Fixes

- **adapters**: update A2A Agent (#1112)
- **adapters**: correctly wrap the inner model in BeeAIPlatformChatModel (#1115)
- add missing retry for embeddings (#1110)


## python_v0.1.46 (2025-09-17)

### Bug Fixes

- **backend**: include tool_choice_support when cloning

### Features

- **adapters**: handle nested initialization of BeeAIPlatformChatModel (#1109)

## python_v0.1.45 (2025-09-15)

### Features

- **adapter**: add LangChain ChatModel integration (#1104)
- make yes/no in AskPermissionRequirement case-insensitive
- **adapters**: support BeeAIPlatform adapter and llm extension (#1098)
- support extensions in BeeAIPlatformAgent (#1091)

## python_v0.1.44 (2025-09-11)

### Bug Fixes

- type cast
- **logging**: prevent TypeError when during retry (#1093)
- **backend**: watsonx tool call streaming (#1085)

### Features

- **adapters**: use FormExtension in BeeAI Platform (#1099)
- **adapters**: support agents in MCP server (#1086)
- **emitter**: improve register/deregister mechanism (#849)
- **adapters**: add support for running the A2A server on multiple protocols (#1077)

## python_v0.1.43 (2025-09-05)

### Bug Fixes

- **agents**: handle an empty list of messages in RequirementAgent

### Features

- simplify and extend PromptTemplate (#1082)
- **tools**: propagate MCP errors (#1065)

## python_v0.1.42 (2025-09-02)

### Features

- Converted all `beeai_framework.agents` into “runnables,” modifying their `run` method signatures (#1013).

**Migration Guide**

This guide will help you update your codebase to the latest version. It outlines breaking changes and new features that may require updates to your application.  Agents now subclass a common `Runnable` interface.

Key changes:

- Agents require a positional `input: str | list[AnyMessage]` (first argument).
- Optional keyword options are defined in the new `AgentOptions` typed dictionary.
- Agent return types all derive from `AgentOutput`. This object contains a field `output: list[AnyMessage]` and a convenience property `last_message` that returns the last message in the output, with a fallback if none is defined.

**Before**

```python
response: RequirementAgentRunOutput = await agent.run(
    prompt="Write a step-by-step tutorial on how to bake bread",
    expected_output="The output should be an ordered list of steps. Each step should ideally be one sentence.",
    context="Assume that the user has no prior knowledge of baking.",
    execution=AgentExecutionConfig(max_iterations=8, max_retries_per_step=3, total_max_retries=10)
)
print(response.result.text) # the result is a message
print(response.answer_structured) # the result is a structured response (if the expected_output is a Pydantic model)
```

- The following return types have been renamed and should be updated as follows:
    - `TooCallingAgentRunOutput` → `TooCallingAgentOutput`
    - `ReActAgentRunOutput` → `ReActAgentOutput`
    - `RequirementsAgentRunOutput` → `RequirementsAgentOutput`

**After**

```python
response: RequirementAgentOutput = await agent.run(
    "Write a step-by-step tutorial on how to bake bread",
    expected_output="The output should be an ordered list of steps. Each step should ideally be one sentence.",
    backstory="Assume that the user has no prior knowledge of baking.",
    max_iterations=8, max_retries_per_step=3, total_max_retries=10
)
print(response.last_message.text) # the result is a message
# print(response.output) # a list of all messages that the agent produced
print(response.output_structured) # structured output, if any
```

### Adapters

- The internal BeeAI Platform agent factories were refactored to align with the new runnable input contract that the framework agents now implement. This affects agent initialization logic: instead of adding the messages from the task context to memory during agent memory initialization, these are now passed directly to the agent’s `run` interface, allowing agents to manage their own memory. Adapters are responsible only for creating and configuring memory.
- The following return types have been renamed and should be updated as follows:
    - `BeeAIPlatformAgentRunOutput` → `BeeAIPlatformAgentOutput`
    - `ACPAgentRunOutput` → `ACPAgentOutput`
    - `A2AAgentRunOutput` → `A2AAgentOutput`
    - `WatsonxOrchestrateAgentRunOutput` → `WatsonxOrchestrateAgentOutput`

### Other Changes

- Removed `ReActAgentRunOutput`, `RAGAgentOutput` (switched to `AgentOutput`)
- Removed `RAGAgentInput`


## python_v0.1.41 (2025-09-01)

### Bug Fixes

- **backend**: handle empty responses for Gemini (#1061)

### Features

- **serve**: interception support in BeeAI Platform (#1063)
- **serve**: support parallel agent runs (#1060)
- **serve**: add support for streamable-http in MCP (#1062)

## python_v0.1.40 (2025-08-29)

### Bug Fixes

- match nested events in GlobalTrajectoryMiddleware (#1057)

## python_v0.1.39 (2025-08-28)

### Features

- add retry logic to ChatModel (#1043)
- **tools**: improve Handoff tool (#1051)

## python_v0.1.38 (2025-08-27)

### Bug Fixes

- **backend**: initialize tool_choice in LiteLLM chat adapter (#1040)

### Features

- **adapters**: update agent's trajectory in BeeAI Platform (#1042)
- **agents**: improve tool error propagation in the RequirementAgent (#1041)


## python_v0.1.37 (2025-08-26)

### Bug Fixes

- **backend**: unify structured generation behavior across providers (#1038)
- **adapters**: fix trajectory for BeeAI platform (#1036)

### Features

- **serve**: switch BeeAIPlatform agent and server to beeai-sdk and a2a (#1004)

## python_v0.1.36 (2025-08-08)

### Bug Fixes

- **backend**: apply strict schema transformation (#996)
- **tools**: handle MCP client session cleanup (#990)

### Features

- improve serialization (#1001)
- introduce runnable interface (#982)
- **serve**: add memory manager (#983)
- **backend**: Vector store tool (#991)

## python_v0.1.35 (2025-08-06)

### Bug Fixes

- **agents**: exclude hidden tools from the system prompt (RequirementAgent) (#988)
- **backend**: correctly merge tool call chunks
- update error message for invalid tool choice
- **backend**: remove deprecated response_format.strict parameter
- **backend**: correctly processes streaming chunks (#973)

### Features

- **backend**: handle parallel tool calls (#986)
- **backend**: support dynamic loading of document processors (#979)
- **adapters**: add context_id based memory to A2A server (#975)
- **backend**: detect non-supported tool choice values (#977)
- **rag**: add text splitter backend class (#974)

## python_v0.1.34 (2025-08-01)

### Bug Fixes

- **adapters**: handle A2A updates (#968)
- **adapters**: do not send task_id for multiple runs (#967)
- **agents**: prevent tool duplication in RequirementAgent rules

## python_v0.1.33 (2025-07-31)

### Bug Fixes

- **backend**: handle costs for non registered models
- **adapters**: remove completion_cost by _hidden_params['response_cost']
- **tools**: exclude the last tool call message during handoff (#964)
- **agents**: copy middlewares when cloning in the RequirementAgent
- **adapters**: handle empty responses for Google Gemini models (#961)

### Features

- **backend**: add response cost to the ChatModelOutput
- address issues
- define the input and output costs on CostBreakdown when returning ChatModelOutput
- **adapters**: add completion_cost from LiteLLM
- **rag**: add document loader (#962)
- **agents**: add abort signal to RequirementAgent #960
- **adapters**: add Google Gemini backend (#939)
- **adapters**: upgrade A2A (#951)

## python_v0.1.32 (2025-07-23)

### Bug Fixes

- **adapters**: correctly propagate watsonx orchestrate events (#947)

### Features

- **backend**: initialize RAG module and agent (#890)
- **adapters**: add state support for Watsonx integration (#948)

## python_v0.1.31 (2025-07-18)

### Bug Fixes

- **internals**: avoid recursion errors when handling empty JSON Schema objects (#929)
- **tools**: handle MCPTool termination (#927)
- MCP client unpacking error (#922)
- remove mypy path in project config (#925)
- **backend**: correctly propagate api_base/base_url in OllamaEmbeddingModel
- **internals**: omit top-level undefines in to_json
- **internals**: prevent piping nested events
- **tools**: correctly serialize the tool's input in events
- **adapters**: fix MCP server (#917)

### Features

- **backend**: update tool choice support for OpenAI compatible endpoints (#933)
- **tools**: switch from duckduckgo-search to ddgs (#932)
- **agents**: add init event to the Requirement class, extend RequirementAgent interfaces (#930)
- prevent sorting keys for JSON schemas
- improve JSONSchemaModel parsing capabilities (#918)

## python_v0.1.30 (2025-07-09)

### Bug Fixes

- **internals**: handle optional fields and types correctly in MCP JSON schema parsing (#902)
- **backend**: add missing usage data during streaming (#910)
- **tools**: fix session in MCP tool (#901)
- **adapters**: prevent duplicate registration on module reload
- **adapters**: ACP invalid type

### Features

- **tools**: allow to disable SSL proxy verify in DDG
- **adapters**: add async serve version for ACP (#914)
- switch to Mise (#908)
- **adapters**: adding Groq adapter embedding and modifiying associated docs (#907)
- **tools**: allow proxy to be set via environment variable in DDG
- **adapters**: update A2A integration
- **adapters**: add RequirementAgent support for A2A

## python_v0.1.29 (2025-07-02)

### Bug Fixes

- acp-sdk import

## python_v0.1.28 (2025-07-02)

### Bug Fixes

- **adapters**: handle result of the RequirementAgent

## python_v0.1.27 (2025-07-01)

### Bug Fixes

- put back accidental changes
- resolve CI failures for PR
- **adapters**: agent's return type in the A2AServer
- **adapters**: agent's return type in the ACPServer
- **agents**: add 'result' field to RequirementAgent's output for backward compatibility

### Features

- **adapters**: add IBM watsonx Orchestrate integration (#897)
- add support for oneOf/anyOf modifiers in the JSONSchemaModel (#896)

## python_v0.1.26 (2025-06-26)

### Bug Fixes

- **agents**: remove extra new lines in the system prompt (RequirementAgent)
- **backend**: remove non-supported tool choice for strict environments
- set value for aliases in embedding model (#888)

### Features

- **adapters**: add Mistral AI backend provider
- **tools**: switch to httpx from requests in OpenMeteoTool, add proxy support
- **tools**: update description of the ThinkTool
- **tools**: ignore case sensitivity for OpenMeteoTool's temperature_unit parameter
- **tools**: update description of the WikipediaTool
- **agents**: update cycle prevention mechanism
- **adapters**: update ACP
- **backend**: allow to set headers for Ollama via ENV
- update logging in TrajectoryMiddleware

## python_v0.1.25 (2025-06-13)

### Bug Fixes

- **internals**: correctly abort tasks
- **agents**: correctly handle the 'force_at_step' argument in ConditionalRequirement
- properly invoke sync and async callbacks in runs (#883)

### Features

- add context dependent IO support (#886)
- **agents**: update RequirementAgent system prompt
- **internals**: execute sync callbacks in threads
- **agents**: add 'force_prevent_stop' attribute to ConditionalRequirement
- **agents**: update the behaviour of 'forced' attribute in RequirementAgent
- **tools**: simplify the Wikipedia tool
- **backend**: add text completion support for OpenAI (#871)
- add middleware arg to the core modules (#880)

## python_v0.1.24 (2025-06-08)

### Features

- **agents**: improve RequirementAgent interfaces, examples, docs (#878)
- expose watsonx embedding model (#877)
- **backend**: Support OpenAI embedding models (#873)
- **agents**: allow RequirementAgent to be exposed via ACP,BeeAIPlatform and A2A

## python_v0.1.23 (2025-06-03)

### Bug Fixes

- update import in GlobalTrajectoryMiddleware

## python_v0.1.22 (2025-06-03)

### Bug Fixes

- **agent**: Enable parser options in python like they are enabled in typescript (#856)

### Features

- **agents**: add experimental RequirementAgent (#852)
- **providers**: add session support for ACP (#854)
- **adapters**: add A2A remote agent (#845)
- **adapters**: Add initial EmbeddingModel adapters (#814)

## python_v0.1.21 (2025-05-15)

### Features

- **adapters**: add validation checks for ACP and BeeAI Platform (#838)
- **adapters**: introduce ACP and BeeAIPlatform serve integrations (#833)
- **adapters**: add MCP server adapter (#830)
- **agents**: prevent cycles in ToolCallingAgent (#832)
- **adapters**: add support for ACP servers (#808)

## python_v0.1.20 (2025-05-06)

### Bug Fixes

- **backend**: update types for chat model parameters (#806)

### Features

- **workflows**: extend AgentWorkflow state
- **backend**: detect invalid tool calls due to the max token constraint (#820)
- **tools**: improve schema parsing in OpenAPITool (#815)
- **agents**: add save_intermediate_steps to AgentWorkflow

## python_v0.1.19 (2025-04-29)

### Features

- **agent**: migrate to newer ACP SDK in RemoteAgent (#794)
- **backend**: Add EmbeddingModel (#787)
- **backend**: add the ability to change the strictness of a tool input and response format schema (#795)

## python_v0.1.18 (2025-04-23)

### Bug Fixes

- **backend**: make ChatModel temperature a float instead of int (#784)

### Features

- **backend**: improve settings propagation and env loading (#790)
- **tools**: improve type hints for JSONToolOutput (#785)

## python_v0.1.17 (2025-04-18)

### Bug Fixes

- context var storage cleanup (#775)
- update event meta context type

### Features

- allow consuming Run instance as an async generator (#778)

## python_v0.1.16 (2025-04-16)

### Bug Fixes

- **adapters**: use text content for system messages to satisfy Groq (#768)
- prevent type error when cloning ChatModel (#760)

### Features

- **tools**: Add OpenAPITool (#747)

## python_v0.1.15 (2025-04-14)

### Bug Fixes

- **adapters**: update tool_choice list in Watsonx (#759)
- **adapters**: handle tool structured fallback in Watsonx

## python_v0.1.14 (2025-04-04)

### Bug Fixes

- **agents**: avoid message duplication in ToolCallingAgent (#728)
- **agents**: remove extra ` in the group_id (#726)

### Features

- add cloneable protocol and implement clone method (#705)

## python_v0.1.13 (2025-04-03)

### Bug Fixes

- **adapter**: use api_base instead of url in WatsonxChatModel (#720)

### Features

- **agents**: enforce tool usage in ToolCallingAgent (#721)
- **backend**: disable loading of external cost map in LiteLLM by default (#723)

## python_v0.1.12 (2025-04-01)

### BREAKING CHANGE

- Removed ability to import classes from beeai_framework without a path
- Moved AbortSignal from beeai_framework.cancellation to beeai_framework.utils
- Moved MCPTool from beeai_framework.tools.mcp_tools to beeai_framework.tools.mcp

### Refactor

- clarify public API (#711)

## python_v0.1.11 (2025-03-28)

### Refactor

- **examples**: improve python_tool.py example readability (#696)
- **agents**: rework agent templates API (#681)

### Bug Fixes

- **templates**: resolve Pydantic deprecation warning (#698)
- **tools**: SandboxTool fails when run by an agent (#684)

### Features

- **backend**: add fallback to structured decoding for environments lacking tool calling support

## python_v0.1.10 (2025-03-26)

### Bug Fixes

- **agents**: respect the stream parameter in the ReActAgent (#666)

### Features

- **tools**: add SandboxTool (#669)
- adding cache to ChatModel and Tool (#627)
- **adapters**: Add support for extra headers to more backend providers (#661)
- **backend**: add support for images (#664)
- **agents**: Granite sample now loops for chat (#663)
- **tools**: Add code interpreter (#583)

## python_v0.1.9 (2025-03-24)

### Bug Fixes

- **backend**: handle empty tool calls for vLLM (#644)

### Features

- **workflows**: add ability to pass agent instance to AgentWorkflow (#641)
- **backend**: add tool_choice parameter (#645)
- **instrumentation**: remove instrumentation module and switch to openinference (#628) (#642)

## python_v0.1.8 (2025-03-19)

### Bug Fixes

- **adapters**: actually return usage in ChatModelOutput (#613)
- **emitter**: propagate errors from user callbacks (#608)
- **tools**: update events definition to pass Pydantic validation (#606)

### Features

- **backend**: simplify chat model configuration (#623)
- cache implemenation & test (#602)
- **agents**: improve ToolCallingAgent (#619)
- **tools**: improve OpenMeteo input schema (#620)
- improve error output with context (#601)
- **backend**: align backend environment variable usage with typescript (#594)

## python_v0.1.7 (2025-03-17)

### Bug Fixes

- **agents**: retry if tool does not exist in ToolCallingAgent (#600)
- **backend**: do not use OpenAI strict response format for Ollama (#598)
- handle compositional schemas in JSONSchemaModel (#599)
- **backend**: do not pass empty tool calls to Watsonx (#597)

## python_v0.1.6 (2025-03-14)

### Bug Fixes

- **tools**: avoid session management in MCPTool (#589)

### Features

- **agents**: improve ToolCallingAgent performance (#593)

## python_v0.1.5 (2025-03-13)

## Features

- **agents** Added Tool Calling Agent (#551)
- **workflows** Rework Agent Workflow (#554)
- **agents** Added **Run.on()** for event callbacks (#516)
- **adapters** Support for Azure OpenAI (#514)
- **adapters** Support for Anthropic (#522)
- **adapters** Support additional headers for OpenAI (#533)

## Bug Fixes

- **emitter** `*.*` matcher to correctly match all events and nested events (#515)
- **tools** handle non-existing locations in OpenMeteo tool (#513)
- **backend** LiteLLM Event Loop Closed Error (#523)
- **tools** MCP tool error (#570)

## Code Quality

- Added types for emitter events (#581)
- Added static type checking with `mypy` (#565)
- Improved error messages across the framework (#519)
- Reworked base agent run and run context (#562)
- Cleaned up dependencies (#526)

## Documentation

- Added MCP tool tutorial (#555)
- Fixed numerous broken links (#544, #560)
- Added multiple examples (e.g., observability) (#560, #535)

## Testing & CI

- Added link checker to verify documentation links (#542, #568)
- Addressed failing end-to-end tests (#508)

## Migration Guide

This guide will help you update your codebase to the latest version. It outlines breaking changes and new features which may require updates to your application.

### Type Checking

Static type checking with `mypy` was added to improve code quality and catch errors earlier. If you plan contributing to the project please be aware of these changes:

- Mypy validation is now part of CI and will check type correctness
- Consider running `poe type-check` locally before submitting PRs

### Agent Framework Changes

#### BaseAgent Generics

The `BaseAgent` class now uses generics for improved type safety. If you've created custom agents that extend `BaseAgent`, you'll need to update your class definitions to specify the appropriate types:

```python
# Before
class MyCustomAgent(BaseAgent):
    ...

# After
class MyCustomAgent(BaseAgent[MyCustomAgentRunOutput]):
    ...
```

> **NOTE**: See a complete example here: https://github.com/i-am-bee/beeai-framework/blob/main/python/examples/agents/custom_agent.py

#### Agent Run and RunContext

Agent `Run` and `RunContext` have been refactored. Take note of the changes and update that may be required:

1. Check for changes in the RunContext API if you access it directly
2. Review any custom agent implementations that override run-related methods

#### Tool Calling Agent

A new tool calling agent has been added. If you were calling tools, consider migrating to `ToolCallingAgent` which provides:

- Standardized tool calling patterns
- Better integration with the framework
- Improved error handling for tool operations

### Run.on Event API

The new `Run.on` API provides a simpler way to listen to emitted events:

```python
# Before
def print_events(data, event):
    print(data)

def observer(emitter: Emitter):
    emitter.on("*", print_events)

agent = ReActAgent(...)
resppnse = agent.run(...).observe(observer)

# After
def print_events(data, event):
    print(data)

agent = ReActAgent(...)
resppnse = agent.run(...).on("*", print_events)
```

This new API supplements the `Run.observe`. The `Run.observe` continues to be available and can be used, but you may consider migrating any existing event observers to use this more direct approach.

### New Adapter Support

#### Anthropic Support

If you've been waiting for Anthropic model support, you can now use it in the Python framework:

```python
from beeai_framework.adapters.anthropic.backend.chat import AnthropicChatModel
from beeai_framework.backend.message import UserMessage

async def anthropic_from_name() -> None:
    llm = AnthropicChatModel("claude-3-haiku-20240307")
    user_message = UserMessage("what states are part of New England?")
    response = await llm.create(messages=[user_message])
    print(response.get_text_content())
```

#### Azure OpenAI Support

Similarly, the Python framework now supports Azure OpenAI:

```python
from beeai_framework.adapters.azure_openai.backend.chat import AzureOpenAIChatModel
from beeai_framework.backend.message import UserMessage

async def azure_openai_sync() -> None:
    llm = AzureOpenAIChatModel("gpt-4o-mini")
    user_message = UserMessage("what is the capital of Massachusetts?")
    response = await llm.create(messages=[user_message])
    print(response.get_text_content())
```

### Emitter Changes

The "match all nested" matcher (i.e., `*.*`) behavior has been fixed. If you were relying on this specific matching patterns, verify that your event handling still works as expected.

### OpenMeteo Tool

If you're using the `OpenMeteo` tool, it now handles non-existing locations more gracefully. Please revisit any error handling around location lookups in your code.

### Workflow Arguments

The workflow `add_agent()` method has been improved to accept keyword arguments.. Review any `workflow.add_agent(..)` you may be using to take advantage of these improvements:

```python
# Before
workflow.add_agent(agent=AgentFactoryInput(name="Agent name", tools=[], llm=chat_model))

# After
workflow.add_agent(name="Agent name", tools=[], llm=chat_model)
```

## python_v0.1.4 (2025-03-06)

### Refactor

- rename Bee agent to ReAct agent (#505)
- move logger to the root (#504)
- update user-facing event data to all be dict and add docs (#431)
- **agents**: remove Bee branding from BaseAgent (#440)

### Bug Fixes

- improve decorated tool output (#499)
- **backend**: correctly merge inference parameters (#496)
- **backend**: tool calling, unify message content (#475)
- **backend**: correctly merge inference parameters (#486)
- **tools**: make emitter required (#461)
- **workflows**: handle relative steps (#463)

### Features

- **adapters**: add Amazon Bedrock support (#466)
- **examples**: adds logger examples and updates docs (#494)
- **internals**: construct Pydantic model from JSON Schema (#502)
- **adapters**: Add Google VertexAI support (#469)
- **tools**: add MCP tool (#481)
- langchain tool (#474)
- **examples**: templates examples ts parity (#480)
- **examples**: adds error examples and updates error docs (#490)
- **agents**: simplify variable usage in prompt templates (#484)
- improve PromptTemplate.render API (#476)
- **examples**: Add custom_agent and bee_advanced examples (#462)
- **agents**: handle message formatting (#470)
- **adapters**: Add xAI backend (#445) (#446)

## python_v0.1.3 (2025-03-03)

### Features

- **adapters** add Groq backend support (#450)

### Bug Fixes

- **agents**: handle native tool calling and retries (#456)
- disregard unset params (#459)
- chatmodel params None (#458)
- pass chatmodel config parameters (#457)
- **tools**: async _run (#452)

## python_v0.1.2 (2025-02-28)

### Refactor

- update public facing APIs to be more pythonic (#397)

### Bug Fixes

- missed review from #397 (#430)
- **agents**: state transitions
- **agents**: propagate tool output to the state
- env var access
- corrections in error class (#409)
- **backend**: watsonx tools (#405)
- ability to specify external Ollama server (#389)
- update some type hints (#381)
- pass through chatmodel params (#382)

### Features

- add runcontext + retryable + emitter to tool (#429)
- add runcontext and emitter to workflow (#416)
- **tools**: wikipedia handle empty results
- **agents**: add granite runner
- **backend**: add tool calling support
- improve error handling (#418)
- **templates**: add fork method for templates (#380)
- improve pre-commit hooks (#404)
- OpenAI chat model (#395)
- retryable implementation (#363)
- typings and error propagating (#383)

## python_v0.1.1 (2025-02-21)

### Refactor

- **examples**: bring agent examples to ts parity (#343)

### Bug Fixes

- apply suggestions from mypy (#369)
- various bug fixes (#361)
- emit parsed react elements (#360)
- debugging pass over example notebooks (#342)

### Features

- **parsers**: add line prefix parser (#359)

## python_v0.1.0 (2025-02-19)

### Features

- init python package
