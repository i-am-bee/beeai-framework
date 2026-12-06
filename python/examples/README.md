# BeeAI Framework Examples

This repository contains examples demonstrating the usage of the BeeAI Framework, a toolkit for building AI agents and applications.

## Table of Contents

1. [Agents](#agents)
2. [Workflows](#workflows)
3. [Helpers](#helpers)
4. [Backend](#backend)
5. [Memory](#memory)
6. [Templates](#templates)
7. [Tools](#tools)
8. [Observability](#observability)
9. [Serve](#serve)

## Agents

- [`react.py`](/python/examples/agents/react.py): Basic ReAct Agent implementation
- [`simple.py`](/python/examples/agents/simple.py): Simple agent implementation

## Workflows

- [`simple.py`](/python/examples/workflows/simple.py): Introduction to workflows
- [`multi_agents.py`](/python/examples/workflows/multi_agents.py): Multi-step sequential agentic workflow.

## Helpers

- [`io.py`](/python/examples/helpers/io.py): Input/Output helpers

## Backend

- [`ollama.py`](/python/examples/backend/providers/ollama.py): Ollama Chat-based language model usage
- [`watsonx.py`](/python/examples/backend/providers/watsonx.py): Watsonx Chat-based language model usage

### LLM Providers

- [`ollama.py`](/python/examples/backend/providers/ollama.py): Ollama model usage
- [`watsonx.py`](/python/examples/backend/providers/watsonx.py): Watsonx integration

## Memory

- [unconstrained_memory.py](/python/examples/memory/unconstrained_memory.py) - Basic memory usage
- [sliding_memory.py](/python/examples/memory/sliding_memory.py) - Sliding window memory example
- [token_memory.py](/python/examples/memory/token_memory.py) - Token-based memory management
- [summarize_memory.py](/python/examples/memory/summarize_memory.py) - Summarization memory example
- [agent_memory.py](/python/examples/memory/agent_memory.py) - Using memory with agents

## Templates

- [`basic_template.py`](/python/examples/templates/basic_template.py): Simple template
- [`functions.py`](/python/examples/templates/functions.py): Template functions
- [`objects.py`](/python/examples/templates/objects.py): Working with objects
- [`arrays.py`](/python/examples/templates/arrays.py): Working with arrays
- [`forking.py`](/python/examples/templates/forking.py): Template forking
- [`system_prompt.py`](/python/examples/templates/system_prompt.py): Using templates with agents

## Tools

- [`decorator.py`](/python/examples/tools/decorator.py): Tool creation using decorator
- [`action_bound_governance.py`](/python/examples/tools/action_bound_governance.py): Tool-side governance checkpoint bound to a canonical action hash
- [`duckduckgo.py`](/python/examples/tools/duckduckgo.py): DDG Search Tool for searching the web
- [`openmeteo.py`](/python/examples/tools/openmeteo.py): Open-Meteo Tool for retrieving weather data
- [`skill_loader.py`](/python/examples/tools/skill_loader.py): Load long skill instructions on demand instead of keeping them in the prompt
- [`custom/xquik.py`](/python/examples/tools/custom/xquik.py): Xquik API tool for searching X posts
- [`mcp/battle_training_arena.py`](/python/examples/tools/mcp/battle_training_arena.py): Streamable HTTP MCP scouting agent for battle.training with allowlisted tools, `ConditionalRequirement` ordering, and deterministic match telemetry diagnostics

## Observability

- [`simple_observe.py`](/python/examples/observability/simple_observe.py): Basic observability example
- [`simple_on.py`](/python/examples/observability/simple_on.py): Event subscription example

## Serve

- [`acp.py`](/python/examples/serve/acp.py): Expose agents as an [ACP](https://agentcommunicationprotocol.dev/how-to/wrap-existing-agent) server
- [`acp_with_custom_agent.py`](/python/examples/serve/acp_with_custom_agent.py): Implement an ACP factory and expose custom agents as an ACP server
- [`mcp_tool.py`](/python/examples/serve/mcp_tool.py): Expose tools as [MCP](https://modelcontextprotocol.io/docs/concepts/tools) server
