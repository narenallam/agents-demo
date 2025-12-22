# Advanced Memory Patterns in LangChain 1.0 / LangGraph

## Overview

In LangChain 1.0, memory management has been **completely redesigned**. The old `langchain.memory` classes are deprecated and moved to `langchain-classic`. The modern approach uses **LangGraph checkpointing** with custom checkpointers for advanced patterns.

## Key Changes

### ❌ Deprecated (LangChain 0.0.x)
```python
from langchain.memory import (
    ConversationBufferMemory,
    ConversationBufferWindowMemory,
    ConversationSummaryMemory,
    ConversationSummaryBufferMemory,
)
```

### ✅ Modern (LangChain 1.0+)
```python
from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.base import BaseCheckpointSaver
```

## Memory Patterns Comparison

| Pattern | Legacy Class | Modern Approach | File |
|---------|-------------|-----------------|------|
| **Buffer** | `ConversationBufferMemory` | `MemorySaver` (default) | `2_conversational_agent.py` |
| **Window** | `ConversationBufferWindowMemory` | `WindowedCheckpointer` (custom) | `11b_advanced_memory_langgraph.py` |
| **Summary** | `ConversationSummaryMemory` | `SummaryCheckpointer` (custom) | `11b_advanced_memory_langgraph.py` |
| **Summary Buffer** | `ConversationSummaryBufferMemory` | Combine window + summary | `11b_advanced_memory_langgraph.py` |

## Implementation Details

### 1. Buffer Memory (Default)

**Simple**: Just use `MemorySaver` - it stores all messages by default.

```python
from langgraph.checkpoint.memory import MemorySaver
from langchain.agents import create_agent

memory = MemorySaver()
agent = create_agent(
    llm,
    tools,
    checkpointer=memory,
    system_prompt="You are a helpful assistant."
)
```

### 2. Window Memory (Last K Messages)

**Custom Checkpointer**: Implement `BaseCheckpointSaver` and slice messages.

```python
class WindowedCheckpointer(BaseCheckpointSaver):
    def __init__(self, window_size: int = 10):
        self.base_checkpointer = MemorySaver()
        self.window_size = window_size

    def put(self, config, checkpoint, metadata, new_versions):
        messages = checkpoint.get("channel_values", {}).get("messages", [])
        # Keep only last K messages
        if len(messages) > self.window_size:
            messages = messages[-self.window_size:]
        # Store windowed messages
        # ...
```

### 3. Summary Memory

**Custom Checkpointer**: Use LLM to summarize old messages, keep recent ones.

```python
class SummaryCheckpointer(BaseCheckpointSaver):
    def __init__(self, llm, summary_threshold: int = 10):
        self.base_checkpointer = MemorySaver()
        self.llm = llm
        self.summary_threshold = summary_threshold
        self.summary = ""

    def _summarize_messages(self, messages):
        # Use LLM to summarize conversation
        # ...

    def put(self, config, checkpoint, metadata, new_versions):
        messages = checkpoint.get("channel_values", {}).get("messages", [])
        if len(messages) > self.summary_threshold:
            # Summarize old messages, keep recent ones
            # ...
```

### 4. Summary Buffer (Hybrid)

**Combine Patterns**: Use both windowing and summarization.

```python
class SummaryBufferCheckpointer(BaseCheckpointSaver):
    def __init__(self, llm, window_size: int = 5, summary_threshold: int = 10):
        # Keep recent messages + summarize older ones
        # ...
```

## Key Differences

### Legacy Approach
- Separate memory classes for each pattern
- Memory managed outside agent execution
- Less flexible, harder to compose
- Memory state separate from agent state

### Modern Approach
- Checkpointing as foundation
- Custom checkpointers for advanced patterns
- Highly composable and flexible
- Memory integrated with agent state
- Works seamlessly with `create_agent()`

## Migration Guide

### Step 1: Basic Memory
Replace `ConversationBufferMemory` with `MemorySaver`:

```python
# OLD
from langchain.memory import ConversationBufferMemory
memory = ConversationBufferMemory()

# NEW
from langgraph.checkpoint.memory import MemorySaver
memory = MemorySaver()
```

### Step 2: Advanced Patterns
For windowed/summarized memory, implement custom checkpointers (see `11b_advanced_memory_langgraph.py`).

### Step 3: Agent Creation
Use `create_agent()` with `checkpointer` parameter:

```python
# OLD
from langchain.agents import AgentExecutor, create_react_agent
agent = create_react_agent(llm, tools, prompt)
executor = AgentExecutor(agent=agent, tools=tools, memory=memory)

# NEW
from langchain.agents import create_agent
agent = create_agent(
    llm,
    tools,
    checkpointer=memory,
    system_prompt="You are a helpful assistant."
)
```

## Examples

- **Basic Memory**: `2_conversational_agent.py`
- **Legacy Patterns**: `11_advanced_memory.py` (uses langchain-classic)
- **Modern Patterns**: `11b_advanced_memory_langgraph.py` (LangGraph checkpointing)

## Benefits of Modern Approach

1. **Unified**: Memory managed through checkpointing system
2. **Composable**: Easy to combine patterns
3. **Flexible**: Custom checkpointers for any pattern
4. **Integrated**: Works seamlessly with LangGraph workflows
5. **Production-Ready**: Built-in persistence and durability

## References

- [LangChain Migration Guide](https://docs.langchain.com/oss/python/releases/langchain-v1#memory)
- [LangGraph Checkpointing](https://langchain-ai.github.io/langgraph/how-tos/persistence/)
- Legacy patterns: `11_advanced_memory.py`
- Modern patterns: `11b_advanced_memory_langgraph.py`

