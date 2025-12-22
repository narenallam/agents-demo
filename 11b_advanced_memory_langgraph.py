"""
Advanced Memory Patterns in LangChain 1.0 / LangGraph

This demonstrates how to achieve advanced memory patterns using LangGraph
checkpointing and message manipulation:

1. Buffer Memory: Store all messages (default MemorySaver behavior)
2. Window Memory: Keep only last K messages
3. Summary Memory: Summarize old messages, keep recent ones
4. Summary Buffer: Hybrid - recent messages + summary of older ones

Key Differences from Legacy LangChain:
- No separate memory classes
- Memory is managed through checkpointing + message manipulation
- More flexible and composable
- Works seamlessly with create_agent()
"""

import os
from typing import Any
from dotenv import load_dotenv
from langchain.tools import tool
from langchain.agents import create_agent
from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.base import (
    BaseCheckpointSaver,
    Checkpoint,
    CheckpointMetadata,
    ChannelVersions,
)
from langchain_core.runnables import RunnableConfig
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from gemini_helpers import get_gemini_llm

# Load environment variables
load_dotenv()


@tool
def get_current_time(dummy: str = "") -> str:
    """Returns the current date and time."""
    from datetime import datetime

    return f"Current time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"


tools = [get_current_time]


class WindowedCheckpointer(BaseCheckpointSaver):
    """
    Custom checkpointer that keeps only the last K messages.

    This implements windowed memory pattern - similar to
    ConversationBufferWindowMemory from legacy LangChain.
    """

    def __init__(self, window_size: int = 10):
        """Initialize with window size."""
        self.base_checkpointer = MemorySaver()
        self.window_size = window_size

    def put(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        """Store checkpoint with windowing applied."""
        # Get current messages
        messages = checkpoint.get("channel_values", {}).get("messages", [])

        # Keep only last window_size messages
        if len(messages) > self.window_size:
            messages = messages[-self.window_size :]

        # Create new checkpoint with windowed messages
        # Copy all fields from original checkpoint
        channel_values = dict(checkpoint.get("channel_values", {}))
        channel_values["messages"] = messages
        windowed_checkpoint: Checkpoint = {
            **checkpoint,
            "channel_values": channel_values,
        }

        # Store using base checkpointer
        return self.base_checkpointer.put(
            config, windowed_checkpoint, metadata, new_versions
        )

    def get(self, config: RunnableConfig) -> Checkpoint | None:
        """Retrieve checkpoint."""
        return self.base_checkpointer.get(config)

    def list(
        self,
        config: RunnableConfig | None,
        *,
        filter: dict[str, Any] | None = None,
        before: RunnableConfig | None = None,
        limit: int | None = None,
    ) -> Any:  # Iterator[CheckpointTuple]
        """List checkpoints."""
        return self.base_checkpointer.list(
            config, filter=filter, before=before, limit=limit
        )


class SummaryCheckpointer(BaseCheckpointSaver):
    """
    Custom checkpointer that summarizes old messages.

    This implements summary memory pattern - similar to
    ConversationSummaryMemory from legacy LangChain.
    """

    def __init__(self, llm, summary_threshold: int = 10):
        """Initialize with LLM and threshold."""
        self.base_checkpointer = MemorySaver()
        self.llm = llm
        self.summary_threshold = summary_threshold
        self.summary = ""

    def _summarize_messages(self, messages: list[BaseMessage]) -> str:
        """Summarize a list of messages."""
        if not messages:
            return ""

        # Convert messages to text
        conversation_text = "\n".join(
            f"{'Human' if isinstance(m, HumanMessage) else 'AI'}: " f"{m.content}"
            for m in messages
        )

        # Create summarization prompt
        prompt = (
            f"Summarize the following conversation concisely, "
            f"preserving key information:\n\n{conversation_text}\n\n"
            f"Summary:"
        )

        # Get summary from LLM
        response = self.llm.invoke(prompt)
        return response.content if hasattr(response, "content") else str(response)

    def put(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        """Store checkpoint with summarization applied."""
        messages = checkpoint.get("channel_values", {}).get("messages", [])

        # If we have many messages, summarize old ones
        if len(messages) > self.summary_threshold:
            # Keep recent messages
            recent_messages = messages[-5:]
            old_messages = messages[:-5]

            # Summarize old messages
            if old_messages:
                new_summary = self._summarize_messages(old_messages)
                if self.summary:
                    # Combine summaries
                    combined = (
                        f"{self.summary}\n\nPrevious conversation "
                        f"summary:\n{new_summary}"
                    )
                    self.summary = self._summarize_messages(
                        [HumanMessage(content=combined)]
                    )
                else:
                    self.summary = new_summary

            # Create checkpoint with summary + recent messages
            summary_msg = (
                AIMessage(
                    content=f"[Previous conversation summary: " f"{self.summary}]"
                )
                if self.summary
                else None
            )

            final_messages = (
                [summary_msg] + recent_messages if summary_msg else recent_messages
            )

            # Copy all fields from original checkpoint
            channel_values = dict(checkpoint.get("channel_values", {}))
            channel_values["messages"] = final_messages
            modified_checkpoint: Checkpoint = {
                **checkpoint,
                "channel_values": channel_values,
            }
        else:
            modified_checkpoint = checkpoint

        # Store using base checkpointer
        return self.base_checkpointer.put(
            config, modified_checkpoint, metadata, new_versions
        )

    def get(self, config: RunnableConfig) -> Checkpoint | None:
        """Retrieve checkpoint."""
        return self.base_checkpointer.get(config)

    def list(
        self,
        config: RunnableConfig | None,
        *,
        filter: dict[str, Any] | None = None,
        before: RunnableConfig | None = None,
        limit: int | None = None,
    ) -> Any:  # Iterator[CheckpointTuple]
        """List checkpoints."""
        return self.base_checkpointer.list(
            config, filter=filter, before=before, limit=limit
        )


def demo_buffer_memory():
    """Demo 1: Buffer Memory - Store all messages (default)."""
    print("\n" + "=" * 80)
    print("DEMO 1: Buffer Memory (Default MemorySaver)")
    print("=" * 80)
    print("Stores ALL conversation history")
    print()

    llm = get_gemini_llm(temperature=0.7, model="gemini-pro")

    # Default MemorySaver stores all messages
    memory = MemorySaver()
    agent = create_agent(
        llm,
        tools,
        checkpointer=memory,
        system_prompt="You are a helpful assistant.",
    )

    config = {"configurable": {"thread_id": "buffer-demo"}}

    messages = [
        "Hi! My name is Alice.",
        "What's the capital of France?",
        "Do you remember my name?",
    ]

    for msg in messages:
        print(f"User: {msg}")
        result = agent.invoke(
            {"messages": [{"role": "user", "content": msg}]},
            config=config,
        )
        response = result.get("messages", [])[-1].content
        print(f"AI: {response}\n")

    print("✅ All messages stored (checkpointed)")
    print()


def demo_window_memory():
    """Demo 2: Window Memory - Keep only last K messages."""
    print("\n" + "=" * 80)
    print("DEMO 2: Window Memory (Custom Checkpointer)")
    print("=" * 80)
    print("Keeps only last 3 messages")
    print()

    llm = get_gemini_llm(temperature=0.7, model="gemini-pro")

    # Custom windowed checkpointer
    memory = WindowedCheckpointer(window_size=3)
    agent = create_agent(
        llm,
        tools,
        checkpointer=memory,
        system_prompt="You are a helpful assistant.",
    )

    config = {"configurable": {"thread_id": "window-demo"}}

    messages = [
        "Hi! My name is Bob.",
        "I live in New York.",
        "I like pizza.",
        "What's my name?",  # May not remember (too old)
        "Where do I live?",  # May not remember (too old)
        "What do I like?",  # Should remember (recent)
    ]

    for msg in messages:
        print(f"User: {msg}")
        result = agent.invoke(
            {"messages": [{"role": "user", "content": msg}]},
            config=config,
        )
        response = result.get("messages", [])[-1].content
        print(f"AI: {response}\n")

    print("✅ Only last 3 messages kept")
    print()


def demo_summary_memory():
    """Demo 3: Summary Memory - Summarize old messages."""
    print("\n" + "=" * 80)
    print("DEMO 3: Summary Memory (Custom Checkpointer)")
    print("=" * 80)
    print("Summarizes old messages, keeps recent ones")
    print()

    llm = get_gemini_llm(temperature=0.7, model="gemini-pro")

    # Custom summary checkpointer
    memory = SummaryCheckpointer(llm=llm, summary_threshold=5)
    agent = create_agent(
        llm,
        tools,
        checkpointer=memory,
        system_prompt="You are a helpful assistant.",
    )

    config = {"configurable": {"thread_id": "summary-demo"}}

    messages = [
        "Hi! My name is Carol and I'm a software engineer.",
        "I've been working with Python for 5 years.",
        "I'm interested in machine learning and AI.",
        "Can you summarize what you know about me?",
    ]

    for msg in messages:
        print(f"User: {msg}")
        result = agent.invoke(
            {"messages": [{"role": "user", "content": msg}]},
            config=config,
        )
        response = result.get("messages", [])[-1].content
        print(f"AI: {response}\n")

    print("✅ Old messages summarized, recent ones kept")
    print()


def main():
    """Run all advanced memory demos."""
    print("=" * 80)
    print("ADVANCED MEMORY PATTERNS IN LANGCHAIN 1.0 / LANGGRAPH")
    print("=" * 80)
    print("\nDemonstrating modern memory strategies using checkpointing")

    demo_buffer_memory()
    demo_window_memory()
    demo_summary_memory()

    print("\n" + "=" * 80)
    print("MEMORY PATTERNS COMPARISON")
    print("=" * 80)
    print(
        """
1. Buffer Memory (MemorySaver)
   - Stores: ALL messages
   - Implementation: Default MemorySaver
   - Use when: Short conversations, need full context

2. Window Memory (WindowedCheckpointer)
   - Stores: Last K messages
   - Implementation: Custom checkpointer with slicing
   - Use when: Want to limit context size

3. Summary Memory (SummaryCheckpointer)
   - Stores: Summary + recent messages
   - Implementation: Custom checkpointer with LLM summarization
   - Use when: Long conversations, need key points

KEY DIFFERENCES FROM LEGACY LANGCHAIN:
- No separate memory classes
- Memory managed through checkpointing + message manipulation
- More flexible and composable
- Works seamlessly with create_agent()
- Can combine patterns (e.g., window + summary)

MODERN APPROACH:
- Use LangGraph checkpointing as foundation
- Implement custom checkpointers for advanced patterns
- Manipulate messages list before/after checkpointing
- Leverage state management for complex scenarios
    """
    )
    print("=" * 80)


if __name__ == "__main__":
    main()
