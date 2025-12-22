"""
Advanced Memory Management Techniques (LEGACY)

NOTE: This demonstrates LEGACY memory patterns from LangChain < 1.0.
These classes are deprecated and moved to langchain-classic.

For modern LangChain 1.0 / LangGraph approaches, see:
- 2_conversational_agent.py: Basic checkpointing with MemorySaver
- 11b_advanced_memory_langgraph.py: Advanced patterns using custom
  checkpointers (windowed, summarization, etc.)

This file demonstrates different LEGACY memory strategies:
- ConversationBufferMemory: Stores all messages
- ConversationBufferWindowMemory: Stores last K messages
- ConversationSummaryMemory: Summarizes old messages
- ConversationSummaryBufferMemory: Hybrid approach

MODERN EQUIVALENTS (LangChain 1.0):
- Buffer Memory: Use MemorySaver (default)
- Window Memory: Use WindowedCheckpointer
  (see 11b_advanced_memory_langgraph.py)
- Summary Memory: Use SummaryCheckpointer
  (see 11b_advanced_memory_langgraph.py)
- Summary Buffer: Combine window + summary patterns

These legacy classes require langchain-classic package.
"""

import os
from dotenv import load_dotenv

# NOTE: langchain.memory moved to langchain-classic in LangChain 1.0+
# For new code, use LangGraph checkpointing (see 2_conversational_agent.py)
from langchain_classic.memory import (
    ConversationBufferMemory,
    ConversationBufferWindowMemory,
    ConversationSummaryMemory,
    ConversationSummaryBufferMemory,
)
from langchain_classic.chains import ConversationChain
from gemini_helpers import get_gemini_llm

# Load environment variables
load_dotenv()


def demo_buffer_memory():
    """Demo 1: ConversationBufferMemory - Stores all messages"""
    print("\n" + "=" * 80)
    print("DEMO 1: ConversationBufferMemory")
    print("=" * 80)
    print("Stores ALL conversation history")
    print()

    llm = get_gemini_llm(temperature=0.7, model="gemini-pro")

    memory = ConversationBufferMemory()
    conversation = ConversationChain(llm=llm, memory=memory, verbose=False)

    # Have a conversation
    messages = [
        "Hi! My name is Alice.",
        "What's the capital of France?",
        "Do you remember my name?",
    ]

    for msg in messages:
        print(f"User: {msg}")
        response = conversation.predict(input=msg)
        print(f"AI: {response}\n")

    print("Memory contents:")
    print(memory.load_memory_variables({}))
    print()


def demo_window_memory():
    """Demo 2: ConversationBufferWindowMemory - Stores last K messages"""
    print("\n" + "=" * 80)
    print("DEMO 2: ConversationBufferWindowMemory")
    print("=" * 80)
    print("Stores only the last K interactions (k=2 in this case)")
    print()

    llm = get_gemini_llm(temperature=0.7, model="gemini-pro")

    # Only keep last 2 interactions
    memory = ConversationBufferWindowMemory(k=2)
    conversation = ConversationChain(llm=llm, memory=memory, verbose=False)

    messages = [
        "Hi! My name is Bob.",
        "I live in New York.",
        "I like pizza.",
        "What's my name?",  # Should NOT remember (too old)
        "Where do I live?",  # Should NOT remember (too old)
        "What do I like?",  # Should remember (recent)
    ]

    for i, msg in enumerate(messages, 1):
        print(f"Message {i}: {msg}")
        response = conversation.predict(input=msg)
        print(f"AI: {response}\n")

    print("Memory contents (only last 2 interactions):")
    print(memory.load_memory_variables({}))
    print()


def demo_summary_memory():
    """Demo 3: ConversationSummaryMemory - Summarizes old messages"""
    print("\n" + "=" * 80)
    print("DEMO 3: ConversationSummaryMemory")
    print("=" * 80)
    print("Creates a running summary of the conversation")
    print()

    llm = get_gemini_llm(temperature=0.7, model="gemini-pro")

    memory = ConversationSummaryMemory(llm=llm)
    conversation = ConversationChain(llm=llm, memory=memory, verbose=False)

    messages = [
        "Hi! My name is Carol and I'm a software engineer.",
        "I've been working with Python for 5 years.",
        "I'm interested in machine learning and AI.",
        "Can you summarize what you know about me?",
    ]

    for msg in messages:
        print(f"User: {msg}")
        response = conversation.predict(input=msg)
        print(f"AI: {response}\n")

    print("Memory summary:")
    print(memory.load_memory_variables({}))
    print()


def demo_summary_buffer_memory():
    """Demo 4: ConversationSummaryBufferMemory - Hybrid approach"""
    print("\n" + "=" * 80)
    print("DEMO 4: ConversationSummaryBufferMemory")
    print("=" * 80)
    print("Keeps recent messages + summary of older ones")
    print()

    llm = get_gemini_llm(temperature=0.7, model="gemini-pro")

    # Summarize when token count exceeds max_token_limit
    memory = ConversationSummaryBufferMemory(llm=llm, max_token_limit=100)
    conversation = ConversationChain(llm=llm, memory=memory, verbose=False)

    messages = [
        "Hello! I'm David, a data scientist.",
        "I work at a tech company in San Francisco.",
        "I specialize in natural language processing.",
        "I also enjoy hiking on weekends.",
        "What do you know about my profession?",
    ]

    for msg in messages:
        print(f"User: {msg}")
        response = conversation.predict(input=msg)
        print(f"AI: {response}\n")

    print("Memory (summary + recent messages):")
    print(memory.load_memory_variables({}))
    print()


def demo_custom_memory_key():
    """Demo 5: Custom Memory Keys"""
    print("\n" + "=" * 80)
    print("DEMO 5: Custom Memory with Specific Keys")
    print("=" * 80)
    print("Store specific information with custom keys")
    print()

    # Note: LLM not needed for this demo - just showing memory storage
    memory = ConversationBufferMemory(
        memory_key="chat_history",
        input_key="user_input",
        output_key="ai_response",
    )

    # Manually add to memory
    memory.save_context(
        {"user_input": "What's 2+2?"},
        {"ai_response": "2+2 equals 4"},
    )
    memory.save_context(
        {"user_input": "What's the capital of Japan?"},
        {"ai_response": "The capital of Japan is Tokyo"},
    )

    print("Stored memory:")
    print(memory.load_memory_variables({}))
    print()


def main():
    """Run all memory demos"""
    print("=" * 80)
    print("ADVANCED MEMORY MANAGEMENT TECHNIQUES")
    print("=" * 80)
    print("\nDemonstrating different memory strategies for agents")

    demo_buffer_memory()
    demo_window_memory()
    demo_summary_memory()
    demo_summary_buffer_memory()
    demo_custom_memory_key()

    print("\n" + "=" * 80)
    print("MEMORY COMPARISON SUMMARY")
    print("=" * 80)
    print(
        """
1. ConversationBufferMemory
   - Stores: ALL messages
   - Pros: Complete history
   - Cons: Can get very long (expensive)
   - Use when: Short conversations, need full context

2. ConversationBufferWindowMemory
   - Stores: Last K interactions
   - Pros: Fixed size, predictable cost
   - Cons: Loses older context
   - Use when: Want to limit context size

3. ConversationSummaryMemory
   - Stores: Running summary
   - Pros: Compact, maintains key info
   - Cons: May lose details
   - Use when: Long conversations, need key points

4. ConversationSummaryBufferMemory
   - Stores: Recent messages + summary of older ones
   - Pros: Best of both worlds
   - Cons: More complex
   - Use when: Production apps, long conversations

MODERN APPROACH (LangChain 1.0+):
   - Use LangGraph's built-in checkpointing with MemorySaver
   - Provides automatic conversation persistence
   - Built into create_agent() via checkpointer parameter
   - See 2_conversational_agent.py for example
    """
    )
    print("=" * 80)


if __name__ == "__main__":
    main()
