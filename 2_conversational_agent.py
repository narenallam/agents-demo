"""
Conversational Agent with Memory

This demonstrates an agent that:
- Maintains conversation history
- Remembers context from previous interactions
- Can use tools while maintaining memory
"""

import os
from dotenv import load_dotenv
from langchain.tools import tool
from langchain.agents import create_agent
from datetime import datetime
from langgraph.checkpoint.memory import MemorySaver
from gemini_helpers import get_gemini_llm

# Load environment variables
load_dotenv()


# Define tools using @tool decorator
@tool
def get_current_time(dummy: str = "") -> str:
    """Returns the current date and time"""
    return f"Current time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"


@tool
def search_mock_database(query: str) -> str:
    """Mock database search"""
    # Simulated database
    database = {
        "naren": "Naren Allam is an AI Engineer working with Gemini models",
        "weather": "The weather today is sunny and pleasant",
        "langchain": "LangChain is a framework for building LLM applications",
    }

    query_lower = query.lower()
    for key, value in database.items():
        if key in query_lower:
            return value

    return "No information found in the database"


# Create tools list
tools = [get_current_time, search_mock_database]


def main():
    """Run the conversational agent"""

    # Initialize LLM (using Gemini API)
    llm = get_gemini_llm(temperature=0.7, model="gemini-2.5-flash")

    # Create memory saver for conversation persistence
    # This replaces the old ConversationBufferMemory
    memory = MemorySaver()

    # Create agent with system prompt and memory
    # create_agent is the new LangChain 1.0 standard
    agent = create_agent(
        llm,
        tools,
        checkpointer=memory,
        system_prompt=(
            "Have a conversation with the human, answering "
            "questions as best you can. You have access to tools that "
            "can help you. Remember the conversation history and refer "
            "to it when needed."
        ),
    )

    print("=" * 80)
    print("Conversational Agent Demo (with Memory)")
    print("Type 'exit' to quit")
    print("=" * 80)

    # Use a thread_id to maintain conversation continuity
    config = {"configurable": {"thread_id": "conversation-1"}}

    # Interactive conversation loop
    while True:
        user_input = input("\nYou: ")

        if user_input.lower() in ["exit", "quit", "bye"]:
            print("\nAgent: Goodbye! Have a great day!")
            break

        if not user_input.strip():
            continue

        print("\nAgent:")

        # Invoke agent with messages format (LangChain 1.0 pattern)
        result = agent.invoke(
            {"messages": [{"role": "user", "content": user_input}]}, config=config
        )

        # Extract the final answer from messages
        messages = result.get("messages", [])
        answer = messages[-1].content if messages else "No response"

        print(f"\n{answer}\n")
        print("─" * 80)


if __name__ == "__main__":
    main()
