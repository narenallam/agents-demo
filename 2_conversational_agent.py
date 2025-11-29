"""
Conversational Agent with Memory

This demonstrates an agent that:
- Maintains conversation history
- Remembers context from previous interactions
- Can use tools while maintaining memory
"""

import os
from dotenv import load_dotenv
from langchain_ollama import ChatOllama
from langchain.tools import tool
from langchain.agents import AgentExecutor, create_react_agent
from langchain.prompts import PromptTemplate
from langchain.memory import ConversationBufferMemory
from datetime import datetime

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
        "langchain": "LangChain is a framework for building LLM applications"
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
    
    # Initialize LLM (using Ollama)
    llm = ChatOllama(
        model=os.getenv("OLLAMA_MODEL", "llama3.1:8b-instruct-q8_0"),
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        temperature=0.7
    )
    
    # Create memory for conversation history
    memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True)
    
    # Create a prompt template for the conversational agent
    prompt = PromptTemplate.from_template("""Have a conversation with the human, answering the following questions as best you can. You have access to the following tools:

{tools}

Use the following format:

Question: the input question you must answer
Thought: you should always think about what to do
Action: the action to take, should be one of [{tool_names}]
Action Input: the input to the action
Observation: the result of the action
... (this Thought/Action/Action Input/Observation can repeat N times)
Thought: I now know the final answer
Final Answer: the final answer to the original input question

Previous conversation:
{chat_history}

Begin!

Question: {input}
Thought:{agent_scratchpad}""")
    
    # Create agent with memory
    agent = create_react_agent(llm, tools, prompt)
    agent_executor = AgentExecutor(agent=agent, tools=tools, memory=memory, verbose=False, handle_parsing_errors=True)
    
    print("=" * 80)
    print("Conversational Agent Demo (with Memory)")
    print("Type 'exit' to quit")
    print("=" * 80)
    
    # Interactive conversation loop
    while True:
        user_input = input("\n You: ")
        
        if user_input.lower() in ['exit', 'quit', 'bye']:
            print("\nAgent: Goodbye! Have a great day!")
            break
        
        if not user_input.strip():
            continue
        
        print("\nAgent:")
        
        # Invoke agent with memory
        result = agent_executor.invoke({"input": user_input})
        
        # Get the final response
        answer = result.get("output", "No response generated")
        
        print(f"\n{answer}\n")
        print("─" * 80)


if __name__ == "__main__":
    main()
