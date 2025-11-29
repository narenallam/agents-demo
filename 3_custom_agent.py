"""
Custom Agent from Scratch

This demonstrates building a custom agent with:
- Custom prompting strategy
- Manual tool invocation logic
- Full control over agent behavior
"""

import os
from dotenv import load_dotenv
from langchain_ollama import ChatOllama
from langchain.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain.tools import tool
from langchain.schema import AgentAction, AgentFinish
from typing import List, Union
import re

# Load environment variables
load_dotenv()


class SimpleCustomAgent:
    """A simple custom agent implementation"""
    
    def __init__(self, llm, tools: List, max_iterations: int = 5):
        self.llm = llm
        self.tools = {t.name: t for t in tools}
        self.max_iterations = max_iterations
        
        # Define the agent prompt
        self.prompt = ChatPromptTemplate.from_messages([
            ("system", """You are a helpful AI assistant with access to the following tools:

{tool_descriptions}

To use a tool, respond with:
Action: [tool_name]
Action Input: [input_to_tool]

When you have the final answer, respond with:
Final Answer: [your answer here]

Always think step by step and use tools when necessary."""),
            ("human", "{input}"),
            MessagesPlaceholder(variable_name="agent_scratchpad")
        ])
        
    def _get_tool_descriptions(self) -> str:
        """Get formatted tool descriptions"""
        descriptions = []
        for name, tool in self.tools.items():
            descriptions.append(f"- {name}: {tool.description}")
        return "\n".join(descriptions)
    
    def _parse_response(self, text: str) -> Union[AgentAction, AgentFinish]:
        """Parse LLM response to determine action or finish"""
        
        # Check for final answer
        if "Final Answer:" in text:
            answer = text.split("Final Answer:")[-1].strip()
            return AgentFinish(return_values={"output": answer}, log=text)
        
        # Parse action
        action_match = re.search(r"Action:\s*(.+?)\n", text)
        action_input_match = re.search(r"Action Input:\s*(.+?)(?:\n|$)", text)
        
        if action_match and action_input_match:
            action = action_match.group(1).strip()
            action_input = action_input_match.group(1).strip()
            return AgentAction(tool=action, tool_input=action_input, log=text)
        
        # If we can't parse, finish with the text as is
        return AgentFinish(return_values={"output": text}, log=text)
    
    def run(self, user_input: str, verbose: bool = True) -> str:
        """Run the agent"""
        
        agent_scratchpad = []
        
        for iteration in range(self.max_iterations):
            if verbose:
                print(f"\n{'='*80}")
                print(f"Iteration {iteration + 1}")
                print(f"{'='*80}\n")
            
            # Format the prompt
            formatted_prompt = self.prompt.format_messages(
                input=user_input,
                tool_descriptions=self._get_tool_descriptions(),
                agent_scratchpad=agent_scratchpad
            )
            
            # Get LLM response
            response = self.llm.invoke(formatted_prompt)
            response_text = response.content
            
            if verbose:
                print(f"Agent Thought:\n{response_text}\n")
            
            # Parse the response
            parsed = self._parse_response(response_text)
            
            # Check if agent is finished
            if isinstance(parsed, AgentFinish):
                if verbose:
                    print(f"{'='*80}\nAgent Finished!\n{'='*80}")
                return parsed.return_values["output"]
            
            # Execute the action
            tool_name = parsed.tool
            if tool_name not in self.tools:
                error_msg = f"Tool '{tool_name}' not found"
                if verbose:
                    print(f"Error: {error_msg}\n")
                agent_scratchpad.append(error_msg)
                continue
            
            if verbose:
                print(f"Executing Tool: {tool_name}")
                print(f"Input: {parsed.tool_input}\n")
            
            tool = self.tools[tool_name]
            observation = tool.invoke(parsed.tool_input)
            
            if verbose:
                print(f"Observation: {observation}\n")
            
            # Add to scratchpad
            agent_scratchpad.append(f"Action: {tool_name}\nAction Input: {parsed.tool_input}\nObservation: {observation}")
        
        return "Agent reached maximum iterations without finishing"


# Define tools using @tool decorator
@tool
def multiply(expression: str) -> str:
    """Multiply two numbers. Input format: 'number1,number2'"""
    try:
        nums = [float(x.strip()) for x in expression.split(',')]
        if len(nums) != 2:
            return "Error: Please provide exactly two numbers separated by comma"
        result = nums[0] * nums[1]
        return str(result)
    except Exception as e:
        return f"Error: {str(e)}"


@tool
def text_length(text: str) -> str:
    """Get the length of a text"""
    return str(len(text))


@tool
def to_uppercase(text: str) -> str:
    """Convert text to uppercase"""
    return text.upper()


def main():
    """Run the custom agent"""
    
    # Initialize LLM (using Ollama)
    llm = ChatOllama(
        model=os.getenv("OLLAMA_MODEL", "llama3.1:8b"),
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        temperature=0
    )
    
    # Define tools list
    tools = [multiply, text_length, to_uppercase]
    
    # Create agent
    agent = SimpleCustomAgent(llm, tools)
    
    # Test queries
    queries = [
        "What is 15 multiplied by 8?",
        "Convert 'hello world' to uppercase",
        "What is the length of the text 'LangChain is awesome'?"
    ]
    
    print("=" * 80)
    print("Custom Agent Demo")
    print("=" * 80)
    
    for query in queries:
        print(f"\n\nQuery: {query}")
        print("─" * 80)
        
        result = agent.run(query, verbose=True)
        
        print(f"\n{'─'*80}")
        print(f"Final Answer: {result}")
        print(f"{'─'*80}\n")


if __name__ == "__main__":
    main()
