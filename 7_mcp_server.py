"""
MCP Server using fastMCP

This demonstrates creating a proper MCP server using the fastMCP library:
- Exposes tools via MCP protocol
- Provides resources (knowledge base)
- Offers prompt templates
- Standards-compliant implementation
"""

from fastmcp import FastMCP
from datetime import datetime
import os

# Create MCP server
mcp = FastMCP("Demo MCP Server")


# ============================================================================
# TOOLS - Functions that can be called by MCP clients
# ============================================================================

@mcp.tool()
def get_current_time(format: str = "%Y-%m-%d %H:%M:%S") -> str:
    """Get the current date and time in the specified format.
    
    Args:
        format: Python strftime format string (default: YYYY-MM-DD HH:MM:SS)
    
    Returns:
        Current time as a formatted string
    """
    return datetime.now().strftime(format)


@mcp.tool()
def calculate(expression: str) -> dict:
    """Safely evaluate a mathematical expression.
    
    Args:
        expression: Mathematical expression (e.g., "2 + 2", "10 * 5")
    
    Returns:
        Dictionary with result or error message
    """
    try:
        # Safe evaluation - only allow basic math operations
        allowed_chars = set("0123456789+-*/() .")
        if not all(c in allowed_chars for c in expression):
            return {"error": "Invalid characters in expression"}
        
        result = eval(expression, {"__builtins__": {}}, {})
        return {
            "expression": expression,
            "result": result
        }
    except Exception as e:
        return {
            "expression": expression,
            "error": str(e)
        }


@mcp.tool()
def text_transform(text: str, operation: str = "upper") -> dict:
    """Transform text using various operations.
    
    Args:
        text: Input text to transform
        operation: One of: upper, lower, reverse, capitalize, title
    
    Returns:
        Dictionary with the transformed text
    """
    operations = {
        "upper": lambda t: t.upper(),
        "lower": lambda t: t.lower(),
        "reverse": lambda t: t[::-1],
        "capitalize": lambda t: t.capitalize(),
        "title": lambda t: t.title()
    }
    
    if operation not in operations:
        return {
            "error": f"Unknown operation '{operation}'",
            "available": list(operations.keys())
        }
    
    return {
        "original": text,
        "operation": operation,
        "result": operations[operation](text)
    }


@mcp.tool()
def word_analysis(text: str) -> dict:
    """Analyze text and return statistics.
    
    Args:
        text: Text to analyze
    
    Returns:
        Dictionary with character count, word count, and line count
    """
    words = text.split()
    lines = text.split('\n')
    
    return {
        "character_count": len(text),
        "word_count": len(words),
        "line_count": len(lines),
        "avg_word_length": sum(len(w) for w in words) / len(words) if words else 0
    }


# ============================================================================
# RESOURCES - Static or dynamic data accessible via URI
# ============================================================================

@mcp.resource("kb://langchain")
def langchain_knowledge() -> str:
    """LangChain framework information."""
    return """LangChain is a framework for developing applications powered by language models.
    
Key Features:
- Composable components for working with LLMs
- Chains for combining multiple components
- Agents for reasoning and tool usage
- Memory for maintaining conversation state
- Integration with various LLM providers

Use Cases:
- Chatbots and conversational AI
- Document analysis and Q&A
- Code generation and analysis
- Data extraction and summarization
"""


@mcp.resource("kb://mcp-protocol")
def mcp_protocol_knowledge() -> str:
    """Model Context Protocol information."""
    return """Model Context Protocol (MCP) is a standardized protocol for sharing context 
between AI applications and external data sources.

Key Concepts:
- Tools: Callable functions exposed by servers
- Resources: Data accessible via URIs (e.g., kb://, file://)
- Prompts: Reusable prompt templates
- Client-Server Architecture

Benefits:
- Standardized context sharing
- Interoperability between AI applications
- Modular tool and data provider ecosystem
"""


@mcp.resource("kb://agent-patterns")
def agent_patterns_knowledge() -> str:
    """Common agent design patterns."""
    return """Agent Design Patterns:

1. ReAct (Reasoning + Acting)
   - Agent alternates between reasoning and taking actions
   - Uses tools to gather information and accomplish tasks

2. Orchestrator Pattern
   - Central agent delegates tasks to specialized sub-agents
   - Aggregates results from multiple agents

3. Hierarchical Multi-Agent
   - Agents organized in hierarchy (executive, manager, worker)
   - Task delegation and escalation

4. Swarm Intelligence
   - Decentralized agents with emergent collective behavior
   - Useful for optimization and consensus

5. A2A (Agent-to-Agent)
   - Direct communication between agents via messages
   - Collaborative problem solving
"""


# ============================================================================
# PROMPTS - Reusable prompt templates
# ============================================================================

@mcp.prompt()
def code_review_prompt(code: str, language: str = "python") -> list:
    """Generate a code review prompt.
    
    Args:
        code: Code to review
        language: Programming language
    
    Returns:
        List of message dictionaries for the LLM
    """
    return [
        {
            "role": "user",
            "content": f"""Please review the following {language} code and provide:

1. Code Quality Assessment
   - Readability and style
   - Adherence to best practices
   
2. Potential Issues
   - Bugs or logical errors
   - Performance concerns
   - Security vulnerabilities
   
3. Suggestions for Improvement
   - Refactoring opportunities
   - Better approaches
   
Code:
```{language}
{code}
```

Provide a detailed review:"""
        }
    ]


@mcp.prompt()
def explain_concept_prompt(concept: str, audience: str = "beginner", 
                          detail_level: str = "moderate") -> list:
    """Generate a concept explanation prompt.
    
    Args:
        concept: Concept to explain
        audience: Target audience (beginner, intermediate, expert)
        detail_level: Level of detail (brief, moderate, comprehensive)
    
    Returns:
        List of message dictionaries for the LLM
    """
    return [
        {
            "role": "user",
            "content": f"""Explain the concept of "{concept}" for a {audience} audience.

Detail level: {detail_level}

Please include:
1. Simple definition
2. Real-world analogy
3. Key points or components
4. Common use cases or applications
{"5. Common misconceptions" if detail_level == "comprehensive" else ""}

Explanation:"""
        }
    ]


@mcp.prompt()
def task_planning_prompt(task: str, constraints: list[str] = None) -> list:
    """Generate a task planning prompt.
    
    Args:
        task: Task to plan
        constraints: List of constraints or requirements
    
    Returns:
        List of message dictionaries for the LLM
    """
    constraints_text = ""
    if constraints:
        constraints_text = "\n\nConstraints:\n" + "\n".join(f"- {c}" for c in constraints)
    
    return [
        {
            "role": "user",
            "content": f"""Create a detailed step-by-step plan to accomplish the following task:

Task: {task}{constraints_text}

Please provide:
1. Break down the task into clear, actionable steps
2. Identify any dependencies between steps
3. Estimate time/effort for each step
4. Note any risks or challenges
5. Suggest resources or tools needed

Plan:"""
        }
    ]


# ============================================================================
# MAIN
# ============================================================================

def main():
    """Run the MCP server"""
    
    print("="*80)
    print("MCP SERVER (using fastMCP)")
    print("="*80)
    
    print("\n📋 Server Information:")
    print(f"   Name: {mcp.name}")
    print(f"   Framework: fastMCP")
    print(f"   Protocol: Model Context Protocol (MCP)")
    
    print("\n🔧 Available Tools:")
    print("   • get_current_time: Get current date/time")
    print("   • calculate: Evaluate math expressions") 
    print("   • text_transform: Transform text (upper, lower, etc)")
    print("   • word_analysis: Analyze text statistics")
    
    print("\n📚 Available Resources:")
    print("   • kb://langchain: LangChain framework info")
    print("   • kb://mcp-protocol: MCP protocol info")
    print("   • kb://agent-patterns: Agent design patterns")
    
    print("\n💬 Available Prompts:")
    print("   • code_review_prompt: Generate code review")
    print("   • explain_concept_prompt: Explain concepts")
    print("   • task_planning_prompt: Create task plans")
    
    # Demo tool calls
    print("\n" + "="*80)
    print("DEMO: Tool Calls")
    print("="*80)
    
    print("\n1. Get Current Time:")
    result = get_current_time()
    print(f"   {result}")
    
    print("\n2. Calculate 25 * 4 + 10:")
    result = calculate("25 * 4 + 10")
    print(f"   {result}")
    
    print("\n3. Transform text 'hello world':")
    result = text_transform("hello world", "title")
    print(f"   {result}")
    
    print("\n4. Analyze text:")
    result = word_analysis("The quick brown fox jumps over the lazy dog")
    print(f"   {result}")
    
    # Demo resource access
    print("\n" + "="*80)
    print("DEMO: Resource Access")
    print("="*80)
    
    print("\n1. LangChain Knowledge:")
    content = langchain_knowledge()
    print(f"   {content[:150]}...")
    
    # Demo prompt generation
    print("\n" + "="*80)
    print("DEMO: Prompt Generation")
    print("="*80)
    
    print("\n1. Code Review Prompt:")
    prompt = code_review_prompt("def hello():\n    print('world')")
    print(f"   Generated prompt with {len(prompt[0]['content'])} characters")
    
    print("\n" + "="*80)
    print("✅ MCP Server ready!")
    print("="*80)
    print("\nThis server exposes tools, resources, and prompts via MCP protocol.")
    print("\nTo run as actual MCP server:")
    print("  mcp run 7_mcp_server.py")
    print("\nTo connect with MCP client:")
    print("  python 7b_mcp_client.py")
    print("="*80)


if __name__ == "__main__":
    # Run in demo mode
    main()
