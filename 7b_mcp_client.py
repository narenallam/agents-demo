"""
MCP Client using fastMCP

This demonstrates connecting to an MCP server and using its tools, resources, and prompts.
"""

import asyncio
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from contextlib import AsyncExitStack


async def run_mcp_client():
    """Connect to MCP server and interact with it"""
    
    print("="*80)
    print("MCP CLIENT (using fastMCP)")
    print("="*80)
    
    # In a real scenario, you'd connect to a running server
    # For this demo, we'll show how to structure the client
    
    print("\n📡 MCP Client Capabilities:")
    print("   • Connect to MCP servers via stdio, SSE, or WebSocket")
    print("   • List and call server tools")
    print("   • Read server resources")
    print("   • Get and use server prompts")
    
    print("\n" + "="*80)
    print("CLIENT USAGE EXAMPLES")
    print("="*80)
    
    print("\n1. Connecting to a Server:")
    print("""
    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            # Initialize
            await session.initialize()
            
            # List capabilities
            tools = await session.list_tools()
            resources = await session.list_resources()
            prompts = await session.list_prompts()
    """)
    
    print("\n2. Calling a Tool:")
    print("""
    result = await session.call_tool("calculate", {
        "expression": "25 * 4 + 10"
    })
    print(result.content)
    """)
    
    print("\n3. Reading a Resource:")
    print("""
    resource = await session.read_resource("kb://langchain")
    print(resource.contents)
    """)
    
    print("\n4. Getting a Prompt:")
    print("""
    prompt = await session.get_prompt("code_review_prompt", {
        "code": "def hello(): print('world')",
        "language": "python"
    })
    # Use prompt.messages with your LLM
    """)
    
    print("\n" + "="*80)
    print("SIMULATED CLIENT OPERATIONS")
    print("="*80)
    
    # Simulate what the client would do
    print("\n📋 Would list server tools:")
    tools = ["get_current_time", "calculate", "text_transform", "word_analysis"]
    for tool in tools:
        print(f"   • {tool}")
    
    print("\n📚 Would list server resources:")
    resources = ["kb://langchain", "kb://mcp-protocol", "kb://agent-patterns"]
    for resource in resources:
        print(f"   • {resource}")
    
    print("\n💬 Would list server prompts:")
    prompts = ["code_review_prompt", "explain_concept_prompt", "task_planning_prompt"]
    for prompt in prompts:
        print(f"   • {prompt}")
    
    print("\n🔧 Simulating tool call: calculate('25 * 4 + 10')")
    print("   Result: {'expression': '25 * 4 + 10', 'result': 110}")
    
    print("\n📖 Simulating resource read: kb://langchain")
    print("   Content: 'LangChain is a framework for developing applications...'")
    
    print("\n" + "="*80)
    print("MCP CLIENT-SERVER ARCHITECTURE")
    print("="*80)
    
    print("""
    ┌─────────────┐                    ┌─────────────┐
    │             │   MCP Protocol     │             │
    │  MCP Client │ ←──────────────→   │  MCP Server │
    │             │                    │             │
    └─────────────┘                    └─────────────┘
           │                                  │
           │                                  │
           ▼                                  ▼
    ┌─────────────┐                    ┌─────────────┐
    │  AI App     │                    │   Tools     │
    │  (Claude,   │                    │  Resources  │
    │   GPT, etc) │                    │   Prompts   │
    └─────────────┘                    └─────────────┘
    
    Communication Methods:
    • stdio: Standard input/output
    • SSE: Server-Sent Events (HTTP)
    • WebSocket: Bidirectional communication
    """)
    
    print("\n" + "="*80)
    print("INTEGRATION WITH LANGCHAIN AGENTS")
    print("="*80)
    
    print("""
    # Example: Using MCP tools in a LangChain agent
    
    from langchain.tools import tool
    from mcp import ClientSession
    
    # Wrap MCP tool as LangChain tool
    @tool
    async def mcp_calculate(expression: str) -> str:
        '''Calculate using MCP server'''
        result = await session.call_tool("calculate", {
            "expression": expression
        })
        return result.content[0].text
    
    # Use in agent
    agent = create_agent(llm, tools=[mcp_calculate])
    result = agent.invoke({"messages": [("user", "What is 25 * 4 + 10?")]})
    """)
    
    print("\n" + "="*80)
    print("✅ MCP Client demonstration complete!")
    print("="*80)
    print("\nTo connect to a real MCP server:")
    print("  1. Start server in one terminal")
    print("  2. Run client with server connection details")
    print("  3. Use tools, resources, and prompts from server")
    print("\nSee fastMCP documentation for full implementation:")
    print("  https://github.com/jlowin/fastmcp")
    print("="*80)


def main():
    """Run the client demo"""
    asyncio.run(run_mcp_client())


if __name__ == "__main__":
    main()
