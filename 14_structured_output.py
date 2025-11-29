"""
Structured Output and Tool Calling

This demonstrates:
- Pydantic models for structured outputs
- Type-safe tool calling
- Output parsing
- Validation and error handling
"""

import os
from dotenv import load_dotenv
from langchain_ollama import ChatOllama
from langchain.tools import tool
from langchain.agents import AgentExecutor, create_react_agent
from langchain.prompts import PromptTemplate
from langchain.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field, validator
from typing import List, Optional
from datetime import datetime

# Load environment variables
load_dotenv()


# ============================================================================
# PYDANTIC MODELS FOR STRUCTURED OUTPUTS
# ============================================================================

class Person(BaseModel):
    """Information about a person"""
    name: str = Field(description="Full name of the person")
    age: int = Field(description="Age in years", ge=0, le=150)
    email: str = Field(description="Email address")
    occupation: Optional[str] = Field(description="Job or profession")
    
    @validator('email')
    def email_must_be_valid(cls, v):
        if '@' not in v:
            raise ValueError('must contain @')
        return v


class TaskItem(BaseModel):
    """A task item with metadata"""
    title: str = Field(description="Task title")
    description: str = Field(description="Detailed description")
    priority: int = Field(description="Priority 1-5, where 5 is highest", ge=1, le=5)
    due_date: Optional[str] = Field(description="Due date in YYYY-MM-DD format")
    tags: List[str] = Field(description="List of tags/categories")


class ResearchSummary(BaseModel):
    """Summary of research findings"""
    topic: str = Field(description="Research topic")
    key_findings: List[str] = Field(description="List of key findings (3-5 points)")
    confidence_score: float = Field(description="Confidence in findings (0.0-1.0)", ge=0.0, le=1.0)
    sources: List[str] = Field(description="List of source references")
    next_steps: List[str] = Field(description="Recommended next steps")


class CodeReview(BaseModel):
    """Code review results"""
    code_quality: int = Field(description="Quality score 1-10", ge=1, le=10)
    issues_found: List[str] = Field(description="List of issues identified")
    strengths: List[str] = Field(description="Code strengths")
    suggestions: List[str] = Field(description="Improvement suggestions")
    approved: bool = Field(description="Whether code is approved")


# ============================================================================
# DEMOS
# ============================================================================

def demo_basic_structured_output():
    """Demo 1: Basic Structured Output with Pydantic"""
    print("\n" + "="*80)
    print("DEMO 1: Basic Structured Output")
    print("="*80)
    
    llm = ChatOllama(
        model=os.getenv("OLLAMA_MODEL", "llama3.1:8b-instruct-q8_0"),
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        temperature=0.3
    )
    
    # Create parser for Person model
    parser = PydanticOutputParser(pydantic_object=Person)
    
    prompt = PromptTemplate(
        template="""Extract person information from the following text.

{format_instructions}

Text: {text}

Output:""",
        input_variables=["text"],
        partial_variables={"format_instructions": parser.get_format_instructions()}
    )
    
    text = "John Doe is a 30-year-old software engineer. His email is john.doe@example.com"
    
    print(f"Input text: {text}\n")
    
    formatted_prompt = prompt.format(text=text)
    response = llm.invoke(formatted_prompt)
    
    try:
        parsed_output = parser.parse(response.content)
        print("Parsed output (Pydantic model):")
        print(f"  Name: {parsed_output.name}")
        print(f"  Age: {parsed_output.age}")
        print(f"  Email: {parsed_output.email}")
        print(f"  Occupation: {parsed_output.occupation}")
        print()
    except Exception as e:
        print(f"Parsing error: {e}")
        print(f"Raw output: {response.content}\n")


def demo_complex_structured_output():
    """Demo 2: Complex Structured Output"""
    print("\n" + "="*80)
    print("DEMO 2: Complex Structured Output (Task Management)")
    print("="*80)
    
    llm = ChatOllama(
        model=os.getenv("OLLAMA_MODEL", "llama3.1:8b-instruct-q8_0"),
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        temperature=0.3
    )
    
    parser = PydanticOutputParser(pydantic_object=TaskItem)
    
    prompt = PromptTemplate(
        template="""Create a task item from the following description.

{format_instructions}

Description: {description}

Output:""",
        input_variables=["description"],
        partial_variables={"format_instructions": parser.get_format_instructions()}
    )
    
    description = "Build a new feature for user authentication by next Friday. This is high priority and relates to security and backend development."
    
    print(f"Task description: {description}\n")
    
    formatted_prompt = prompt.format(description=description)
    response = llm.invoke(formatted_prompt)
    
    try:
        task = parser.parse(response.content)
        print("Created task:")
        print(f"  Title: {task.title}")
        print(f"  Description: {task.description}")
        print(f"  Priority: {task.priority}/5")
        print(f"  Due date: {task.due_date}")
        print(f"  Tags: {', '.join(task.tags)}")
        print()
    except Exception as e:
        print(f"Parsing error: {e}")
        print(f"Raw output: {response.content}\n")


def demo_tool_with_structured_output():
    """Demo 3: Tools with Structured Outputs"""
    print("\n" + "="*80)
    print("DEMO 3: Tools with Structured Outputs")
    print("="*80)
    
    @tool
    def analyze_code(code: str) -> dict:
        """Analyze code and return structured review"""
        # Simulated analysis
        review = {
            "code_quality": 7,
            "issues_found": [
                "Missing type hints",
                "No docstring"
            ],
            "strengths": [
                "Clean logic",
                "Good variable names"
            ],
            "suggestions": [
                "Add type hints for better IDE support",
                "Add docstring to explain function purpose"
            ],
            "approved": True
        }
        return review
    
    @tool
    def create_task(title: str, priority: int) -> dict:
        """Create a new task with given title and priority"""
        task = {
            "id": f"TASK-{datetime.now().strftime('%Y%m%d%H%M%S')}",
            "title": title,
            "priority": priority,
            "status": "created",
            "created_at": datetime.now().isoformat()
        }
        return task
    
    # Test the tools
    print("\n1. Code Analysis Tool:")
    code_sample = "def add(a, b):\n    return a + b"
    result = analyze_code.invoke(code_sample)
    print(f"   Code: {code_sample}")
    print(f"   Review: {result}\n")
    
    print("2. Task Creation Tool:")
    result = create_task.invoke({"title": "Fix bug in login", "priority": 5})
    print(f"   Created: {result}")
    print()


def demo_agent_with_structured_tools():
    """Demo 4: Agent using tools with structured outputs"""
    print("\n" + "="*80)
    print("DEMO 4: Agent with Structured Output Tools")
    print("="*80)
    
    llm = ChatOllama(
        model=os.getenv("OLLAMA_MODEL", "llama3.1:8b-instruct-q8_0"),
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        temperature=0.3
    )
    
    @tool
    def get_user_info(user_id: str) -> dict:
        """Get user information by ID"""
        # Simulated database lookup
        users = {
            "user001": {
                "name": "Alice Johnson",
                "email": "alice@example.com",
                "role": "Engineer",
                "active": True
            },
            "user002": {
                "name": "Bob Smith",
                "email": "bob@example.com",
                "role": "Manager",
                "active": True
            }
        }
        return users.get(user_id, {"error": "User not found"})
    
    @tool
    def calculate_stats(numbers: str) -> dict:
        """Calculate statistics for a comma-separated list of numbers"""
        try:
            nums = [float(n.strip()) for n in numbers.split(',')]
            return {
                "count": len(nums),
                "sum": sum(nums),
                "average": sum(nums) / len(nums) if nums else 0,
                "min": min(nums) if nums else None,
                "max": max(nums) if nums else None
            }
        except:
            return {"error": "Invalid input"}
    
    tools = [get_user_info, calculate_stats]
    
    prompt = PromptTemplate.from_template("""Answer the following questions as best you can. You have access to the following tools:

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

Begin!

Question: {input}
Thought:{agent_scratchpad}""")
    
    agent = create_react_agent(llm, tools, prompt)
    agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=False, handle_parsing_errors=True)
    
    queries = [
        "Get information for user001",
        "Calculate statistics for these numbers: 10, 20, 30, 40, 50"
    ]
    
    for query in queries:
        print(f"\nQuery: {query}")
        print("-" * 80)
        result = agent_executor.invoke({"input": query})
        print(f"Result: {result['output']}\n")


def demo_validation():
    """Demo 5: Validation with Pydantic"""
    print("\n" + "="*80)
    print("DEMO 5: Data Validation")
    print("="*80)
    
    print("\n1. Valid person data:")
    try:
        valid_person = Person(
            name="Jane Doe",
            age=25,
            email="jane@example.com",
            occupation="Designer"
        )
        print(f"   ✓ Created: {valid_person.name}, {valid_person.email}")
    except Exception as e:
        print(f"   ✗ Error: {e}")
    
    print("\n2. Invalid email:")
    try:
        invalid_person = Person(
            name="John Doe",
            age=30,
            email="invalid-email",  # No @
            occupation="Engineer"
        )
        print(f"   ✓ Created: {invalid_person.name}")
    except Exception as e:
        print(f"   ✗ Validation Error: {e}")
    
    print("\n3. Invalid age:")
    try:
        invalid_person = Person(
            name="Old Person",
            age=200,  # Over 150
            email="old@example.com",
            occupation="Retired"
        )
        print(f"   ✓ Created: {invalid_person.name}")
    except Exception as e:
        print(f"   ✗ Validation Error: {e}")
    
    print()


def main():
    """Run all structured output demos"""
    print("="*80)
    print("STRUCTURED OUTPUT & TOOL CALLING")
    print("="*80)
    print("\nUsing Pydantic for type-safe, validated outputs\n")
    
    demo_basic_structured_output()
    demo_complex_structured_output()
    demo_tool_with_structured_output()
    demo_agent_with_structured_tools()
    demo_validation()
    
    print("\n" + "="*80)
    print("STRUCTURED OUTPUT BENEFITS")
    print("="*80)
    print("""
Why Use Structured Outputs?

1. Type Safety
   - Catch errors at development time
   - IDE autocomplete and type hints
   - Clear data contracts

2. Validation
   - Automatic data validation
   - Custom validators for complex rules
   - Clear error messages

3. Documentation
   - Self-documenting code
   - Field descriptions for LLM
   - Easy to understand data structures

4. Reliability
   - Consistent output format
   - Easier parsing and processing
   - Reduced runtime errors

5. Integration
   - Easy to serialize (JSON, dict)
   - Works with databases (via ORM)
   - Compatible with APIs

Best Practices:
✓ Define clear field descriptions
✓ Add validation rules
✓ Use appropriate types
✓ Provide default values where appropriate
✓ Document expected formats
    """)
    print("="*80)


if __name__ == "__main__":
    main()

