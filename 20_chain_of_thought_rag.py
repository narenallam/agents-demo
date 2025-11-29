"""
Chain of Thought (CoT) Prompting Techniques

This demonstrates:
- Zero-shot CoT
- Few-shot CoT
- Self-consistency CoT
- CoT with RAG
- Tree of Thought (ToT)
- Graph of Thought (GoT)

Target Learning: Master advanced prompting techniques
"""

import os
from dotenv import load_dotenv
from langchain_ollama import ChatOllama
from langchain.prompts import ChatPromptTemplate, FewShotChatMessagePromptTemplate
from langchain.chains import LLMChain
from typing import List, Dict
import json

load_dotenv()


def demo_zero_shot_cot():
    """Demo 1: Zero-shot Chain of Thought"""
    
    print("\n" + "="*80)
    print("DEMO 1: Zero-Shot Chain of Thought")
    print("="*80)
    print("Add 'Let's think step by step' to enable reasoning")
    
    llm = ChatOllama(
        model=os.getenv("OLLAMA_MODEL", "llama3.1:8b-instruct-q8_0"),
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        temperature=0.3
    )
    
    # Without CoT
    direct_prompt = ChatPromptTemplate.from_template(
        "Q: {question}\nA:"
    )
    
    # With CoT
    cot_prompt = ChatPromptTemplate.from_template(
        "Q: {question}\nA: Let's think step by step."
    )
    
    question = "If a store has 15 apples and sells 40% of them, then receives 8 more, how many apples does it have?"
    
    print(f"\nQuestion: {question}\n")
    
    print("WITHOUT Chain of Thought:")
    direct_chain = LLMChain(llm=llm, prompt=direct_prompt)
    direct_answer = direct_chain.run(question=question)
    print(direct_answer)
    
    print("\nWITH Chain of Thought:")
    cot_chain = LLMChain(llm=llm, prompt=cot_prompt)
    cot_answer = cot_chain.run(question=question)
    print(cot_answer)


def demo_few_shot_cot():
    """Demo 2: Few-shot Chain of Thought"""
    
    print("\n" + "="*80)
    print("DEMO 2: Few-Shot Chain of Thought")
    print("="*80)
    print("Provide examples with step-by-step reasoning")
    
    llm = ChatOllama(
        model=os.getenv("OLLAMA_MODEL", "llama3.1:8b-instruct-q8_0"),
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        temperature=0.3
    )
    
    # Define examples with reasoning
    examples = [
        {
            "question": "Roger has 5 tennis balls. He buys 2 more cans of tennis balls. Each can has 3 tennis balls. How many tennis balls does he have now?",
            "reasoning": """Step 1: Roger starts with 5 tennis balls.
Step 2: He buys 2 cans, each with 3 balls = 2 × 3 = 6 balls
Step 3: Total = 5 + 6 = 11 balls
Answer: 11 tennis balls"""
        },
        {
            "question": "A school has 3 classes. Each class has 25 students. If 15 students are absent today, how many students are present?",
            "reasoning": """Step 1: Total students = 3 classes × 25 students = 75 students
Step 2: Students absent = 15
Step 3: Students present = 75 - 15 = 60
Answer: 60 students"""
        }
    ]
    
    # Create few-shot prompt
    example_prompt = ChatPromptTemplate.from_messages([
        ("human", "{question}"),
        ("ai", "{reasoning}")
    ])
    
    few_shot_prompt = FewShotChatMessagePromptTemplate(
        example_prompt=example_prompt,
        examples=examples
    )
    
    final_prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a helpful math tutor. Show your step-by-step reasoning."),
        few_shot_prompt,
        ("human", "{question}")
    ])
    
    question = "A library has 120 books. It lends out 25% of them and receives 30 new books as donations. How many books does it have now?"
    
    print(f"\nQuestion: {question}\n")
    
    chain = LLMChain(llm=llm, prompt=final_prompt)
    answer = chain.run(question=question)
    print("Answer with few-shot CoT:")
    print(answer)


def demo_self_consistency_cot():
    """Demo 3: Self-Consistency with CoT"""
    
    print("\n" + "="*80)
    print("DEMO 3: Self-Consistency Chain of Thought")
    print("="*80)
    print("Generate multiple reasoning paths and pick most consistent answer")
    
    llm = ChatOllama(
        model=os.getenv("OLLAMA_MODEL", "llama3.1:8b-instruct-q8_0"),
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        temperature=0.7  # Higher temperature for diversity
    )
    
    cot_prompt = ChatPromptTemplate.from_template(
        "Q: {question}\nA: Let's solve this step by step."
    )
    
    question = "If it takes 5 machines 5 minutes to make 5 widgets, how long would it take 100 machines to make 100 widgets?"
    
    print(f"\nQuestion: {question}\n")
    
    # Generate multiple reasoning paths
    num_paths = 3
    answers = []
    
    chain = LLMChain(llm=llm, prompt=cot_prompt)
    
    for i in range(num_paths):
        response = chain.run(question=question)
        answers.append(response)
        print(f"Reasoning Path {i+1}:")
        print(response)
        print()
    
    # In production, you'd parse and find consensus answer
    print("Self-consistency: Compare multiple paths to find most reliable answer")


def demo_cot_with_verification():
    """Demo 4: CoT with Self-Verification"""
    
    print("\n" + "="*80)
    print("DEMO 4: Chain of Thought with Self-Verification")
    print("="*80)
    print("Generate answer, then verify it")
    
    llm = ChatOllama(
        model=os.getenv("OLLAMA_MODEL", "llama3.1:8b-instruct-q8_0"),
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        temperature=0.3
    )
    
    # Step 1: Generate answer with reasoning
    solve_prompt = ChatPromptTemplate.from_template(
        "Solve this step by step:\n\n{question}\n\nSolution:"
    )
    
    # Step 2: Verify the answer
    verify_prompt = ChatPromptTemplate.from_template(
        """Given this solution to a problem, verify if it's correct.

Problem: {question}

Solution: {solution}

Verification (check each step and confirm if answer is correct):"""
    )
    
    question = "A train travels 60 km in 40 minutes. What is its speed in km/h?"
    
    print(f"\nQuestion: {question}\n")
    
    # Solve
    solve_chain = LLMChain(llm=llm, prompt=solve_prompt)
    solution = solve_chain.run(question=question)
    print("Initial Solution:")
    print(solution)
    print()
    
    # Verify
    verify_chain = LLMChain(llm=llm, prompt=verify_prompt)
    verification = verify_chain.run(question=question, solution=solution)
    print("Verification:")
    print(verification)


def demo_tree_of_thought():
    """Demo 5: Tree of Thought (ToT)"""
    
    print("\n" + "="*80)
    print("DEMO 5: Tree of Thought (ToT)")
    print("="*80)
    print("Explore multiple reasoning branches, evaluate, and select best path")
    
    llm = ChatOllama(
        model=os.getenv("OLLAMA_MODEL", "llama3.1:8b-instruct-q8_0"),
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        temperature=0.7
    )
    
    # Generate multiple initial approaches
    branch_prompt = ChatPromptTemplate.from_template(
        """For the following problem, suggest 3 different approaches to solve it.

Problem: {problem}

Approach 1:
Approach 2:
Approach 3:"""
    )
    
    # Evaluate each approach
    evaluate_prompt = ChatPromptTemplate.from_template(
        """Evaluate this approach for solving the problem. Rate its likelihood of success (1-10).

Problem: {problem}
Approach: {approach}

Evaluation (rating and reasoning):"""
    )
    
    problem = "Design a system to recommend products to users based on their browsing history and preferences."
    
    print(f"\nProblem: {problem}\n")
    
    # Generate branches
    branch_chain = LLMChain(llm=llm, prompt=branch_prompt)
    branches = branch_chain.run(problem=problem)
    print("Generated Approaches:")
    print(branches)
    print()
    
    # In full ToT, you'd:
    # 1. Generate multiple branches
    # 2. Evaluate each branch
    # 3. Expand promising branches
    # 4. Prune unpromising branches
    # 5. Select best path to solution
    
    print("ToT Process:")
    print("1. Generate multiple solution approaches")
    print("2. Evaluate each approach")
    print("3. Expand most promising branches")
    print("4. Continue until solution found")


def demo_graph_of_thought():
    """Demo 6: Graph of Thought (GoT)"""
    
    print("\n" + "="*80)
    print("DEMO 6: Graph of Thought (GoT)")
    print("="*80)
    print("Create graph of interconnected reasoning steps")
    
    llm = ChatOllama(
        model=os.getenv("OLLAMA_MODEL", "llama3.1:8b-instruct-q8_0"),
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        temperature=0.5
    )
    
    # Step 1: Break down into components
    decompose_prompt = ChatPromptTemplate.from_template(
        """Break down this complex question into key components or sub-questions.

Question: {question}

Components:"""
    )
    
    # Step 2: Show relationships
    relate_prompt = ChatPromptTemplate.from_template(
        """Given these components of a problem, describe how they relate to each other.

Components:
{components}

Relationships:"""
    )
    
    question = "How can we build a sustainable and scalable cloud infrastructure for a growing startup?"
    
    print(f"\nComplex Question: {question}\n")
    
    # Decompose
    decompose_chain = LLMChain(llm=llm, prompt=decompose_prompt)
    components = decompose_chain.run(question=question)
    print("Components:")
    print(components)
    print()
    
    # Show relationships
    relate_chain = LLMChain(llm=llm, prompt=relate_prompt)
    relationships = relate_chain.run(components=components)
    print("Relationships (Graph Structure):")
    print(relationships)
    print()
    
    print("GoT creates a graph where:")
    print("- Nodes = reasoning steps or concepts")
    print("- Edges = relationships/dependencies")
    print("- Allows non-linear, iterative reasoning")


def main():
    """Main function"""
    
    print("="*80)
    print("CHAIN OF THOUGHT & ADVANCED PROMPTING")
    print("="*80)
    
    demo_zero_shot_cot()
    demo_few_shot_cot()
    demo_self_consistency_cot()
    demo_cot_with_verification()
    demo_tree_of_thought()
    demo_graph_of_thought()
    
    print("\n" + "="*80)
    print("PROMPTING TECHNIQUES COMPARISON")
    print("="*80)
    print("""
1. Zero-Shot CoT
   Trigger: "Let's think step by step"
   ✓ Simple to implement
   ✓ Works without examples
   ✗ Less reliable than few-shot
   Use: General reasoning tasks

2. Few-Shot CoT
   Provide: Examples with reasoning
   ✓ More accurate
   ✓ Guides format
   ✗ Requires good examples
   Use: When you have quality examples

3. Self-Consistency CoT
   Method: Multiple paths → pick consensus
   ✓ More reliable
   ✓ Self-correcting
   ✗ Computationally expensive
   Use: Critical decisions

4. CoT with Verification
   Process: Solve → verify → correct
   ✓ Catches errors
   ✓ Improves accuracy
   ✗ Extra LLM calls
   Use: Math, logic problems

5. Tree of Thought (ToT)
   Structure: Branching exploration
   ✓ Explores alternatives
   ✓ Systematic search
   ✗ Complex to implement
   Use: Creative problem solving

6. Graph of Thought (GoT)
   Structure: Graph of concepts
   ✓ Non-linear reasoning
   ✓ Shows relationships
   ✗ Most complex
   Use: Complex, interconnected problems

Performance Gains:
- Zero-shot CoT: +15-20% accuracy
- Few-shot CoT: +25-35% accuracy
- Self-consistency: +30-40% accuracy
- ToT: +40-50% on complex problems
- GoT: Best for multi-faceted problems

Cost Considerations:
- Zero-shot: 1x cost
- Few-shot: 1-2x cost (longer prompts)
- Self-consistency: 3-5x cost (multiple generations)
- ToT: 5-10x cost (tree exploration)
- GoT: 10-20x cost (graph construction)
    """)
    print("="*80)


if __name__ == "__main__":
    main()

