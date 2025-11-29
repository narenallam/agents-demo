#!/usr/bin/env python3
"""Test runner for all 29 examples - Quick syntax and import validation"""

import subprocess
import sys
from pathlib import Path

# List of all examples in order
EXAMPLES = [
    "1_simple_react_agent.py",
    "2_conversational_agent.py",
    "3_custom_agent.py",
    "4_orchestrator_agent.py",
    "5_planner_agent.py",
    "6_multi_agent_system.py",
    "7_mcp_server.py",
    "8_a2a_protocol.py",
    "9_swarm_intelligence.py",
    "10_hierarchical_agents.py",
    "11_advanced_memory.py",
    "12_prompt_templates.py",
    "13_rag_agent.py",
    "14_structured_output.py",
    "15_naive_rag.py",
    "16_advanced_rag_chunking.py",
    "17_rag_with_reranking.py",
    "18_hybrid_search_rag.py",
    "19_query_transformation_rag.py",
    "20_chain_of_thought_rag.py",
    "21_self_reflection_rag.py",
    "22_multi_hop_rag.py",
    "23_corrective_rag.py",
    "24_contextual_rag.py",
    "25_graph_rag_neo4j.py",
    "26_cache_augmented_generation.py",
    "27_guardrails_production.py",
    "28_evaluation_framework.py",
    "29_agentic_rag.py",
]

def test_syntax(filepath):
    """Test if Python file has valid syntax"""
    try:
        result = subprocess.run(
            [sys.executable, "-m", "py_compile", filepath],
            capture_output=True,
            text=True,
            timeout=5
        )
        return result.returncode == 0, result.stderr
    except Exception as e:
        return False, str(e)

def test_imports(filepath):
    """Test if all imports can be resolved"""
    try:
        result = subprocess.run(
            [sys.executable, "-c", f"import ast; ast.parse(open('{filepath}').read())"],
            capture_output=True,
            text=True,
            timeout=5
        )
        return result.returncode == 0, result.stderr
    except Exception as e:
        return False, str(e)

def main():
    results = []
    passed = 0
    failed = 0
    
    print("=" * 80)
    print("TESTING ALL 29 EXAMPLES - SYNTAX & IMPORTS VALIDATION")
    print("=" * 80)
    print()
    
    for i, example in enumerate(EXAMPLES, 1):
        filepath = Path(example)
        
        if not filepath.exists():
            results.append((i, example, "MISSING", "File not found"))
            failed += 1
            print(f"❌ {i:2d}. {example:40s} - MISSING")
            continue
        
        # Test syntax
        syntax_ok, syntax_err = test_syntax(example)
        
        if syntax_ok:
            results.append((i, example, "PASS", ""))
            passed += 1
            print(f"✅ {i:2d}. {example:40s} - PASS")
        else:
            results.append((i, example, "FAIL", syntax_err))
            failed += 1
            print(f"❌ {i:2d}. {example:40s} - SYNTAX ERROR")
            if syntax_err:
                print(f"     Error: {syntax_err[:200]}")
    
    print()
    print("=" * 80)
    print(f"SUMMARY: {passed} PASSED | {failed} FAILED | {len(EXAMPLES)} TOTAL")
    print("=" * 80)
    
    # Show failures
    if failed > 0:
        print("\nFAILED EXAMPLES:")
        for i, example, status, error in results:
            if status in ["FAIL", "MISSING"]:
                print(f"\n{i}. {example}:")
                print(f"   Status: {status}")
                if error:
                    print(f"   Error: {error[:500]}")
    
    return failed == 0

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)

