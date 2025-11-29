#!/usr/bin/env python3
"""Runtime validation - Check imports and basic functionality"""

import ast
import sys
from pathlib import Path

# Test a few key examples
TEST_EXAMPLES = [
    "1_simple_react_agent.py",
    "2_conversational_agent.py", 
    "11_advanced_memory.py",
    "12_prompt_templates.py",
    "15_naive_rag.py",
    "20_chain_of_thought_rag.py",
    "27_guardrails_production.py",
]

def check_imports(filepath):
    """Extract and verify all imports from a file"""
    try:
        with open(filepath, 'r') as f:
            tree = ast.parse(f.read(), filename=filepath)
        
        imports = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imports.add(alias.name.split('.')[0])
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    imports.add(node.module.split('.')[0])
        
        # Try importing each
        missing = []
        for imp in imports:
            if imp in ['__future__']:
                continue
            try:
                __import__(imp)
            except ImportError:
                missing.append(imp)
        
        return len(missing) == 0, missing
    except Exception as e:
        return False, [str(e)]

def main():
    print("=" * 80)
    print("RUNTIME VALIDATION - Import Check")
    print("=" * 80)
    print()
    
    passed = 0
    failed = 0
    
    for example in TEST_EXAMPLES:
        filepath = Path(example)
        
        if not filepath.exists():
            print(f"❌ {example:45s} - MISSING")
            failed += 1
            continue
        
        ok, missing = check_imports(filepath)
        
        if ok:
            print(f"✅ {example:45s} - All imports OK")
            passed += 1
        else:
            print(f"❌ {example:45s} - Missing: {', '.join(missing[:3])}")
            failed += 1
    
    print()
    print("=" * 80)
    print(f"IMPORT CHECK: {passed} OK | {failed} MISSING DEPS | {len(TEST_EXAMPLES)} TESTED")
    print("=" * 80)
    
    return failed == 0

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)

