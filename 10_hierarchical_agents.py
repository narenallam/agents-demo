"""
Hierarchical Multi-Agent System

This demonstrates:
- Hierarchical agent organization
- Manager-worker pattern
- Task delegation and escalation
- Performance monitoring
"""

import os
from dotenv import load_dotenv
from langchain_ollama import ChatOllama
from langchain.tools import tool
from typing import List, Dict, Any, Optional
from enum import Enum
from dataclasses import dataclass, field
import time

# Load environment variables
load_dotenv()


class AgentLevel(Enum):
    """Agent hierarchy levels"""
    EXECUTIVE = "executive"
    MANAGER = "manager"
    WORKER = "worker"


class TaskStatus(Enum):
    """Task status"""
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"
    ESCALATED = "escalated"


@dataclass
class Task:
    """Task definition"""
    id: str
    description: str
    priority: int = 1  # 1-5, 5 is highest
    status: TaskStatus = TaskStatus.PENDING
    assigned_to: Optional[str] = None
    result: Optional[Any] = None
    metadata: Dict = field(default_factory=dict)


class HierarchicalAgent:
    """Base class for hierarchical agents"""
    
    def __init__(self, name: str, level: AgentLevel, 
                 manager: Optional['HierarchicalAgent'] = None):
        self.name = name
        self.level = level
        self.manager = manager
        self.subordinates: List['HierarchicalAgent'] = []
        self.tasks: List[Task] = []
        self.completed_tasks = 0
        self.failed_tasks = 0
    
    def add_subordinate(self, agent: 'HierarchicalAgent'):
        """Add a subordinate agent"""
        agent.manager = self
        self.subordinates.append(agent)
        print(f"   {agent.name} ({agent.level.value}) → reports to → {self.name}")
    
    def delegate_task(self, task: Task) -> bool:
        """Delegate task to a subordinate"""
        if not self.subordinates:
            print(f"   ⚠️  {self.name} has no subordinates, handling task directly")
            return self.execute_task(task)
        
        # Find best subordinate (simple load balancing)
        best_agent = min(
            self.subordinates,
            key=lambda a: len([t for t in a.tasks if t.status == TaskStatus.IN_PROGRESS])
        )
        
        print(f"   📤 {self.name} delegating to {best_agent.name}")
        task.assigned_to = best_agent.name
        best_agent.assign_task(task)
        return True
    
    def assign_task(self, task: Task):
        """Assign task to this agent"""
        task.status = TaskStatus.IN_PROGRESS
        self.tasks.append(task)
        print(f"   📥 {self.name} received task: {task.description}")
        
        # Execute or delegate based on level
        if self.level == AgentLevel.WORKER:
            self.execute_task(task)
        else:
            self.delegate_task(task)
    
    def execute_task(self, task: Task) -> bool:
        """Execute a task"""
        print(f"   ⚙️  {self.name} executing: {task.description}")
        
        # Simulate work
        success_rate = 0.8  # 80% success rate
        import random
        success = random.random() < success_rate
        
        if success:
            task.status = TaskStatus.COMPLETED
            task.result = f"Completed by {self.name}"
            self.completed_tasks += 1
            print(f"   ✅ {self.name} completed task")
            return True
        else:
            # Escalate to manager
            if self.manager:
                print(f"   ⬆️  {self.name} escalating to manager")
                task.status = TaskStatus.ESCALATED
                self.manager.assign_task(task)
            else:
                task.status = TaskStatus.FAILED
                self.failed_tasks += 1
                print(f"   ❌ {self.name} failed task (no manager to escalate)")
            return False
    
    def get_status_report(self) -> Dict[str, Any]:
        """Get status report"""
        return {
            "name": self.name,
            "level": self.level.value,
            "total_tasks": len(self.tasks),
            "completed": self.completed_tasks,
            "failed": self.failed_tasks,
            "success_rate": self.completed_tasks / len(self.tasks) if self.tasks else 0,
            "subordinates": len(self.subordinates)
        }


class ExecutiveAgent(HierarchicalAgent):
    """Executive-level agent"""
    
    def __init__(self, name: str):
        super().__init__(name, AgentLevel.EXECUTIVE)
        self.strategic_goals = []
    
    def set_strategic_goal(self, goal: str):
        """Set a strategic goal"""
        self.strategic_goals.append(goal)
        print(f"\n🎯 Executive ({self.name}) set goal: {goal}")
    
    def breakdown_goal(self, goal: str) -> List[Task]:
        """Break down strategic goal into tasks"""
        print(f"\n📋 {self.name} breaking down goal into tasks...")
        
        # Simple breakdown (in real scenario, use LLM)
        tasks = []
        if "research" in goal.lower():
            tasks = [
                Task("task_1", "Collect market data", priority=5),
                Task("task_2", "Analyze competitors", priority=4),
                Task("task_3", "Identify trends", priority=3)
            ]
        elif "develop" in goal.lower():
            tasks = [
                Task("task_1", "Design architecture", priority=5),
                Task("task_2", "Implement features", priority=4),
                Task("task_3", "Test and validate", priority=3)
            ]
        else:
            tasks = [
                Task("task_1", f"Execute: {goal}", priority=3)
            ]
        
        print(f"   Created {len(tasks)} tasks")
        for task in tasks:
            print(f"   • {task.description} (priority: {task.priority})")
        
        return tasks


class ManagerAgent(HierarchicalAgent):
    """Manager-level agent"""
    
    def __init__(self, name: str, specialty: str):
        super().__init__(name, AgentLevel.MANAGER)
        self.specialty = specialty
    
    def prioritize_tasks(self):
        """Prioritize tasks for workers"""
        pending = [t for t in self.tasks if t.status == TaskStatus.PENDING]
        return sorted(pending, key=lambda t: t.priority, reverse=True)


class WorkerAgent(HierarchicalAgent):
    """Worker-level agent"""
    
    def __init__(self, name: str, skills: List[str]):
        super().__init__(name, AgentLevel.WORKER)
        self.skills = skills


def demo_hierarchical_system():
    """Demonstrate hierarchical multi-agent system"""
    
    print("="*80)
    print("HIERARCHICAL MULTI-AGENT SYSTEM DEMO")
    print("="*80)
    
    # Build hierarchy
    print("\n🏗️  Building organizational hierarchy...")
    
    # Executive
    ceo = ExecutiveAgent("CEO")
    
    # Managers
    eng_manager = ManagerAgent("Engineering Manager", "engineering")
    research_manager = ManagerAgent("Research Manager", "research")
    
    # Workers
    dev1 = WorkerAgent("Developer-1", ["python", "backend"])
    dev2 = WorkerAgent("Developer-2", ["javascript", "frontend"])
    researcher1 = WorkerAgent("Researcher-1", ["data analysis"])
    researcher2 = WorkerAgent("Researcher-2", ["market research"])
    
    # Build hierarchy
    print("\n📊 Organizational Structure:")
    ceo.add_subordinate(eng_manager)
    ceo.add_subordinate(research_manager)
    eng_manager.add_subordinate(dev1)
    eng_manager.add_subordinate(dev2)
    research_manager.add_subordinate(researcher1)
    research_manager.add_subordinate(researcher2)
    
    # Set strategic goal
    print("\n" + "="*80)
    ceo.set_strategic_goal("Develop new AI-powered features")
    
    # Break down into tasks
    tasks = ceo.breakdown_goal("Develop new AI-powered features")
    
    # Delegate tasks
    print("\n" + "="*80)
    print("🔄 Task Delegation Process")
    print("="*80)
    
    for i, task in enumerate(tasks, 1):
        print(f"\n--- Task {i}: {task.description} ---")
        ceo.delegate_task(task)
    
    # Generate reports
    print("\n\n" + "="*80)
    print("📈 PERFORMANCE REPORTS")
    print("="*80)
    
    all_agents = [ceo, eng_manager, research_manager, dev1, dev2, researcher1, researcher2]
    
    for agent in all_agents:
        report = agent.get_status_report()
        print(f"\n{report['name']} ({report['level']}):")
        print(f"  Total tasks: {report['total_tasks']}")
        print(f"  Completed: {report['completed']}")
        print(f"  Failed: {report['failed']}")
        if report['total_tasks'] > 0:
            print(f"  Success rate: {report['success_rate']:.1%}")
        print(f"  Subordinates: {report['subordinates']}")
    
    print("\n" + "="*80)
    print("Hierarchical System Demo Complete!")
    print("="*80)


if __name__ == "__main__":
    demo_hierarchical_system()
