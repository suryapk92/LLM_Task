"""
Multi-Agent Lending Data Analysis - VERIFIED EXECUTION VERSION
Forces actual code execution and shows debug info
"""

import pandas as pd
import numpy as np
from typing import TypedDict, Annotated, Sequence
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from langchain_openai import AzureChatOpenAI
from langgraph.graph import StateGraph, END
import operator
import os
from datetime import datetime

# Azure OpenAI Configuration
llm = AzureChatOpenAI(
    azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
    api_key=os.getenv("AZURE_OPENAI_API_KEY"),
    azure_deployment=os.getenv("AZURE_OPENAI_DEPLOYMENT", "gpt-4o"),
    api_version=os.getenv("AZURE_OPENAI_API_VERSION", "2024-08-01-preview"),
    temperature=0
)

# Global variables
df_global = None
conversation_memory = []
data_dictionary = {}
DEBUG_MODE = True  # Set to False to hide debug output

class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], operator.add]
    query: str
    analysis_result: str

def execute_code_safely(code: str) -> dict:
    """Execute pandas code and return result with error handling"""
    global df_global
    
    if df_global is None:
        return {"success": False, "error": "No data loaded", "result": None}
    
    try:
        # Create safe execution environment
        local_vars = {
            'df': df_global.copy(),
            'pd': pd,
            'np': np,
            'result': None
        }
        
        # Execute code
        exec(code, {}, local_vars)
        
        # Get result
        result = local_vars.get('result')
        
        if result is None:
            return {
                "success": False,
                "error": "No 'result' variable was set. Please store output in 'result'.",
                "result": None
            }
        
        # Format result based on type
        if isinstance(result, pd.DataFrame):
            formatted = result.to_string() if len(result) <= 20 else f"{result.head(20).to_string()}\n... ({len(result)} total rows)"
        elif isinstance(result, pd.Series):
            formatted = result.to_string() if len(result) <= 20 else f"{result.head(20).to_string()}\n... ({len(result)} total items)"
        else:
            formatted = str(result)
        
        return {
            "success": True,
            "error": None,
            "result": formatted,
            "raw_result": result
        }
        
    except Exception as e:
        return {
            "success": False,
            "error": str(e),
            "result": None
        }

class AnalystAgent:
    def __init__(self, llm):
        self.llm = llm
    
    def invoke(self, state: AgentState):
        query = state["query"]
        
        # Build context
        context_parts = []
        
        # Add column info
        context_parts.append("AVAILABLE COLUMNS:")
        for col in df_global.columns:
            dtype = str(df_global[col].dtype)
            desc = f" - {data_dictionary[col]}" if col in data_dictionary else ""
            context_parts.append(f"  • {col} ({dtype}){desc}")
        
        # Add sample
        context_parts.append("\nSAMPLE DATA (first 3 rows):")
        context_parts.append(df_global.head(3).to_string())
        
        # Add memory
        if conversation_memory:
            context_parts.append("\nPREVIOUS QUERIES:")
            for entry in conversation_memory[-2:]:
                context_parts.append(f"  Q: {entry['query']}")
        
        context = "\n".join(context_parts)
        
        # Create prompt that FORCES code generation
        prompt = f"""You are a data analyst. You MUST write pandas code to answer the query.

{context}

USER QUERY: {query}

INSTRUCTIONS:
1. Write pandas code that operates on dataframe 'df'
2. ALWAYS store the final result in variable 'result'
3. Use ONLY the columns shown above
4. Be precise with column names (case-sensitive)

RESPOND IN THIS EXACT FORMAT:
```python
# Your pandas code here
result = ...
```

Then after the code block, briefly explain what the code does.

IMPORTANT: 
- Don't make assumptions about data
- Use exact column names from the list above
- Write actual executable pandas code"""

        # Get LLM response
        response = self.llm.invoke([HumanMessage(content=prompt)])
        llm_response = response.content
        
        if DEBUG_MODE:
            print("\n" + "="*80)
            print("🔍 DEBUG: LLM Response")
            print("="*80)
            print(llm_response[:500])
            print("="*80 + "\n")
        
        # Extract code from response
        code = self._extract_code(llm_response)
        
        if not code:
            return self._handle_no_code(state, llm_response)
        
        if DEBUG_MODE:
            print("📝 EXECUTING CODE:")
            print("-"*80)
            print(code)
            print("-"*80 + "\n")
        
        # Execute code
        execution_result = execute_code_safely(code)
        
        if DEBUG_MODE:
            print("✅ EXECUTION RESULT:")
            print("-"*80)
            if execution_result['success']:
                print(execution_result['result'])
            else:
                print(f"❌ ERROR: {execution_result['error']}")
            print("-"*80 + "\n")
        
        # Generate final response based on actual results
        if execution_result['success']:
            final_prompt = f"""Based on this ACTUAL data analysis result, provide insights:

USER QUERY: {query}

CODE EXECUTED:
{code}

ACTUAL RESULT:
{execution_result['result']}

Provide a clear, accurate answer based ONLY on these actual results. Do not make up numbers."""
            
            final_response = self.llm.invoke([HumanMessage(content=final_prompt)])
            answer = f"📊 ANALYSIS:\n\n{final_response.content}\n\n---\nCode executed:\n```python\n{code}\n```"
        else:
            answer = f"❌ Error executing analysis: {execution_result['error']}\n\nAttempted code:\n```python\n{code}\n```"
        
        # Save to memory
        conversation_memory.append({
            "query": query,
            "summary": final_response.content[:300] if execution_result['success'] else "Error",
            "timestamp": datetime.now().isoformat()
        })
        
        state["analysis_result"] = answer
        return state
    
    def _extract_code(self, response: str) -> str:
        """Extract Python code from LLM response"""
        # Try to find code in markdown blocks
        if "```python" in response:
            parts = response.split("```python")
            if len(parts) > 1:
                code = parts[1].split("```")[0].strip()
                return code
        
        # Try generic code blocks
        if "```" in response:
            parts = response.split("```")
            if len(parts) >= 3:
                code = parts[1].strip()
                # Remove language identifier if present
                if code.startswith("python\n"):
                    code = code[7:]
                return code
        
        # Try to find lines that look like code
        lines = response.split("\n")
        code_lines = []
        in_code = False
        
        for line in lines:
            stripped = line.strip()
            if any(stripped.startswith(x) for x in ['result =', 'df.', 'df[', 'pd.', 'np.']):
                in_code = True
            if in_code and stripped:
                code_lines.append(line)
            elif in_code and not stripped:
                break
        
        if code_lines:
            return "\n".join(code_lines)
        
        return None
    
    def _handle_no_code(self, state: AgentState, response: str):
        """Handle case where no code was extracted"""
        answer = f"⚠️ I couldn't generate executable code for your query. Please rephrase or be more specific.\n\nResponse: {response}"
        state["analysis_result"] = answer
        return state

def create_graph():
    workflow = StateGraph(AgentState)
    analyst = AnalystAgent(llm)
    
    workflow.add_node("analyst", analyst.invoke)
    workflow.set_entry_point("analyst")
    workflow.add_edge("analyst", END)
    
    return workflow.compile()

class LendingChatbot:
    def __init__(self, csv_path: str, data_dict: dict = None, debug: bool = True):
        global df_global, data_dictionary, DEBUG_MODE
        
        DEBUG_MODE = debug
        
        # Load data
        print("\n⏳ Loading data...")
        df_global = pd.read_csv(csv_path)
        
        # Convert date columns
        date_cols = []
        for col in df_global.columns:
            if 'date' in col.lower():
                try:
                    df_global[col] = pd.to_datetime(df_global[col])
                    date_cols.append(col)
                except:
                    pass
        
        if date_cols:
            print(f"  ✓ Converted to datetime: {', '.join(date_cols)}")
        
        if data_dict:
            data_dictionary = data_dict
            print(f"  ✓ Data dictionary loaded ({len(data_dict)} fields)")
        
        print(f"\n{'='*80}")
        print(f"✓ Dataset loaded successfully!")
        print(f"  • Shape: {df_global.shape[0]:,} rows × {df_global.shape[1]} columns")
        print(f"  • Columns: {', '.join(df_global.columns.tolist()[:10])}")
        if len(df_global.columns) > 10:
            print(f"    ... and {len(df_global.columns)-10} more")
        print('='*80)
        
        self.graph = create_graph()
        print(f"\n✓ Analysis engine ready! (Debug mode: {'ON' if debug else 'OFF'})")
    
    def query(self, question: str):
        """Ask a single question"""
        state = {
            "messages": [],
            "query": question,
            "analysis_result": ""
        }
        
        result = self.graph.invoke(state)
        return result["analysis_result"]
    
    def chat(self):
        """Start interactive chat"""
        print("\n" + "="*80)
        print("💬 LENDING DATA ANALYSIS CHAT (Verified Execution)")
        print("="*80)
        print("Commands: 'quit', 'clear', 'columns', 'sample', 'debug on/off'")
        print("="*80 + "\n")
        
        while True:
            try:
                question = input("🔵 YOU: ").strip()
                
                if question.lower() in ['quit', 'exit', 'q']:
                    print("\n👋 Goodbye!")
                    break
                
                if question.lower() == 'clear':
                    conversation_memory.clear()
                    print("  ✓ Memory cleared\n")
                    continue
                
                if question.lower() == 'columns':
                    print(f"\n📋 Columns ({len(df_global.columns)}):")
                    for i, col in enumerate(df_global.columns, 1):
                        dtype = df_global[col].dtype
                        desc = f" - {data_dictionary[col]}" if col in data_dictionary else ""
                        print(f"  {i}. {col} ({dtype}){desc}")
                    print()
                    continue
                
                if question.lower() == 'sample':
                    print("\n📊 Sample Data:")
                    print(df_global.head(5).to_string())
                    print()
                    continue
                
                if question.lower() == 'debug on':
                    global DEBUG_MODE
                    DEBUG_MODE = True
                    print("  ✓ Debug mode ON\n")
                    continue
                
                if question.lower() == 'debug off':
                    DEBUG_MODE = False
                    print("  ✓ Debug mode OFF\n")
                    continue
                
                if not question:
                    continue
                
                # Process query
                print("\n🤖 ASSISTANT:")
                print("="*80)
                response = self.query(question)
                print(response)
                print("="*80 + "\n")
                
            except KeyboardInterrupt:
                print("\n\n👋 Goodbye!")
                break
            except Exception as e:
                print(f"\n❌ Error: {e}\n")
                import traceback
                traceback.print_exc()

def start_chat(csv_path: str, data_dict: dict = None, debug: bool = True):
    """
    Start the chatbot with verified code execution
    
    Args:
        csv_path: Path to CSV file
        data_dict: Optional column descriptions
        debug: Show code execution (recommended to keep True)
    """
    return LendingChatbot(csv_path, data_dict, debug)

if __name__ == "__main__":
    print("""
╔══════════════════════════════════════════════════════════════════════════════╗
║         LENDING ANALYSIS - VERIFIED EXECUTION VERSION                        ║
╚══════════════════════════════════════════════════════════════════════════════╝

This version SHOWS YOU the actual code being executed so you can verify accuracy!

SETUP:
    import os
    os.environ["AZURE_OPENAI_ENDPOINT"] = "https://..."
    os.environ["AZURE_OPENAI_API_KEY"] = "..."
    os.environ["AZURE_OPENAI_DEPLOYMENT"] = "gpt-4o"

START:
    chat = start_chat("lending_data.csv", debug=True)
    chat.chat()

COMMANDS:
    • 'columns' - See all columns
    • 'sample' - See sample data
    • 'debug on/off' - Toggle debug output
    • 'quit' - Exit

EXAMPLE:
    YOU: What's the average loan amount by state?
    
    [Shows you the exact pandas code being run]
    [Shows you the actual output]
    [Then provides interpretation]

You can verify the code and results yourself!
╚══════════════════════════════════════════════════════════════════════════════╝
    """)
