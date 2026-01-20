"""
Multi-Agent Lending Data Analysis - FIXED VERSION
Azure OpenAI GPT-4o with proper tool execution
"""

# Install: pip install langgraph langchain langchain-openai pandas numpy

import pandas as pd
import numpy as np
from typing import TypedDict, Annotated, Sequence
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, ToolMessage
from langchain_openai import AzureChatOpenAI
from langgraph.graph import StateGraph, END
from langchain_core.tools import tool
import operator
import os
from datetime import datetime
import json

# Azure OpenAI Configuration
llm = AzureChatOpenAI(
    azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
    api_key=os.getenv("AZURE_OPENAI_API_KEY"),
    azure_deployment=os.getenv("AZURE_OPENAI_DEPLOYMENT", "gpt-4o"),
    api_version=os.getenv("AZURE_OPENAI_API_VERSION", "2024-08-01-preview"),
    temperature=0,
    model_kwargs={"seed": 42}
)

# Global variables
df_global = None
conversation_memory = []
data_dictionary = {}

class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], operator.add]
    query: str
    analysis_result: str

# Analysis tools
@tool
def execute_pandas_code(code: str) -> str:
    """
    Execute pandas code on the dataframe 'df'. 
    ALWAYS store your final result in a variable called 'result'.
    
    Example: result = df.groupby('state')['loan_amount'].mean()
    """
    global df_global
    if df_global is None:
        return "Error: No data loaded"
    
    try:
        # Safe execution environment
        local_vars = {
            'df': df_global.copy(),
            'pd': pd,
            'np': np,
            'result': None
        }
        
        # Execute code
        exec(code, {"__builtins__": {}}, local_vars)
        
        # Get result
        if local_vars['result'] is not None:
            result = local_vars['result']
            
            # Format based on type
            if isinstance(result, pd.DataFrame):
                if len(result) > 50:
                    return f"DataFrame with {len(result)} rows:\n{result.head(20).to_string()}\n... (showing first 20 rows)"
                return result.to_string()
            elif isinstance(result, pd.Series):
                if len(result) > 50:
                    return f"Series with {len(result)} items:\n{result.head(20).to_string()}\n... (showing first 20 items)"
                return result.to_string()
            else:
                return str(result)
        else:
            return "Code executed but no result was set. Please store output in 'result' variable."
            
    except Exception as e:
        return f"Error executing code: {str(e)}\n\nCode attempted:\n{code}"

@tool
def get_data_info() -> str:
    """Get comprehensive information about the dataset"""
    global df_global, data_dictionary
    
    if df_global is None:
        return "No data loaded"
    
    # Build info string
    info_parts = []
    
    info_parts.append(f"Dataset Shape: {df_global.shape[0]} rows × {df_global.shape[1]} columns\n")
    
    # Column info
    info_parts.append("\nColumn Information:")
    for col in df_global.columns:
        dtype = df_global[col].dtype
        null_count = df_global[col].isnull().sum()
        
        # Add description if available
        desc = f" - {data_dictionary[col]}" if col in data_dictionary else ""
        
        if pd.api.types.is_numeric_dtype(dtype):
            info_parts.append(f"  • {col} ({dtype}){desc}")
            info_parts.append(f"    Range: {df_global[col].min()} to {df_global[col].max()}, Nulls: {null_count}")
        else:
            unique = df_global[col].nunique()
            info_parts.append(f"  • {col} ({dtype}){desc}")
            info_parts.append(f"    Unique values: {unique}, Nulls: {null_count}")
    
    # Sample data
    info_parts.append("\nSample Data (first 3 rows):")
    info_parts.append(df_global.head(3).to_string())
    
    return "\n".join(info_parts)

# Analyst Agent with proper tool handling
class AnalystAgent:
    def __init__(self, llm):
        self.llm = llm.bind_tools([execute_pandas_code, get_data_info])
    
    def invoke(self, state: AgentState):
        query = state["query"]
        
        # Build context
        context_parts = []
        
        if data_dictionary:
            context_parts.append("Data Dictionary:")
            for col, desc in list(data_dictionary.items())[:15]:
                context_parts.append(f"  - {col}: {desc}")
            if len(data_dictionary) > 15:
                context_parts.append(f"  ... and {len(data_dictionary)-15} more columns")
        
        if conversation_memory:
            context_parts.append("\nRecent Conversation:")
            for i, entry in enumerate(conversation_memory[-3:], 1):
                context_parts.append(f"  {i}. Q: {entry['query']}")
                context_parts.append(f"     A: {entry['summary'][:100]}...")
        
        context = "\n".join(context_parts)
        
        # Create system message
        system_msg = """You are an expert data analyst specializing in lending data analysis.

CRITICAL INSTRUCTIONS:
1. ALWAYS use the execute_pandas_code tool to analyze data
2. ALWAYS store your pandas result in a variable called 'result'
3. Write clear, executable pandas code
4. After getting the tool result, provide business insights

Available tools:
- execute_pandas_code(code): Run pandas/numpy code on dataframe 'df'
- get_data_info(): Get column names, types, and sample data

Example workflow:
User: "Show me loan trends by month"
You: Call execute_pandas_code with:
  code = '''
result = df.groupby(df['loan_date'].dt.to_period('M')).size()
'''
Then provide insights based on the result.

Common patterns:
- Trends over time: df.groupby(df['date_col'].dt.to_period('M'))['metric'].agg(['sum', 'mean', 'count'])
- Correlations: df[['col1', 'col2', 'col3']].corr()
- Anomalies: df[df['col'] > df['col'].quantile(0.95)]
- Segments: df.groupby('segment_col')['metric_col'].agg(['mean', 'count', 'sum'])
- Distribution: df['col'].value_counts()

REMEMBER: Use the tools! Don't make up data."""

        user_msg = f"""{context}

Current query: {query}

Step 1: Use tools to analyze the data
Step 2: Provide clear insights based on the actual results"""

        messages = [
            HumanMessage(content=system_msg),
            HumanMessage(content=user_msg)
        ]
        
        # Initial invocation
        response = self.llm.invoke(messages)
        messages.append(response)
        
        # Handle tool calls iteratively
        max_iterations = 5
        iteration = 0
        
        while response.tool_calls and iteration < max_iterations:
            iteration += 1
            
            for tool_call in response.tool_calls:
                # Execute tool
                if tool_call['name'] == 'execute_pandas_code':
                    result = execute_pandas_code.invoke(tool_call['args'])
                elif tool_call['name'] == 'get_data_info':
                    result = get_data_info.invoke({})
                else:
                    result = f"Unknown tool: {tool_call['name']}"
                
                # Add tool result to messages
                messages.append(ToolMessage(
                    content=result,
                    tool_call_id=tool_call['id']
                ))
            
            # Get next response
            response = self.llm.invoke(messages)
            messages.append(response)
        
        # Extract final response
        final_response = response.content
        
        # Save to memory
        conversation_memory.append({
            "query": query,
            "summary": final_response[:500],
            "timestamp": datetime.now().isoformat()
        })
        
        state["analysis_result"] = final_response
        return state

# Create graph
def create_graph():
    workflow = StateGraph(AgentState)
    analyst = AnalystAgent(llm)
    
    workflow.add_node("analyst", analyst.invoke)
    workflow.set_entry_point("analyst")
    workflow.add_edge("analyst", END)
    
    return workflow.compile()

# Simple Chat Interface
class LendingChatbot:
    def __init__(self, csv_path: str, data_dict: dict = None):
        global df_global, data_dictionary
        
        # Load data
        print("\n⏳ Loading data...")
        df_global = pd.read_csv(csv_path)
        
        # Convert date columns
        for col in df_global.columns:
            if 'date' in col.lower():
                try:
                    df_global[col] = pd.to_datetime(df_global[col])
                    print(f"  ✓ Converted {col} to datetime")
                except:
                    pass
        
        if data_dict:
            data_dictionary = data_dict
            print(f"  ✓ Data dictionary loaded ({len(data_dict)} fields)")
        
        print(f"\n{'='*80}")
        print(f"✓ Dataset loaded successfully!")
        print(f"  • {df_global.shape[0]:,} rows × {df_global.shape[1]} columns")
        print(f"  • Columns: {', '.join(df_global.columns.tolist()[:8])}")
        if len(df_global.columns) > 8:
            print(f"    ... and {len(df_global.columns)-8} more")
        print('='*80)
        
        self.graph = create_graph()
        print("\n✓ Analysis engine ready!")
    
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
        print("💬 LENDING DATA ANALYSIS CHAT")
        print("="*80)
        print("Commands:")
        print("  • 'quit' or 'exit' - End chat")
        print("  • 'clear' - Reset conversation memory")
        print("  • 'history' - View past queries")
        print("  • 'columns' - Show all column names")
        print("="*80 + "\n")
        
        while True:
            try:
                # Get user input
                question = input("🔵 YOU: ").strip()
                
                # Handle commands
                if question.lower() in ['quit', 'exit', 'q']:
                    print("\n👋 Goodbye!")
                    break
                
                if question.lower() == 'clear':
                    conversation_memory.clear()
                    print("  ✓ Memory cleared\n")
                    continue
                
                if question.lower() == 'columns':
                    print(f"\n📋 Available columns ({len(df_global.columns)}):")
                    for i, col in enumerate(df_global.columns, 1):
                        desc = f" - {data_dictionary[col]}" if col in data_dictionary else ""
                        print(f"  {i}. {col}{desc}")
                    print()
                    continue
                
                if question.lower() == 'history':
                    if conversation_memory:
                        print("\n📜 Conversation History:")
                        for i, entry in enumerate(conversation_memory, 1):
                            print(f"\n  {i}. {entry['query']}")
                            print(f"     {entry['summary'][:120]}...")
                        print()
                    else:
                        print("  No conversation history yet\n")
                    continue
                
                if not question:
                    continue
                
                # Process query
                print("\n🤖 ASSISTANT:")
                print("-" * 80)
                response = self.query(question)
                print(response)
                print("-" * 80 + "\n")
                
            except KeyboardInterrupt:
                print("\n\n👋 Goodbye!")
                break
            except Exception as e:
                print(f"\n❌ Error: {e}\n")
                import traceback
                traceback.print_exc()

def start_chat(csv_path: str, data_dict: dict = None):
    """
    Start the lending analysis chatbot
    
    Args:
        csv_path: Path to your CSV file
        data_dict: Optional dictionary mapping column names to descriptions
    
    Returns:
        LendingChatbot instance
    """
    return LendingChatbot(csv_path, data_dict)

# Example usage
if __name__ == "__main__":
    print("""
╔══════════════════════════════════════════════════════════════════════════════╗
║         LENDING DATA ANALYSIS CHATBOT - FIXED VERSION                        ║
╚══════════════════════════════════════════════════════════════════════════════╝

QUICK START:

1. Configure Azure OpenAI:
   
   import os
   os.environ["AZURE_OPENAI_ENDPOINT"] = "https://your-resource.openai.azure.com/"
   os.environ["AZURE_OPENAI_API_KEY"] = "your-api-key"
   os.environ["AZURE_OPENAI_DEPLOYMENT"] = "gpt-4o"

2. Optional - Create data dictionary:
   
   data_dict = {
       'loan_date': 'Date when loan was disbursed',
       'loan_amount': 'Loan amount in rupees',
       'customer_cibil_score': 'Credit score (300-900)',
       'state': 'State where customer resides',
       # ... your other columns
   }

3. Start chatbot:
   
   chat = start_chat("lending_data.csv", data_dict)
   chat.chat()

EXAMPLE QUERIES:
• "Show me total loans by month for 2024"
• "What's the average loan amount by state?"
• "Find customers with CIBIL score above 800"
• "Show me correlation between age and loan amount"
• "Which cities have the highest loan volumes?"
• "Are there any anomalies in loan amounts?"

TIP: Type 'columns' to see all available fields!
╚══════════════════════════════════════════════════════════════════════════════╝
    """)
