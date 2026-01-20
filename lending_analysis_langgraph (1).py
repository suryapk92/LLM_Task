"""
Multi-Agent Lending Data Analysis with Simple Chat Interface
Azure OpenAI GPT-4o with conversation memory
"""

# Install: pip install langgraph langchain langchain-openai pandas numpy

import pandas as pd
import numpy as np
from typing import TypedDict, Annotated, Sequence
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from langchain_openai import AzureChatOpenAI
from langgraph.graph import StateGraph, END
from langchain_core.tools import tool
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

class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], operator.add]
    query: str
    analysis_result: str

# Analysis tools
@tool
def execute_analysis(python_code: str) -> str:
    """Execute Python code for data analysis. Store result in 'result' variable."""
    global df_global
    if df_global is None:
        return "Error: No data loaded"
    
    try:
        local_vars = {'df': df_global, 'pd': pd, 'np': np}
        exec(python_code, {"__builtins__": __builtins__}, local_vars)
        
        if 'result' in local_vars:
            return str(local_vars['result'])
        else:
            return "Code executed successfully (no result variable set)"
    except Exception as e:
        return f"Error: {str(e)}"

@tool
def get_column_info() -> str:
    """Get information about available columns and data types"""
    global df_global, data_dictionary
    if df_global is None:
        return "No data loaded"
    
    info = {
        "columns": df_global.columns.tolist(),
        "shape": df_global.shape,
        "dtypes": {col: str(dtype) for col, dtype in df_global.dtypes.items()},
        "sample": df_global.head(2).to_dict('records')
    }
    
    if data_dictionary:
        info["column_descriptions"] = data_dictionary
    
    return str(info)

# Analyst Agent
class AnalystAgent:
    """Performs any data analysis requested"""
    def __init__(self, llm):
        self.llm = llm.bind_tools([execute_analysis, get_column_info])
    
    def invoke(self, state: AgentState):
        query = state["query"]
        
        # Build context
        context = ""
        if data_dictionary:
            context += "\n\nData Dictionary:\n"
            for col, desc in list(data_dictionary.items())[:10]:
                context += f"- {col}: {desc}\n"
            if len(data_dictionary) > 10:
                context += f"... and {len(data_dictionary)-10} more fields\n"
        
        if conversation_memory:
            context += "\n\nPrevious conversation:\n"
            for entry in conversation_memory[-3:]:
                context += f"Q: {entry['query']}\nA: {entry['summary'][:150]}...\n"
        
        prompt = f"""You are a data analyst. The dataframe is available as 'df'.
{context}

Current query: {query}

Available tools:
1. execute_analysis(python_code) - Execute pandas/numpy code, store result in 'result' variable
2. get_column_info() - Get column information

Write Python code to analyze the data and provide insights.

Examples:
- Trends: result = df.groupby(df['loan_date'].dt.to_period('M')).size()
- Correlations: result = df[['col1', 'col2']].corr()
- Anomalies: result = df[df['amount'] > df['amount'].quantile(0.95)]
- Segments: result = df.groupby('state')['loan_amount'].agg(['mean', 'count'])
"""
        
        response = self.llm.invoke([HumanMessage(content=prompt)])
        
        # Handle tool calls
        if response.tool_calls:
            for tool_call in response.tool_calls:
                if tool_call['name'] == 'execute_analysis':
                    result = execute_analysis.invoke(tool_call['args'])
                    response = self.llm.invoke([
                        HumanMessage(content=prompt),
                        response,
                        HumanMessage(content=f"Analysis result: {result}\n\nProvide clear insights.")
                    ])
                elif tool_call['name'] == 'get_column_info':
                    result = get_column_info.invoke({})
                    response = self.llm.invoke([
                        HumanMessage(content=prompt),
                        response,
                        HumanMessage(content=f"Column info: {result}\n\nNow perform analysis.")
                    ])
        
        state["messages"].append(AIMessage(content=response.content))
        state["analysis_result"] = response.content
        
        # Save to memory
        conversation_memory.append({
            "query": query,
            "summary": response.content[:300],
            "timestamp": datetime.now().isoformat()
        })
        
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
        df_global = pd.read_csv(csv_path)
        
        if data_dict:
            data_dictionary = data_dict
            print("✓ Data dictionary loaded")
        
        print(f"\n{'='*80}")
        print(f"✓ Data loaded: {df_global.shape[0]} rows, {df_global.shape[1]} columns")
        print(f"✓ Columns: {', '.join(df_global.columns.tolist()[:12])}")
        if len(df_global.columns) > 12:
            print(f"  ... and {len(df_global.columns)-12} more columns")
        print('='*80)
        
        self.graph = create_graph()
    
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
        print("\n💬 LENDING DATA ANALYSIS CHAT")
        print("="*80)
        print("Commands: 'quit' to exit | 'clear' to reset memory | 'history' to view past queries")
        print("="*80 + "\n")
        
        while True:
            try:
                # Get user input
                question = input("\n🔵 YOU: ").strip()
                
                # Handle commands
                if question.lower() in ['quit', 'exit', 'q']:
                    print("\n👋 Goodbye!")
                    break
                
                if question.lower() == 'clear':
                    conversation_memory.clear()
                    print("✓ Memory cleared")
                    continue
                
                if question.lower() == 'history':
                    if conversation_memory:
                        print("\n📜 Conversation History:")
                        for i, entry in enumerate(conversation_memory, 1):
                            print(f"\n{i}. {entry['query']}")
                            print(f"   {entry['summary'][:100]}...")
                    else:
                        print("No conversation history yet")
                    continue
                
                if not question:
                    continue
                
                # Process query
                print("\n🤖 ASSISTANT: ", end="", flush=True)
                response = self.query(question)
                print(response)
                print("\n" + "-"*80)
                
            except KeyboardInterrupt:
                print("\n\n👋 Goodbye!")
                break
            except Exception as e:
                print(f"\n❌ Error: {e}")

def start_chat(csv_path: str, data_dict: dict = None):
    """
    Start the chatbot
    
    Args:
        csv_path: Path to your CSV file
        data_dict: Optional dictionary with column descriptions
                  Example: {'customer_id': 'Unique ID', 'loan_amount': 'Amount in rupees'}
    
    Returns:
        LendingChatbot instance
    """
    return LendingChatbot(csv_path, data_dict)

# Example usage
if __name__ == "__main__":
    print("""
╔══════════════════════════════════════════════════════════════════════════════╗
║           LENDING DATA ANALYSIS - MULTI-AGENT CHATBOT                        ║
╚══════════════════════════════════════════════════════════════════════════════╝

SETUP INSTRUCTIONS:

1. Configure Azure OpenAI:
   
   import os
   os.environ["AZURE_OPENAI_ENDPOINT"] = "https://your-resource.openai.azure.com/"
   os.environ["AZURE_OPENAI_API_KEY"] = "your-api-key-here"
   os.environ["AZURE_OPENAI_DEPLOYMENT"] = "gpt-4o"

2. (Optional) Create data dictionary:
   
   data_dict = {
       'customer_id': 'Unique customer identifier',
       'loan_id': 'Unique loan identifier',
       'loan_date': 'Date when loan was disbursed',
       'loan_amount': 'Loan amount in rupees',
       'customer_age': 'Age of customer in years',
       'customer_cibil_score': 'Credit score (300-900, higher is better)',
       'customer_occupation': 'Customer profession',
       'state': 'State where customer resides',
       'city': 'City where customer resides',
       # ... add all your 30 columns
   }

3. Start chatbot:
   
   # With data dictionary (recommended)
   chat = start_chat("lending_data.csv", data_dict)
   
   # Or without
   chat = start_chat("lending_data.csv")

4. Start chatting:
   
   chat.chat()

EXAMPLE QUERIES:
• "Show me loan approval trends by month for the last year"
• "Find anomalies in CIBIL scores and explain what you found"
• "What's the correlation between customer age and loan amount?"
• "Analyze loan distribution by state and occupation"
• "Why did we see a spike in Q3?" (remembers previous context!)
• "Which customer segments have the highest default rates?"

╚══════════════════════════════════════════════════════════════════════════════╝
    """)
