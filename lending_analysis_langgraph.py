"""
Simplified Multi-Agent LangGraph System for Lending Data Analysis
With Azure OpenAI GPT-4o, conversation memory, and interactive Jupyter chat
"""

# Install: pip install langgraph langchain langchain-openai pandas numpy ipywidgets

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
from IPython.display import display, HTML, clear_output
import ipywidgets as widgets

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
data_dictionary = {}  # Store field descriptions

class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], operator.add]
    query: str
    analysis_result: str

# Python code execution tool for flexible analysis
@tool
def execute_analysis(python_code: str) -> str:
    """
    Execute Python code for data analysis on df_global.
    The dataframe is available as 'df'.
    Returns the result as a string.
    """
    global df_global
    if df_global is None:
        return "Error: No data loaded"
    
    try:
        # Create safe execution environment
        local_vars = {'df': df_global, 'pd': pd, 'np': np}
        
        # Execute the code
        exec(python_code, {"__builtins__": __builtins__}, local_vars)
        
        # Get result if 'result' variable was set
        if 'result' in local_vars:
            return str(local_vars['result'])
        else:
            return "Code executed successfully (no result variable set)"
    except Exception as e:
        return f"Error executing code: {str(e)}"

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
        "sample": df_global.head(3).to_dict('records')
    }
    
    # Add data dictionary if available
    if data_dictionary:
        info["column_descriptions"] = data_dictionary
    
    return str(info)

# Agent Nodes
class RouterAgent:
    """Routes queries and manages conversation flow"""
    def __init__(self, llm):
        self.llm = llm
    
    def invoke(self, state: AgentState):
        query = state["query"]
        
        # Build context from memory
        context = ""
        if conversation_memory:
            context = "\n\nPrevious conversation:\n"
            for entry in conversation_memory[-3:]:
                context += f"Q: {entry['query']}\nA: {entry['summary']}\n"
        
        prompt = f"""You are a routing agent for lending data analysis.
{context}

Current query: {query}

Determine if this query requires:
1. Data analysis (trends, statistics, correlations, anomalies, etc.) -> route to 'analyst'
2. Just a conversational response about previous results -> route to 'conversational'

Respond with either 'analyst' or 'conversational'.
"""
        
        response = self.llm.invoke([HumanMessage(content=prompt)])
        route = "analyst" if "analyst" in response.content.lower() else "conversational"
        
        state["messages"].append(AIMessage(content=f"Router: {route}"))
        return state, route

class AnalystAgent:
    """Performs any numerical/statistical analysis requested"""
    def __init__(self, llm):
        self.llm = llm.bind_tools([execute_analysis, get_column_info])
    
    def invoke(self, state: AgentState):
        query = state["query"]
        
        # Build context with data dictionary
        context = ""
        if data_dictionary:
            context += "\n\nData Dictionary:\n"
            for col, desc in data_dictionary.items():
                context += f"- {col}: {desc}\n"
        
        if conversation_memory:
            context += "\n\nPrevious analyses:\n"
            for entry in conversation_memory[-3:]:
                context += f"Q: {entry['query']}\nA: {entry['summary'][:200]}...\n"
        
        prompt = f"""You are a data analyst. The dataframe is available as 'df'.
{context}

Current query: {query}

Available tools:
1. execute_analysis(python_code) - Execute any pandas/numpy analysis code
2. get_column_info() - Get column names and info

Instructions:
- Use the data dictionary to understand what each field means
- For ANY analysis request, write Python code using pandas/numpy
- Store final result in a variable called 'result'
- Use tools to perform the analysis
- Provide insights based on the results

Examples:
- Trends: df.groupby(df['loan_date'].dt.to_period('M')).size()
- Correlations: df[['col1', 'col2']].corr()
- Anomalies: df[df['amount'] > df['amount'].quantile(0.95)]
- Segments: df.groupby('state')['loan_amount'].agg(['mean', 'count'])

Execute the analysis and explain the findings.
"""
        
        response = self.llm.invoke([HumanMessage(content=prompt)])
        
        # Check if tool calls were made
        if response.tool_calls:
            for tool_call in response.tool_calls:
                if tool_call['name'] == 'execute_analysis':
                    result = execute_analysis.invoke(tool_call['args'])
                    response = self.llm.invoke([
                        HumanMessage(content=prompt),
                        response,
                        HumanMessage(content=f"Analysis result: {result}\n\nProvide insights.")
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

class ConversationalAgent:
    """Handles conversational queries"""
    def __init__(self, llm):
        self.llm = llm
    
    def invoke(self, state: AgentState):
        query = state["query"]
        
        context = ""
        if conversation_memory:
            context = "\n\nConversation history:\n"
            for entry in conversation_memory[-5:]:
                context += f"Q: {entry['query']}\nA: {entry['summary']}\n"
        
        prompt = f"""You are a helpful assistant discussing lending data analysis.
{context}

Current query: {query}

Respond conversationally based on the previous analysis results.
"""
        
        response = self.llm.invoke([HumanMessage(content=prompt)])
        state["messages"].append(AIMessage(content=response.content))
        state["analysis_result"] = response.content
        
        return state

# Build Graph
def create_graph():
    workflow = StateGraph(AgentState)
    
    router = RouterAgent(llm)
    analyst = AnalystAgent(llm)
    conversational = ConversationalAgent(llm)
    
    def router_node(state):
        new_state, route = router.invoke(state)
        return new_state
    
    def route_query(state):
        last_msg = state["messages"][-1].content
        if "analyst" in last_msg.lower():
            return "analyst"
        return "conversational"
    
    workflow.add_node("router", router_node)
    workflow.add_node("analyst", analyst.invoke)
    workflow.add_node("conversational", conversational.invoke)
    
    workflow.set_entry_point("router")
    workflow.add_conditional_edges("router", route_query)
    workflow.add_edge("analyst", END)
    workflow.add_edge("conversational", END)
    
    return workflow.compile()

# Interactive Chat Interface for Jupyter
class LendingChatbot:
    def __init__(self, csv_path: str, data_dict: dict = None):
        global df_global, data_dictionary
        
        # Load data
        df_global = pd.read_csv(csv_path)
        
        # Store data dictionary
        if data_dict:
            data_dictionary = data_dict
            print("✓ Data dictionary loaded")
        
        print(f"✓ Data loaded: {df_global.shape[0]} rows, {df_global.shape[1]} columns")
        print(f"✓ Columns: {', '.join(df_global.columns.tolist()[:10])}{'...' if len(df_global.columns) > 10 else ''}\n")
        
        self.graph = create_graph()
        self.chat_history = []
        
        # Create UI
        self.output = widgets.Output()
        self.input_box = widgets.Text(
            placeholder='Ask me anything about your lending data...',
            layout=widgets.Layout(width='80%')
        )
        self.send_button = widgets.Button(
            description='Send',
            button_style='primary',
            layout=widgets.Layout(width='15%')
        )
        self.clear_button = widgets.Button(
            description='Clear',
            button_style='warning',
            layout=widgets.Layout(width='15%')
        )
        
        # Event handlers
        self.send_button.on_click(lambda b: self.send_message())
        self.clear_button.on_click(lambda b: self.clear_chat())
        self.input_box.on_submit(lambda x: self.send_message())
        
        # Layout
        input_row = widgets.HBox([self.input_box, self.send_button])
        self.ui = widgets.VBox([
            widgets.HTML("<h2>💬 Lending Data Analysis Chat</h2>"),
            self.output,
            input_row,
            self.clear_button
        ])
        
        self.display_welcome()
    
    def display_welcome(self):
        with self.output:
            welcome_msg = """
                <div style='padding: 15px; background: #f0f0f0; border-radius: 8px; margin: 10px 0;'>
                    <b>🤖 Assistant:</b> Hello! I'm your lending data analyst. Ask me anything about trends, 
                    anomalies, correlations, or any analysis you need. I'll remember our conversation context.
                    <br><br>
            """
            
            if data_dictionary:
                welcome_msg += "<b>📖 Data Dictionary Loaded:</b><br><ul>"
                for col, desc in list(data_dictionary.items())[:5]:
                    welcome_msg += f"<li><b>{col}:</b> {desc}</li>"
                if len(data_dictionary) > 5:
                    welcome_msg += f"<li>... and {len(data_dictionary)-5} more fields</li>"
                welcome_msg += "</ul><br>"
            
            welcome_msg += """
                    <i>Example queries:</i>
                    <ul>
                        <li>Show me loan approval trends by month</li>
                        <li>Find anomalies in CIBIL scores</li>
                        <li>What's the correlation between age and loan amount?</li>
                        <li>Analyze loans by state and occupation</li>
                    </ul>
                </div>
            """
            display(HTML(welcome_msg))
    
    def send_message(self):
        query = self.input_box.value.strip()
        if not query:
            return
        
        # Display user message
        with self.output:
            display(HTML(f"""
                <div style='padding: 10px; background: #e3f2fd; border-radius: 8px; margin: 10px 0;'>
                    <b>👤 You:</b> {query}
                </div>
            """))
        
        self.input_box.value = ""
        
        # Process query
        with self.output:
            display(HTML("<div style='padding: 10px;'><i>🔍 Analyzing...</i></div>"))
        
        state = {
            "messages": [],
            "query": query,
            "analysis_result": ""
        }
        
        result = self.graph.invoke(state)
        response = result["analysis_result"]
        
        # Display response
        with self.output:
            # Remove "Analyzing..." message
            clear_output(wait=False)
            
            # Re-display all history
            for msg in self.chat_history:
                display(HTML(msg))
            
            # Display new messages
            display(HTML(f"""
                <div style='padding: 10px; background: #e3f2fd; border-radius: 8px; margin: 10px 0;'>
                    <b>👤 You:</b> {query}
                </div>
            """))
            
            display(HTML(f"""
                <div style='padding: 10px; background: #f1f8e9; border-radius: 8px; margin: 10px 0;'>
                    <b>🤖 Assistant:</b> {response.replace(chr(10), '<br>')}
                </div>
            """))
        
        # Save to history
        self.chat_history.append(f"""
            <div style='padding: 10px; background: #e3f2fd; border-radius: 8px; margin: 10px 0;'>
                <b>👤 You:</b> {query}
            </div>
        """)
        self.chat_history.append(f"""
            <div style='padding: 10px; background: #f1f8e9; border-radius: 8px; margin: 10px 0;'>
                <b>🤖 Assistant:</b> {response.replace(chr(10), '<br>')}
            </div>
        """)
    
    def clear_chat(self):
        global conversation_memory
        conversation_memory = []
        self.chat_history = []
        
        with self.output:
            clear_output()
            self.display_welcome()
    
    def show(self):
        display(self.ui)

# Simple function to start chat
def start_chat(csv_path: str, data_dict: dict = None):
    """
    Start interactive chat in Jupyter
    
    Args:
        csv_path: Path to your CSV file
        data_dict: Optional dictionary mapping column names to descriptions
                  Example: {
                      'customer_id': 'Unique customer identifier',
                      'loan_amount': 'Loan amount in rupees',
                      'cibil_score': 'Credit score (300-900)',
                      'customer_age': 'Age of customer in years'
                  }
    """
    return LendingChatbot(csv_path, data_dict)

# Usage example
if __name__ == "__main__":
    print("""
    QUICK START:
    
    1. Set Azure OpenAI credentials:
       import os
       os.environ["AZURE_OPENAI_ENDPOINT"] = "https://your-resource.openai.azure.com/"
       os.environ["AZURE_OPENAI_API_KEY"] = "your-key"
       os.environ["AZURE_OPENAI_DEPLOYMENT"] = "gpt-4o"
    
    2. Create a data dictionary (RECOMMENDED):
       data_dict = {
           'customer_id': 'Unique identifier for each customer',
           'loan_id': 'Unique identifier for each loan',
           'loan_date': 'Date when loan was disbursed',
           'loan_amount': 'Loan amount in rupees',
           'customer_location': 'Customer location/region',
           'state': 'State where customer resides',
           'city': 'City where customer resides',
           'customer_age': 'Age of customer in years',
           'customer_cibil_score': 'Credit score (300-900, higher is better)',
           'customer_occupation': 'Customer occupation/profession',
           'loan_tenure': 'Loan duration in months',
           'interest_rate': 'Annual interest rate percentage',
           'emi_amount': 'Monthly EMI amount in rupees',
           'product_type': 'Type of product being financed',
           # ... add all your columns
       }
    
    3. Start chat WITH data dictionary:
       chat = start_chat("lending_data.csv", data_dict)
       chat.show()
       
       OR without data dictionary:
       chat = start_chat("lending_data.csv")
       chat.show()
    
    4. Ask questions in the chat window!
    
    WHY USE A DATA DICTIONARY?
    - The LLM understands what each field means
    - Better analysis recommendations
    - More accurate insights
    - Proper handling of categorical vs numerical fields
    - Context-aware anomaly detection
    """)

