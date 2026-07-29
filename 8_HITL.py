from typing import Annotated, TypedDict
from langgraph import graph
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langchain.chat_models import init_chat_model
from langchain_core.tools import tool
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.checkpoint.memory import MemorySaver
from IPython.display import Image, display
from langgraph.types import interrupt, Command

from dotenv import load_dotenv
load_dotenv()

class State(TypedDict):
    messages: Annotated[list, add_messages]

@tool
def get_stock_price(symbol: str) -> float:
    '''
    Returns the stock price of a given symbol
    :param symbol:
    :return:
    '''
    print("get_stock_price called with symbol:", symbol)

    return {
        "RIL": 123.50,
        "AMZN": 100.50,
        "TSLA": 235.50,
    }.get(symbol,0.0)

@tool
def buy_stocks(symbol: str, quantity: int, total_price: float) -> str:
    '''Buys stocks of a given symbol and quantity'''

    decision = interrupt(f"Are you sure you want to buy {quantity} shares of {symbol} for ${total_price:.2f}? (yes/no)")

    # decision = "yes"  # For testing purposes, we can assume the user approves the purchase

    if decision == "yes":
        return f"Successfully bought {quantity} shares of {symbol} for a total price of {total_price}"
    else:
        return "Purchase cancelled."

tools = [get_stock_price, buy_stocks]

llm = init_chat_model("google_genai:gemini-2.5-flash") #google_genai:gemini-2.5-flash-lite
llm_with_tools = llm.bind_tools(tools)

def chatbot(state: State):
    return {"messages": [llm_with_tools.invoke(state["messages"])]}

memory = MemorySaver()

builder = StateGraph(State)

builder.add_node(chatbot)
builder.add_node("tools", ToolNode(tools))

builder.add_edge(START, "chatbot")
builder.add_conditional_edges("chatbot", tools_condition)
builder.add_edge("tools", "chatbot")
builder.add_edge("chatbot", END)

graph = builder.compile(checkpointer=memory)

# display(Image(graph.get_graph().draw_mermaid_png()))

config1 = {"configurable": {"thread_id": "1"}}

# Step 1: User asks for the price of a stock and total price of 10 shares
msg = "tell me the current price of a RIL stock and give me total price of 10 shares of RIL?"
state = graph.invoke({"messages": [{"role": "user", "content": msg}]},config=config1)
print(state["messages"][-1].content)

# Step 2: User asks to buy the stock
msg = "buy 10 shares of RIL stock at current price"
state = graph.invoke({"messages": [{"role": "user", "content": msg}]},config=config1)
print(state.get("__interrupt__"))

decision = input("Approve (yes/no): ")
state = graph.invoke(Command(resume=decision), config=config1)
print(state["messages"][-1].content)