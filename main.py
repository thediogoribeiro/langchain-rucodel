from dotenv import load_dotenv
load_dotenv()

from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage
from langchain_anthropic import ChatAnthropic

# OPTION 1 - CUSTOM MADE
# This is a custom tool using the tavily SDK, where we designed the search tool
from tavily import TavilyClient

tavily = TavilyClient()

@tool
def search(query: str) -> str:
    """
    Tool that searches
    Args:
        query (str): query to search for
    Returns:
        str: search result
    """
    print(f"Searching for {query}")
    return tavily.search(query)
########################

# OPTION 2 - Tavily search tool for langchain
# Tavily SDK wrapped in Langchain solution
from langchain_tavily import TavilySearch
########################

#llm = ChatAnthropic(model="claude-haiku-4-5")
llm = ChatAnthropic(model="claude-sonnet-5")

# option 1
#tools = [search]

#option2
tools = [TavilySearch()]

agent = create_agent(model=llm, tools=tools)

def main():
    print("Hello from langchain-rucodel!")
    result = agent.invoke({"messages": HumanMessage(content="Tell me the top 5 Rucodel competitors in Portugal in the rims reparation business")})
    print(result)


if __name__ == "__main__":
    main()
