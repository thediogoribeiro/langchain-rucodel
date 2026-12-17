from typing import List

from dotenv import load_dotenv
from pydantic import BaseModel, Field

load_dotenv()

from langchain.agents import create_agent
from langchain.tools import tool
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage


class Source(BaseModel):
    """Schema for a source used by the agent"""

    url: str = Field(description="The URL of the source")


class AgentResponse(BaseModel):
    """Schema for agent response with answer and sources"""

    answer: str = Field(description="Agent Answer to the query")
    sources: List[Source] = Field(
        default_factory=list, description="List of sources used to genereate the answer"
    )


llm = ChatAnthropic(model="claude-haiku-4-5")
#llm = ChatAnthropic(model="claude-sonnet-5")


######### OPTION 1 - CUSTOM MADE ########################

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


# tools = [search]

########################################################

######### OPTION 2 - Tavily search tool for langchain ########################

# Tavily SDK wrapped in Langchain solution

from langchain_tavily import TavilySearch

tools = [TavilySearch()]

########################################################################

agent = create_agent(model=llm, tools=tools, response_format=AgentResponse)
# the responde_format allows us to get the response in structured output, basically get a specific format to downstream to our app
# the

def main():
    print("Hello from langchain-rucodel!")
    result = agent.invoke(
        {
            "messages": HumanMessage(
                content="Tell me the top 5 Rucodel competitors in Portugal in the rims reparation business"
            )
        }
    )
    print(result)


if __name__ == "__main__":
    main()
