import os

from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain_core.tools import tool

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

@tool
def get_weather() -> str:
    """
    用于获取当前温度
    """
    return "32";


if __name__ == '__main__':
    agent = create_agent(
        model=init_chat_model("groq:llama-3.3-70b-versatile",
                              api_key=GROQ_API_KEY),
        tools=[get_weather],
        system_prompt="""
        你是天气助手。
        工作流程：
        1、使用get_weather获取温度
        
        输出格式：
        当前温度为：{weather}
        
        """
    )
    response = agent.invoke({
        "messages": [
            {
                "role": "user",
                "content": "当前温度是？"
            }
        ]
    })

    print(response['messages'][-1].content)
