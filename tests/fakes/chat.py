from collections.abc import Callable

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult


class FixedChatModel(BaseChatModel):
    """Choose a synthetic reply from the current invocation, without a shared response queue."""

    reply: Callable[[list[BaseMessage]], AIMessage]

    @property
    def _llm_type(self):
        return "fixed"

    def bind_tools(self, tools, *, tool_choice=None, **kwargs):
        return self.bind(tools=tools)

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        return ChatResult(generations=[ChatGeneration(message=self.reply(messages))])
