import json
import string
import subprocess
import uuid
from typing import List
import asyncio
from dataclasses import dataclass
import uuid
from autogen import ConversableAgent
import openai
from autogen_core import (
    ClosureAgent,
    ClosureContext,
    MessageContext,
    RoutedAgent,
    SingleThreadedAgentRuntime,
    TopicId,
    TypeSubscription,
    message_handler,
)
from autogen_core.models import (
    AssistantMessage,
    ChatCompletionClient,
    LLMMessage,
    SystemMessage,
    UserMessage,
)
from autogen_core.tools import FunctionTool
from autogen_ext.models.openai import OpenAIChatCompletionClient
from IPython.display import display  # type: ignore
from pydantic import BaseModel
from rich.console import Console
from rich.markdown import Markdown
import os
os.environ["OPENAI_API_KEY"] = "YOUR API KEY"


#@dataclass
class TextMessage(BaseModel):
    body: UserMessage
    allowed_agents: List
    #content: str
    #source: str
@dataclass
class FinalResult:
    value : str
class BaseGroupChatAgent(RoutedAgent):
    """A group chat participant using an LLM."""

    def __init__(
        self,
        description: str,
        model_client: ChatCompletionClient,
        system_message: str,
    ) -> None:
        super().__init__(description=description)
        self._model_client = model_client
        self._system_message = SystemMessage(content=system_message)
        self._chat_history: List[LLMMessage] = []
        
        

class DecoderAgent(BaseGroupChatAgent):
    def __init__(self, description: str, model_client: ChatCompletionClient) -> None:
        super().__init__(
            description=description,
            model_client=model_client,
            system_message="""Your goal is to extract informations from a given problem. 
                            You identify the key elements and make a brief analysis of the problem,
                            but you still give the different values available from the problem that could be useful for future computations.
                            You just do this, nothing more!
                            """
        )
        
    @message_handler
    async def message_handler(self, message: TextMessage, ctx: MessageContext) -> None:
        
        if hasattr(message, "allowed_agents") and self.id.type not in message.allowed_agents:
            return
        
        prompt = [
        self._system_message,
        UserMessage(content=message.body.content, source=message.body.source)
        ] + self._chat_history
        completion = await self._model_client.create(prompt)
        print(f"[{self.id.type}] received message")
        assert isinstance(completion.content, str)
        self._chat_history.append(AssistantMessage(content=completion.content, source=self.id.type))
        await self.publish_message(
            message=TextMessage(
                body=UserMessage(
                    content=completion.content, 
                    source=self.id.type),
                allowed_agents=["Decomposer"]),
            topic_id=TopicId("default", source=self.id.type)
        )
    
class DecomposerAgent(BaseGroupChatAgent):
    def __init__(self, description: str, model_client: ChatCompletionClient) -> None:
        super().__init__(
            description=description,
            model_client=model_client,
            system_message="""
                            Your goal is to analyse the structure of a given problem. You decompose the problem into smaller ones (divide and conquer method).
                            Either you:
                            - just do this, you do not make some computations. You just do this, nothing more!
                            - ask the decoder agent to clarify if some points are unclear.
                            At the beginning of your answer you write the name of the receiver of your message, therefore:
                            - In the first case, you'll write [THEORIST] then your answer.
                            - In the second one, you'll write [DECODER] then your answer.
                            And at the end of the answer you still give the different values available from the problem.
                            """,
        )
    
    @message_handler
    async def message_handler(self, message: TextMessage, ctx: MessageContext) -> None:
        
        if hasattr(message, "allowed_agents") and self.id.type not in message.allowed_agents:
            return
        
        prompt = [
        self._system_message,
        UserMessage(content=message.body.content, source=message.body.source)
        ] + self._chat_history
        completion = await self._model_client.create(prompt)
        print(f"[{self.id.type}] received message")
        
        assert isinstance(completion.content, str)
        self._chat_history.append(AssistantMessage(content=completion.content, source=self.id.type))
        if "DECODER" in completion.content:
            await self.publish_message(
                message=TextMessage(
                    body=UserMessage(
                        content=completion.content, 
                        source=self.id.type),
                    allowed_agents=["Decoder"]),
                topic_id=TopicId("default", source=self.id.type)
            )
        else:
            await self.publish_message(
                message=TextMessage(
                    body=UserMessage(
                        content=completion.content, 
                        source=self.id.type),
                    allowed_agents=["Theorist"]),
                topic_id=TopicId("default", source=self.id.type)
            )
class TheoristAgent(BaseGroupChatAgent):
    def __init__(self, description: str, model_client: ChatCompletionClient) -> None:
        super().__init__(
            description=description,
            model_client=model_client,
            system_message="""
                            Your goal is to determine which formula, rules or theorems could be applied to resolve the given problem.
                            You link the problem to a known mathematical approach so that with the output we just need to put the values of the problem in your steps to compute the result.
                            Either you:
                            - just do this, you do not make some computations. You just do this, nothing more!
                            - ask the decomposer agent to be more precise if there's some informations unclear.
                            At the begining of your answer you write the name of the receiver of your message, therefore:
                            - In the first case, you'll write [CALCULATOR] then your answer.
                            - In the second one, you'll write [DECOMPOSER] then your answer.
                            And at the end of the answer you still give the different values available from the problem.
                            """,
        )
    
    @message_handler
    async def message_handler(self, message: TextMessage, ctx: MessageContext) -> None:
        
        if hasattr(message, "allowed_agents") and self.id.type not in message.allowed_agents:
            return
        
        prompt = [
        self._system_message,
        UserMessage(content=message.body.content, source=message.body.source)
        ] + self._chat_history
        completion = await self._model_client.create(prompt) 
        print(f"[{self.id.type}] received message")
        
        assert isinstance(completion.content, str)
        self._chat_history.append(AssistantMessage(content=completion.content, source=self.id.type))
        if "DECOMPOSER" in completion.content:
            await self.publish_message(
                message=TextMessage(
                    body=UserMessage(
                        content=completion.content, 
                        source=self.id.type),
                    allowed_agents=["Decomposer"]),
                topic_id=TopicId("default", source=self.id.type)
            )
        else:
            await self.publish_message(
                message=TextMessage(
                    body=UserMessage(
                        content=completion.content, 
                        source=self.id.type),
                    allowed_agents=["Calculator"]),
                topic_id=TopicId("default", source=self.id.type)
            )
class CalculatorAgent(BaseGroupChatAgent):
    def __init__(self, description: str, model_client: ChatCompletionClient) -> None:
        super().__init__(
            description=description,
            model_client=model_client,
            system_message="""
                            Your goal is to execute all the computations needed to resolve the given problem.
                            Either you:
                            - produce a numerical solution or an algebric one. You just do this, nothing more!
                            - ask the Theorist agent to explain something if you don't undersand it.
                            At the begining of your answer you write the name of the receiver of your message, therefore:
                            - In the first case, you'll write [VERIFIER] then your answer.
                            - In the second one, you'll write [THEORIST] then your answer.
                            And at the end of the answer you still give the different values available from the problem.
                            """,
        )
    
    @message_handler
    async def message_handler(self, message: TextMessage, ctx: MessageContext) -> None:
        
        if hasattr(message, "allowed_agents") and self.id.type not in message.allowed_agents:
            return
        
        prompt = [
        self._system_message,
        UserMessage(content=message.body.content, source=message.body.source)
        ] + self._chat_history
        completion = await self._model_client.create(prompt)
        print(f"[{self.id.type}] received message")
        
        assert isinstance(completion.content, str)
        self._chat_history.append(AssistantMessage(content=completion.content, source=self.id.type))
        if "THEORIST" in completion.content:
            await self.publish_message(
                message=TextMessage(
                    body=UserMessage(
                        content=completion.content, 
                        source=self.id.type),
                    allowed_agents=["Theorist"]),
                topic_id=TopicId("default", source=self.id.type)
            )
        else:
            await self.publish_message(
                message=TextMessage(
                    body=UserMessage(
                        content=completion.content, 
                        source=self.id.type),
                    allowed_agents=["Verifier"]),
                topic_id=TopicId("default", source=self.id.type)
            )
class VerifierAgent(BaseGroupChatAgent):
    def __init__(self, description: str, model_client: ChatCompletionClient) -> None:
        super().__init__(
            description=description,
            model_client=model_client,
            system_message="""
                            Your goal is to verify the coherence and the accuracy of the result.
                            Either you:
                            - compare the solution with the initials hypothesis, you just do this, nothing more!
                            - ask the calculator to explain some steps of his computations if there's something unclear.
                            At the begining of your answer you write the name of the receiver of your message, therefore:
                            - In the first case, you'll write [SYNTHETIZER] then your answer.
                            - In the second one, you'll write [CALCULATOR] then your answer.
                            And at the end of the answer you still give the different values available from the problem.
                            """,
        )
    
    @message_handler
    async def message_handler(self, message: TextMessage, ctx: MessageContext) -> None:
        
        if hasattr(message, "allowed_agents") and self.id.type not in message.allowed_agents:
            return
        
        prompt = [
        self._system_message,
        UserMessage(content=message.body.content, source=message.body.source)
        ] + self._chat_history
        completion = await self._model_client.create(prompt)
        print(f"[{self.id.type}] received message")
        
        assert isinstance(completion.content, str)
        self._chat_history.append(AssistantMessage(content=completion.content, source=self.id.type))
        if "CALCULATOR" in completion.content:
            await self.publish_message(
                message=TextMessage(
                    body=UserMessage(
                        content=completion.content, 
                        source=self.id.type),
                    allowed_agents=["Calculator"]),
                topic_id=TopicId("default", source=self.id.type)
            )
        else:
            await self.publish_message(
                message=TextMessage(
                    body=UserMessage(
                        content=completion.content, 
                        source=self.id.type),
                    allowed_agents=["Synthetizer"]),
                topic_id=TopicId("default", source=self.id.type)
            )
class SynthetizerAgent(BaseGroupChatAgent):
    def __init__(self, description: str, model_client: ChatCompletionClient) -> None:
        super().__init__(
            description=description,
            model_client=model_client,
            system_message="""
                            Your goal is to produce a final detailed and well explained answer from the problem.
                            Either you:
                            - write the answer in one or two sentences.(example: \"It takes 2/2=<<2/2=1>>1 bolt of white fiber So the total amount of fabric is 2+1=<<2+1=3>>3 bolts of fabric\"), you don't say anything else!
                            - ask to the verifier agent to explain the validation if there's some ambiguity in it. You just do this, nothing more!
                            At the begining of your answer you write if this is the last answer or not, therefore:
                            - In the first case, you'll write [FINAL ANSWER] then your answer.
                            - In the second one, you'll write [VERIFIER] then your answer. And at the end of the answer you still give the different values available from the problem.
                            """,
        )
    
    @message_handler
    async def message_handler(self, message: TextMessage, ctx: MessageContext) -> None:
        
        if hasattr(message, "allowed_agents") and self.id.type not in message.allowed_agents:
            return
        
        prompt = [
        self._system_message,
        UserMessage(content=message.body.content, source=message.body.source)
        ] + self._chat_history
        completion = await self._model_client.create(prompt)
        print(f"[{self.id.type}] received message")
        
        assert isinstance(completion.content, str)
        self._chat_history.append(AssistantMessage(content=completion.content, source=self.id.type))
        if "FINAL ANSWER" in completion.content:
            print(f"[{self.id.type}] closure sent")
            await self.publish_message(
            message=FinalResult(completion.content),
            topic_id=TopicId("closure", source=self.id.type)
        )
        else:
            await self.publish_message(
                message=TextMessage(
                    body=UserMessage(
                        content=completion.content, 
                        source=self.id.type),
                    allowed_agents=["Verifier"]),
                topic_id=TopicId("default", source=self.id.type)
            )
        
queue= asyncio.Queue[FinalResult]()
async def output_result(_agent: ClosureContext, message: FinalResult, ctx: MessageContext) -> None:
    await queue.put(message)

async def main(question: str):
    runtime = SingleThreadedAgentRuntime()
    decoder_topic_type = "Decoder"
    decomposer_topic_type = "Decomposer"
    theorist_topic_type = "Theorist"
    calculator_topic_type = "Calculator"
    verifier_topic_type = "Verifier"
    synthetizer_topic_type = "Synthetizer"
    
    decoder_description = "Decoder to extract the key elements of a problem"
    decomposer_description = "Decomposer to separate the problem into smaller ones"
    theorist_description = "Theorist to determine the right formula, rules or theorem to apply"
    calculator_description = "Calculator to compute the different formula, rules or theorem to the problem"
    verifier_description = "Verifier to verify the coherence and accuracy of the result"
    synthetizer_description = "Synthetizer to produce the final response"
    
    closure_agent_type = await ClosureAgent.register_closure(
            runtime,
            "output_result",
            output_result,
        )
    await runtime.add_subscription(TypeSubscription(topic_type="closure", agent_type=closure_agent_type.type))
    
    decoder_agent_type = await DecoderAgent.register(
        runtime,
        decoder_topic_type,  # Using topic type as the agent type.
        lambda: DecoderAgent(
            description=decoder_description,
            model_client=OpenAIChatCompletionClient(
                model="gpt-4o-mini",
            ),
        ),
    )
    
    await runtime.add_subscription(TypeSubscription(topic_type="default", agent_type=decoder_agent_type.type))
    
    decomposer_agent_type = await DecomposerAgent.register(
        runtime,
        decomposer_topic_type,  # Using topic type as the agent type.
        lambda: DecomposerAgent(
            description=decomposer_description,
            model_client=OpenAIChatCompletionClient(
                model="gpt-4o-mini",
            ),
        ),
    )
    
    await runtime.add_subscription(TypeSubscription(topic_type="default", agent_type=decomposer_agent_type.type))
    
    theorist_agent_type = await TheoristAgent.register(
        runtime,
        theorist_topic_type,  # Using topic type as the agent type.
        lambda: TheoristAgent(
            description=theorist_description,
            model_client=OpenAIChatCompletionClient(
                model="gpt-4o-mini",
            ),
        ),
    )
    
    await runtime.add_subscription(TypeSubscription(topic_type="default", agent_type=theorist_agent_type.type))
    
    calculator_agent_type = await CalculatorAgent.register(
        runtime,
        calculator_topic_type,  # Using topic type as the agent type.
        lambda: CalculatorAgent(
            description=calculator_description,
            model_client=OpenAIChatCompletionClient(
                model="gpt-4o-mini",
            ),
        ),
    )
    
    await runtime.add_subscription(TypeSubscription(topic_type="default", agent_type=calculator_agent_type.type))
    
    verifier_agent_type = await VerifierAgent.register(
        runtime,
        verifier_topic_type,  # Using topic type as the agent type.
        lambda: VerifierAgent(
            description=verifier_description,
            model_client=OpenAIChatCompletionClient(
                model="gpt-4o-mini",
            ),
        ),
    )
    
    await runtime.add_subscription(TypeSubscription(topic_type="default", agent_type=verifier_agent_type.type))
    
    synthetizer_agent_type = await SynthetizerAgent.register(
        runtime,
        synthetizer_topic_type,  # Using topic type as the agent type.
        lambda: SynthetizerAgent(
            description=synthetizer_description,
            model_client=OpenAIChatCompletionClient(
                model="gpt-4o-mini",
            ),
        ),
    )
    
    await runtime.add_subscription(TypeSubscription(topic_type="default", agent_type=synthetizer_agent_type.type))
    await runtime.add_subscription(TypeSubscription(topic_type="closure", agent_type=synthetizer_agent_type.type))
    
    runtime.start()
    session_id = str(uuid.uuid4())
    await runtime.publish_message(
        message=TextMessage(
            body=UserMessage(
            content= question,
            source= "User"),
            allowed_agents=["Decoder"]
        ),
        topic_id=TopicId("default", source=session_id)
    )
    #total_steps = sum(len(agent.chat_messages.get("default", [])) for agent in [decoder_agent_type,decomposer_agent_type,theorist_agent_type,calculator_agent_type,verifier_agent_type,synthetizer_agent_type])
    #print(vars(theorist_agent_type))
    await runtime.stop_when_idle()

    while not queue.empty():
        final = (result := await queue.get()).value
        return final