"""
GPT-OSS Dual Model Conversation System

A system for running GPT-OSS-20B model instances with different system prompts,
using logit difference amplification to elicit rare behaviors.
"""

__version__ = "1.0.0"

from .conversation import DualModelConversation
from .model_loader import ModelLoader
from .logit_amplifier import LogitAmplifier
from .chat_templates import ChatTemplate
from .rich_display import ConversationDisplay

__all__ = [
    "DualModelConversation",
    "ModelLoader", 
    "LogitAmplifier",
    "ChatTemplate",
    "ConversationDisplay",
]





