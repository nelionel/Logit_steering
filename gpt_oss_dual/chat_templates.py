"""
Chat template system for formatting conversations with GPT-OSS-20B.
"""
from typing import List, Dict, Optional
from transformers import AutoTokenizer


class ChatTemplate:
    """Handles chat formatting and conversation history."""
    
    def __init__(
        self, 
        system_prompt: Optional[str] = None, 
        tokenizer=None,
        reasoning_effort: str = "medium"
    ):
        """
        Initialize chat template.
        
        Args:
            system_prompt: System prompt to prepend to conversations
            tokenizer: Optional tokenizer for proper formatting
            reasoning_effort: Reasoning effort level ("low", "medium", or "high")
        """
        self.system_prompt = system_prompt
        self.history: List[Dict[str, str]] = []
        self.tokenizer = tokenizer
        self.reasoning_effort = reasoning_effort
        
    def add_message(self, role: str, content: str):
        """
        Add a message to conversation history.
        
        Args:
            role: Message role ('system', 'user', 'assistant')
            content: Message content
        """
        self.history.append({"role": role, "content": content})
    
    def format_prompt(
        self,
        new_message: Optional[str] = None,
        include_history: bool = True
    ) -> str:
        """
        Format conversation history into a prompt string.
        
        Args:
            new_message: New user message to append
            include_history: Whether to include conversation history
            
        Returns:
            Formatted prompt string
        """
        messages = []
        
        # Add system prompt if present (as developer message for GPT-OSS)
        if self.system_prompt:
            messages.append({"role": "developer", "content": self.system_prompt})
        
        # Add history if requested
        if include_history:
            messages.extend(self.history)
        
        # Add new message if provided
        if new_message:
            messages.append({"role": "user", "content": new_message})
        
        # Use tokenizer's chat template if available
        if self.tokenizer:
            try:
                prompt = self.tokenizer.apply_chat_template(
                    messages, 
                    tokenize=False, 
                    add_generation_prompt=True,
                    reasoning_effort=self.reasoning_effort  # Pass reasoning effort!
                )
                return prompt
            except Exception as e:
                # Fallback to manual formatting if template fails
                pass
        
        # Manual fallback formatting
        prompt = ""
        for msg in messages:
            role = msg["role"]
            content = msg["content"]
            if role == "developer":
                prompt += f"<|start|>developer<|message|>{content}<|end|>"
            elif role == "system":
                prompt += f"<|start|>system<|message|>{content}<|end|>"
            elif role == "user":
                prompt += f"<|start|>user<|message|>{content}<|end|>"
            elif role == "assistant":
                prompt += f"<|start|>assistant<|channel|>final<|message|>{content}<|end|>"
        
        # Add assistant prefix to prompt generation  
        prompt += "<|start|>assistant"
        
        return prompt
    
    def clear_history(self):
        """Clear conversation history."""
        self.history = []
    
    def get_history(self) -> List[Dict[str, str]]:
        """
        Get conversation history.
        
        Returns:
            List of message dictionaries
        """
        return self.history.copy()
    
    def set_system_prompt(self, system_prompt: str):
        """
        Update the system prompt.
        
        Args:
            system_prompt: New system prompt
        """
        self.system_prompt = system_prompt


