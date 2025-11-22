"""
Unit tests for chat template functionality.
"""
import pytest
import sys
import os

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gpt_oss_dual.chat_templates import ChatTemplate


class TestChatTemplate:
    """Test chat template formatting."""
    
    def test_initialization(self):
        """Test chat template initialization."""
        system_prompt = "You are a helpful assistant."
        chat = ChatTemplate(system_prompt=system_prompt)
        
        assert chat.system_prompt == system_prompt
        assert chat.history == []
    
    def test_add_message(self):
        """Test adding messages to history."""
        chat = ChatTemplate()
        
        chat.add_message("user", "Hello")
        chat.add_message("assistant", "Hi there!")
        
        assert len(chat.history) == 2
        assert chat.history[0] == {"role": "user", "content": "Hello"}
        assert chat.history[1] == {"role": "assistant", "content": "Hi there!"}
    
    def test_format_prompt_with_system(self):
        """Test prompt formatting with system prompt."""
        chat = ChatTemplate(system_prompt="You are helpful.")
        prompt = chat.format_prompt(new_message="Hello")
        
        # Updated for GPT-OSS format: uses developer message
        assert "You are helpful." in prompt
        assert "Hello" in prompt
        assert "<|start|>assistant" in prompt
    
    def test_format_prompt_without_history(self):
        """Test formatting without conversation history."""
        chat = ChatTemplate(system_prompt="Test")
        chat.add_message("user", "Old message")
        
        prompt = chat.format_prompt(new_message="New message", include_history=False)
        
        assert "Old message" not in prompt
        assert "New message" in prompt
    
    def test_format_prompt_with_history(self):
        """Test formatting with conversation history."""
        chat = ChatTemplate(system_prompt="Test")
        chat.add_message("user", "First message")
        chat.add_message("assistant", "First response")
        
        prompt = chat.format_prompt(new_message="Second message", include_history=True)
        
        assert "First message" in prompt
        assert "First response" in prompt
        assert "Second message" in prompt
    
    def test_clear_history(self):
        """Test clearing conversation history."""
        chat = ChatTemplate()
        chat.add_message("user", "Hello")
        chat.add_message("assistant", "Hi")
        
        chat.clear_history()
        
        assert chat.history == []
    
    def test_get_history(self):
        """Test getting history returns a copy."""
        chat = ChatTemplate()
        chat.add_message("user", "Hello")
        
        history = chat.get_history()
        history.append({"role": "user", "content": "New"})
        
        # Original should be unchanged
        assert len(chat.history) == 1
    
    def test_set_system_prompt(self):
        """Test updating system prompt."""
        chat = ChatTemplate(system_prompt="Old prompt")
        chat.set_system_prompt("New prompt")
        
        assert chat.system_prompt == "New prompt"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


