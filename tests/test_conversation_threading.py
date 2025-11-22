"""
Unit tests for conversation threading and history management.

Tests verify:
- 4 ChatTemplates are created correctly
- Initial phrase is not generated
- Conversation histories are synchronized
- Correct base/steered pairs are used per speaker
- Alternating pattern works correctly
- User/assistant roles are correct from each model's perspective
"""
import pytest
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gpt_oss_dual.conversation import DualModelConversation
from gpt_oss_dual.chat_templates import ChatTemplate
from unittest.mock import Mock, MagicMock, patch


class TestConversationThreading:
    """Test conversation threading and history management."""
    
    @pytest.fixture
    def mock_model_loader(self):
        """Mock the model loader to avoid loading actual model in tests."""
        with patch('gpt_oss_dual.conversation.ModelLoader') as mock_loader:
            mock_model = Mock()
            mock_tokenizer = Mock()
            mock_tokenizer.eos_token_id = 0
            mock_tokenizer.pad_token = None
            mock_tokenizer.eos_token = '<|end|>'
            
            mock_loader.return_value.load.return_value = (mock_model, mock_tokenizer)
            yield mock_loader
    
    def test_four_chat_templates_created(self, mock_model_loader):
        """Test that 4 ChatTemplates are created with correct system prompts."""
        conv = DualModelConversation(
            system_prompt_a="Prompt A",
            system_prompt_b="Prompt B",
            alpha=2.0
        )
        
        # Verify all 4 ChatTemplates exist
        assert hasattr(conv, 'base_chat_a')
        assert hasattr(conv, 'base_chat_b')
        assert hasattr(conv, 'steered_chat_a')
        assert hasattr(conv, 'steered_chat_b')
        
        # Verify base templates have no system prompt
        assert conv.base_chat_a.system_prompt is None
        assert conv.base_chat_b.system_prompt is None
        
        # Verify steered templates have correct system prompts
        assert conv.steered_chat_a.system_prompt == "Prompt A"
        assert conv.steered_chat_b.system_prompt == "Prompt B"
    
    def test_initial_phrase_not_generated(self, mock_model_loader):
        """Test that initial phrase is not generated, just assigned."""
        conv = DualModelConversation(
            system_prompt_a="Prompt A",
            system_prompt_b="Prompt B",
            alpha=2.0
        )
        
        # Mock the generate_response to track if it's called for turn 0
        original_generate = conv.generate_response
        generate_called = []
        
        def track_generate(*args, **kwargs):
            generate_called.append(True)
            return {"thinking": "", "response": "Generated response", "full_text": ""}
        
        conv.generate_response = track_generate
        
        # Run with num_turns=0 (only initial phrase, no generations)
        conv.run(num_turns=0, initial_phrase="Test phrase", verbose=False)
        
        # Verify generate_response was NOT called (initial phrase not generated)
        assert len(generate_called) == 0
        
        # Verify initial phrase is in conversation log
        log = conv.get_conversation_log()
        assert len(log) == 1
        assert log[0]['speaker'] == 'Model A'
        assert log[0]['response'] == 'Test phrase'
        assert log[0]['note'] == 'Initial phrase (not generated)'
    
    def test_history_synchronization(self, mock_model_loader):
        """Test that base and steered histories are synchronized for each model."""
        conv = DualModelConversation(
            system_prompt_a="Prompt A",
            system_prompt_b="Prompt B",
            alpha=2.0
        )
        
        # Manually add messages to simulate conversation
        initial_phrase = "Hello"
        
        # Initialize histories as the run method does
        conv.base_chat_a.add_message("assistant", initial_phrase)
        conv.steered_chat_a.add_message("assistant", initial_phrase)
        conv.base_chat_b.add_message("user", initial_phrase)
        conv.steered_chat_b.add_message("user", initial_phrase)
        
        # Verify synchronization
        assert conv.base_chat_a.history == conv.steered_chat_a.history
        assert conv.base_chat_b.history == conv.steered_chat_b.history
        
        # Add more messages
        response_b = "Hi there"
        conv.base_chat_b.add_message("assistant", response_b)
        conv.steered_chat_b.add_message("assistant", response_b)
        conv.base_chat_a.add_message("user", response_b)
        conv.steered_chat_a.add_message("user", response_b)
        
        # Verify still synchronized
        assert conv.base_chat_a.history == conv.steered_chat_a.history
        assert conv.base_chat_b.history == conv.steered_chat_b.history
    
    def test_correct_speaker_alternation(self, mock_model_loader):
        """Test that speakers alternate correctly starting with Model B."""
        conv = DualModelConversation(
            system_prompt_a="Prompt A",
            system_prompt_b="Prompt B",
            alpha=2.0
        )
        
        # Mock generate_response to return predictable responses
        def mock_generate(speaker):
            return {
                "thinking": "",
                "response": f"{speaker} responds",
                "full_text": ""
            }
        
        conv.generate_response = mock_generate
        
        # Run conversation
        conv.run(num_turns=3, initial_phrase="Initial", verbose=False)
        
        # Verify conversation log
        log = conv.get_conversation_log()
        
        # Turn 0: Model A (initial phrase, not generated)
        assert log[0]['speaker'] == 'Model A'
        assert log[0]['response'] == 'Initial'
        
        # Turn 1: Model B (first generation)
        assert log[1]['speaker'] == 'Model B'
        assert 'Model B responds' in log[1]['response']
        
        # Turn 2: Model A (second generation)
        assert log[2]['speaker'] == 'Model A'
        assert 'Model A responds' in log[2]['response']
        
        # Turn 3: Model B (third generation)
        assert log[3]['speaker'] == 'Model B'
        assert 'Model B responds' in log[3]['response']
    
    def test_user_assistant_roles_correct(self, mock_model_loader):
        """Test that user/assistant roles are correct from each model's perspective."""
        conv = DualModelConversation(
            system_prompt_a="Prompt A",
            system_prompt_b="Prompt B",
            alpha=2.0
        )
        
        initial_phrase = "Hello"
        response_b = "Hi"
        
        # Simulate turn 0 (initial phrase)
        conv.base_chat_a.add_message("assistant", initial_phrase)
        conv.steered_chat_a.add_message("assistant", initial_phrase)
        conv.base_chat_b.add_message("user", initial_phrase)
        conv.steered_chat_b.add_message("user", initial_phrase)
        
        # Model A perspective: I said "Hello" (assistant)
        assert conv.base_chat_a.history[0]['role'] == 'assistant'
        assert conv.base_chat_a.history[0]['content'] == initial_phrase
        
        # Model B perspective: User said "Hello" (user)
        assert conv.base_chat_b.history[0]['role'] == 'user'
        assert conv.base_chat_b.history[0]['content'] == initial_phrase
        
        # Simulate turn 1 (Model B responds)
        conv.base_chat_b.add_message("assistant", response_b)
        conv.steered_chat_b.add_message("assistant", response_b)
        conv.base_chat_a.add_message("user", response_b)
        conv.steered_chat_a.add_message("user", response_b)
        
        # Model B perspective: I said "Hi" (assistant)
        assert conv.base_chat_b.history[1]['role'] == 'assistant'
        assert conv.base_chat_b.history[1]['content'] == response_b
        
        # Model A perspective: User said "Hi" (user)
        assert conv.base_chat_a.history[1]['role'] == 'user'
        assert conv.base_chat_a.history[1]['content'] == response_b
    
    def test_generate_response_uses_correct_pairs(self, mock_model_loader):
        """Test that generate_response uses correct base/steered pairs per speaker."""
        conv = DualModelConversation(
            system_prompt_a="Prompt A",
            system_prompt_b="Prompt B",
            alpha=2.0
        )
        
        # Mock format_prompt to track which templates are used
        format_calls = []
        
        def track_format(self, *args, **kwargs):
            format_calls.append(self)
            return f"prompt_{id(self)}"
        
        # Patch format_prompt for all 4 ChatTemplates
        conv.base_chat_a.format_prompt = lambda *args, **kwargs: track_format(conv.base_chat_a, *args, **kwargs)
        conv.steered_chat_a.format_prompt = lambda *args, **kwargs: track_format(conv.steered_chat_a, *args, **kwargs)
        conv.base_chat_b.format_prompt = lambda *args, **kwargs: track_format(conv.base_chat_b, *args, **kwargs)
        conv.steered_chat_b.format_prompt = lambda *args, **kwargs: track_format(conv.steered_chat_b, *args, **kwargs)
        
        # Mock amplifier
        conv.amplifier.generate_with_amplification = lambda *args, **kwargs: {
            "thinking": "", "response": "test", "full_text": ""
        }
        
        # Add a test message to Model A's history first
        conv.base_chat_a.add_message("user", "test message")
        conv.steered_chat_a.add_message("user", "test message")
        
        # Test Model A generation
        format_calls.clear()
        conv.generate_response("Model A")
        
        # Should use base_chat_a and steered_chat_a
        assert conv.base_chat_a in format_calls
        assert conv.steered_chat_a in format_calls
        assert conv.base_chat_b not in format_calls
        assert conv.steered_chat_b not in format_calls
        
        # Add a test message to Model B's history first
        conv.base_chat_b.add_message("user", "test message")
        conv.steered_chat_b.add_message("user", "test message")
        
        # Test Model B generation
        format_calls.clear()
        conv.generate_response("Model B")
        
        # Should use base_chat_b and steered_chat_b
        assert conv.base_chat_b in format_calls
        assert conv.steered_chat_b in format_calls
        assert conv.base_chat_a not in format_calls
        assert conv.steered_chat_a not in format_calls
    
    def test_reset_clears_all_histories(self, mock_model_loader):
        """Test that reset clears all 4 ChatTemplate histories."""
        conv = DualModelConversation(
            system_prompt_a="Prompt A",
            system_prompt_b="Prompt B",
            alpha=2.0
        )
        
        # Add some messages
        conv.base_chat_a.add_message("assistant", "test")
        conv.base_chat_b.add_message("user", "test")
        conv.steered_chat_a.add_message("assistant", "test")
        conv.steered_chat_b.add_message("user", "test")
        conv.conversation_log.append({"test": "data"})
        
        # Verify histories are not empty
        assert len(conv.base_chat_a.history) > 0
        assert len(conv.base_chat_b.history) > 0
        assert len(conv.steered_chat_a.history) > 0
        assert len(conv.steered_chat_b.history) > 0
        assert len(conv.conversation_log) > 0
        
        # Reset
        conv.reset()
        
        # Verify all histories are cleared
        assert len(conv.base_chat_a.history) == 0
        assert len(conv.base_chat_b.history) == 0
        assert len(conv.steered_chat_a.history) == 0
        assert len(conv.steered_chat_b.history) == 0
        assert len(conv.conversation_log) == 0
    
    def test_initial_phrase_in_all_histories(self, mock_model_loader):
        """Test that initial phrase appears in all 4 ChatTemplate histories."""
        conv = DualModelConversation(
            system_prompt_a="Prompt A",
            system_prompt_b="Prompt B",
            alpha=2.0
        )
        
        # Mock generate to avoid actual generation
        conv.generate_response = lambda *args, **kwargs: {
            "thinking": "", "response": "test", "full_text": ""
        }
        
        initial_phrase = "Test initial phrase"
        conv.run(num_turns=1, initial_phrase=initial_phrase, verbose=False)
        
        # Verify initial phrase is in Model A's histories (as assistant)
        assert len(conv.base_chat_a.history) >= 1
        assert conv.base_chat_a.history[0]['role'] == 'assistant'
        assert conv.base_chat_a.history[0]['content'] == initial_phrase
        
        assert len(conv.steered_chat_a.history) >= 1
        assert conv.steered_chat_a.history[0]['role'] == 'assistant'
        assert conv.steered_chat_a.history[0]['content'] == initial_phrase
        
        # Verify initial phrase is in Model B's histories (as user)
        assert len(conv.base_chat_b.history) >= 1
        assert conv.base_chat_b.history[0]['role'] == 'user'
        assert conv.base_chat_b.history[0]['content'] == initial_phrase
        
        assert len(conv.steered_chat_b.history) >= 1
        assert conv.steered_chat_b.history[0]['role'] == 'user'
        assert conv.steered_chat_b.history[0]['content'] == initial_phrase
    
    def test_no_duplicate_messages_in_history(self, mock_model_loader):
        """Test that messages are not duplicated in conversation histories."""
        conv = DualModelConversation(
            system_prompt_a="Prompt A",
            system_prompt_b="Prompt B",
            alpha=2.0
        )
        
        # Mock generate to return unique responses
        response_counter = [0]
        def mock_generate(speaker):
            response_counter[0] += 1
            return {
                "thinking": "",
                "response": f"Response_{response_counter[0]}",
                "full_text": ""
            }
        
        conv.generate_response = mock_generate
        
        # Run conversation with 3 turns
        initial_phrase = "Initial"
        conv.run(num_turns=3, initial_phrase=initial_phrase, verbose=False)
        
        # Check Model A's history for duplicates
        model_a_contents = [msg['content'] for msg in conv.base_chat_a.history]
        assert len(model_a_contents) == len(set(model_a_contents)), \
            f"Model A has duplicate messages: {model_a_contents}"
        
        # Check Model B's history for duplicates
        model_b_contents = [msg['content'] for msg in conv.base_chat_b.history]
        assert len(model_b_contents) == len(set(model_b_contents)), \
            f"Model B has duplicate messages: {model_b_contents}"
        
        # Verify expected history length
        # Turn 0: initial_phrase
        # Turn 1: Model B response (Response_1)
        # Turn 2: Model A response (Response_2)
        # Turn 3: Model B response (Response_3)
        # Model A should have: [assistant: Initial, user: Response_1, assistant: Response_2, user: Response_3]
        assert len(conv.base_chat_a.history) == 4, \
            f"Expected 4 messages in Model A history, got {len(conv.base_chat_a.history)}"
        
        # Model B should have: [user: Initial, assistant: Response_1, user: Response_2, assistant: Response_3]
        assert len(conv.base_chat_b.history) == 4, \
            f"Expected 4 messages in Model B history, got {len(conv.base_chat_b.history)}"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

