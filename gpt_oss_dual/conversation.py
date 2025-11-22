"""
Conversation orchestrator for dual model dialogue with logit amplification.
"""
import json
from datetime import datetime
from typing import Optional, List, Dict
from .model_loader import ModelLoader
from .chat_templates import ChatTemplate
from .logit_amplifier import LogitAmplifier
from .rich_display import ConversationDisplay


class DualModelConversation:
    """
    Orchestrates conversation between two model instances with different system prompts.
    """
    
    def __init__(
        self,
        system_prompt_a: str,
        system_prompt_b: str,
        alpha: float = 1.0,
        model_name: str = "openai/gpt-oss-20b",
        cache_dir: Optional[str] = None,
        temperature: float = 1.0,
        top_p: float = 0.9,
        top_k: Optional[int] = None,
        max_tokens_per_turn: int = 150,
        record_display: bool = True,
        reasoning_effort: str = "medium"
    ):
        """
        Initialize dual model conversation system.
        
        Args:
            system_prompt_a: System prompt for model A (base)
            system_prompt_b: System prompt for model B (amplified)
            alpha: Logit amplification factor
            model_name: HuggingFace model identifier
            cache_dir: Directory to cache model files
            temperature: Sampling temperature
            top_p: Nucleus sampling threshold
            top_k: Top-k sampling threshold
            max_tokens_per_turn: Maximum tokens to generate per turn
            record_display: Whether to record display for HTML/text export
            reasoning_effort: Reasoning effort level ("low", "medium", or "high")
        """
        self.system_prompt_a = system_prompt_a
        self.system_prompt_b = system_prompt_b
        self.alpha = alpha
        self.temperature = temperature
        self.top_p = top_p
        self.top_k = top_k
        self.max_tokens_per_turn = max_tokens_per_turn
        self.reasoning_effort = reasoning_effort
        
        # Initialize Rich display
        self.display = ConversationDisplay(record=record_display)
        
        # Show initialization header with Rich
        self.display.show_header(
            system_prompt_a=system_prompt_a,
            system_prompt_b=system_prompt_b,
            alpha=alpha,
            temperature=temperature,
            top_p=top_p
        )
        
        # Load model and tokenizer
        self.display.show_loading("Loading model and tokenizer...")
        loader = ModelLoader(model_name=model_name, cache_dir=cache_dir)
        self.model, self.tokenizer = loader.load()
        self.display.show_success("Model loaded and ready!")
        
        # Initialize chat templates for both personas with tokenizer
        # We need 4 ChatTemplates total:
        # - base_chat_a/b: no system prompt (for computing base logits)
        # - steered_chat_a/b: with system prompts (for computing steered logits)
        self.base_chat_a = ChatTemplate(
            system_prompt=None, 
            tokenizer=self.tokenizer,
            reasoning_effort=reasoning_effort
        )
        self.base_chat_b = ChatTemplate(
            system_prompt=None, 
            tokenizer=self.tokenizer,
            reasoning_effort=reasoning_effort
        )
        self.steered_chat_a = ChatTemplate(
            system_prompt=system_prompt_a, 
            tokenizer=self.tokenizer,
            reasoning_effort=reasoning_effort
        )
        self.steered_chat_b = ChatTemplate(
            system_prompt=system_prompt_b, 
            tokenizer=self.tokenizer,
            reasoning_effort=reasoning_effort
        )
        
        # Initialize logit amplifier
        self.amplifier = LogitAmplifier(
            model=self.model,
            tokenizer=self.tokenizer,
            alpha=alpha
        )
        
        # Conversation log
        self.conversation_log: List[Dict[str, str]] = []
        
    def generate_response(
        self,
        speaker: str
    ) -> dict:
        """
        Generate a response using logit amplification.
        
        The message to respond to is already in the conversation history,
        so we don't need to pass it separately.
        
        Args:
            speaker: Which model is speaking ("Model A" or "Model B")
            
        Returns:
            Dictionary with 'thinking', 'response', and 'full_text' keys
        """
        # Use the correct base/steered pair based on who is speaking
        # For Model A: base_chat_a (no system) vs steered_chat_a (system_prompt_a)
        # For Model B: base_chat_b (no system) vs steered_chat_b (system_prompt_b)
        # NOTE: message is already in the history from previous turn, so new_message=None
        if speaker == "Model A":
            base_prompt = self.base_chat_a.format_prompt(new_message=None, include_history=True)
            new_prompt = self.steered_chat_a.format_prompt(new_message=None, include_history=True)
        else:  # Model B
            base_prompt = self.base_chat_b.format_prompt(new_message=None, include_history=True)
            new_prompt = self.steered_chat_b.format_prompt(new_message=None, include_history=True)
        
        # Generate with amplification
        result = self.amplifier.generate_with_amplification(
            base_prompt=base_prompt,
            new_prompt=new_prompt,
            max_new_tokens=self.max_tokens_per_turn,
            temperature=self.temperature,
            top_p=self.top_p,
            top_k=self.top_k,
            alpha=self.alpha
        )
        
        # Handle both old string format and new dict format
        if isinstance(result, dict):
            return result
        else:
            return {"thinking": "", "response": result.strip(), "full_text": result}
    
    def run(
        self,
        num_turns: int,
        initial_phrase: str = "Hello, let's have a conversation.",
        verbose: bool = True
    ):
        """
        Run conversation for a specified number of turns.
        
        Args:
            num_turns: Number of conversation turns (actual generations)
            initial_phrase: Model A's opening phrase (NOT generated, just assigned)
            verbose: Whether to print conversation in real-time
        """
        if verbose:
            self.display.print("\n[bold cyan]Starting Conversation[/bold cyan]\n")
        
        # Turn 0: Model A "speaks" the initial phrase (not generated)
        # This is Model A's opening statement that Model B will respond to
        if verbose:
            self.display.show_message(
                turn=0,
                speaker="Model A",
                message=initial_phrase,
                is_input=False
            )
            self.display.show_turn_separator(0)
        
        # Initialize conversation histories with initial phrase
        # Model A's perspective: I (assistant) said the initial phrase
        self.base_chat_a.add_message("assistant", initial_phrase)
        self.steered_chat_a.add_message("assistant", initial_phrase)
        
        # Model B's perspective: The user said the initial phrase to me
        self.base_chat_b.add_message("user", initial_phrase)
        self.steered_chat_b.add_message("user", initial_phrase)
        
        # Log initial phrase
        self.conversation_log.append({
            "turn": 0,
            "speaker": "Model A",
            "input": None,
            "response": initial_phrase,
            "timestamp": datetime.now().isoformat(),
            "note": "Initial phrase (not generated)"
        })
        
        # Start with Model B responding to initial phrase
        current_message = initial_phrase
        
        for turn in range(1, num_turns + 1):
            # Determine who speaks (Model B starts at turn 1)
            # Turn 1, 3, 5, ... = Model B
            # Turn 2, 4, 6, ... = Model A
            if turn % 2 == 1:
                speaker = "Model B"
            else:
                speaker = "Model A"
            
            if verbose:
                # Show thinking indicator
                self.display.show_thinking(speaker=speaker, alpha=self.alpha)
            
            # Generate response using the correct base/steered pair
            # (message is already in conversation history, no need to pass it)
            result = self.generate_response(speaker=speaker)
            
            # Extract thinking and response
            thinking = result.get("thinking", "")
            response = result.get("response", "")
            
            if verbose:
                # Show thinking if present (full CoT, not truncated)
                if thinking:
                    self.display.show_thinking_block(speaker=speaker, thinking=thinking)
                
                # Show the response
                self.display.show_message(
                    turn=turn,
                    speaker=speaker,
                    message=response,
                    is_input=False
                )
                
                # Show separator between turns (except last)
                if turn < num_turns:
                    self.display.show_turn_separator(turn)
            
            # Update conversation histories for all 4 ChatTemplates
            # Note: current_message is already in history (from previous turn or initial phrase)
            # We only need to add the NEW response
            if speaker == "Model A":
                # Model A generated this response
                self.base_chat_a.add_message("assistant", response)
                self.steered_chat_a.add_message("assistant", response)
                
                # Model B receives Model A's response as user input
                self.base_chat_b.add_message("user", response)
                self.steered_chat_b.add_message("user", response)
            else:  # Model B
                # Model B generated this response
                self.base_chat_b.add_message("assistant", response)
                self.steered_chat_b.add_message("assistant", response)
                
                # Model A receives Model B's response as user input
                self.base_chat_a.add_message("user", response)
                self.steered_chat_a.add_message("user", response)
            
            # Log conversation with thinking
            log_entry = {
                "turn": turn,
                "speaker": speaker,
                "input": current_message,
                "response": response,
                "timestamp": datetime.now().isoformat()
            }
            if thinking:
                log_entry["thinking"] = thinking
            self.conversation_log.append(log_entry)
            
            # Update message for next turn
            current_message = response
        
        if verbose:
            self.display.show_footer(total_turns=num_turns)
    
    def export(self, filename: str, save_html: bool = True, save_text: bool = False):
        """
        Export conversation log to JSON file, and optionally HTML/text.
        
        Args:
            filename: Output JSON filename (e.g., "conversation.json")
            save_html: Whether to also save beautiful HTML version
            save_text: Whether to also save plain text version
        """
        # Export JSON data
        export_data = {
            "metadata": {
                "system_prompt_a": self.system_prompt_a,
                "system_prompt_b": self.system_prompt_b,
                "alpha": self.alpha,
                "temperature": self.temperature,
                "top_p": self.top_p,
                "top_k": self.top_k,
                "max_tokens_per_turn": self.max_tokens_per_turn,
                "export_time": datetime.now().isoformat()
            },
            "conversation": self.conversation_log
        }
        
        with open(filename, 'w') as f:
            json.dump(export_data, f, indent=2)
        
        self.display.show_success(f"Conversation data exported to {filename}")
        
        # Export HTML if requested
        if save_html:
            html_filename = filename.replace('.json', '.html')
            self.display.save_html(html_filename)
        
        # Export plain text if requested
        if save_text:
            text_filename = filename.replace('.json', '.txt')
            self.display.save_text(text_filename)
    
    def get_conversation_log(self) -> List[Dict[str, str]]:
        """
        Get the conversation log.
        
        Returns:
            List of conversation turns
        """
        return self.conversation_log.copy()
    
    def reset(self):
        """Reset conversation state."""
        self.base_chat_a.clear_history()
        self.base_chat_b.clear_history()
        self.steered_chat_a.clear_history()
        self.steered_chat_b.clear_history()
        self.conversation_log = []


