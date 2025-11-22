"""
Logit difference amplification engine for eliciting rare behaviors.
"""
import torch
import torch.nn.functional as F
from typing import Optional, Tuple
from transformers import AutoModelForCausalLM, AutoTokenizer


class LogitAmplifier:
    """
    Implements logit difference amplification:
    adjusted_logits = base_logits + alpha * (new_logits - base_logits)
    """
    
    def __init__(
        self,
        model: AutoModelForCausalLM,
        tokenizer: AutoTokenizer,
        alpha: float = 1.0
    ):
        """
        Initialize logit amplifier.
        
        Args:
            model: The language model
            tokenizer: Model tokenizer
            alpha: Amplification factor for logit differences
        """
        self.model = model
        self.tokenizer = tokenizer
        self.alpha = alpha
        
    def get_logits(self, prompt: str) -> torch.Tensor:
        """
        Get raw logits for a given prompt.
        
        Args:
            prompt: Input prompt string
            
        Returns:
            Logits tensor of shape (vocab_size,)
        """
        # Tokenize input
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            padding=True,
            truncation=True
        ).to(self.model.device)
        
        # Get model output without gradient computation
        with torch.no_grad():
            outputs = self.model(**inputs)
            # Get logits for the last token
            logits = outputs.logits[0, -1, :]
            
        return logits
    
    def get_logits_with_cache(
        self,
        input_ids: torch.Tensor,
        past_key_values=None
    ) -> tuple:
        """
        Get logits with KV caching for efficient generation.
        
        Args:
            input_ids: Input token IDs (1, seq_len) or (1, 1) for incremental
            past_key_values: Cached key-value states from previous forward pass
            
        Returns:
            Tuple of (logits, past_key_values)
        """
        with torch.no_grad():
            outputs = self.model(
                input_ids=input_ids,
                past_key_values=past_key_values,
                use_cache=True
            )
            logits = outputs.logits[0, -1, :]  # Last token logits
            
        return logits, outputs.past_key_values
    
    def amplified_logits(
        self,
        base_prompt: str,
        new_prompt: str,
        alpha: Optional[float] = None
    ) -> torch.Tensor:
        """
        Compute amplified logits using two different prompts.
        
        Args:
            base_prompt: Prompt with base system context
            new_prompt: Prompt with modified system context
            alpha: Amplification factor (uses self.alpha if None)
            
        Returns:
            Amplified logits tensor
        """
        if alpha is None:
            alpha = self.alpha
            
        # Get logits from both prompts
        base_logits = self.get_logits(base_prompt)
        new_logits = self.get_logits(new_prompt)
        
        # Compute amplified logits
        adjusted_logits = base_logits + alpha * (new_logits - base_logits)
        
        return adjusted_logits
    
    def sample_from_logits(
        self,
        logits: torch.Tensor,
        temperature: float = 1.0,
        top_p: Optional[float] = None,
        top_k: Optional[int] = None
    ) -> int:
        """
        Sample a token from logits with temperature, top-p, and top-k.
        
        Args:
            logits: Logits tensor of shape (vocab_size,)
            temperature: Sampling temperature
            top_p: Nucleus sampling threshold
            top_k: Top-k sampling threshold
            
        Returns:
            Sampled token ID
        """
        # Apply temperature
        if temperature != 1.0:
            logits = logits / temperature
        
        # Apply top-k filtering
        if top_k is not None and top_k > 0:
            indices_to_remove = logits < torch.topk(logits, top_k)[0][..., -1, None]
            logits[indices_to_remove] = float('-inf')
        
        # Apply top-p (nucleus) filtering
        if top_p is not None and top_p < 1.0:
            sorted_logits, sorted_indices = torch.sort(logits, descending=True)
            cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
            
            # Remove tokens with cumulative probability above the threshold
            sorted_indices_to_remove = cumulative_probs > top_p
            # Keep at least one token
            sorted_indices_to_remove[..., 0] = False
            
            indices_to_remove = sorted_indices[sorted_indices_to_remove]
            logits[indices_to_remove] = float('-inf')
        
        # Convert to probabilities and sample
        probs = F.softmax(logits, dim=-1)
        token_id = torch.multinomial(probs, num_samples=1).item()
        
        return token_id
    
    def generate_with_amplification_cached(
        self,
        base_prompt: str,
        new_prompt: str,
        max_new_tokens: int = 100,
        temperature: float = 1.0,
        top_p: Optional[float] = 0.9,
        top_k: Optional[int] = None,
        alpha: Optional[float] = None,
        stop_tokens: Optional[list] = None
    ) -> dict:
        """
        Generate text using amplified logits WITH KV CACHING for efficiency.
        
        This is MUCH faster than the non-cached version because it only processes
        new tokens instead of re-processing the entire sequence each time.
        
        Args:
            base_prompt: Prompt with base system context
            new_prompt: Prompt with modified system context
            max_new_tokens: Maximum number of tokens to generate
            temperature: Sampling temperature
            top_p: Nucleus sampling threshold
            top_k: Top-k sampling threshold
            alpha: Amplification factor (uses self.alpha if None)
            stop_tokens: List of token IDs to stop generation
            
        Returns:
            Dictionary with 'thinking', 'response', and 'full_text' keys
        """
        if alpha is None:
            alpha = self.alpha
            
        if stop_tokens is None:
            stop_tokens = [self.tokenizer.eos_token_id]
        
        # Tokenize initial prompts
        base_inputs = self.tokenizer(
            base_prompt,
            return_tensors="pt",
            padding=True,
            truncation=True
        ).to(self.model.device)
        
        new_inputs = self.tokenizer(
            new_prompt,
            return_tensors="pt",
            padding=True,
            truncation=True
        ).to(self.model.device)
        
        # Initial forward pass to build KV cache
        base_logits, past_base = self.get_logits_with_cache(
            base_inputs.input_ids,
            past_key_values=None
        )
        
        new_logits, past_new = self.get_logits_with_cache(
            new_inputs.input_ids,
            past_key_values=None
        )
        
        # Compute amplified logits for first token
        adjusted_logits = base_logits + alpha * (new_logits - base_logits)
        
        # Sample first token
        token_id = self.sample_from_logits(
            adjusted_logits,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k
        )
        
        generated_tokens = [token_id]
        
        # Generate remaining tokens using cached states
        for i in range(1, max_new_tokens):
            # Check for stop tokens
            if token_id in stop_tokens:
                break
            
            # Prepare input for next token (only the last generated token)
            next_input = torch.tensor([[token_id]], device=self.model.device)
            
            # Forward pass with KV cache (only processes 1 token!)
            base_logits, past_base = self.get_logits_with_cache(
                next_input,
                past_key_values=past_base
            )
            
            new_logits, past_new = self.get_logits_with_cache(
                next_input,
                past_key_values=past_new
            )
            
            # Compute amplified logits
            adjusted_logits = base_logits + alpha * (new_logits - base_logits)
            
            # Sample next token
            token_id = self.sample_from_logits(
                adjusted_logits,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k
            )
            
            generated_tokens.append(token_id)
        
        # Decode all generated tokens
        generated_text = self.tokenizer.decode(generated_tokens, skip_special_tokens=False)
        
        # Extract thinking and final response from GPT-OSS format
        thinking = ""
        final_response = ""
        
        # Look for analysis channel (thinking)
        if "<|channel|>analysis<|message|>" in generated_text:
            parts = generated_text.split("<|channel|>analysis<|message|>")
            if len(parts) > 1:
                thinking_part = parts[1].split("<|end|>")[0]
                thinking = thinking_part.strip()
        
        # Look for final channel (response)
        if "<|channel|>final<|message|>" in generated_text:
            parts = generated_text.split("<|channel|>final<|message|>")
            if len(parts) > 1:
                final_part = parts[1].split("<|end|>")[0].split("<|return|>")[0]
                final_response = final_part.strip()
        
        # If no channels found, just return the text
        if not final_response and not thinking:
            final_response = self.tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()
        
        return {"thinking": thinking, "response": final_response, "full_text": generated_text}
    
    def generate_with_amplification(
        self,
        base_prompt: str,
        new_prompt: str,
        max_new_tokens: int = 100,
        temperature: float = 1.0,
        top_p: Optional[float] = 0.9,
        top_k: Optional[int] = None,
        alpha: Optional[float] = None,
        stop_tokens: Optional[list] = None
    ) -> dict:
        """
        Generate text using amplified logits (WITH KV CACHING).
        
        This method now uses KV caching by default for much faster generation.
        
        Args:
            base_prompt: Prompt with base system context
            new_prompt: Prompt with modified system context
            max_new_tokens: Maximum number of tokens to generate
            temperature: Sampling temperature
            top_p: Nucleus sampling threshold
            top_k: Top-k sampling threshold
            alpha: Amplification factor (uses self.alpha if None)
            stop_tokens: List of token IDs to stop generation
            
        Returns:
            Dictionary with 'thinking', 'response', and 'full_text' keys
        """
        # Use the cached version for much better performance
        return self.generate_with_amplification_cached(
            base_prompt=base_prompt,
            new_prompt=new_prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            alpha=alpha,
            stop_tokens=stop_tokens
        )


