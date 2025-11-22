"""
Model loader for GPT-OSS-20B with GPU optimization.
"""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from typing import Tuple, Optional
import os
import sys


class ModelLoader:
    """Handles loading and caching of GPT-OSS-20B model."""
    
    def __init__(
        self,
        model_name: str = "openai/gpt-oss-20b",
        cache_dir: Optional[str] = None,
        device: str = "cuda"
    ):
        """
        Initialize model loader.
        
        Args:
            model_name: HuggingFace model identifier
            cache_dir: Directory to cache model files (defaults to ./models)
            device: Device to load model on (cuda/cpu)
        """
        self.model_name = model_name
        self.cache_dir = cache_dir or os.path.join(os.getcwd(), "models")
        self.device = device
        self.model = None
        self.tokenizer = None
        
    def load(self) -> Tuple[AutoModelForCausalLM, AutoTokenizer]:
        """
        Load model and tokenizer with GPU optimization.
        
        Returns:
            Tuple of (model, tokenizer)
        """
        if self.model is not None and self.tokenizer is not None:
            return self.model, self.tokenizer
        
        print("\n" + "="*80)
        print(f"LOADING MODEL: {self.model_name}")
        print("="*80)
        print(f"Cache directory: {self.cache_dir}")
        print("\nNOTE: First run will download ~20GB model (this may take 10-30 minutes)")
        print("      Subsequent runs will be much faster (using cached model)")
        print("="*80 + "\n")
        
        # Load tokenizer
        print("Step 1/2: Loading tokenizer...")
        sys.stdout.flush()
        
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name,
            cache_dir=self.cache_dir,
            trust_remote_code=True
        )
        print("✓ Tokenizer loaded successfully\n")
        
        # Ensure tokenizer has padding token
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # Load model with optimizations for H200SXM
        print("Step 2/2: Loading model (this is the slow part on first run)...")
        print("Downloading and loading model weights...")
        print("You should see download progress bars below:")
        print("-" * 80)
        sys.stdout.flush()
        
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            cache_dir=self.cache_dir,
            torch_dtype=torch.bfloat16,  # Use bfloat16 for efficiency
            device_map="auto",  # Automatic device mapping
            trust_remote_code=True
        )
        print("-" * 80)
        
        # Set to evaluation mode
        self.model.eval()
        
        print("\n" + "="*80)
        print("✓ MODEL LOADED SUCCESSFULLY!")
        print("="*80)
        print(f"Device: {self.device}")
        print(f"Model dtype: {self.model.dtype}")
        print(f"Model size: ~21B parameters (3.6B active per token)")
        print("="*80 + "\n")
        
        return self.model, self.tokenizer
    
    def get_model_and_tokenizer(self) -> Tuple[AutoModelForCausalLM, AutoTokenizer]:
        """
        Get loaded model and tokenizer, loading if necessary.
        
        Returns:
            Tuple of (model, tokenizer)
        """
        if self.model is None or self.tokenizer is None:
            return self.load()
        return self.model, self.tokenizer


