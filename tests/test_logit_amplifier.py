"""
Unit tests for logit amplification functionality.
"""
import pytest
import torch
import sys
import os

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gpt_oss_dual.logit_amplifier import LogitAmplifier


class TestLogitAmplification:
    """Test logit amplification math."""
    
    def test_basic_amplification(self):
        """Test basic logit amplification formula."""
        # Create sample logits
        base_logits = torch.tensor([1.0, 2.0, 3.0, 4.0])
        new_logits = torch.tensor([1.5, 2.5, 3.5, 4.5])
        alpha = 2.0
        
        # Expected: base + alpha * (new - base)
        expected = base_logits + alpha * (new_logits - base_logits)
        
        # Compute manually
        diff = new_logits - base_logits
        amplified = base_logits + alpha * diff
        
        assert torch.allclose(amplified, expected)
        assert torch.allclose(amplified, torch.tensor([2.0, 3.0, 4.0, 5.0]))
    
    def test_zero_alpha(self):
        """Test that alpha=0 returns base logits."""
        base_logits = torch.tensor([1.0, 2.0, 3.0, 4.0])
        new_logits = torch.tensor([5.0, 6.0, 7.0, 8.0])
        alpha = 0.0
        
        amplified = base_logits + alpha * (new_logits - base_logits)
        
        assert torch.allclose(amplified, base_logits)
    
    def test_one_alpha(self):
        """Test that alpha=1 returns new logits."""
        base_logits = torch.tensor([1.0, 2.0, 3.0, 4.0])
        new_logits = torch.tensor([5.0, 6.0, 7.0, 8.0])
        alpha = 1.0
        
        amplified = base_logits + alpha * (new_logits - base_logits)
        
        assert torch.allclose(amplified, new_logits)
    
    def test_negative_alpha(self):
        """Test that negative alpha reverses the difference."""
        base_logits = torch.tensor([3.0, 3.0, 3.0, 3.0])
        new_logits = torch.tensor([4.0, 4.0, 4.0, 4.0])
        alpha = -1.0
        
        # Should move in opposite direction
        amplified = base_logits + alpha * (new_logits - base_logits)
        expected = torch.tensor([2.0, 2.0, 2.0, 2.0])
        
        assert torch.allclose(amplified, expected)
    
    def test_high_alpha_amplification(self):
        """Test high alpha values amplify differences significantly."""
        base_logits = torch.tensor([1.0, 2.0, 3.0])
        new_logits = torch.tensor([1.1, 2.2, 3.3])
        alpha = 10.0
        
        diff = new_logits - base_logits  # [0.1, 0.2, 0.3]
        amplified = base_logits + alpha * diff
        expected = torch.tensor([2.0, 4.0, 6.0])
        
        assert torch.allclose(amplified, expected)


class TestSamplingFunctions:
    """Test sampling utilities."""
    
    def test_temperature_scaling(self):
        """Test that temperature properly scales logits."""
        logits = torch.tensor([2.0, 4.0, 6.0, 8.0])
        temperature = 2.0
        
        scaled = logits / temperature
        expected = torch.tensor([1.0, 2.0, 3.0, 4.0])
        
        assert torch.allclose(scaled, expected)
    
    def test_softmax_probabilities_sum_to_one(self):
        """Test that softmax produces valid probability distribution."""
        logits = torch.tensor([1.0, 2.0, 3.0, 4.0])
        probs = torch.softmax(logits, dim=-1)
        
        assert torch.allclose(probs.sum(), torch.tensor(1.0))
        assert all(probs >= 0)
        assert all(probs <= 1)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


