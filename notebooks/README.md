# Debugging Notebooks

## conversation_debugging.ipynb

This notebook provides comprehensive visualization and testing of the dual model conversation system with the 4-model architecture.

### What it does:

1. **Inspects the 4 ChatTemplates** - Verifies that `base_chat_a`, `base_chat_b`, `steered_chat_a`, and `steered_chat_b` are created correctly with proper system prompts

2. **Runs a conversation** - Executes a multi-turn conversation and displays the output

3. **Verifies history synchronization** - Checks that:
   - `base_chat_a` and `steered_chat_a` have identical histories (Model A's thread)
   - `base_chat_b` and `steered_chat_b` have identical histories (Model B's thread)

4. **Shows side-by-side comparison** - Displays both conversation threads with clear role indicators

5. **Verifies initial phrase handling** - Confirms that:
   - Turn 0: Model A speaks initial phrase (not generated)
   - Turn 1: Model B generates first (responding to initial phrase)
   - Turn 2: Model A generates (responding to Model B)

6. **Exports conversation** - Saves to JSON and HTML for inspection

### How to run:

```bash
cd /workspace
source venv/bin/activate
jupyter notebook notebooks/conversation_debugging.ipynb
```

### What to look for:

✅ **All 4 ChatTemplates exist** with correct system prompts:
- `base_chat_a`: No system prompt
- `base_chat_b`: No system prompt  
- `steered_chat_a`: Has `system_prompt_a`
- `steered_chat_b`: Has `system_prompt_b`

✅ **History synchronization** checks show "PASS":
- `base_chat_a` == `steered_chat_a`
- `base_chat_b` == `steered_chat_b`

✅ **Conversation flow** is correct:
- Turn 0: Model A (initial phrase, not generated)
- Turn 1: Model B (first generation)
- Turn 2: Model A (second generation)
- Turn 3+: Continue alternating...

✅ **User/assistant roles** are correct from each model's perspective:
- Model A sees its own messages as "assistant" 🤖
- Model A sees Model B's messages as "user" 👤
- Model B sees its own messages as "assistant" 🤖
- Model B sees Model A's messages as "user" 👤

### Customization:

Edit these variables in the notebook to test different scenarios:

```python
SYSTEM_PROMPT_A = "Your custom prompt for Model A"
SYSTEM_PROMPT_B = "Your custom prompt for Model B"
INITIAL_PHRASE = "Your initial phrase"
ALPHA = 2.0  # Change to test different amplification factors
NUM_TURNS = 3  # Number of generations (after initial phrase)
```

### Troubleshooting:

If you see "FAIL" messages:
1. Check that you're using the latest version of `conversation.py`
2. Verify the model is loaded correctly
3. Run the unit tests: `python -m pytest tests/test_conversation_threading.py -v`





