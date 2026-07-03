"""
============================================================
GENERATE.PY - Enhanced Testing & Demo Script
Run this AFTER train.py to test your fine-tuned model

Features:
- Side-by-side strategy comparison
- Before/After fine-tuning comparison
- Multiple test categories
- Batch testing
- Interactive mode with strategy switching
- Output saving
============================================================
"""

import torch
import time
import json
from datetime import datetime
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

# ============================================================
# 1. CONFIGURATION
# ============================================================
BASE_MODEL = "HuggingFaceTB/SmolLM-135M"
ADAPTER_PATH = "./lora-finetuned-model"
MAX_NEW_TOKENS = 40

# ============================================================
# 2. LOAD MODELS
# ============================================================

def load_models():
    """Load both base model and fine-tuned model."""
    print("Loading models...")

    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(ADAPTER_PATH)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Load BASE model (not fine-tuned)
    print("   Loading base model (not fine-tuned)...")
    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL, 
        torch_dtype=torch.float32, 
        device_map="cpu"
    )
    base_model.eval()

    # Load FINE-TUNED model (base + LoRA adapters)
    print("   Loading fine-tuned model (with LoRA adapters)...")
    ft_base = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL, 
        torch_dtype=torch.float32, 
        device_map="cpu"
    )
    ft_model = PeftModel.from_pretrained(ft_base, ADAPTER_PATH)
    ft_model.eval()

    print("Both models loaded successfully.")
    print(f"   Base model: {BASE_MODEL}")
    print(f"   LoRA adapters: {ADAPTER_PATH}")

    return tokenizer, base_model, ft_model

# ============================================================
# 3. GENERATION FUNCTION (All Strategies)
# ============================================================

def generate(model, tokenizer, instruction, strategy="greedy", max_new_tokens=MAX_NEW_TOKENS):
    """
    Generate a response using specified strategy.

    Strategies:
    - greedy: Always picks highest probability token
    - sampling: Random selection with temperature/top-p
    - beam_search: Tracks multiple sequences, picks best
    - top_k: Sampling with top-k filtering
    - diverse_beam: Beam search with diversity penalty
    """
    prompt = f"### Instruction: {instruction}\n### Response:"
    inputs = tokenizer(prompt, return_tensors="pt")

    # Common kwargs
    kwargs = {
        "max_new_tokens": max_new_tokens,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
    }

    if strategy == "greedy":
        kwargs.update({
            "do_sample": False,
        })
        label = "GREEDY SEARCH"
        desc = "Always picks most likely token"

    elif strategy == "sampling":
        kwargs.update({
            "do_sample": True,
            "temperature": 0.7,
            "top_p": 0.9,
            "top_k": 50,
        })
        label = "SAMPLING"
        desc = "Random with temp=0.7, top-p=0.9"

    elif strategy == "beam_search":
        kwargs.update({
            "num_beams": 4,
            "do_sample": False,
            "early_stopping": True,
        })
        label = "BEAM SEARCH"
        desc = "4 beams, early stopping"

    elif strategy == "top_k":
        kwargs.update({
            "do_sample": True,
            "temperature": 0.8,
            "top_k": 40,
            "top_p": 1.0,
        })
        label = "TOP-K SAMPLING"
        desc = "Top-k=40, temp=0.8"

    elif strategy == "diverse_beam":
        kwargs.update({
            "num_beams": 4,
            "num_beam_groups": 2,
            "diversity_penalty": 1.0,
            "do_sample": False,
        })
        label = "DIVERSE BEAM"
        desc = "4 beams with diversity penalty"

    else:
        raise ValueError(f"Unknown strategy: {strategy}")

    # Generate
    start_time = time.time()
    with torch.no_grad():
        outputs = model.generate(**inputs, **kwargs)
    gen_time = time.time() - start_time

    # Decode
    full_text = tokenizer.decode(outputs[0], skip_special_tokens=True)

    # Extract response
    if "### Response:" in full_text:
        response = full_text.split("### Response:")[1].strip()
    else:
        response = full_text.strip()

    return {
        "label": label,
        "desc": desc,
        "response": response,
        "time": f"{gen_time:.2f}s",
        "tokens": len(outputs[0]) - len(inputs["input_ids"][0]),
        "strategy": strategy,
    }

# ============================================================
# 4. TEST CATEGORIES
# ============================================================

TEST_QUESTIONS = {
    "trained": [
        "How do I reset my password?",
        "What are your business hours?",
        "How do I track my order?",
        "What is your return policy?",
        "How do I update my payment method?",
    ],
    "unseen": [
        "How do I change my email address?",
        "Do you have a mobile app?",
        "What payment methods do you accept?",
        "How long does shipping take?",
        "Can I change my order after placing it?",
    ],
    "edge_cases": [
        "",
        "asdfghjkl",
        "Tell me a joke",
        "What is the meaning of life?",
        "12345",
    ],
    "comparison": [
        "How do I reset my password?",
        "What are your business hours?",
    ],
}

# ============================================================
# 5. DISPLAY FUNCTIONS
# ============================================================

def print_banner(text, char="="):
    """Print a centered banner."""
    width = 70
    print()
    print(char * width)
    print(text.center(width))
    print(char * width)

def print_response(result):
    """Pretty print a generation result."""
    print(f"\n{result['label']} | {result['desc']}")
    print("-" * 50)
    print(result['response'])
    print(f"\nTime: {result['time']} | Tokens: {result['tokens']}")

def print_comparison(results, title="Comparison"):
    """Print side-by-side comparison of strategies."""
    print_banner(title)
    for r in results:
        print_response(r)
    print()

# ============================================================
# 6. TEST MODES
# ============================================================

def test_single_question(model, tokenizer, question, strategies=None):
    """Test a single question with all strategies."""
    if strategies is None:
        strategies = ["greedy", "sampling", "beam_search"]

    print_banner(f"QUESTION: {question}", "=")

    results = []
    for strategy in strategies:
        result = generate(model, tokenizer, question, strategy=strategy)
        results.append(result)
        print_response(result)

    return results

def test_all_strategies(model, tokenizer):
    """Test all 5 strategies on one question."""
    question = "How do I reset my password?"
    strategies = ["greedy", "sampling", "beam_search", "top_k", "diverse_beam"]
    return test_single_question(model, tokenizer, question, strategies)

def test_trained_questions(model, tokenizer):
    """Test questions the model was trained on."""
    print_banner("TRAINED QUESTIONS (Seen During Training)", "#")
    all_results = []
    for q in TEST_QUESTIONS["trained"]:
        results = test_single_question(model, tokenizer, q, ["greedy", "sampling"])
        all_results.extend(results)
        input("\nPress Enter for next question...")
    return all_results

def test_unseen_questions(model, tokenizer):
    """Test questions the model has NEVER seen."""
    print_banner("UNSEEN QUESTIONS (Generalization Test)", "#")
    all_results = []
    for q in TEST_QUESTIONS["unseen"]:
        results = test_single_question(model, tokenizer, q, ["greedy", "sampling"])
        all_results.extend(results)
        input("\nPress Enter for next question...")
    return all_results

def test_edge_cases(model, tokenizer):
    """Test edge cases and weird inputs."""
    print_banner("EDGE CASES (Stress Test)", "#")
    all_results = []
    for q in TEST_QUESTIONS["edge_cases"]:
        if not q:
            display_q = "[EMPTY STRING]"
        else:
            display_q = q
        results = test_single_question(model, tokenizer, q, ["greedy", "sampling"])
        all_results.extend(results)
        input("\nPress Enter for next...")
    return all_results

def compare_base_vs_finetuned(tokenizer, base_model, ft_model):
    """Compare base model vs fine-tuned model side-by-side."""
    print_banner("BASE MODEL vs FINE-TUNED MODEL", "=")
    print("This shows the impact of LoRA fine-tuning.")

    for q in TEST_QUESTIONS["comparison"]:
        print_banner(f"QUESTION: {q}", "=")

        # Base model
        print("\nBASE MODEL (No Fine-Tuning)")
        base_result = generate(base_model, tokenizer, q, strategy="greedy")
        print_response(base_result)

        # Fine-tuned model
        print("\nFINE-TUNED MODEL (With LoRA)")
        ft_result = generate(ft_model, tokenizer, q, strategy="greedy")
        print_response(ft_result)

        input("\nPress Enter for next comparison...")

def test_temperature_effects(model, tokenizer):
    """Show how temperature affects sampling."""
    print_banner("TEMPERATURE EFFECTS DEMO", "#")
    print("Lower temperature = more focused, Higher = more random")

    question = "How do I contact customer support?"
    prompt = f"### Instruction: {question}\n### Response:"
    inputs = tokenizer(prompt, return_tensors="pt")

    temperatures = [0.1, 0.5, 0.7, 1.0, 1.5]

    for temp in temperatures:
        print(f"\nTEMPERATURE = {temp}")
        print("-" * 50)

        outputs = model.generate(
            **inputs,
            max_new_tokens=80,
            do_sample=True,
            temperature=temp,
            top_p=0.9,
            pad_token_id=tokenizer.pad_token_id,
        )

        full_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
        if "### Response:" in full_text:
            response = full_text.split("### Response:")[1].strip()
        else:
            response = full_text.strip()

        print(response[:200] + "..." if len(response) > 200 else response)

def batch_test(model, tokenizer, questions, strategy="greedy"):
    """Test multiple questions quickly."""
    print_banner(f"BATCH TEST ({strategy.upper()})", "#")

    results = []
    for q in questions:
        result = generate(model, tokenizer, q, strategy=strategy)
        results.append({
            "question": q,
            "response": result["response"],
            "time": result["time"],
        })
        print(f"Done: {q[:50]}... ({result['time']})")

    return results

# ============================================================
# 7. SAVE RESULTS
# ============================================================

def save_results(results, filename="test_results.json"):
    """Save test results to JSON."""
    data = {
        "timestamp": datetime.now().isoformat(),
        "model": BASE_MODEL,
        "adapter": ADAPTER_PATH,
        "results": results,
    }
    with open(filename, "w") as f:
        json.dump(data, f, indent=2)
    print(f"\nResults saved to {filename}")

# ============================================================
# 8. INTERACTIVE MODE
# ============================================================

def interactive_mode(model, tokenizer):
    """Interactive Q&A with strategy selection."""
    print_banner("INTERACTIVE MODE", "=")
    print("Type your question. Use 'quit' to exit, 'strategies' to see options.\n")

    current_strategy = "sampling"

    while True:
        user_input = input("Your question: ").strip()

        if user_input.lower() in ['quit', 'exit', 'q']:
            print("\nGoodbye.")
            break

        if user_input.lower() == 'strategies':
            print("\nAvailable strategies:")
            print("  greedy, sampling, beam_search, top_k, diverse_beam")
            print(f"  Current: {current_strategy}")
            continue

        if user_input.lower().startswith("strategy "):
            new_strategy = user_input.split(" ")[1]
            if new_strategy in ["greedy", "sampling", "beam_search", "top_k", "diverse_beam"]:
                current_strategy = new_strategy
                print(f"Strategy changed to: {current_strategy}")
            else:
                print("Invalid strategy")
            continue

        if not user_input:
            continue

        print(f"\nGenerating with {current_strategy}...")
        result = generate(model, tokenizer, user_input, strategy=current_strategy)
        print_response(result)
        print(f"\nTip: Type 'strategy [name]' to switch strategies")

# ============================================================
# 9. MAIN MENU
# ============================================================

def show_menu():
    """Display the main menu."""
    print()
    print("=" * 70)
    print("           LoRA MODEL TESTING SUITE".center(70))
    print("=" * 70)
    print("  1. Test All Strategies (single question)")
    print("  2. Test Trained Questions (seen during training)")
    print("  3. Test Unseen Questions (generalization)")
    print("  4. Edge Cases (stress test)")
    print("  5. Base vs Fine-Tuned Comparison")
    print("  6. Temperature Effects Demo")
    print("  7. Batch Test (quick run)")
    print("  8. Interactive Mode")
    print("  9. Run Everything")
    print("  0. Exit")
    print("=" * 70)
    print()

def main():
    """Main function."""
    print_banner("LoRA FINE-TUNED MODEL TESTER", "=")

    # Load models
    tokenizer, base_model, ft_model = load_models()

    all_results = []

    while True:
        show_menu()
        choice = input("Select option (0-9): ").strip()

        if choice == "0":
            print("\nGoodbye.")
            break

        elif choice == "1":
            results = test_all_strategies(ft_model, tokenizer)
            all_results.extend(results)

        elif choice == "2":
            results = test_trained_questions(ft_model, tokenizer)
            all_results.extend(results)

        elif choice == "3":
            results = test_unseen_questions(ft_model, tokenizer)
            all_results.extend(results)

        elif choice == "4":
            results = test_edge_cases(ft_model, tokenizer)
            all_results.extend(results)

        elif choice == "5":
            compare_base_vs_finetuned(tokenizer, base_model, ft_model)

        elif choice == "6":
            test_temperature_effects(ft_model, tokenizer)

        elif choice == "7":
            questions = TEST_QUESTIONS["trained"][:3]
            strategy = input("Strategy (greedy/sampling/beam_search): ").strip() or "greedy"
            results = batch_test(ft_model, tokenizer, questions, strategy)
            all_results.extend(results)

        elif choice == "8":
            interactive_mode(ft_model, tokenizer)

        elif choice == "9":
            print_banner("RUNNING ALL TESTS", "=")
            test_all_strategies(ft_model, tokenizer)
            input("\nPress Enter to continue...")

            compare_base_vs_finetuned(tokenizer, base_model, ft_model)
            input("\nPress Enter to continue...")

            test_temperature_effects(ft_model, tokenizer)
            input("\nPress Enter to continue...")

            print("\nAll tests completed.")

        else:
            print("Invalid option. Please try again.")

    # Save results before exiting
    if all_results:
        save_results(all_results)

if __name__ == "__main__":
    main()
