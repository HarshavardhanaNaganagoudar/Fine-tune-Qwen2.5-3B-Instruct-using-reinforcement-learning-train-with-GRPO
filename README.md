# 🧠 Qwen2.5-3B GRPO Math Reasoning (LoRA)

A reinforcement learning fine-tuned model based on **Qwen2.5-3B-Instruct**, trained with **GRPO (Group Relative Policy Optimization)** using **Unsloth** for solving arithmetic reasoning tasks.

---

## 🚀 Overview

This model is trained to solve structured math problems of the form:

> Given a set of numbers, construct an equation using basic arithmetic operations (`+`, `-`, `*`, `/`) to reach a target value, using each number exactly once.

The model produces:

* Step-by-step reasoning inside `<think>...</think>`
* Final equation inside `<answer>...</answer>`

---

## 🏗️ Base Model

* **Model**: Qwen2.5-3B-Instruct
* **Fine-tuning**: LoRA (PEFT)
* **Framework**: Unsloth + TRL (GRPOTrainer)
* **Quantization**: 4-bit (for efficient training)

---

## 🧪 Training Details

* **Method**: Reinforcement Learning (GRPO)
* **Steps**: ~200+ RL steps
* **Batch size**: 2
* **Generations per prompt**: 2
* **Max completion length**: 1024 (initial), later reduced for efficiency
* **KL penalty (beta)**: 0.04

### Reward Function Highlights

The model is trained using a custom reward function that encourages:

✅ Proper output structure (`<think>` + `<answer>`)
✅ Valid mathematical expressions
✅ Correct usage of all input numbers
✅ Correct final result matching the target

Penalties include:

❌ Excessively long outputs
❌ Invalid syntax or operations
❌ Incorrect or missing answers

---

## 📊 Dataset

* [Jiayi-Pan/Countdown-Tasks-3to4 dataset, which contains samples with 3 to 4 numbers and solutions.](https://huggingface.co/datasets/Jiayi-Pan/Countdown-Tasks-3to4-Unique)
* Format:

  ```json
  {
    "nums": [a, b, c, d],
    "target": x
  }
  ```
* ~10K samples used for training subset

---

## ✨ Example

### Input

```
Using the numbers 39, 16, and 55, create an equation that equals 78.
```

### Output

```
<think>
39 - 16 = 23  
23 + 55 = 78  
</think>

<answer>
39 - 16 + 55 = 78
</answer>
```

---

## ⚠️ Limitations

* May produce:

  * Multiple `<answer>` tags (early-stage RL artifact)
  * Verbose or redundant reasoning
  * Occasional arithmetic inconsistencies in reasoning (while final answer may still be correct)

* Not optimized for:

  * General QA tasks
  * Non-math reasoning
  * Complex symbolic algebra

---

## 🧠 Key Learnings

* GRPO effectively enables reasoning behavior even with small models (3B)
* Reward shaping is critical to avoid:

  * Output drift
  * Format violations
  * Reward hacking (e.g., multiple answers)
* Length control is essential for stable training

---

## 🛠️ Usage

```python
from unsloth import FastModel
from unsloth.chat_templates import get_chat_template
import torch

model, tokenizer = FastModel.from_pretrained(
    model_name="nharshavardhana/unsloth_Qwen2.5-3B-Instruct_Countdown_Tasks",
    load_in_4bit=True,
)

FastModel.for_inference(model)

tokenizer = get_chat_template(tokenizer, chat_template="qwen2.5")

messages = [
    {"role": "system", "content": "You are a math reasoning assistant."},
    {"role": "user", "content": "Using the numbers 60, 56, 9, and 10, create an equation that equals 41."},
]

text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

inputs = tokenizer(text, return_tensors="pt").to("cuda")

outputs = model.generate(
    **inputs,
    max_new_tokens=128,
    temperature=0.7,
    top_p=0.9,
)

print(tokenizer.decode(outputs[0]))
```

---

## 📌 Future Improvements

* Enforce single `<answer>` constraint in reward
* Improve reasoning consistency
* Reduce verbosity further
* Add curriculum learning (easy → hard problems)
