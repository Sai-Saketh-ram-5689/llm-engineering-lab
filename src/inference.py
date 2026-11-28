
import time

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
)

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
DEVICE = "cuda"
DTYPE = torch.float16



def load_model():

    print("\n===== INITIALIZING MODEL =====")

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is not available.")

    print("GPU:", torch.cuda.get_device_name(0))
    print("Model:", MODEL_ID)
    print("Precision:", DTYPE)

    print("\nLoading tokenizer...")

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_ID,
        token=False,
    )

    print("Loading model weights...")
    start = time.perf_counter()

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        dtype=DTYPE,
        token=False,
    ).to(DEVICE)

    model.eval()

    # Configure greedy decoding
    model.generation_config.do_sample = False
    model.generation_config.temperature = None
    model.generation_config.top_p = None
    model.generation_config.top_k = None

    torch.cuda.synchronize()

    load_time = time.perf_counter() - start

    print(f"Model loaded in {load_time:.2f} seconds")

    parameters = sum(
        p.numel() for p in model.parameters()
    )

    print(f"Parameters: {parameters:,}")

    memory = torch.cuda.memory_allocated()

    print(
        f"Model GPU allocation: "
        f"{memory / 1024**3:.3f} GiB"
    )

    return tokenizer, model



@torch.inference_mode()
def generate(prompt, tokenizer, model):

    messages = [
        {
            "role": "system",
            "content": "You are an AI engineering assistant.",
        },
        {
            "role": "user",
            "content": prompt,
        },
    ]

    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    inputs = tokenizer(
        text,
        return_tensors="pt",
        add_special_tokens=False,
    ).to(DEVICE)

    input_tokens = inputs["input_ids"].shape[1]

    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()

    print("\nGenerating response...")

    start = time.perf_counter()

    outputs = model.generate(
        **inputs,
        max_new_tokens=128,
        do_sample=False,
        use_cache=True,
    )

    torch.cuda.synchronize()

    latency = time.perf_counter() - start

    generated = outputs[0, input_tokens:]
    output_tokens = generated.numel()

    response = tokenizer.decode(
        generated,
        skip_special_tokens=True,
    )

    peak_allocated = torch.cuda.max_memory_allocated()
    peak_reserved = torch.cuda.max_memory_reserved()

    print("\n===== MODEL RESPONSE =====")
    print(response)

    print("\n===== PERFORMANCE METRICS =====")

    print(f"Input tokens: {input_tokens}")
    print(f"Output tokens: {output_tokens}")
    print(f"Latency: {latency:.3f} seconds")

    print(
        f"Effective throughput: "
        f"{output_tokens / latency:.2f} tokens/s"
    )

    print(
        f"Peak allocated VRAM: "
        f"{peak_allocated / 1024**3:.3f} GiB"
    )

    print(
        f"Peak reserved VRAM: "
        f"{peak_reserved / 1024**3:.3f} GiB"
    )


def main():

    print("LLM Engineering Lab")
    print("Local GPU Inference Engine")

    tokenizer, model = load_model()

    while True:

        prompt = input("\nEnter your prompt (or 'exit'): ").strip()

        if prompt.lower() in {"exit", "quit"}:
            print("Inference session ended.")
            break

        if not prompt:
            continue

        generate(prompt, tokenizer, model)


if __name__ == "__main__":
    main()
