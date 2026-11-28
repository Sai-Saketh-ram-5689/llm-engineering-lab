
import torch
from transformers import AutoConfig, AutoTokenizer

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"


def inspect_model():

    config = AutoConfig.from_pretrained(
        MODEL_ID,
        token=False
    )

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_ID,
        token=False
    )

    print("\n===== MODEL ARCHITECTURE =====")

    print("Model:", MODEL_ID)
    print("Architecture:", config.architectures)
    print("Hidden size:", config.hidden_size)
    print("Transformer layers:", config.num_hidden_layers)
    print("Attention heads:", config.num_attention_heads)
    print("KV heads:", config.num_key_value_heads)
    print("Vocabulary size:", config.vocab_size)
    print("Context configuration:", config.max_position_embeddings)

    print("\n===== TOKENIZER =====")

    text = "Fine-tuning large language models."

    tokens = tokenizer.tokenize(text)

    token_ids = tokenizer.encode(
        text,
        add_special_tokens=False
    )

    print("Input:", text)
    print("Tokens:", tokens)
    print("Token IDs:", token_ids)
    print("Token count:", len(token_ids))

    print("\n===== HARDWARE =====")

    print("PyTorch:", torch.__version__)
    print("CUDA available:", torch.cuda.is_available())

    if torch.cuda.is_available():

        print("GPU:", torch.cuda.get_device_name(0))

        free, total = torch.cuda.mem_get_info()

        print(f"Free VRAM: {free / 1024**3:.2f} GiB")
        print(f"Total VRAM: {total / 1024**3:.2f} GiB")


if __name__ == "__main__":
    inspect_model()
