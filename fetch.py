"""Fetch the exact public checkpoint and data snapshot used in the pilots."""
from huggingface_hub import snapshot_download


def main():
    snapshot_download(
        repo_id="HuggingFaceTB/SmolVLM-256M-Instruct",
        revision="d039ab0d4b9311b617e8ffec1d06c8464364aeb3",
        local_dir="data/model",
        allow_patterns=["*.json", "*.txt", "model.safetensors"],
    )



if __name__ == "__main__":
    main()
