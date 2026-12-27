from pathlib import Path

import torch # type: ignore

from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer
)

from peft import ( # type: ignore
    PeftConfig,
    PeftModel
)


ROOT = Path(__file__).resolve().parents[1]

EXPECTED_BASE_MODEL = (
    "Qwen/Qwen2.5-3B-Instruct"
)

ADAPTER_PATH = (
    ROOT / "models/maieutic_sft_run01/best_adapter"
)

OUTPUT_PATH = (
    ROOT / "models/maieutic_sft_v1_merged"
)


def main():

    # Verify adapter
    if not ADAPTER_PATH.exists():

        raise FileNotFoundError(
            f"Adapter not found: {ADAPTER_PATH}"
        )

    if OUTPUT_PATH.exists():

        raise FileExistsError(
            f"Output directory already exists: "
            f"{OUTPUT_PATH}"
        )

    adapter_config = PeftConfig.from_pretrained(
        str(ADAPTER_PATH)
    )

    base_model_id = (
        adapter_config.base_model_name_or_path
    )

    print("Base model:", base_model_id)
    print("Adapter:", ADAPTER_PATH)

    if base_model_id != EXPECTED_BASE_MODEL:

        raise ValueError(
            "Unexpected adapter base model."
        )

    # Preserve the original model revision if recorded
    revision = getattr(
        adapter_config,
        "revision",
        None
    )

    revision_kwargs = (
        {"revision": revision}
        if revision
        else {}
    )

    print(
        "Base model revision:",
        revision or "Not recorded"
    )

    # Load the tokenizer from our training checkpoint
    print("\nLoading tokenizer...")

    tokenizer = AutoTokenizer.from_pretrained(
        str(ADAPTER_PATH)
    )

    # Load a fresh unquantized base model
    print("Loading base model in FP16...")

    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_id,
        dtype=torch.float16,
        device_map={"": "cpu"},
        low_cpu_mem_usage=True,
        **revision_kwargs
    )

    # Attach trained adapter
    print("Loading Maieutic SFT adapter...")

    model = PeftModel.from_pretrained(
        base_model,
        str(ADAPTER_PATH),
        is_trainable=False
    )

    model.eval()

    # Merge adapter weights
    print("\nMerging LoRA weights...")

    with torch.no_grad():

        merged_model = model.merge_and_unload(
            safe_merge=True
        )

    merged_model.config.use_cache = True

    merged_model.eval()

    # Ensure there are no remaining LoRA parameters
    remaining_lora = [
        name
        for name, _ in merged_model.named_parameters()
        if "lora_" in name
    ]

    assert not remaining_lora

    # Save standalone model
    print("Saving merged model...")

    merged_model.save_pretrained(
        str(OUTPUT_PATH),
        safe_serialization=True,
        max_shard_size="2GB"
    )

    tokenizer.save_pretrained(
        str(OUTPUT_PATH)
    )

    total_bytes = sum(
        path.stat().st_size
        for path in OUTPUT_PATH.rglob("*")
        if path.is_file()
    )

    print("\n=== MERGE COMPLETED ===")

    print("Output directory:", OUTPUT_PATH)

    print(
        "Model parameters:",
        f"{sum(p.numel() for p in merged_model.parameters()):,}"
    )

    print(
        "Model size:",
        f"{total_bytes / 1024**3:.3f} GiB"
    )

    print(
        "Remaining LoRA tensors:",
        len(remaining_lora)
    )


if __name__ == "__main__":
    main()