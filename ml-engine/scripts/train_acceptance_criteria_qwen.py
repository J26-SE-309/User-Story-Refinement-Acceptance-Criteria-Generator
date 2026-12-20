"""Fine-tune a local Qwen2.5-3B-Instruct LoRA adapter on acceptance-criteria data."""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Any

MODEL_ROOT = Path(__file__).resolve().parents[1] / "models"
DEFAULT_BASE = MODEL_ROOT / "base-models" / "Qwen2.5-3B-Instruct"
DEFAULT_OUTPUT = MODEL_ROOT / "acceptance-criteria-qwen"

CATEGORIES = (
    ("Happy Path / Success", "Happy Path"),
    ("Negative / Rejection", "Negative"),
    ("Edge / Boundary Case", "Edge"),
    ("Concurrency / Security / Error", "Concurrency"),
    ("Failure / Exception Handling", "Failure"),
)
REQUIRED_COLUMNS = {
    "id": ("id",),
    "domain": ("domain",),
    "requirement": ("validated requirement", "requirement"),
    "user_story": ("user story",),
}
GWT_FIELD = re.compile(
    r"(?:^|\n)\s*(given|when|then)\s*:\s*(.*?)(?=\n\s*(?:given|when|then)\s*:|\Z)",
    re.IGNORECASE | re.DOTALL,
)


def _normalise_column(value: Any) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(value).casefold()).strip()


def _column_map(columns: list[Any]) -> dict[str, Any]:
    normalised = {_normalise_column(column): column for column in columns}
    result: dict[str, Any] = {}
    for key, aliases in REQUIRED_COLUMNS.items():
        match = next(
            (column for name, column in normalised.items() if any(alias in name for alias in aliases)),
            None,
        )
        if match is None:
            raise ValueError(f"Dataset is missing the required {key.replace('_', ' ')} column.")
        result[key] = match
    result["project_context"] = next(
        (column for name, column in normalised.items() if name in {"project context", "confirmed project context"}),
        None,
    )
    for index, _ in enumerate(CATEGORIES, start=1):
        prefix = f"ac {index}"
        match = next(
            (column for name, column in normalised.items() if name == prefix or name.startswith(f"{prefix} ")),
            None,
        )
        if match is None:
            raise ValueError(f"Dataset is missing the AC {index} ({CATEGORIES[index - 1][0]}) column.")
        result[f"ac{index}"] = match
    return result


def _cell(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str) and value.strip().casefold() in {"nan", "<na>", "nat"}:
        return ""
    try:
        if math.isnan(value):
            return ""
    except (TypeError, ValueError):
        pass
    return str(value).strip()


def _parse_criterion(value: str, record_id: str, category: str) -> dict[str, str]:
    fields = {
        name.casefold(): " ".join(content.split())
        for name, content in GWT_FIELD.findall(value)
    }
    missing = [field for field in ("given", "when", "then") if not fields.get(field)]
    if missing:
        raise ValueError(
            f"Record {record_id!r}, {category}: source must provide explicit, non-empty "
            f"Given/When/Then fields; missing {', '.join(missing)}."
        )
    return {field: fields[field] for field in ("given", "when", "then")}


def _read_dataset(path: Path) -> list[dict[str, Any]]:
    import pandas as pd

    frame = pd.read_excel(path) if path.suffix.casefold() in {".xlsx", ".xls"} else pd.read_csv(path)
    columns = _column_map(list(frame.columns))
    records: list[dict[str, Any]] = []
    for _, row in frame.iterrows():
        record_id = _cell(row[columns["id"]])
        requirement = _cell(row[columns["requirement"]])
        user_story = _cell(row[columns["user_story"]])
        if not record_id or not requirement or not user_story:
            raise ValueError(f"Record {record_id or '<missing ID>'!r} has an empty ID, requirement, or user story.")

        grouped_criteria = []
        for index, (category, _) in enumerate(CATEGORIES, start=1):
            raw_criterion = _cell(row[columns[f"ac{index}"]])
            if not raw_criterion:
                raise ValueError(f"Record {record_id!r} is missing the {category} criterion.")
            grouped_criteria.append({
                "category": category,
                "criteria": [_parse_criterion(raw_criterion, record_id, category)],
            })

        context_column = columns["project_context"]
        project_context = _cell(row[context_column]) if context_column is not None else ""
        if not project_context:
            project_context = "Not supplied in the training dataset."
        instruction = (
            "TASK: GENERATE_ACCEPTANCE_CRITERIA\n\n"
            "Return JSON only with exactly five category objects, each containing a criteria array. "
            "Each criterion must contain Given, When, and Then fields. Do not invent details.\n\n"
            f"DOMAIN:\n{_cell(row[columns['domain']])}\n\n"
            f"VALIDATED REQUIREMENT:\n{requirement}\n\n"
            f"CONFIRMED PROJECT CONTEXT:\n{project_context}\n\n"
            f"SELECTED USER STORY:\n{user_story}"
        )
        target = {
            "acceptance_criteria": grouped_criteria,
            "validation_warnings": [],
        }
        records.append({
            "text_instruction": instruction,
            "target_json": json.dumps(target, ensure_ascii=False, separators=(",", ":")),
        })
    if not records:
        raise ValueError("The training dataset contains no records.")
    return records


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True, help="Existing CSV or XLSX acceptance-criteria dataset.")
    parser.add_argument("--base-model", type=Path, default=DEFAULT_BASE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--epochs", type=float, default=3)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--qlora", action="store_true", help="Use 4-bit QLoRA; requires bitsandbytes on CUDA.")
    return parser.parse_args()


def main() -> None:
    args = _arguments()
    base_path = args.base_model.expanduser().resolve()
    output_path = args.output_dir.expanduser().resolve()
    if not (base_path / "config.json").is_file() or not (base_path / "model.safetensors.index.json").is_file():
        raise FileNotFoundError(f"Complete local Qwen base checkpoint is unavailable: {base_path}")
    if not args.dataset.is_file():
        raise FileNotFoundError(f"Training dataset does not exist: {args.dataset}")
    if output_path.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing model files: {output_path}. "
            "Choose a new output directory or archive the current adapter explicitly first."
        )

    records = _read_dataset(args.dataset)
    import torch
    from datasets import Dataset
    from peft import LoraConfig, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import SFTConfig, SFTTrainer

    tokenizer = AutoTokenizer.from_pretrained(str(base_path), local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    dataset_records = []
    for record in records:
        messages = [
            {"role": "user", "content": record["text_instruction"]},
            {"role": "assistant", "content": record["target_json"]},
        ]
        dataset_records.append({
            "text": tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False),
        })

    model_kwargs: dict[str, Any] = {"local_files_only": True}
    if args.qlora:
        if not torch.cuda.is_available():
            raise RuntimeError("QLoRA requires a CUDA-enabled Colab runtime.")
        from transformers import BitsAndBytesConfig

        compute_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        model_kwargs.update({
            "quantization_config": BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=compute_dtype,
            ),
            "device_map": "auto",
        })
    elif torch.cuda.is_available():
        model_kwargs.update({
            "torch_dtype": torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
            "device_map": "auto",
        })

    model = AutoModelForCausalLM.from_pretrained(str(base_path), **model_kwargs)
    if args.qlora:
        model = prepare_model_for_kbit_training(model)
    model.config.use_cache = False

    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    training_args = SFTConfig(
        output_dir=str(output_path),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,
        learning_rate=args.learning_rate,
        logging_steps=10,
        save_strategy="epoch",
        save_total_limit=2,
        max_length=args.max_length,
        dataset_text_field="text",
        gradient_checkpointing=True,
        fp16=torch.cuda.is_available() and not torch.cuda.is_bf16_supported(),
        bf16=torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
        optim="paged_adamw_8bit" if args.qlora else "adamw_torch",
        report_to="none",
    )
    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=Dataset.from_list(dataset_records),
        processing_class=tokenizer,
        peft_config=lora_config,
    )
    trainer.train()
    trainer.save_model(str(output_path))
    tokenizer.save_pretrained(str(output_path))
    print(f"Training completed; LoRA adapter saved to {output_path}")


if __name__ == "__main__":
    main()
