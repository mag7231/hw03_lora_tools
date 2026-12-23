#!/usr/bin/env python3
"""Generate tool calls for Qwen3.5-0.8B with an optional LoRA adapter.

Usage:
    python predict.py --adapter none --input data/test_inputs.jsonl --output test_answers_base.jsonl
    python predict.py --adapter adapters/adapter_final --input data/test_inputs.jsonl --output test_answers.jsonl
"""
import argparse
import json
import re
from typing import Any, Dict, Iterable, List, Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "Qwen/Qwen3.5-0.8B"
IM_END = "<|im_end|>"

SYSTEM_PROMPT = """You are a tool-calling assistant. Given a user request and a list of available tools, decide which tools to call and return the calls as JSON.

Return a JSON array. Each element must have exactly this shape:
{"name": "<tool name>", "arguments": {"<argument name>": <value>}}

Rules:
- Use only tools from the list below.
- Copy tool names and argument names exactly.
- Follow the argument types shown in the tool definitions.
- Keep JSON types: numbers as numbers, booleans as true/false, arrays as arrays, strings as strings.
- Include all required arguments. Include an optional argument only when the request gives its value.
- If the same tool must be called several times, add one array element per call.
- If none of the listed tools can satisfy the request, return [].
- Return only the JSON array. No explanations, no markdown, no code fences.
"""


def read_jsonl(path: str) -> List[Dict[str, Any]]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: str, rows: Iterable[Dict[str, Any]]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _base_type(raw: Any) -> str:
    """'int, optional' -> 'int'."""
    text = str(raw or "").strip()
    text = re.sub(r",?\s*optional\s*$", "", text, flags=re.IGNORECASE).strip()
    return text


def format_tools(tools: List[Dict[str, Any]]) -> str:
    """Compact JSON description of tools; keeps names, descriptions and types."""
    out = []
    for tool in tools:
        params = {}
        for name, spec in (tool.get("parameters") or {}).items():
            spec = spec or {}
            raw_type = str(spec.get("type", ""))
            item = {
                "type": _base_type(raw_type),
                "description": spec.get("description", ""),
            }
            if "optional" in raw_type.lower():
                item["optional"] = True
            params[name] = item
        out.append({
            "name": tool["name"],
            "description": tool.get("description", ""),
            "parameters": params,
        })
    return json.dumps(out, ensure_ascii=False, separators=(",", ":"))


def build_system(tools: List[Dict[str, Any]]) -> str:
    return SYSTEM_PROMPT + "\nAvailable tools:\n" + format_tools(tools)


def build_messages(
    tools: List[Dict[str, Any]],
    query: str,
    examples: Optional[List[Dict[str, Any]]] = None,
) -> List[Dict[str, str]]:
    messages = [{"role": "system", "content": build_system(tools)}]
    for ex in examples or []:
        messages.append({
            "role": "user",
            "content": ex["query"] + "\n\nAvailable tools:\n" + format_tools(ex["tools"]),
        })
        messages.append({
            "role": "assistant",
            "content": json.dumps(ex["answers"], ensure_ascii=False, separators=(",", ":")),
        })
    messages.append({"role": "user", "content": query})
    return messages


def build_prompt(
    tokenizer,
    tools: List[Dict[str, Any]],
    query: str,
    examples: Optional[List[Dict[str, Any]]] = None,
) -> str:
    return tokenizer.apply_chat_template(
        build_messages(tools, query, examples),
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def _coerce_scalar(value: Any, type_name: str) -> Any:
    typ = type_name.strip().lower()
    if typ in ("int", "integer"):
        if isinstance(value, bool):
            return value
        if isinstance(value, float) and value.is_integer():
            return int(value)
        if isinstance(value, str) and re.fullmatch(r"[+-]?\d+", value.strip()):
            return int(value.strip())
    elif typ in ("float", "number", "double"):
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return float(value)
        if isinstance(value, str):
            try:
                return float(value.strip())
            except ValueError:
                pass
    elif typ in ("bool", "boolean"):
        if isinstance(value, str) and value.strip().lower() in ("true", "false"):
            return value.strip().lower() == "true"
    elif typ in ("str", "string"):
        if isinstance(value, bool):
            return "true" if value else "false"
        if isinstance(value, (int, float)):
            return str(value)
    return value


def _coerce_value(value: Any, type_name: str) -> Any:
    """Best-effort type recovery using the tool definition."""
    typ = _base_type(type_name)
    match = re.fullmatch(r"(?:List|list|Sequence|sequence)\[(.+)\]", typ)
    if match and isinstance(value, list):
        inner = match.group(1).strip()
        return [_coerce_value(item, inner) for item in value]
    union = re.fullmatch(r"(?:Union|union|Optional|optional)\[(.+)\]", typ)
    if union:
        if not isinstance(value, str):
            return value
        options = [part.strip() for part in union.group(1).split(",")]
        for option in options:
            if option.lower() in ("none", "nonetype"):
                continue
            coerced = _coerce_value(value, option)
            if not isinstance(coerced, str):
                return coerced
        return value
    return _coerce_scalar(value, typ)


def _tool_types(tools: List[Dict[str, Any]]) -> Dict[str, Dict[str, str]]:
    types = {}
    for tool in tools:
        types[tool["name"]] = {
            name: str((spec or {}).get("type", ""))
            for name, spec in (tool.get("parameters") or {}).items()
        }
    return types


def _coerce_calls(calls: List[Dict[str, Any]], tools: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    types = _tool_types(tools)
    out = []
    for call in calls:
        name = call["name"]
        args = call.get("arguments") or {}
        if not isinstance(args, dict):
            args = {}
        if name in types:
            known = types[name]
            args = {
                key: _coerce_value(val, known[key]) if key in known else val
                for key, val in args.items()
            }
        out.append({"name": name, "arguments": args})
    return out


def _arguments_dict(value: Any) -> Optional[Dict[str, Any]]:
    """Accept a dict or a JSON object encoded as a string; None means invalid."""
    if value is None:
        return {}
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            return None
    return value if isinstance(value, dict) else None


def _valid_calls(obj: Any) -> bool:
    if not isinstance(obj, list):
        return False
    for call in obj:
        if not isinstance(call, dict) or not isinstance(call.get("name"), str):
            return False
        if _arguments_dict(call.get("arguments")) is None:
            return False
    return True


def _strip_fences(text: str) -> str:
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text)
    return text.strip()


def parse_calls(text: str, tools: Optional[List[Dict[str, Any]]] = None) -> Optional[List[Dict[str, Any]]]:
    """Extract the first valid JSON call list. Returns None if the answer is unusable."""
    if text is None:
        return None
    text = _strip_fences(text)
    if "</think>" in text:
        text = text.split("</think>")[-1].strip()

    decoder = json.JSONDecoder()
    for start, char in enumerate(text):
        if char not in "[{":
            continue
        try:
            obj, _ = decoder.raw_decode(text[start:])
        except json.JSONDecodeError:
            continue

        if isinstance(obj, dict):
            if isinstance(obj.get("calls"), list):
                obj = obj["calls"]
            elif "name" in obj:
                obj = [obj]
            else:
                continue

        if not _valid_calls(obj):
            continue

        calls = [
            {"name": call["name"], "arguments": _arguments_dict(call.get("arguments"))}
            for call in obj
        ]
        if tools:
            calls = _coerce_calls(calls, tools)
        return calls
    return None


def load_tokenizer(model_id: str = MODEL_ID):
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    return tokenizer


def load_model(
    model_id: str = MODEL_ID,
    adapter: Optional[str] = None,
    load_in_4bit: bool = False,
    dtype: torch.dtype = torch.float16,
):
    kwargs: Dict[str, Any] = {"device_map": {"": 0}}
    if load_in_4bit:
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
        kwargs["dtype"] = torch.float16
    else:
        kwargs["dtype"] = dtype

    model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    if adapter and adapter.lower() not in ("none", "base", ""):
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    return model


def _eos_ids(tokenizer) -> List[int]:
    ids = []
    if tokenizer.eos_token_id is not None:
        ids.append(tokenizer.eos_token_id)
    if IM_END in tokenizer.get_vocab():
        im_end_id = tokenizer.convert_tokens_to_ids(IM_END)
        if im_end_id not in ids:
            ids.append(im_end_id)
    return ids


@torch.inference_mode()
def generate_texts(
    model,
    tokenizer,
    prompts: List[str],
    batch_size: int = 4,
    max_new_tokens: int = 320,
) -> List[str]:
    model.eval()
    outputs = []
    eos_ids = _eos_ids(tokenizer)
    for start in range(0, len(prompts), batch_size):
        batch = prompts[start:start + batch_size]
        encoded = tokenizer(
            batch,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=2048,
        )
        encoded = {key: value.to(model.device) for key, value in encoded.items()}
        generated = model.generate(
            **encoded,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            num_beams=1,
            eos_token_id=eos_ids,
            pad_token_id=tokenizer.pad_token_id,
        )
        new_tokens = generated[:, encoded["input_ids"].shape[1]:]
        outputs.extend(tokenizer.batch_decode(new_tokens, skip_special_tokens=True))
    return outputs


def predict_rows(
    model,
    tokenizer,
    rows: List[Dict[str, Any]],
    batch_size: int = 4,
    max_new_tokens: int = 320,
    examples: Optional[List[Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    prompts = [
        build_prompt(tokenizer, row["tools"], row["query"], examples=examples)
        for row in rows
    ]
    texts = generate_texts(
        model,
        tokenizer,
        prompts,
        batch_size=batch_size,
        max_new_tokens=max_new_tokens,
    )
    return [
        {"id": row["id"], "calls": parse_calls(text, row["tools"])}
        for row, text in zip(rows, texts)
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Tool-call predictions with Qwen3.5-0.8B")
    parser.add_argument("--adapter", default="none", help="adapter path or Hub id; 'none' for the base model")
    parser.add_argument("--input", required=True, help="input JSONL")
    parser.add_argument("--output", required=True, help="output JSONL")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=320)
    parser.add_argument("--load-in-4bit", action="store_true", help="load the base model in 4-bit (for QLoRA adapters)")
    args = parser.parse_args()

    rows = read_jsonl(args.input)
    tokenizer = load_tokenizer()
    model = load_model(adapter=args.adapter, load_in_4bit=args.load_in_4bit)
    predictions = predict_rows(
        model,
        tokenizer,
        rows,
        batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens,
    )
    write_jsonl(args.output, predictions)
    parsed = sum(1 for row in predictions if row["calls"] is not None)
    print(f"Wrote {len(predictions)} rows to {args.output}; parsed: {parsed}/{len(predictions)}")


if __name__ == "__main__":
    main()
