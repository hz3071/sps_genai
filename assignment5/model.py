from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE_MODEL = "openai-community/gpt2"
REVISION = "607a30d783dfa663caf39e06633721c8d4cfcd7e"
ROOT = Path(__file__).resolve().parent
QA_MODEL = ROOT / "checkpoints" / "qa"
RL_MODEL = ROOT / "checkpoints" / "rl"


def load_gpt(adapter=None, trainable=False):
    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, revision=REVISION, use_safetensors=True)
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, revision=REVISION)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    if adapter is not None:
        model = PeftModel.from_pretrained(model, adapter, is_trainable=trainable)
    return model, tokenizer


def question_ids(tokenizer, question):
    start = tokenizer.encode("Human: " + question.strip(), truncation=True, max_length=75)
    return start + tokenizer.encode("\n\nAssistant:")


def device_for_training():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


@torch.inference_mode()
def generate_answer(model, tokenizer, question, length):
    ids = torch.tensor([question_ids(tokenizer, question)], device=model.device)
    sequence = model.generate(
        input_ids=ids,
        attention_mask=torch.ones_like(ids),
        max_new_tokens=length,
        do_sample=False,
        pad_token_id=tokenizer.eos_token_id,
    )
    return tokenizer.decode(sequence[0, ids.size(1):], skip_special_tokens=True).strip()
