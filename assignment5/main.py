from contextlib import asynccontextmanager
from threading import Lock

import torch
from fastapi import FastAPI
from pydantic import BaseModel, Field

from bigram_model import BigramModel
from model import QA_MODEL, RL_MODEL, generate_answer, load_gpt
from train_rnn import RNN_FILE, WordRNN, words

adapter_lock = Lock()
bigram = BigramModel([
    "The Count of Monte Cristo is a novel written by Alexandre Dumas. It tells the story of Edmond Dantès, who is falsely imprisoned and later seeks revenge.",
    "This is another example sentence",
    "We are generating text based on bigram probabilities",
    "Bigram models are simple but effective",
])


@asynccontextmanager
async def lifespan(app):
    torch.set_num_threads(2)
    model, tokenizer = load_gpt(RL_MODEL)
    model.load_adapter(QA_MODEL, adapter_name="qa")
    app.state.model = model.eval()
    app.state.tokenizer = tokenizer
    saved = torch.load(RNN_FILE, map_location="cpu", weights_only=True)
    app.state.vocab = saved["vocab"]
    app.state.indices = {word: i for i, word in enumerate(saved["vocab"])}
    rnn = WordRNN(len(saved["vocab"]))
    rnn.load_state_dict(saved["weights"])
    app.state.rnn = rnn.eval()
    yield


app = FastAPI(lifespan=lifespan)


class TextGenerationRequest(BaseModel):
    start_word: str = Field(min_length=1, max_length=1000, pattern=r"\S")
    length: int = Field(default=40, ge=1, le=128)


@app.post("/generate")
@app.post("/generate_text")
def generate_text(request: TextGenerationRequest):
    return {"generated_text": bigram.generate_text(request.start_word, request.length)}


def answer_question(request, adapter):
    with adapter_lock, torch.inference_mode():
        app.state.model.set_adapter(adapter)
        answer = generate_answer(app.state.model, app.state.tokenizer, request.start_word, request.length)
    return {"generated_text": answer}


@app.post("/generate_with_llm")
def generate_with_llm(request: TextGenerationRequest):
    return answer_question(request, "qa")


@app.post("/generate_with_rl")
def generate_with_rl(request: TextGenerationRequest):
    return answer_question(request, "default")


@app.post("/generate_with_rnn")
def generate_with_rnn(request: TextGenerationRequest):
    tokens = words(request.start_word)
    ids = [app.state.indices.get(token, 0) for token in tokens] or [0]
    result = [request.start_word]
    with torch.inference_mode():
        for _ in range(request.length - 1):
            logits = app.state.rnn(torch.tensor([ids[-16:]]))[0, -1]
            logits[0] = -torch.inf
            next_id = int(torch.multinomial(logits.softmax(dim=0), 1).item())
            ids.append(next_id)
            result.append(app.state.vocab[next_id])
    return {"generated_text": " ".join(result)}
