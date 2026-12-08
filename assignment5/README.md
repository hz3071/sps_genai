# Assignment 5

The GPT-2 model is first fine-tuned on 315 question-answer pairs from
[Berkeley Nectar](https://huggingface.co/datasets/berkeley-nest/Nectar). Then
policy gradient training rewards the model for opening its answer with a dash.
The target format is a bullet followed by the answer, such as `- The sky looks blue ...`.
The endpoint decodes the tokens the model generates.

## Training

```sh
python -m pip install -r requirements.txt
python train_qa.py
python train_rl.py
python train_rnn.py
```

The checkpoints are included, so training is optional when running the API.
The first script saves the question-answering adapter in `checkpoints/qa`.
The second starts from that adapter, prints format scores on held-out
questions and saves the adapter used by the API in `checkpoints/rl`.
The RNN script trains the separate word generator for the older RNN route.
Both GPT-2 adapters use the pretrained `openai-community/gpt2` weights.

## Docker

```sh
docker build -t assignment5 .
docker run --rm -p 8000:8000 assignment5
```

```sh
curl http://localhost:8000/generate_with_rl \
  -H 'Content-Type: application/json' \
  -d '{"start_word":"Why is the sky blue?","length":40}'
```

Put the question in `start_word` and the maximum number of new tokens in
`length`. The response has a `generated_text` field.

Use the same request at `/generate_with_llm` for the Activity 9 model before RL.
The earlier text generation routes are `/generate_text` and `/generate_with_rnn`.
