# BERT Masked Language Modeling

A small demonstration of using a pretrained BERT model to predict masked tokens.
It loads `google-bert/bert-base-uncased` via `BertForPreTraining` and evaluates how
well the model recovers randomly masked words from short passages in the
[TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) dataset.

## How it works

The pipeline is built from three functions in `bert_inference.py`:

- **`mask_random_tokens()`** — takes a list of sentences, randomly replaces one (or
  more) tokens per sentence with the `[MASK]` token, and records the original
  ground-truth tokens along with their positions.
- **`predict_masked_tokens()`** — runs a forward pass of BERT over each masked
  sentence and returns the top-k predicted words for every masked position.
- **`compute_accuracy()`** — compares predictions against the ground truth and
  reports **Pass@1** (the top prediction is correct) and **Pass@5** (the correct
  token appears anywhere in the top 5 predictions).

## Results

On the default run over TinyStories validation passages:

- Pass@1: ~80.86%
- Pass@5: ~94.14%

## Installation

```bash
pip install -r requirements.txt
```

## Usage

Run the full inference and evaluation pipeline:

```bash
python bert_inference.py
```

You can change how many passages are evaluated with `--n-to-test`, for example:

```bash
python bert_inference.py --n-to-test 50
```

To quickly verify that the three core functions behave as expected, run the
included sanity checks:

```bash
python sanity_check.py
```
