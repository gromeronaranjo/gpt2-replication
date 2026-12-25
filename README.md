# GPT-2 replication

A GPT-2-style language model written in PyTorch, pretrained on a part of the planned data and then fine-tuned on chat data.

## Model

12 layers, 12 heads, 768-dimensional embeddings, 1,024-token context, GPT-2 tokenizer (50,257 tokens). About 163M parameters: the output layer does not share weights with the token embedding, unlike the 124M GPT-2 small.

## Code

| File | What it holds |
| --- | --- |
| `gpt2/model.py` | Attention, MLP, block and `GPTModel` |
| `gpt2/config.py` | Model and training settings |
| `gpt2/tools.py` | Data loader, cosine learning-rate schedule, validation and HellaSwag helpers |
| `gpt2/data_processing.ipynb` | Builds the token chunks |
| `gpt2/train.ipynb` | Pretraining and fine-tuning |
| `gpt2/testing.ipynb` | Loads the checkpoints and generates text |

## Results

From the saved output of `train.ipynb`:

| Measure | Value |
| --- | --- |
| Last logged step | 139,930 (about 23% of the planned run) |
| Validation loss at step 139,900 | 3.43 |
| Next-token validation accuracy at step 139,900 | 37.5% |

The saved log starts at step 107,300. Validation figures swing between checks, so read them as approximate. `testing.ipynb` shows sample chat replies from the fine-tuned checkpoint.

## Running it

The notebooks were written for Google Colab and read data and checkpoints from Google Drive, so change those paths first. Data and weights are not in this repository.

```
pip install -r requirements.txt
```
