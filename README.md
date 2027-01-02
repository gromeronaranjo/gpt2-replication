# A GPT-2–style decoder in PyTorch

This 12-layer language model has **163,058,257 trainable parameters**. It uses a 1,024-token context, 12 attention heads per layer and a hidden width of 768. The token embedding and output projection use separate weights, so each holds its own 50,257 × 768 matrix.

## Pretraining results

The [saved log](gpt2/train.ipynb) ends at step **139,930**, or **23.05%** of the planned run. It contains 327 evaluation checks, one every 100 updates from step 107,300 through 139,900.

| Steps | Checks | Mean cross-entropy | Next-token accuracy |
| --- | ---: | ---: | ---: |
| 107,300–112,200 | 50 | 3.3907 | 37.88% |
| 135,000–139,900 | 50 | 3.3598 | 38.03% |
| 139,900 alone | 1 | 3.4348 | 37.51% |

The notebook labels these lines `validation`. After each update that triggers a check, it switches to evaluation mode and scores the batch it just trained on. The table averages the logged checks with equal weight. A separate evaluation corpus would be needed to measure generalization.

## Generation

[testing.ipynb](gpt2/testing.ipynb) includes continuations from the pretraining checkpoint at step 130,000 and a chat example from fine-tuning step 40,000. The chat example follows the requested workout format, then repeats the same warm-up instruction. Both the prompt and the full completion are saved in the notebook.

## Reproducing the setup

Install the [dependencies](requirements.txt) with `python -m pip install -r requirements.txt`. The notebooks use Google Colab. Point the Drive paths to a working directory containing [model.py](gpt2/model.py), [config.py](gpt2/config.py) and [tools.py](gpt2/tools.py).

1. [Prepare the data](gpt2/data_processing.ipynb) from Parquet files in `fine_web/data/`. The notebook writes token chunks of up to one million tokens under `fine_web/chunks/`.
2. [Train the decoder](gpt2/train.ipynb) with AdamW, a learning rate of 0.0003 and batches of up to 16 sequences. Each sequence pairs 1,024 input tokens with targets shifted one position forward.
3. For chat fine-tuning, prepare [UltraChat data](gpt2/fine_tuning/data_processing.ipynb) and use the fine-tuning cells. For sampling, select an available file in `checkpoint_model/` and update the path in the testing notebook.

The training corpus and model checkpoints are external to this repository.
