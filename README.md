# GPT-2 from Scratch: Architecture, Pretraining & Fine-Tuning in PyTorch

An end-to-end implementation of a GPT-2-style language model in PyTorch, covering transformer architecture, pretraining, pretrained weight loading, and downstream fine-tuning. Core implementations are organized as reusable modules in `src/gpt/`, while eight notebooks demonstrate their usage through experiments and evaluation.

## Workflow

```mermaid
flowchart TD
    A["Prepare text data<br/>(01)"] --> B["Build attention and GPT model<br/>(02–03)"]
    B --> C["Pretraining demo on a short story<br/>(04)"]
    C --> D["Load OpenAI GPT-2 weights<br/>(05)"]
    D --> E["Spam classification<br/>(06)<br/>97.3% test accuracy"]
    D --> F["Instruction fine-tuning<br/>(07)"]
    F --> G["LLM judge evaluation<br/>(08)<br/>37.8 / 100"]
```

## What’s inside

- Causal multi-head self-attention and the GPT model
- A pretraining loop with temperature and top-k text generation
- Loading OpenAI’s GPT-2 weights into the custom architecture
- Fine-tuning for spam classification
- Fine-tuning to follow instructions, scored by an LLM judge

## Results

All training ran on an NVIDIA GeForce RTX 3050 Laptop GPU. Each result comes from a single run with seed 123.
All experimental results, including evaluation metrics, plots, generated responses, and sample outputs, are available in the [`results/`](results/) directory.

### Spam classification (GPT-2 124M)

The last transformer block, the final layer normalization and a new output layer are trained (about 7.1M parameters). The best of 8 epochs is chosen by validation loss. Training took 13 minutes.

| Test set (299 messages) | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Before fine-tuning | 49.8% | 49.8% | 100% | 66.5% |
| After fine-tuning | **97.3%** | **98.6%** | **96.0%** | **97.3%** |

The dataset is balanced by undersampling ham (747 messages per class), so real SMS traffic, which is mostly ham, may give different precision.

<img src="results/classification/confusion_matrix.png" alt="Confusion matrix on the test set" width="360">

### Instruction fine-tuning (GPT-2 355M)

Trained for 2 epochs on 913 examples, with 55 for validation and 107 for testing (1,075 after removing duplicates). Training took 38 minutes.

| Measure | Value |
|---|---|
| Test loss before fine-tuning | 3.82 |
| Test loss after fine-tuning | **0.69** |
| Average judge score after fine-tuning | 37.8 / 100 |

The judge is `gemini-3.5-flash-lite`, which scores each response against a reference answer. The score shows that the model has learned the response format but still makes many factual and language mistakes.

Some of the better responses (selected by hand):

| Instruction | Model response |
|---|---|
| Name the author of ‘Pride and Prejudice’. | The author of ‘Pride and Prejudice’ is Jane Austen. |
| What is the chemical symbol for mercury? | The chemical symbol for mercury is Hg. |

All responses and scores are in [`results/instruction/`](results/instruction/).

### Pretraining demonstration

The model is also trained from random weights on one short story, to show how pretraining works. It is a learning exercise, not a full pretraining run: the training loss falls to 0.28 while the validation loss stays at 6.51. For this reason, both fine-tuning tasks start from OpenAI’s GPT-2 weights. Sample outputs are in [`results/pretraining/samples.txt`](results/pretraining/samples.txt).

## Notebooks

| Notebook | Topic |
|---|---|
| [01](notebooks/01Prepare_Pretraining_Data.ipynb) | Preparing text data |
| [02](notebooks/02Multi_Head_Attention.ipynb) | Causal multi-head attention |
| [03](notebooks/03GPT_Model_Architecture.ipynb) | GPT model architecture |
| [04](notebooks/04Unsupervised_Pretraining.ipynb) | Pretraining from scratch |
| [05](notebooks/05Loading_Pretrained_GPT2_Weights.ipynb) | Loading GPT-2 weights |
| [06](notebooks/06Fine_Tuning_For_Classification.ipynb) | Spam classification |
| [07](notebooks/07instruction_fine_tuning.ipynb) | Instruction fine-tuning |
| [08](notebooks/08LLM_as_a_judge.ipynb) | LLM as a judge |

## Getting started

```bash
git clone https://github.com/<shubhamnagane2205-stack>/<GPT-2-from-Scratch-Architecture-Pretraining-Fine-Tuning-in-PyTorch>.git
cd <GPT-2-from-Scratch-Architecture-Pretraining-Fine-Tuning-in-PyTorch>
pip install -e .
pytest
jupyter lab
```

Run the notebooks in order. GPT-2 weights and the spam dataset are downloaded when first needed.

- For GPU training, install the CUDA build of PyTorch.
- Notebook 07 used up to 7.7 GB of GPU memory as reported by PyTorch. On a smaller GPU it may run slowly or run out of memory.
- Notebook 08 needs a Gemini API key, which you type when asked. It is not stored in the notebook.

## Project structure

```
├── src/gpt/       # model, data, training, evaluation, generation, weight loading
├── notebooks/     # step-by-step walkthrough
├── tests/         # attention and model tests
├── data/          # short story and instruction dataset
├── results/       # metrics, plots, responses
└── licenses/      # license for third-party code and data
```

Unlike the original GPT-2, this model does not share weights between the token embedding and output layers, so the small configuration has about 163M parameters instead of 124M.

## Credits

- This project was built while following Sebastian Raschka’s book [*Build a Large Language Model (From Scratch)*](https://www.manning.com/books/build-a-large-language-model-from-scratch).
- `src/gpt/gpt_download.py` and the instruction dataset come from [his repository](https://github.com/rasbt/LLMs-from-scratch), under the [Apache 2.0 license](licenses/Apache-2.0.txt).
- GPT-2 weights are from OpenAI.
- Spam data is the [SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) from the UCI Machine Learning Repository.
- The pretraining text is *The Verdict* by Edith Wharton.


## License

My own work is released under the [MIT License](LICENSE). Code and data from Sebastian Raschka’s repository remain under the [Apache 2.0 License](licenses/Apache-2.0.txt).
