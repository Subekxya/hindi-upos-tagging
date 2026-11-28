# Cross-Lingual POS Tagging: Hindi to Nepali with Multilingual DistilBERT

A research-oriented NLP project exploring multilingual Part-of-Speech (POS) tagging using a pretrained Transformer model. This project investigates how fine-tuning strategies affect Hindi UPOS tagging performance and explores zero-shot cross-lingual transfer from Hindi to Nepali.

## Project Overview

**Research questions:**

1. How does partially freezing a pretrained multilingual Transformer affect Hindi UPOS tagging performance compared with full fine-tuning?
2. Can a multilingual Transformer fine-tuned on Hindi UPOS tagging transfer its learned grammatical knowledge to Nepali without additional training?

The project uses the Hindi Universal Dependencies Hindi-HDTB treebank, the Nepali UD_Nepali-BK treebank, and the pretrained `distilbert/distilbert-base-multilingual-cased` model.

Three experiments are conducted:

- **Baseline:** Fine-tune the multilingual Transformer model and its token-classification head on Hindi data.
- **Partial freezing:** Freeze the first three of the model's six Transformer layers while training the remaining layers and classification head.
- **Zero-shot transfer:** Apply the Hindi fine-tuned model directly to Nepali POS tagging without additional training or fine-tuning on Nepali data.

The first two experiments compare different fine-tuning strategies on Hindi. The third explores whether the learned knowledge can transfer to another language.

## Objectives

- Explore and prepare linguistic datasets in CoNLL-U format.
- Understand the UPOS tag inventory and token-level labeling task.
- Implement subword tokenization and align word-level labels with Transformer tokens.
- Fine-tune a multilingual pretrained language model for sequence labeling.
- Compare full fine-tuning with partial layer freezing.
- Evaluate Hindi POS tagging using accuracy, precision, recall, and F1-score.
- Investigate zero-shot cross-lingual transfer from Hindi to Nepali.
- Analyze the strengths and limitations of multilingual POS tagging.

## Datasets

### 1. Hindi UD-HDTB

The Hindi experiments use **Hindi UD-HDTB**, a Hindi treebank in the Universal Dependencies framework.

Dataset repository: [Universal Dependencies — Hindi-HDTB](https://github.com/UniversalDependencies/UD_Hindi-HDTB)

The experiments use the following splits:

| Split | Number of sentences | Purpose |
|---|---:|---|
| Training subset | 2,500 | Model training |
| Development | 1,659 | Validation during training |
| Test | 1,684 | Final held-out evaluation |

The training subset is stored in `data/processed/hi_hdtb_train_2500_seed42.json`. It contains 2,500 sentences sampled using seed 42.

The development and test datasets are loaded from CoNLL-U files.

### 2. Nepali UD_Nepali-BK

The zero-shot experiment uses the **UD_Nepali-BK** treebank to evaluate cross-lingual transfer.

The Nepali test dataset contains:

| Split | Number of sentences | Number of tokens |
|---|---:|---:|
| Test | 69 | 801 |

The Hindi fine-tuned model is evaluated directly on this dataset without additional training or fine-tuning on Nepali data.

### UPOS Labels

The task uses the Universal Dependencies UPOS tag inventory, consisting of 17 possible categories:

`ADJ`, `ADP`, `ADV`, `AUX`, `CCONJ`, `DET`, `INTJ`, `NOUN`, `NUM`, `PART`, `PRON`, `PROPN`, `PUNCT`, `SCONJ`, `VERB`, and `X`.

## Dataset Setup

The datasets used in this project are not included in the GitHub repository because of their size and storage requirements. They must be downloaded separately before running the experiments.

### 1. Hindi UD-HDTB

Download the Hindi UD-HDTB treebank from the [Universal Dependencies GitHub repository](https://github.com/UniversalDependencies/UD_Hindi-HDTB).

The following files are required:

- `hi_hdtb-ud-train.conllu`
- `hi_hdtb-ud-dev.conllu`
- `hi_hdtb-ud-test.conllu`

Place these files inside the `data/` directory.

### 2. Nepali UD_Nepali-BK

Download the Nepali UD_Nepali-BK treebank from the [Universal Dependencies GitHub repository](https://github.com/UniversalDependencies/UD_Nepali-BK).

The zero-shot experiment requires:

- `ne_bk-ud-test.conllu`

Place the file inside `data/UD_Nepali-BK/`.

### 3. Processed Hindi Training Data

The Hindi training subset is generated during the data exploration stage.

Run `01_hindi_hdtb_data_exploration.ipynb` to prepare the 2,500-sentence training subset using seed 42.

The processed file is saved as:

`data/processed/hi_hdtb_train_2500_seed42.json`

### Expected Local Dataset Structure

After downloading and preparing the datasets, your local project should have the following structure:

```text
data/
├── hi_hdtb-ud-train.conllu
├── hi_hdtb-ud-dev.conllu
├── hi_hdtb-ud-test.conllu
├── UD_Nepali-BK/
│   └── ne_bk-ud-test.conllu
└── processed/
    └── hi_hdtb_train_2500_seed42.json
```

**Note:** These dataset files are excluded from version control through `.gitignore` and must be available locally at the expected paths before running the notebooks.

## Methodology

### 1. Data Exploration

The notebook `01_hindi_hdtb_data_exploration.ipynb` explores the Hindi treebank and prepares the training subset used in the experiments.

### 2. Tokenization and Label Alignment

The notebook `02_baseline_finetuning.ipynb` uses the fast tokenizer from the multilingual DistilBERT checkpoint.

Because the tokenizer can split a Hindi word into multiple subword tokens, word-level UPOS labels must be aligned with the resulting token sequence.

The implementation assigns each word's UPOS label to its first subtoken. Special tokens, such as `[CLS]` and `[SEP]`, and continuation subtokens receive the label `-100`, which excludes these positions from the token-classification loss.

### 3. Baseline Fine-Tuning

The pretrained model is loaded with a token-classification head containing 16 output labels. The model is fine-tuned for two epochs using a training batch size of 8 and a validation batch size of 8.

### 4. Partial Layer Freezing

A second model is initialized from the same pretrained checkpoint. The first three of its six Transformer layers are frozen, while the remaining layers and classification head remain trainable.

In this experiment, 84.22% of the model parameters remain trainable after freezing the first three layers.

### 5. Zero-Shot Cross-Lingual Transfer

The third experiment evaluates the Hindi fine-tuned model on Nepali UPOS tagging.

The model is applied directly to the Nepali test dataset without any additional training or fine-tuning on Nepali data.

For each original word, the prediction is obtained from its first subword token. The predicted UPOS tags are then compared with the gold annotations.

This experiment investigates how well the model's learned Hindi grammatical representations transfer to Nepali.

### 6. Evaluation

The experiments use the following evaluation metrics:

- Accuracy
- Precision
- Recall
- F1-score

For the Hindi experiments, both validation and held-out test performance are evaluated.

For the zero-shot experiment, per-class precision, recall, F1-score, and support are also examined to understand how performance differs across UPOS categories.

Evaluation metrics are saved as JSON files in the `outputs/` directory.

## Results

### 1. Hindi UPOS Tagging: Baseline vs. Partial Freezing

**Held-out test set**

| Model | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Baseline: full fine-tuning | **94.67%** | **88.38%** | **88.02%** | **88.19%** |
| Partial freezing | 93.20% | 86.89% | 85.63% | 86.18% |

**Validation set**

| Model | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Baseline: full fine-tuning | **94.65%** | **88.08%** | **87.56%** | **87.80%** |
| Partial freezing | 93.11% | 86.38% | 84.87% | 85.51% |

**Interpretation**

The baseline model achieved a test F1-score of 88.19%, approximately 2.01 percentage points higher than the partially frozen model's 86.18%.

The baseline also achieved higher accuracy, precision, and recall. Under this experimental setup, allowing all Transformer layers to adapt to the Hindi UPOS tagging task produced better results than freezing the first half of the encoder.

This is a preliminary comparison using a limited training subset and two training epochs. It does not establish that full fine-tuning will outperform partial freezing in every setting.

### 2. Zero-Shot Cross-Lingual Evaluation: Hindi to Nepali

The Hindi fine-tuned model was evaluated directly on the Nepali UD_Nepali-BK test dataset without additional training or fine-tuning.

**Overall results**

| Metric                |  Score |
| --------------------- | -----: |
| Test tokens           |    801 |
| Correct predictions   |    457 |
| Incorrect predictions |    344 |
| Accuracy              | 57.05% |
| Macro Precision       | 41.73% |
| Macro Recall          | 40.44% |
| Macro F1-score        | 34.38% |
| Weighted F1-score     | 55.97% |

**Performance across UPOS categories**

| UPOS  | Support | Precision | Recall | F1-score |
| ----- | ------: | --------: | -----: | -------: |
| PUNCT |     144 |      0.99 |   1.00 |     1.00 |
| NUM   |       5 |      0.56 |   1.00 |     0.71 |
| NOUN  |     161 |      0.59 |   0.78 |     0.68 |
| VERB  |     187 |      0.63 |   0.52 |     0.57 |
| ADJ   |      25 |      0.31 |   0.72 |     0.43 |
| PRON  |      30 |      0.25 |   0.63 |     0.36 |
| AUX   |      10 |      0.26 |   0.60 |     0.36 |
| ADV   |      63 |      0.74 |   0.22 |     0.34 |
| CCONJ |      42 |      1.00 |   0.17 |     0.29 |
| PART  |      75 |      0.79 |   0.15 |     0.25 |
| PROPN |      13 |      0.14 |   0.38 |     0.21 |
| ADP   |       5 |      0.14 |   0.20 |     0.17 |
| DET   |      33 |      0.27 |   0.09 |     0.14 |
| INTJ  |       3 |         — |      — |     0.00 |
| X     |       5 |         — |      — |     0.00 |

SCONJ had no gold-standard examples in the test set, so its performance could not be evaluated. INTJ and X had very limited support.

The model performed best on punctuation and nouns, while performance varied considerably across other grammatical categories. In particular, recall was low for determiners, particles, adverbs, and coordinating conjunctions. The difference between macro F1 (34.38%) and weighted F1 (55.97%) reflects this uneven performance across categories.

**Error analysis**

The most frequent gold-to-predicted confusions included VERB→NOUN (53 errors), PART→VERB (32), CCONJ→SCONJ (28), DET→PRON (21), and PRON→PROPN (19). Repeated errors were also concentrated in particular Nepali words: रे was misclassified 36 times and अनि 35 times. Together, these two words accounted for 71 errors, approximately 20.6% of all incorrect predictions.

Sentence-level inspection revealed additional errors involving Nepali verb forms, including inflected and non-finite forms that were sometimes predicted as nouns or other grammatical categories. These observations suggest possible difficulties with Nepali-specific lexical and grammatical patterns, although further linguistic analysis would be needed to establish the causes.

**Tokenizer fragmentation analysis**

Incorrectly classified tokens contained an average of 2.73 WordPiece subwords, compared with 2.25 for correctly classified tokens, approximately 21% more. However, the relationship varied across POS categories: fragmentation was higher for incorrect predictions in some categories, while the difference was negligible or reversed in others. WordPiece units do not necessarily correspond to linguistic morphemes. Therefore, fragmentation may be associated with prediction errors, but it does not consistently explain them.

**Hindi–Nepali lexical overlap**

The Nepali test tokens were also grouped according to whether their exact surface forms appeared in the Hindi training vocabulary. The model achieved 84.92% accuracy on seen tokens (169/199) and 47.84% on unseen tokens (288/602). However, further analysis showed that this raw difference was sensitive to POS composition and a small number of frequently misclassified words.

After adjusting for POS category, the difference in model-predicted accuracy was much smaller: 59.09% for seen tokens compared with 56.78% for unseen tokens. Sentence-level bootstrap analyses of the non-punctuation data also produced confidence intervals that included zero, both before and after excluding रे and अनि. These results provide limited evidence for a consistent seen-token advantage after accounting for the effects examined.

**Interpretation**

Overall, the experiment demonstrates that Hindi-to-Nepali zero-shot POS transfer is possible, but performance is uneven. The model recognizes some broad grammatical patterns while struggling with specific lexical items and distinctions between grammatical categories. The error and tokenizer analyses also suggest that lexical overlap and subword fragmentation are relevant factors to investigate, but neither alone explains the model's performance.

### Overall Findings

### Overall Findings

The experiments provide an initial exploration of multilingual POS tagging and cross-lingual transfer.

- Full fine-tuning achieved better Hindi UPOS tagging performance than partial layer freezing under the tested conditions.
- Partial freezing still achieved relatively strong Hindi tagging performance, although it did not outperform the baseline.
- The Hindi fine-tuned model achieved 57.05% accuracy in zero-shot evaluation on Nepali, without additional training.
- Zero-shot performance varied substantially across grammatical categories, with frequent confusion between verbs and nouns, particles and verbs, and conjunctions.
- The large raw seen–unseen lexical overlap difference became much smaller in subsequent analyses, indicating that the initial gap was sensitive to POS distribution and repeated errors.
- Incorrectly classified tokens had more WordPiece subwords on average, but fragmentation did not consistently explain errors within individual POS categories.

Overall, the results highlight both the potential and limitations of multilingual models for cross-lingual POS tagging. They also motivate further investigation into lexical overlap, grammatical category differences, tokenization, and language-specific patterns in low-resource languages such as Nepali.

## Technologies

- **Python 3.11** — programming language
- **PyTorch** — model training and tensor computation
- **Hugging Face Transformers** — pretrained model, tokenizer, and Trainer API
- **Hugging Face Datasets** — dataset preparation
- **NumPy and Pandas** — numerical computation and data exploration
- **Scikit-learn** — model evaluation and classification metrics
- **Matplotlib and Seaborn** — data visualization
- **Jupyter Notebook** — experimentation and documentation
- **Apple Metal Performance Shaders (MPS)** — hardware acceleration on Apple Silicon

## Project Structure

```text
MLP/
├── data/
│   ├── UD_Nepali-BK/
│   │   ├── README.md
│   │   ├── LICENSE.txt
│   │   └── ne_bk-ud-test.conllu
│   ├── hi_hdtb-ud-train.conllu
│   ├── hi_hdtb-ud-dev.conllu
│   ├── hi_hdtb-ud-test.conllu
│   └── processed/
│       └── hi_hdtb_train_2500_seed42.json
├── notebooks/
│   ├── 01_hindi_hdtb_data_exploration.ipynb
│   ├── 02_baseline_finetuning.ipynb
│   └── 03_zero_shot_hindi_to_nepali.ipynb
├── outputs/
│   ├── baseline_metrics.json
│   ├── partial_freezing_metrics.json
│   └── nepali_zero_shot/
│       └── nepali_zero_shot_metrics.json
├── src/
│   ├── __init__.py
│   ├── conllu_utils.py
│   └── evaluation.py
├── .gitignore
├── README.md
└── requirements.txt
```

The repository includes the Hindi and Nepali test data required for the experiments, the processed Hindi training subset, Jupyter notebooks, helper modules, and saved evaluation metrics.

Model checkpoints, virtual environments, Python cache files, temporary logs, and other generated files are excluded from version control.

## Installation

Clone your repository and enter its directory:

```bash
git clone <your-repository-url>
cd hindi-upos-tagging
```

Create and activate a Python virtual environment:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

On Windows, activate the environment with:

```powershell
.venv\Scripts\activate
```

Install the dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

For Apple Silicon, install a PyTorch version compatible with MPS. For other platforms, follow the official [PyTorch installation guide](https://pytorch.org/get-started/locally/).

Launch JupyterLab:

```bash
jupyter lab
```

Run the notebooks in the following order:

1. `01_hindi_hdtb_data_exploration.ipynb`
2. `02_baseline_finetuning.ipynb`
3. `03_zero_shot_hindi_to_nepali.ipynb`

The fine-tuning notebook expects the processed Hindi training subset, development and test CoNLL-U files, and helper modules under `src/` to be available at the configured paths.

The zero-shot notebook additionally requires the Nepali test data and the Hindi fine-tuned model checkpoint used in the experiment.

## Limitations and Future Work

The current experiments have several limitations:

- Hindi model training uses only 2,500 sentences rather than the entire training treebank.
- Each Hindi training configuration is evaluated after only two epochs.
- Only one partial-freezing strategy is evaluated.
- The experiments do not include repeated runs across multiple random seeds.
- The Nepali zero-shot evaluation uses a relatively small test set of 69 sentences and 801 tokens.
- The Nepali test dataset has an uneven distribution of UPOS categories.
- The zero-shot experiment does not establish how well the model generalizes to other Nepali domains or datasets.

Potential next steps include:

1. Train on larger portions of the Hindi treebank.
2. Compare freezing different numbers of Transformer layers.
3. Run multiple seeds and report variability.
4. Investigate per-tag errors and confusion matrices.
5. Compare against a simple majority-tag baseline.
6. Evaluate cross-lingual transfer using additional language pairs.
7. Explore multilingual training or Nepali fine-tuning to improve target-language performance.
8. Investigate cross-lingual transfer for low-resource languages such as Nepali.

## References

- **Hindi Dataset:** [Universal Dependencies — Hindi-HDTB](https://github.com/UniversalDependencies/UD_Hindi-HDTB)
- **Nepali Dataset:** [Universal Dependencies — Nepali](https://universaldependencies.org/treebanks/ne_np/index.html)
- **Model:** [DistilBERT multilingual cased](https://huggingface.co/distilbert/distilbert-base-multilingual-cased)
- **Transformers:** [Hugging Face documentation](https://huggingface.co/docs/transformers)
- **Datasets:** [Hugging Face Datasets documentation](https://huggingface.co/docs/datasets)
- **PyTorch:** [Official documentation](https://pytorch.org/docs/stable/index.html)

---

*This project is an exploratory study of multilingual NLP, Transformer fine-tuning, and zero-shot cross-lingual transfer for Hindi and Nepali POS tagging.*