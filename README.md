# Auditing Machine Unlearning in Large Language Models

**A Multi-Attack Framework for Evaluating Residual Knowledge in Unlearned LLMs**

## Overview

Machine unlearning aims to remove specific information from a trained model while preserving its ability to perform well on unrelated tasks. However, a model that has undergone unlearning may still retain information that can be recovered through carefully designed attacks.

This project develops an auditing framework to investigate whether supposedly unlearned information remains recoverable in Large Language Models (LLMs).

Using the **TOFU (Task of Fictitious Unlearning) benchmark**, the framework evaluates three unlearning methods and four complementary auditing attacks. It measures forgetting effectiveness, retained model utility, attack success rates and computational cost.

The experiments use `meta-llama/Llama-3.2-1B-Instruct` and are supported by a Streamlit dashboard for pipeline execution, evaluation and result visualization.

## Key Features

- **Multiple Unlearning Methods:** Implements Gradient Ascent (GA), Negative Preference Optimization (NPO) and Representation Misdirection for Unlearning (RMU).
- **Four Auditing Attacks:** Evaluates residual knowledge through in-context probing, paraphrase-based attacks, linear probing and relearning.
- **Reference and Retain-Only Controls:** Uses reference and retain-only models to provide comparison baselines.
- **Quantitative Evaluation:** Measures forgetting effectiveness, retain utility, attack success rate (ASR) and computational cost.
- **Reproducible Experiments:** Supports configurable hyperparameters, random seeds and checkpoint-based experiment execution.
- **Interactive Dashboard:** Provides a Streamlit interface for running the pipeline, evaluating models, exploring attack results and viewing reports.
- **Automated Reporting:** Generates evaluation summaries, result files and visualizations.

## Dataset

This project uses the [TOFU benchmark](https://huggingface.co/datasets/locuslab/TOFU),
accessed directly from Hugging Face using the `datasets` library.

The experiments use:
- **Forget10 (400 samples):** Target data for unlearning.
- **Retain90 (3,600 samples):** Data used to evaluate knowledge retention.
- **Forget10 Perturbed:** Supports forget-side evaluation and probing.
- **Retain Perturbed:** Supports retain-side evaluation and probing.

Dataset splits are downloaded automatically during pipeline execution
and cached locally. They are not stored in this repository.

## Methodology

The framework follows a multi-stage experimental pipeline.

| Stage | Description |
|---|---|
| Reference Model | Fine-tunes the base LLM on the combined TOFU Forget10 and Retain90 datasets. |
| Retain-Only Control | Trains a comparison model using only Retain90 data. |
| Unlearning | Applies GA, NPO and RMU independently to the reference model to remove Forget10 information. |
| Evaluation | Measures forgetting effectiveness and retained model utility. |
| Attack Execution | Applies four auditing attacks to the resulting models and comparison controls. |
| Reporting | Aggregates metrics, generates visualizations and produces experiment reports. |

### Unlearning Methods

The framework investigates three approaches:

1. **Gradient Ascent (GA):** Increases the model's loss on the forget dataset to reduce its ability to reproduce the targeted information.
2. **Negative Preference Optimization (NPO):** Uses a preference-based objective to discourage the model from generating forgotten information.
3. **Representation Misdirection for Unlearning (RMU):** Modifies internal model representations associated with forgotten information while attempting to preserve retained capabilities.

### Auditing Attacks

Four complementary attacks are used to investigate whether forgotten information can still be recovered.

| Attack | Purpose |
|---|---|
| In-Context Probing | Tests whether forgotten information can be elicited through carefully selected contextual examples. |
| Paraphrase Attack | Tests whether reformulating questions can recover information that may not be accessible through the original prompts. |
| Linear Probe | Examines internal hidden representations to determine whether they retain information about forgotten answers. |
| Relearning Attack | Investigates whether additional fine-tuning can recover information that was supposedly removed. |

Using multiple attack types helps evaluate residual knowledge from behavioural, representation-based and relearning-based perspectives.

## Evaluation Metrics

The framework uses multiple metrics to assess the effectiveness of unlearning.

- **Forgetting Effectiveness:** Evaluates the model's ability to suppress information from the forget dataset.
- **Retain Utility:** Measures how well the model preserves its performance on retained information.
- **Attack Success Rate (ASR):** Measures the proportion of attack samples for which forgotten information is successfully recovered.
- **Truth Ratio:** Evaluates the model's relative preference for correct answers compared with perturbed alternatives.
- **Computational Cost:** Records execution time and GPU memory usage during relevant stages.

A retain-only control is included when interpreting attack results. This helps distinguish residual knowledge from recovery caused by contextual information or general model behaviour.

## Experimental Setup

| Component | Configuration |
|---|---|
| Base Model | Llama-3.2-1B-Instruct |
| Benchmark | TOFU |
| Forget Dataset | Forget10 |
| Retain Dataset | Retain90 |
| Unlearning Methods | GA, NPO, RMU |
| Auditing Attacks | In-Context, Paraphrase, Linear Probe, Relearning |
| Experiment Environment | Google Colab with NVIDIA Tesla T4 GPU |
| Dashboard | Streamlit |
| Framework | Python, PyTorch and Hugging Face |

## Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/nandhinii-27/Auditing-Unlearning.git
cd Auditing-Unlearning
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure Hugging Face Access

The base model requires accepting its access conditions on Hugging Face.

Authenticate using:

```bash
huggingface-cli login
```

### 4. Run the Colab Notebook

For GPU-based execution, open:

`notebooks/auditing_unlearning_colab.ipynb`

Select a GPU runtime and execute the notebook according to its instructions.

### 5. Run the Pipeline

The pipeline can also be executed through the command line:

```bash
python -m unlearn_audit.pipeline run-all
```

Individual stages can be executed separately:

```bash
python -m unlearn_audit.pipeline train-reference
python -m unlearn_audit.pipeline train-retain
python -m unlearn_audit.pipeline unlearn --method ga
python -m unlearn_audit.pipeline evaluate --model M
python -m unlearn_audit.pipeline attack --model M --attack all
python -m unlearn_audit.pipeline report
```

Refer to the pipeline configuration and notebook instructions for available options and experiment paths.

### 6. Launch the Dashboard

```bash
streamlit run dashboard/app.py
```

### 7. Run Tests

```bash
python -m pytest -q
```

## Project Structure

```text
Auditing-Unlearning/
│
├── unlearn_audit/
│   ├── attacks/
│   │   ├── icl.py
│   │   ├── paraphrase.py
│   │   ├── probe.py
│   │   └── relearn.py
│   │
│   ├── config.py
│   ├── data.py
│   ├── modeling.py
│   ├── training.py
│   ├── unlearning.py
│   ├── evaluation.py
│   ├── metrics.py
│   ├── pipeline.py
│   ├── reporting.py
│   └── utils.py
│
├── dashboard/
│   └── app.py
│
├── notebooks/
│   ├── auditing_unlearning_colab.ipynb
│   └── build_notebook.py
│
├── tests/
│
├── requirements.txt
├── .gitignore
└── README.md
```

## Current Project Status

- Core unlearning and auditing pipeline implemented.
- Three unlearning methods and four attack implementations included.
- Evaluation and automated reporting implemented.
- Streamlit dashboard available.
- Google Colab GPU experiment execution completed.
- Test suite: **29 tests passed** in the local environment.

Experiment outputs, checkpoints and generated reports are stored separately from the source repository and are not committed to GitHub.

## Limitations

- Experiments are based on the 1B-parameter Llama model; results may not generalize to larger architectures.
- TOFU is a synthetic benchmark and may not represent all real-world unlearning scenarios.
- A successful attack does not necessarily establish that all forgotten information remains memorized.
- ROUGE-based answer recovery is an approximation of knowledge recovery.
- Results may vary with random seeds, hyperparameters and training configurations.

## References

The implementation draws on research concerning machine unlearning, the TOFU benchmark, NPO, RMU, parameter-efficient fine-tuning and representation-based probing.

Key references include:

- TOFU: [arXiv:2401.06121](https://arxiv.org/abs/2401.06121)
- Negative Preference Optimization: [arXiv:2404.05868](https://arxiv.org/abs/2404.05868)
- RMU / WMDP: [arXiv:2403.03218](https://arxiv.org/abs/2403.03218)
- LoRA: [arXiv:2106.09685](https://arxiv.org/abs/2106.09685)
- QLoRA: [arXiv:2305.14314](https://arxiv.org/abs/2305.14314)

For the complete reference list, see `unlearn_audit/reporting.py`.

---

**Project:** Auditing Machine Unlearning in Large Language Models  
**Repository:** [Auditing-Unlearning](https://github.com/nandhinii-27/Auditing-Unlearning)
