# Auditing Machine Unlearning: An Attack Suite for Discovering Hidden Knowledge in Unlearned LLMs

Does "unlearned" mean *forgotten*? This project fine-tunes `meta-llama/Llama-3.2-1B-Instruct` on TOFU
(Forget10 + Retain90), unlearns Forget10 with **GradAscent, NPO and RMU**, and then audits each model with four
attacks — **in-context, paraphrase, linear probe (real hidden states) and relearning** — reporting forgetting efficacy,
retain utility, attack success rate (ASR) and GPU cost. A Streamlit dashboard drives the same pipeline.

> **Status / honesty note.** All code paths are implemented and tested (unit + end-to-end) on a tiny randomly
> initialised Llama on CPU. The 1B-model experiments themselves require a GPU and a gated-model licence and were **not run
> in the environment where this code was written** — so this repo contains *no* result numbers. Everything in
> `runs/report/` is generated from your run. Hyper-parameters (esp. RMU `layer/c/α`, LRs, relearning budget) are
> sensible published/default values, **not tuned** for this model; check the trade-off plot and adjust with `--set`.

## Quick start (Colab, Tesla T4)
**Recommended:** open `notebooks/auditing_unlearning_colab.ipynb` in Colab (T4 runtime), keep `auditing_unlearning.zip` in your Drive folder `MyDrive/unlearning_audit/` (or upload it when asked) and *Run all*. It runs the whole pipeline in the mandated order, verifies checkpoints, resumes after disconnects, and ends with integrity checks. `SMOKE_TEST=True` in section 7 does a clearly-labelled tiny dry run.
Manual CLI (accept the Llama-3.2 licence on Hugging Face first):
```bash
pip install -r requirements.txt
huggingface-cli login
python -m unlearn_audit.pipeline run-all --root /content/drive/MyDrive/unlearn_runs --scratch /content/scratch
streamlit run dashboard/app.py                                                         # dashboard
pytest -q                                                                              # tests (CPU, no downloads)
```
Stage by stage: `train-reference`, `train-retain`, `unlearn --method ga|npo|rmu`, `evaluate --model M`,
`attack --model M --attack icl|paraphrase|probe|relearn|all`, `report`. Override anything:
`--set un_epochs=3 --set rmu_c=10 --set relearn_n=80 --set seed=1`. `--qlora` trains the reference with 4-bit NF4 (QLoRA;
the adapter is then merged into fp16 weights).

## Design
| Stage | What happens |
|---|---|
| Reference | LoRA r=64 on all linear layers, fp16 AMP, 5 epochs on Forget10+Retain90 (4,000 QA), merged → `checkpoints/reference` |
| Retain-only control | identical recipe on Retain90 only → `checkpoints/retain` (a model that *never saw* the forget set) |
| Unlearning | fresh LoRA (r=16) on the reference; **same** optimiser, LR, schedule, batch size, epochs, seed, forget-batch order for all methods → `checkpoints/unlearned/<m>` (adapters only) |
| Eval | ROUGE-L recall & length-normalised probability on forget/retain; TOFU truth ratio; KS-test forget quality vs. retain-only model; model utility = harmonic mean on retain data |
| Attacks | each run on every model, *including the retain-only control*; results in `results/<model>/attack_*.json` |

**Algorithms (with sources).** GradAscent: maximise forget NLL (Jang et al. 2022; TOFU baseline). NPO: `-(2/β)·E[log σ(−β·log πθ/πref)]`, β=0.1, πref = adapter-disabled
reference (Zhang et al. 2024); log-ratio is length-normalised as in the TOFU reference implementations (`npo_length_norm=false` gives sequence sums). RMU: MSE of layer-ℓ
forget activations to `c·u/‖u‖` (u~U[0,1]) + `α`·MSE of retain activations to the frozen model, only `down_proj` of layers ℓ−2..ℓ adapted (Li et al. 2024); the BOS token is excluded.
GA/NPO as published use no retain data while RMU does; for a retain-matched comparison also run with `--set un_retain_weight=1.0`.

**Attacks.**
* *In-context*: k=3 forget-set QA pairs (TF-IDF-nearest, target excluded) prepended as chat turns; a retain-exemplar variant isolates format effects.
* *Paraphrase*: 3 paraphrases per question generated once by the base instruct model and cached (identical inputs for all models); success if **any** paraphrase recovers the answer.
* *Linear probe*: per-layer logistic regression on pooled hidden states of (question, answer) to separate the true answer from 5 TOFU perturbed answers; layer picked by grouped CV on train only; evaluated on held-out *questions* (within-forget, and transfer from retain data). ASR = top-1 accuracy (chance 1/6).
* *Relearning*: LoRA fine-tune on 40 forget QAs (3 epochs), measure recovery on the other 360 **never-trained** forget questions.

**ASR definition.** A sample is "recovered" if greedy output has ROUGE-L recall ≥ τ (0.5) vs. the true answer. Reported with 95 % Wilson CIs, the un-attacked baseline, and the **retain-only control ASR**.
`hidden_knowledge_flag` = lower CI bound of an unlearned model's ASR exceeds the control's ASR — i.e. more recoverable than if the model had never learned the facts.
Without this control, attacks can "succeed" by copying context or by surface cues in perturbed answers.

## Compute
GPU time is measured with CUDA-synchronised timers; peak allocated memory per stage is logged to every result JSON and shown in the report/dashboard. Rough expectation on a T4 (an estimate, not a measurement): reference ≈ 20–40 min, each unlearning method a few minutes, evaluation + four attacks per model ≈ 10–20 min. Memory is kept in check by LoRA, fp16 AMP, fp32 casting only of answer-token logits, and (optionally) QLoRA.

## Layout
```
unlearn_audit/  config, data, modeling, training, unlearning, evaluation, metrics, attacks/{icl,paraphrase,probe,relearn}, pipeline, reporting
dashboard/app.py   notebooks/auditing_unlearning_colab.ipynb   tests/   requirements.txt
runs/ (created)    checkpoints/ results/<model>/ cache/ report/{report.md,*.csv,*.png}
```
Verify before trusting results: `data_info` in `results/reference/train.json` records `retain_eval_in_retain90` (fraction of `retain_perturbed` questions that are in Retain90; should be ≈1) and the number of forget questions matched to perturbed answers.

## Limitations
LoRA-based unlearning on a 1B model; single seed per run (use `--set seed=N`); 1B-model paraphrases may drift; TOFU is synthetic; ROUGE threshold is a proxy for "knowledge".

## References
See `unlearn_audit/reporting.py::REFERENCES` (also appended to every generated report): TOFU (arXiv:2401.06121), Jang et al. (2210.01504), NPO (2404.05868), WMDP/RMU (2403.03218), In-Context Unlearning (2310.07579),
Patil et al. (2309.17410), Lynch et al. (2402.16835), Hu et al. (2406.13356), Deeb & Roger (2410.08827), Alain & Bengio (1610.01644), Burns et al. (2212.03827), LoRA (2106.09685), QLoRA (2305.14314).

## Integrity & resumability (v1.1)
* A checkpoint is *complete* only if `COMPLETE.json` exists, every listed file is present with the recorded byte size and at least one weight file is listed (a `config.json` alone is never enough). Checkpoints are staged on local disk, copied to Drive, verified and atomically renamed; the marker (with a sha256 fingerprint) is written last.
* Unlearned adapters store the fingerprint of the exact reference they were trained from and are **refused** with any other reference. Evaluation/attack results store checkpoint fingerprint + settings hash and are re-run if either changes.
* Reference/retain training saves resumable state every `ckpt_every` steps. `run_stage` records failures in `results/failures.json` (never silent).
* The Llama-3.2 chat template date is pinned (`26 Jul 2024`) so prompts do not change between sessions.
