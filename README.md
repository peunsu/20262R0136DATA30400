# 20262R0136DATA30400

Final project for Big Data Analysis (DATA304), Korea University, Fall 2026.

Each query is five user reviews of one product whose identity is hidden. The system returns ten product IDs, best first, from a catalog of 50,000 products. The metric is Recall@10 on Kaggle.

## Pipeline

![Inference pipeline: a fine-tuned Contriever retriever selects 100 candidates, and a fine-tuned RankT5-large FiD reranker scores them before rank fusion returns ten products.](assets/framework.png)

*Inference pipeline (Figure 1 of the report). Gray boxes are inputs, blue boxes are Contriever, orange boxes are RankT5, and white boxes are intermediate results and the output.*

- **Retriever.** Starts from [`facebook/contriever-msmarco`](https://huggingface.co/facebook/contriever-msmarco) ([Izacard et al., 2022](https://arxiv.org/abs/2112.09118)).
  - It embeds each review and each product separately. The query vector is the mean of the five review embeddings.
  - The 100 products with the highest cosine similarity become the candidates.
  - It is fine-tuned with the in-batch contrastive loss of [Henderson et al. (2017)](https://arxiv.org/abs/1705.00652) ([Reimers & Gurevych, 2019](https://arxiv.org/abs/1908.10084)), with scale 20, batch 128, AdamW at lr 1e-4, and 5 epochs.
- **Reranker.** Starts from [`Soyoung97/RankT5-large`](https://huggingface.co/Soyoung97/RankT5-large) ([Zhuang et al., 2023](https://arxiv.org/abs/2210.10634)), used as a Fusion-in-Decoder (FiD) model ([Izacard & Grave, 2021](https://arxiv.org/abs/2007.01282)).
  - The encoder reads each review paired with the candidate, `Query: <review> Document: <product>`, as a separate input of up to 512 tokens. The review is cut to 256 tokens.
  - The decoder combines the five encodings into one score.
  - Training uses a listwise softmax loss over the target and 15 negatives sampled from the retriever's 100 candidates. The optimizer is Adafactor ([Shazeer & Stern, 2018](https://arxiv.org/abs/1804.04235)) at lr 3e-4, with 16 queries per step and 2 epochs.
- **Rank fusion.** The final score is 0.1 / retriever rank + 0.9 / reranker rank, a weighted reciprocal rank fusion ([Cormack et al., 2009](https://doi.org/10.1145/1571941.1572114)).

Both learning rates warm up linearly over the first 6% of steps, then decay linearly to zero. The reranking depth (100) and the fusion weight (0.1) were selected on a validation split of 2,000 labeled queries, with both models trained on the other 18,000 (the training split). For the submission, both models are retrained with the same settings on all 20,000 labeled queries (train + val).

## Results

| System | Val Recall@1 | Val Recall@10 | Val Recall@100 | Public Recall@10 |
|---|---|---|---|---|
| BM25 ([Robertson et al., 1994](https://trec.nist.gov/pubs/trec3/papers/city.ps.gz); k1 1.5, b 0.75) | 0.1575 | 0.3960 | 0.7305 | 0.40517 |
| Contriever, zero-shot | 0.1255 | 0.3685 | 0.7370 | 0.39319 |
| Contriever, fine-tuned (retriever only) | 0.3170 | 0.6660 | 0.9445 | 0.69785 |
| + RankT5-base reranker | 0.4480 | 0.7695 | 0.9445 | 0.79927 |
| + RankT5-large reranker (ours) | 0.4605 | 0.7815 | 0.9445 | 0.82284 |
| Contriever + RankT5-base, retrained on train + val | – | – | – | 0.80179 |
| **Final: Contriever + RankT5-large (ours), retrained on train + val** | – | – | – | **0.82485** |

- Validation scores come from models trained on the training split.
- The retrained models have no validation scores, because the validation queries are part of their training data.
- BM25 joins the five reviews into one query.

## Setup

```bash
pip install -r requirements.txt
```

- **System:** Linux with bash 4 or newer.
- **Python:** 3.12 or newer. The pinned numpy and transformers do not install on 3.10 or 3.11.
- **GPU:** an NVIDIA GPU with compute capability 7.5 or higher and a driver for CUDA 12.8. The models run in bfloat16, which is native from Ampere on.
  - Reranker training needs about 17 GB.
  - Reranking with the default batch peaks at about 19 GB.
  - On a smaller GPU, set `RERANK_BATCH=128` (about 12 GB) or `RERANK_BATCH=64` (about 8 GB). Scores can then differ slightly from ours.
- **Internet:** needed to download the Hugging Face models, the NLTK data, and our checkpoints.

We ran everything with Python 3.12, PyTorch 2.11.0 (CUDA 12.8), and one NVIDIA RTX 5090 (32 GB). The provided data files are already in `data/`.

## Reproduce the final submission

```bash
./run_all.sh final                       # download the final checkpoints and predict
RERANK_BATCH=128 ./run_all.sh final      # the same on a GPU with less than 24 GB
```

This mode does three things:
1. It downloads the two final checkpoints from Google Drive (about 3.4 GB). Both were trained on train + val.
2. It retrieves 100 candidates for each test query and reranks them.
3. It writes the final submission to `outputs/submissions/2021170827_final.csv` (public Recall@10 0.82485).

It takes about 13 h on an RTX 5090, almost all of it reranking the test set.

Our submitted file is `results/2021170827_final.csv`. To check a reproduction, run `cmp outputs/submissions/2021170827_final.csv results/2021170827_final.csv`. On a different GPU or with a smaller `RERANK_BATCH`, bfloat16 rounding can change a few rankings.

### Checkpoints

All four checkpoints are in [this Google Drive folder](https://drive.google.com/drive/folders/1R7Y3gA8MjKg2V0nDO5zjKLVqRITYgjIK?usp=sharing). The `final` mode uses the last two.

| Checkpoint | Model | Trained on | Used for | Size | Link |
|---|---|---|---|---|---|
| `contriever-ltr-tuned` | retriever | training split (18k) | validation results | 0.4 GB | [tar](https://drive.google.com/file/d/1bUMQ7atlr89ri-Bb8e_mZ-uiJiHt6JrE/view) |
| `rankt5-large-ltr2-fid` | reranker | training split (18k) | validation results | 3.0 GB | [tar](https://drive.google.com/file/d/1FiwboPQsj8FRF-5bWN174W8ed4gUbIW1/view) |
| `contriever-ltr-all` | retriever | train + val (20k) | final submission | 0.4 GB | [tar](https://drive.google.com/file/d/1ESNyASLPWmm7RZ_sV0xGmvf4F_cDTOVT/view) |
| `rankt5-large-ltr2-fid-all` | reranker | train + val (20k) | final submission | 3.0 GB | [tar](https://drive.google.com/file/d/1Z22bxmiSc5oUbjGNX-isxGH2vu2xQvZ1/view) |

`run_all.sh` fetches the checkpoints with `gdown`. To download them by hand, extract each `.tar` into `models/` so that `models/<name>/config.json` exists. `run_all.sh` then skips the download.

## Train from scratch

```bash
./run_all.sh            # train every model, then reproduce every reported result
./run_all.sh download   # the same results with our four checkpoints instead of training
```

Both modes run these steps in order:
1. The train/val split.
2. The required baselines: random, BM25, and zero-shot Contriever.
3. The pipeline trained on the training split, scored on validation.
4. The pipeline retrained on train + val, which produces the final submission at the same path as above.

Each run writes:
- its ranking to `outputs/runs/<run>.{val,test}.json`
- a checked Kaggle CSV to `outputs/submissions/<run>.csv`
- its validation scores to `results/val_results.csv`

Training scripts save a checkpoint after every epoch, and rerunning the same command resumes from it. Every script seeds `random`, `numpy`, and `torch` with 42, as the spec requires. Some GPU kernels are nondeterministic, so retrained models can differ slightly from ours.

| Step (RTX 5090) | Time |
|---|---|
| Split, BM25, zero-shot retrieval | a few minutes |
| Retriever training (18k or 20k queries) | 15 min each |
| Reranker training (18k / 20k) | 16.6 h / 18.4 h |
| Reranking, validation / test | 1.3 h / 13 h |

Training from scratch takes about 50 h. `download` skips training and takes about 15 h.

## Pretrained models and their training data

The course allows a pretrained model only if its training data is documented and contains no Amazon product data.

| Model | Role | Training data |
|---|---|---|
| [`facebook/contriever-msmarco`](https://huggingface.co/facebook/contriever-msmarco) | retriever initialization | BERT-base ([Devlin et al., 2019](https://arxiv.org/abs/1810.04805)), pre-trained without labels on Wikipedia and CCNet ([Wenzek et al., 2020](https://arxiv.org/abs/1911.00359)), then fine-tuned on MS MARCO ([Bajaj et al., 2016](https://arxiv.org/abs/1611.09268)) |
| [`Soyoung97/RankT5-large`](https://huggingface.co/Soyoung97/RankT5-large) | reranker initialization | The official RankT5 checkpoint, converted to PyTorch by the ListT5 authors ([Yoon et al., 2024](https://arxiv.org/abs/2402.15838)). It starts from T5 ([Raffel et al., 2020](https://arxiv.org/abs/1910.10683)), pre-trained on C4 and the T5 supervised task mixture (GLUE, SuperGLUE, CNN/DM, SQuAD, WMT), and is fine-tuned on MS MARCO with a listwise loss |
| [`Soyoung97/RankT5-base`](https://huggingface.co/Soyoung97/RankT5-base) | ablations | Same as RankT5-large |
| [`google-t5/t5-base`](https://huggingface.co/google-t5/t5-base) | ablation | T5 pre-training data, as above |

## Ablations

The table follows the rows of Table 3 in the report. All ablations are scored on validation with models trained on the training split.
- Run every command as `python -m scripts.<name>`.
- Add `--name <run> --val-only` to `run_rerank`.

| Report row | Command |
|---|---|
| No reranker | run `dense_ltr_tuned` (written by `run_all.sh` in the `train` and `download` modes) |
| Reranker without fine-tuning | `run_rerank --model Soyoung97/RankT5-large` |
| Zero-shot Contriever / BM25 as retriever | `run_rerank --first-stage dense_zeroshot` / `--first-stage bm25` |
| Rerank 50 instead of 100 candidates | printed in the depth × weight grid of every validation `run_rerank` |
| RankT5-base instead of large | `train_ce --base Soyoung97/RankT5-base --micro-queries 3 --out models/rankt5-ltr2-fid` |

The *Reranker training* block adds one change to the RankT5-base command above:

| Report row | Change |
|---|---|
| Pointwise loss | `--loss pointwise` |
| Random negatives | `mine_negatives --method random --out random`, then `--negatives random` |
| T5 instead of RankT5 initialization | `--base google-t5/t5-base` |
| Concatenated reviews instead of FiD | `--input-mode concat --review-len 64`, in both `train_ce` and `run_rerank` |

`python -m scripts.tune_stage1` runs the retriever's grid search and writes the results to `results/tuning_stage1.csv`.

## LLM usage (GPT-4o mini)

GPT-4o mini was used only for the synthetic-review experiment in Section 5.3 of the report. The final pipeline does not use it.
- **What was sent:** only catalog metadata (title, store, features, description). No review text was sent to any LLM.
- **Calls:** `src/llm.py` stops at 1,000 calls; 926 were used.
- **Files in `llm/`:**
  - `calls/NNNN.json`: one file per call, with the full prompt, parameters, output, and token usage.
  - `calls.jsonl`: the call ledger that the limit is counted from.
  - `synth_v4.jsonl`: the generated reviews.
  - `synth_v*_pilot.jsonl` and `synth_v*_test.jsonl`: outputs of the prompt pilots.
- **To rerun it:**
  1. Set `OPENAI_API_KEY`, either in the environment (`export OPENAI_API_KEY=<key>`) or as a line `OPENAI_API_KEY=<key>` in a `.env` file at the repository root. `.env` is git-ignored.
  2. Run `python -m scripts.make_synth_targets`.
  3. Run `python -m scripts.gpt_synth --split all --prompt v4 --out synth_v4.jsonl --max-calls <n>`.
  4. Pass `--synth synth_v4` to the training scripts.

## Repository layout

```
run_all.sh    full pipeline
scripts/      entry points (python -m scripts.<name>): split, baselines, training, retrieval, reranking, GPT experiment
src/          BM25, Contriever encoder, RankT5 reranker, data loading, evaluation, submission checks
data/         provided data files
results/      validation scores, retriever grid search, Kaggle public scores, submitted CSV
splits/       validation query IDs
llm/          all GPT-4o mini prompts and outputs
notebooks/    provided random baseline
assets/       pipeline figure
```
