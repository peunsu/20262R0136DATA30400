# 20262R0136DATA30400

Final project for Big Data Analysis (DATA304), Korea University, Fall 2026.

Each query is five user reviews of one product whose identity is hidden. The system returns the ten most likely product IDs, best first, from a catalog of 50,000 products, and is scored by Recall@10.

## Final pipeline

```
5 reviews ──► Stage 1: fine-tuned Contriever bi-encoder ──► top 100 products
              (query = mean of the 5 review embeddings,      │
               cosine similarity to product embeddings)      ▼
              Stage 2: RankT5-large Fusion-in-Decoder reranker
              (each review is encoded with the product separately,
               the decoder reads all five; score = logit of <extra_id_10>)
                                                             │
              final score = 0.1 / stage-1 rank + 0.9 / reranker rank ──► top 10
```

Stage 1 starts from [`facebook/contriever-msmarco`](https://huggingface.co/facebook/contriever-msmarco) ([Izacard et al., 2022](https://arxiv.org/abs/2112.09118)). A query is the mean of its five review embeddings, and products are ranked by cosine similarity. We fine-tune it with the in-batch softmax loss of [Henderson et al. (2017)](https://arxiv.org/abs/1705.00652), implemented as `MultipleNegativesRankingLoss` in Sentence-Transformers ([Reimers & Gurevych, 2019](https://arxiv.org/abs/1908.10084)), at scale 20, with batch 128, lr 1e-4, 5 epochs, and 6% warmup.

Stage 2 reranks the top 100 with [`Soyoung97/RankT5-large`](https://huggingface.co/Soyoung97/RankT5-large) ([Zhuang et al., 2023](https://arxiv.org/abs/2210.10634)) used as a Fusion-in-Decoder model ([Izacard & Grave, 2021](https://arxiv.org/abs/2007.01282)). The encoder reads each review paired with the product, `Query: <review> Document: <product>`, as a separate input of at most 512 tokens with the review cut to 256. The decoder attends over all five, and the score is the first-step logit of `<extra_id_10>`, as in RankT5. Training uses a listwise softmax loss over 16 candidates per query: the gold product and 15 negatives sampled from that query's top 100 non-gold stage-1 results. The optimizer is Adafactor ([Shazeer & Stern, 2018](https://arxiv.org/abs/1804.04235)) with lr 3e-4, weight decay 5e-5, 16 queries per step, and 2 epochs.

The final order comes from a weighted reciprocal-rank sum, a form of reciprocal rank fusion ([Cormack et al., 2009](https://doi.org/10.1145/1571941.1572114)) without the smoothing constant. The stage-1 weight (0.1) and the reranking depth (100) were chosen on a validation split of 2,000 labelled queries, with both models trained on the other 18,000. For the submission, both stages were retrained with the same settings on all 20,000 labelled queries.

| System | val R@10 | val R@1 | val MRR | Kaggle public R@10 |
|---|---|---|---|---|
| BM25 (k1 1.5, b 0.75) | 0.3960 | 0.1575 | 0.2372 | 0.40517 |
| Dense retrieval, zero-shot Contriever | 0.3685 | 0.1255 | 0.2068 | 0.39319 |
| Fine-tuned Contriever (learning to rank, stage 1 only) | 0.6660 | 0.3170 | 0.4341 | 0.69785 |
| + RankT5-large FiD reranker (trained on 18k) | 0.7815 | 0.4605 | 0.5708 | 0.82284 |
| + both stages retrained on all 20k (**final**) | – | – | – | **0.82485** |

BM25 follows [Robertson et al. (1994)](https://trec.nist.gov/pubs/trec3/papers/city.ps.gz), with the five reviews joined into one query. The final row has no val score because the val queries are part of its training data.

## Setup

```bash
pip install -r requirements.txt
```

Requirements:
- Linux. `run_all.sh` needs bash 4 or newer, and BM25 tokenization uses a Linux-only CPU affinity call.
- Python 3.12 or newer. The pinned numpy (2.5.5) and transformers (5.24.1) do not install on Python 3.10 or 3.11.
- An NVIDIA GPU with compute capability 7.5 or higher (Turing or newer) and a driver recent enough for CUDA 12.8, as the pinned PyTorch build requires. V100 and P100 are not supported. The models run in bfloat16, which is native from Ampere (A100, RTX 30xx) on.
- GPU memory: stage-2 training uses about 17 GB, and reranking with the default batch peaks at about 19 GB, so a 24 GB GPU is enough. On a smaller GPU, set `RERANK_BATCH=128` (about 12 GB) or `RERANK_BATCH=64` (about 8 GB) for reranking. A smaller batch changes bfloat16 rounding, so scores can differ slightly from ours.
- Internet access, to download the Hugging Face models, the NLTK data, and our trained models.

We ran everything on Linux with Python 3.12, PyTorch 2.11.0 (CUDA 12.8), and one NVIDIA RTX 5090 (32 GB). A clean install from `requirements.txt` on Python 3.12 gave the same BM25 tokens, embeddings, and reranker scores as our environment.

The provided data files are already in `data/`: `catalog.json`, `train_gold.json`, `test_queries.json`, and `category_taxonomy.txt`.

## Reproduce

```bash
./run_all.sh                             # train everything from scratch
./run_all.sh download                    # use the trained models from Google Drive
RERANK_BATCH=128 ./run_all.sh download   # the same on a GPU with less than 24 GB
```

Both modes write the final submission to `outputs/submissions/2021170827_final.csv`.

Approximate times on an RTX 5090:

| Step | Time |
|---|---|
| BM25, zero-shot dense retrieval, train/val split | a few minutes |
| Stage-1 training (18k or 20k queries) | 15 min each |
| Stage-2 training, RankT5-large (18k / 20k) | 16.5 h / 18.5 h |
| Stage-2 reranking of val / test (top 100) | 1.3 h / 13 h |

A full `train` run takes about 50 h. `download` skips training and takes about 15 h, most of it reranking the test set.

### Trained models (Google Drive)

All four are in [this Drive folder](https://drive.google.com/drive/folders/1R7Y3gA8MjKg2V0nDO5zjKLVqRITYgjIK?usp=sharing).

| Model | Used for | Link |
|---|---|---|
| `contriever-ltr-tuned` | stage 1, trained on 18k (val results, LTR baseline) | [contriever-ltr-tuned.tar](https://drive.google.com/file/d/1bUMQ7atlr89ri-Bb8e_mZ-uiJiHt6JrE/view) |
| `rankt5-large-ltr2-fid` | stage 2, trained on 18k (val results) | [rankt5-large-ltr2-fid.tar](https://drive.google.com/file/d/1FiwboPQsj8FRF-5bWN174W8ed4gUbIW1/view) |
| `contriever-ltr-all` | stage 1, trained on 20k (final submission) | [contriever-ltr-all.tar](https://drive.google.com/file/d/1ESNyASLPWmm7RZ_sV0xGmvf4F_cDTOVT/view) |
| `rankt5-large-ltr2-fid-all` | stage 2, trained on 20k (final submission) | [rankt5-large-ltr2-fid-all.tar](https://drive.google.com/file/d/1Z22bxmiSc5oUbjGNX-isxGH2vu2xQvZ1/view) |

`./run_all.sh download` fetches them into `models/` with `gdown`. To download them by hand, extract each `.tar` into `models/` so that `models/<name>/config.json` exists, and `run_all.sh` will skip the download.

### Steps

| Step | Command | Output |
|---|---|---|
| Train/val split (18,000 / 2,000, stratified by category, seed 42) | `python -m scripts.make_split` | `splits/val_query_ids.json` |
| Random baseline | `python -m scripts.run_dummy` | `dummy` |
| BM25 | `python -m scripts.run_bm25` | `bm25` |
| Zero-shot dense retrieval | `python -m scripts.run_dense --model facebook/contriever-msmarco --name dense_zeroshot --similarity dot` | `dense_zeroshot` |
| Stage-1 training | `python -m scripts.train_ltr [--full] --out models/<name>` | `models/contriever-ltr-{tuned,all}` |
| Stage-1 retrieval | `python -m scripts.run_dense --model models/<name> --name <run> --similarity cos` | `dense_ltr_{tuned,all}` |
| Negatives for stage 2 (top 200 non-gold products per train query) | `python -m scripts.mine_negatives --model models/<name> [--full] --depth 200 --out <name>` | `outputs/negatives/<name>.json` |
| Stage-2 training | `python -m scripts.train_ce [--full] --negatives <name> --out models/<name>` | `models/rankt5-large-ltr2-fid[-all]` |
| Stage-2 reranking, val (selects depth and stage-1 weight) | `python -m scripts.run_rerank --model <model> --first-stage <run> --name <run> --val-only` | `rankt5_large_ltr2_fid` |
| Stage-2 reranking, test only with fixed settings | `python -m scripts.run_rerank ... --depth 100 --test-only-weight 0.1` | `rankt5_large_ltr2_fid_all` |

`--full` trains on train + val (20k queries). Each retrieval or reranking run writes:
- its top-200 ranking to `outputs/runs/<run>.{val,test}.json`
- reranker scores to `outputs/ce_scores/`
- a checked Kaggle submission to `outputs/submissions/<run>.csv`
- its val R@1, R@10, R@100, and MRR to `results/val_results.csv`

The val row of `dense_ltr_all` is not a real val score, since that model was trained on val.

Training scripts save a checkpoint after every epoch, and rerunning the same command resumes from it.

Every script sets its seeds at the start with `random.seed(42); np.random.seed(42); torch.manual_seed(42); torch.cuda.manual_seed_all(42)`. Some GPU kernels are not deterministic, so retrained models can differ slightly from ours.

## Pretrained models and their training data

The course allows a pretrained model only if its training data is documented and includes no Amazon product data.

| Model | Role | Training data |
|---|---|---|
| [`facebook/contriever-msmarco`](https://huggingface.co/facebook/contriever-msmarco) | stage 1 initialization | Contriever ([Izacard et al., 2022](https://arxiv.org/abs/2112.09118)): BERT-base uncased ([Devlin et al., 2019](https://arxiv.org/abs/1810.04805); BooksCorpus and English Wikipedia), further pre-trained without labels by contrastive learning on Wikipedia and CCNet ([Wenzek et al., 2020](https://arxiv.org/abs/1911.00359)), then fine-tuned on MS MARCO passage ranking ([Bajaj et al., 2016](https://arxiv.org/abs/1611.09268)) |
| [`Soyoung97/RankT5-large`](https://huggingface.co/Soyoung97/RankT5-large) | stage 2 initialization | The official RankT5 checkpoint ([Zhuang et al., 2023](https://arxiv.org/abs/2210.10634)), converted to PyTorch by the ListT5 authors ([Yoon et al., 2024](https://arxiv.org/abs/2402.15838)). It starts from T5 ([Raffel et al., 2020](https://arxiv.org/abs/1910.10683)), pre-trained on C4 plus the T5 supervised task mixture (GLUE, SuperGLUE, CNN/DM, SQuAD, WMT), and is fine-tuned on MS MARCO passage ranking with a listwise softmax loss |
| [`Soyoung97/RankT5-base`](https://huggingface.co/Soyoung97/RankT5-base) | ablations only | Same as RankT5-large, at base size |
| [`google-t5/t5-base`](https://huggingface.co/google-t5/t5-base) | ablation only (no ranking training) | T5 pre-training data, as above |

## Ablations

All ablations are scored on val with models trained on the 18k train split. Each one changes a single setting of the commands in `run_all.sh`, unless the table says otherwise.

| Ablation | Change |
|---|---|
| Reranker without fine-tuning | `run_rerank --model Soyoung97/RankT5-large --name rankt5_large_zs_fid --val-only` |
| Stage 1 replaced by zero-shot Contriever / BM25 | `run_rerank --first-stage dense_zeroshot` / `--first-stage bm25` |
| Reranking depth and stage-1 weight | printed as a grid by every `run_rerank` val run (depths 50 and 100, weights 0.0–0.9) |
| RankT5-base instead of large | `train_ce --base Soyoung97/RankT5-base --micro-queries 3 --out models/rankt5-ltr2-fid` |

The following ablations use RankT5-base:

| Ablation | Change |
|---|---|
| Pointwise loss (sigmoid cross-entropy per candidate) | `train_ce --loss pointwise` |
| Random negatives | `mine_negatives --method random --out random`, then `train_ce --negatives random` |
| Original T5 initialization | `train_ce --base google-t5/t5-base` |
| Concatenated reviews instead of FiD (64 tokens per review) | `train_ce --input-mode concat --review-len 64` and `run_rerank --input-mode concat --review-len 64` |
| Stage-1 hyperparameter grid | `python -m scripts.tune_stage1` (writes `results/tuning_stage1.csv`) |

## LLM usage (GPT-4o mini)

GPT-4o mini was used in one experiment only, and the final pipeline does not use it. The experiment generated five synthetic reviews for each product without training reviews, to serve as extra training queries. It did not improve val or the public leaderboard.

- Only catalog metadata (title, store, features, description) was sent. No review text was sent.
- `src/llm.py` stops at 1,000 calls; 926 were used.
- Every call is stored in `llm/`:
  - `llm/calls/NNNN.json`: one file per call, with the full prompt (system and user messages), parameters, output, finish reason, and token usage.
  - `llm/calls.jsonl`: the call ledger that the limit is counted from.
  - `llm/targets.json`: the products to generate reviews for.
  - `llm/synth_v4.jsonl`: the generated reviews used in the experiment.
  - `llm/synth_v*_pilot.jsonl`, `llm/synth_v4_test.jsonl`, and `llm/synth_v5_test.jsonl`: outputs of the prompt pilots.
- To rerun it, set `OPENAI_API_KEY` in the environment or in a `.env` file, then run `python -m scripts.make_synth_targets` and `python -m scripts.gpt_synth --split all --prompt v4 --out synth_v4.jsonl --max-calls <n>`.
- The training scripts add the synthetic queries with `--synth synth_v4`.

## Repository layout

```
run_all.sh               full pipeline
scripts/                 entry points (python -m scripts.<name>)
  make_split.py          train/val split
  run_dummy.py           random baseline
  run_bm25.py            BM25 retrieval
  run_dense.py           bi-encoder retrieval
  train_ltr.py           stage-1 bi-encoder training
  tune_stage1.py         stage-1 hyperparameter grid
  mine_negatives.py      stage-2 training negatives
  train_ce.py            stage-2 RankT5 training
  run_rerank.py          stage-2 reranking and rank fusion
  make_synth_targets.py  GPT experiment: product list
  gpt_synth.py           GPT experiment: synthetic reviews
src/                     BM25, encoder, RankT5 reranker, data loading, evaluation, submission checks
data/                    provided data files
results/                 val scores, stage-1 grid, Kaggle public scores
splits/                  val query IDs
llm/                     all GPT-4o mini prompts and outputs
notebooks/               provided random baseline
```

## References

Bajaj, P., Campos, D., Craswell, N., Deng, L., Gao, J., Liu, X., Majumder, R., McNamara, A., Mitra, B., Nguyen, T., Rosenberg, M., Song, X., Stoica, A., Tiwary, S., & Wang, T. (2016). *MS MARCO: A human generated MAchine Reading COmprehension dataset* (arXiv:1611.09268). arXiv. https://arxiv.org/abs/1611.09268

Cormack, G. V., Clarke, C. L. A., & Büttcher, S. (2009). Reciprocal rank fusion outperforms Condorcet and individual rank learning methods. In *Proceedings of the 32nd International ACM SIGIR Conference on Research and Development in Information Retrieval* (pp. 758–759). ACM. https://doi.org/10.1145/1571941.1572114

Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2019). BERT: Pre-training of deep bidirectional transformers for language understanding. In *Proceedings of the 2019 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies, Volume 1 (Long and Short Papers)* (pp. 4171–4186). Association for Computational Linguistics. https://doi.org/10.18653/v1/N19-1423 (arXiv: [1810.04805](https://arxiv.org/abs/1810.04805))

Henderson, M., Al-Rfou, R., Strope, B., Sung, Y.-H., Lukacs, L., Guo, R., Kumar, S., Miklos, B., & Kurzweil, R. (2017). *Efficient natural language response suggestion for Smart Reply* (arXiv:1705.00652). arXiv. https://arxiv.org/abs/1705.00652

Izacard, G., Caron, M., Hosseini, L., Riedel, S., Bojanowski, P., Joulin, A., & Grave, E. (2022). Unsupervised dense information retrieval with contrastive learning. *Transactions on Machine Learning Research*. https://arxiv.org/abs/2112.09118

Izacard, G., & Grave, E. (2021). Leveraging passage retrieval with generative models for open domain question answering. In *Proceedings of the 16th Conference of the European Chapter of the Association for Computational Linguistics: Main Volume* (pp. 874–880). Association for Computational Linguistics. https://doi.org/10.18653/v1/2021.eacl-main.74 (arXiv: [2007.01282](https://arxiv.org/abs/2007.01282))

Raffel, C., Shazeer, N., Roberts, A., Lee, K., Narang, S., Matena, M., Zhou, Y., Li, W., & Liu, P. J. (2020). Exploring the limits of transfer learning with a unified text-to-text transformer. *Journal of Machine Learning Research*, *21*(140), 1–67. https://jmlr.org/papers/v21/20-074.html (arXiv: [1910.10683](https://arxiv.org/abs/1910.10683))

Reimers, N., & Gurevych, I. (2019). Sentence-BERT: Sentence embeddings using Siamese BERT-networks. In *Proceedings of the 2019 Conference on Empirical Methods in Natural Language Processing and the 9th International Joint Conference on Natural Language Processing (EMNLP-IJCNLP)* (pp. 3980–3990). Association for Computational Linguistics. https://doi.org/10.18653/v1/D19-1410 (arXiv: [1908.10084](https://arxiv.org/abs/1908.10084))

Robertson, S. E., Walker, S., Jones, S., Hancock-Beaulieu, M., & Gatford, M. (1994). Okapi at TREC-3. In D. K. Harman (Ed.), *Proceedings of the Third Text REtrieval Conference (TREC-3)* (NIST Special Publication 500-225, pp. 109–126). National Institute of Standards and Technology. https://trec.nist.gov/pubs/trec3/papers/city.ps.gz

Shazeer, N., & Stern, M. (2018). Adafactor: Adaptive learning rates with sublinear memory cost. In *Proceedings of the 35th International Conference on Machine Learning* (pp. 4596–4604). PMLR. https://proceedings.mlr.press/v80/shazeer18a.html (arXiv: [1804.04235](https://arxiv.org/abs/1804.04235))

Wenzek, G., Lachaux, M.-A., Conneau, A., Chaudhary, V., Guzmán, F., Joulin, A., & Grave, E. (2020). CCNet: Extracting high quality monolingual datasets from web crawl data. In *Proceedings of the Twelfth Language Resources and Evaluation Conference* (pp. 4003–4012). European Language Resources Association. https://aclanthology.org/2020.lrec-1.494/ (arXiv: [1911.00359](https://arxiv.org/abs/1911.00359))

Yoon, S., Choi, E., Kim, J., Yun, H., Kim, Y., & Hwang, S.-w. (2024). ListT5: Listwise reranking with Fusion-in-Decoder improves zero-shot retrieval. In *Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)* (pp. 2287–2308). Association for Computational Linguistics. https://doi.org/10.18653/v1/2024.acl-long.125 (arXiv: [2402.15838](https://arxiv.org/abs/2402.15838))

Zhuang, H., Qin, Z., Jagerman, R., Hui, K., Ma, J., Lu, J., Ni, J., Wang, X., & Bendersky, M. (2023). RankT5: Fine-tuning T5 for text ranking with ranking losses. In *Proceedings of the 46th International ACM SIGIR Conference on Research and Development in Information Retrieval* (pp. 2308–2313). ACM. https://doi.org/10.1145/3539618.3592047 (arXiv: [2210.10634](https://arxiv.org/abs/2210.10634))
