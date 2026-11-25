# References

BibTeX keys refer to `references.bib`. Bibliographic data was checked against Crossref (DOI entries) and the arXiv API (arXiv entries) on 2026-11-25.

## Where each reference is used

| Component | Code | Cite |
|---|---|---|
| BM25 (lecture IDF, k1=1.5, b=0.75) | `src/bm25.py`, `scripts/run_bm25.py` | `robertson2009bm25`, `bird2009nltk`, `data304` |
| Zero-shot dense retrieval | `src/dense.py`, `scripts/run_dense.py` | `izacard2022contriever`, `hf_contriever_msmarco`, `data304` |
| Weighted RRF hybrid | `src/fusion.py`, `scripts/run_hybrid.py` | `cormack2009rrf`, `data304` |
| Fine-tuning with LTR (MNRL, in-batch negatives) | `scripts/train_ltr.py` | `henderson2017smartreply`, `reimers2019sbert`, `karpukhin2020dpr`, `data304` |
| Hard negatives from the round-1 retriever | `scripts/mine_negatives.py`, `train_ltr --negatives` | `karpukhin2020dpr`, `xiong2021ance` |
| Skipping top ranks as possible false negatives ("Top-K shifted by N") | `train_ltr --neg-start 2` | `moreira2024nvretriever`, `qu2021rocketqa` |
| Cross-encoder reranking | `src/cross.py`, `scripts/run_rerank.py` | `nogueira2019passage`, `nogueira2019multistage`, `devlin2019bert`, `data304` |
| MiniLM cross-encoders | `ce-minilm`, `ce-minilm12` | `wang2020minilm`, `hofstatter2020kd`, `bajaj2016msmarco`, `hf_minilm_l6`, `hf_minilm_l12` |
| BERT cross-encoder | `ce-bert` | `devlin2019bert`, `hf_bert_base_uncased` |
| Listwise softmax CE over 1 positive + sampled negatives | `train_ce --loss listwise` | `cao2007listnet`, `gao2021lce`, `zhuang2023rankt5` |
| monoT5 reranker (true/false logit score) | `src/monot5.py` | `raffel2020t5`, `nogueira2020monot5`, `hf_monot5_base` |
| monoT5 optimizer settings (Adafactor, lr 3e-4, wd 5e-5) | `train_ce --optimizer adafactor` | `shazeer2018adafactor`, `pygaggle_monot5` |
| AdamW, linear warmup/decay | `train_ltr`, `train_ce` | `loshchilov2019adamw` |
| Gradient checkpointing | `train_ce --grad-checkpointing` | `chen2016checkpointing` |
| Libraries | all | `paszke2019pytorch`, `wolf2020transformers` |

## Pretrained checkpoints and training-data documentation

The course requires public training-data documentation showing no fine-tuning on Amazon product data.

| Checkpoint | Training data | Cite |
|---|---|---|
| `bert-base-uncased` | BooksCorpus + English Wikipedia | `devlin2019bert` |
| `facebook/contriever-msmarco` | Contrastive pre-training on Wikipedia + CCNet, then MS MARCO passage | `izacard2022contriever`, `wenzek2020ccnet`, `bajaj2016msmarco` |
| `cross-encoder/ms-marco-MiniLM-L-6-v2`, `-L12-v2` | MiniLM, fine-tuned on MS MARCO passage with distillation from a BERT-CAT ensemble | `wang2020minilm`, `hofstatter2020kd`, `bajaj2016msmarco` |
| `castorini/monot5-base-msmarco` | T5 pre-training mixture (C4 + GLUE, SuperGLUE, CNN/DM, SQuAD, WMT), then MS MARCO passage | `raffel2020t5`, `nogueira2020monot5`, `bajaj2016msmarco`; C4 contents: `dodge2021c4` |

## Considered, not used

| Item | Reason | Cite |
|---|---|---|
| duoT5 (pairwise T5 reranker) | Needs more than 10 candidates to change R@10; cost grows as k(k-1) pairs per query | `pradeep2021duot5` |
| `cross-encoder/ettin-reranker-*-v1` | Training data includes `amazon_reviews` and `amazon_qa` | Hugging Face card |
| `BAAI/bge-m3`, `BAAI/bge-reranker-v2-m3` | Fine-tuning sources include Amazon review data | Hugging Face card |
| `intfloat/e5-base-v2` | Training data undisclosed (TA ruling) | LMS Q&A |
