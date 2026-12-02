# PeerGen: Survival-Aligned Generative Retrieval over People for Social Relationship Recommendation in Online Games

Official companion repository for the **KDD 2027** paper:

> **PeerGen: Survival-Aligned Generative Retrieval over People for Social Relationship Recommendation in Online Games**  
> Minghao Chen and Jiali Wang  
> *Proceedings of the 33rd ACM SIGKDD Conference on Knowledge Discovery and Data Mining V.1 (KDD '27)*, August 01–05, 2027, San Jose, CA, USA  
> DOI: [10.1145/3862868.3871502](https://doi.org/10.1145/3862868.3871502) · ISBN: `979-8-4007-3134-1/2027/08`

## Method Overview

**PeerGen** unifies open-vocabulary candidate generation and survival-aligned ranking over a single 26M-parameter decoder-only Transformer (`d=512, 8 layers, 8 heads`) through three pillars:

1. **Graph-Aware Hierarchical Semantic IDs & Label-Free Pretraining (§3.1–§3.3):** Each player is tokenized into a 3-level residual *k*-means triple $(c_1, c_2, c_3) \in \{0,\dots,255\}^3$ ($V=784$) over standardized profile/behavior aggregates concatenated with a 32-d `TruncatedSVD` embedding of the social graph (`graph_snapshot` $\cup$ `train` interactions). Interaction histories serialize as `[BOS] [evt] c1 c2 c3 ...` and pretrain label-free via next-token prediction.
2. **Decoding-Time De-Concentration & Lifecycle DPO (§3.4):** At decode time, **PMI debiasing** subtracts a context-free prior, $g(c \mid H) = \log p_\theta(c \mid H) - \lambda \log p_\theta(c \mid \varnothing)$, during occupied-code constrained beam search. **Lifecycle DPO** aligns generation toward 30-day durability using same-source preference pairs ($\text{chosen}: \text{accepted} \land \Delta\text{intimacy}_{30}>0$ vs. $\text{rejected}: \text{exposed-but-failed}$).
3. **Shared-Backbone Discriminative Survival Head (§3.5):** A lightweight cross-attention survival head scores the backbone's user state $u = \mathrm{Backbone}_\theta(H)_{[-1]}$ against candidate self + 8-neighbor features. Training the head atop a **frozen** backbone matches the strongest survival baselines while preserving generation by construction; optional **KL-regularized joint fine-tuning** ($\mathcal{L}_\text{surv} + \gamma \mathcal{L}_\text{pres}$) refines survival precision further.

---

## Repository Structure & Paper-to-Code Map

| Paper Section / Artifact | Description | Module / Command |
| :--- | :--- | :--- |
| §3.1 Graph-aware SID Tokenization | Standardized profile/behavior + 32-d SVD + 3-level residual *k*-means (`--no-graph` ablation) | `peergen/tokenizer.py` |
| §3.2 Sequence Construction | Bucketed DuckDB serialization (`L=512, stride=256`) | `peergen/seqdata.py` |
| §3.3 Generative Pretraining & Fig. 6 | Decoder-only Transformer + `OneCycleLR` + `--frac` data scaling | `peergen/model.py`, `peergen/pretrain.py` |
| §3.4 Lifecycle DPO & PMI Debiasing | DPO alignment (`beta=0.1, multi=6`) + PMI beam decoding + occupied-code mask | `peergen/dpo.py`, `peergen/decoding.py` |
| §3.5 Unified Survival Head | `UnifiedHeadMM` / `SurvHead`; frozen (`--freeze-backbone`) or joint (`--joint --gamma 1.0`) | `peergen/model.py`, `peergen/train_unified.py` |
| Table 1 & Fig. 5a | Fixed-pool survival precision, 95% bootstrap CIs, all baselines (`Popularity`, `Adamic-Adar`, `BPR-MF`, `Two-Tower`, `LightGCN`, `GraFRank`, `FROG`, `SASRec-SID`, `HSTU-SID`) | `peergen/baselines.py`, `peergen/eval_ranking.py` |
| Table 2 & §4.2 | Request vs. survival misalignment & conditional funnel pools | `peergen/eval_ranking.py` (`eval_misalignment_and_funnel`) |
| §4.1 Echo-Chamber Diagnostic | History SID overlap audit (`all_negs`, `excl_requested`, `excl_hist_code`) | `peergen/eval_ranking.py` (`eval_echo_chamber`) |
| Table 5 | Robustness across 7 stricter 30-day persistence definitions | `peergen/eval_ranking.py` (`eval_strict_survival`) |
| §4.4 Complementarity | Paired *z*-score fusion (`PeerGen + FROG_surv`) | `peergen/eval_ranking.py` (`eval_zscore_fusion`) |
| Table 3 | Open-vocabulary generation vs. `Popularity`, `eps-greedy`, `Uniform`, `2-hop FoF`, `SASRec-SID`, `HSTU-SID` | `peergen/decoding.py`, `peergen/eval_generation.py` |
| Table 6 & Fig. 5b | PMI-$\lambda$ operating sweep & person-level exposure/bias audit (`Gini`, `Never-Shown`, `>60 Acc.`, `Distinct People`) | `peergen/eval_generation.py` (`eval_generator_suite`) |
| Table 7 | Open-corpus ANN retrieval vs. PeerGen (`MCAP=500`) | `peergen/eval_generation.py` (`eval_open_corpus_retrieval`) |
| §5.1 Serving Benchmark | Online ranking latency, near-line beam generation latency, and memory footprint | `peergen/bench_serving.py` |

---

## Installation

```bash
pip install -r requirements.txt
```

## Synthetic Quickstart (CPU End-to-End Smoke Test)

Production interaction logs are proprietary and cannot be released (§6 Ethics & Reproducibility). We provide a schema-faithful synthetic dataset generator (`scripts/make_synthetic_data.py`) and a self-contained CPU smoke test (`scripts/run_smoke_e2e.py`) that executes every stage from tokenization through ranking, open-vocabulary generation, bias auditing, and serving benchmarks in a temporary directory:

```bash
python scripts/run_smoke_e2e.py
```

---

## Expected Parquet Schema

Full-scale training and evaluation expect a directory `--data-dir` with the following Parquet files:

- `user_feat.parquet`: `uid_id` (int64) followed by standardized/raw numeric profile and training-window behavior aggregates (e.g., 14 profile features + 10 behavior features, `active_days`, `exposed_as_cand`).
- `graph_snapshot.parquet`: `uid_id` (int64), `friend_id` (int64), `ftf` (int), `intim` (int).
- `events_l1/*.parquet` (e.g., `expose.parquet`, `make_req.parquet`, `ack.parquet`, `interactions.parquet`): `ts` (timestamp), `src_id` (int64), `dst_id` (int64), `etype_id` (int in `0..11`), `value` (numeric), `aux` (numeric), `split` (`'train'`, `'val'`, or `'test'`).
- `funnel/*.parquet`: `ts` (timestamp), `src_id` (int64), `dst_id` (int64), `value` (numeric), `aux` (numeric), `split` (str), `clicked` (bool), `accepted` (bool), `explicit_neg` (bool), `intimacy_gain_30d` (numeric).
- `uid_map.parquet` *(optional)*: `uid` (int64), `uid_id` (int64).

---

## Full-Scale Reproduction CLI (Table 4 Hyperparameters)

Assuming processed data is stored at `./data/processed` and checkpoints at `./outputs`:

```bash
# 1. Graph-aware Semantic ID tokenization (K=256, 32-d graph SVD)
python -m peergen.tokenizer --data-dir ./data/processed --k 256 --svd-dim 32
# Optional no-graph ablation:
# python -m peergen.tokenizer --data-dir ./data/processed --k 256 --no-graph --sid-file sid_nograph.parquet

# 2. Event-stream window serialization (L=512, stride=256)
python -m peergen.seqdata --data-dir ./data/processed --split train --max-len 512 --stride 256

# 3. Label-free generative pretraining (d=512, L=8, H=8, V=784, ~26M params)
python -m peergen.pretrain --data-dir ./data/processed --output-dir ./outputs \
    --windows windows_train.npy --d 512 --layers 8 --heads 8 --bs 24 --lr 3e-4 --tag peergen_pt

# 4. Lifecycle DPO alignment (beta=0.1, multi=6, 1200 steps, <70th temporal quantile)
python -m peergen.dpo --data-dir ./data/processed --ckpt ./outputs/peergen_pt.pt \
    --output ./outputs/peergen_dpo.pt --steps 1200 --beta 0.1 --multi 6 --bs 32 --lr 5e-6 --before-frac 0.7

# 5a. Discriminative survival head (default frozen backbone)
python -m peergen.train_unified --data-dir ./data/processed --ckpt ./outputs/peergen_dpo.pt \
    --output ./outputs/peergen_unified_frozen.pt --head-type mm --head-dim 64 \
    --freeze-backbone --bs 48 --steps 3000 --before-frac 0.7

# 5b. Discriminative survival head (optional KL-regularized joint fine-tuning, gamma=1.0)
python -m peergen.train_unified --data-dir ./data/processed --ckpt ./outputs/peergen_dpo.pt \
    --output ./outputs/peergen_unified_joint.pt --head-type mm --head-dim 64 \
    --joint --bb-lr 2e-6 --gamma 1.0 --bs 48 --steps 3000 --before-frac 0.7

# 6. Ranking, open-vocabulary generation, bias audit, and serving benchmarks
python -m peergen.eval_ranking --data-dir ./data/processed \
    --pretrain-ckpt ./outputs/peergen_pt.pt --dpo-ckpt ./outputs/peergen_dpo.pt \
    --unified-ckpt ./outputs/peergen_unified_joint.pt --after-frac 0.7 --seeds 5 --run-extended

python -m peergen.eval_generation --data-dir ./data/processed \
    --pretrain-ckpt ./outputs/peergen_pt.pt --dpo-ckpt ./outputs/peergen_dpo.pt \
    --unified-ckpt ./outputs/peergen_unified_joint.pt --after-frac 0.7 --cases 1500 \
    --eval-fof --eval-sid-seq --eval-open-corpus

python -m peergen.bench_serving --data-dir ./data/processed \
    --unified-ckpt ./outputs/peergen_unified_joint.pt --dpo-ckpt ./outputs/peergen_dpo.pt --n 300
```

---

## Citation

```bibtex
@inproceedings{chen2027peergen,
  author    = {Chen, Minghao and Wang, Jiali},
  title     = {PeerGen: Survival-Aligned Generative Retrieval over People for Social Relationship Recommendation in Online Games},
  booktitle = {Proceedings of the 33rd ACM SIGKDD Conference on Knowledge Discovery and Data Mining V.1},
  series    = {KDD '27},
  year      = {2027},
  month     = aug,
  location  = {San Jose, CA, USA},
  publisher = {Association for Computing Machinery},
  address   = {New York, NY, USA},
  isbn      = {979-8-4007-3134-1/2027/08},
  doi       = {10.1145/3862868.3871502},
  url       = {https://doi.org/10.1145/3862868.3871502}
}
```

## License

This project is released under the [MIT License](LICENSE).
