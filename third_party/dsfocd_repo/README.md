# DSF-OCD: Dual-Stream Fusion for Overlapping Community Detection

Official code, raw per-seed results and analysis scripts for the manuscript

> **DSF-OCD: Dual-stream fusion of node attributes and random-projection structural encodings for overlapping community detection in social networks**
> Sajid Hossain Khan, Md. Shohel Rana, Shah Md. Rafiul Kadir, Nusrat Kaniz Khan
> *Manuscript under review, 2026.*

DSF-OCD is an unsupervised graph neural network that finds **overlapping communities** in attributed social networks, where a user can belong to several groups at once. The model has two streams:

- an **attribute stream**, built from the users' node features;
- a **structural stream**, built from a parameter-free *random-projection structural encoding* of the graph, computed once in time linear in the number of edges.

Each stream is propagated over the graph separately, and the two are fused afterwards. The model learns non-negative community strengths under a Bernoulli–Poisson edge model. Its parameter count does **not** grow with the number of nodes, unlike GNNs that take the adjacency matrix as their input features.

## Main results

Overlapping NMI (%) on 13 networks with ground-truth overlapping communities, compared against **13 methods**:
- five published in 2023–2025: DMoN, UCoDe, DGCluster, AOCD and DPCNCM, with UCoDe, DGCluster and DPCNCM ported from their authors' public code;
- the NOCD family (NOCD-X, NOCD-G, NOCD-X+G);
- BigCLAM, SC-GMM, Louvain, Leiden and LPA.

**Every method, including DSF-OCD, is tuned with the same label-free protocol.** For each network, the grid is run on seed 0 and the configuration with the highest overlapping modularity Q_ov is kept; ground-truth labels are never used. Means are over 10 seeds (Facebook), 5 seeds (MAG-Eng, MAG-CS) or 3 seeds (MAG-Chem, MAG-Med).

| Dataset | DSF-OCD | Best competing method |
|---|---|---|
| Facebook-0 | 7.1 | AOCD (11.5) |
| Facebook-107 | 10.0 | LPA (14.9) |
| Facebook-348 | **35.6** | NOCD-G (32.7) |
| Facebook-414 | **53.2** | NOCD-X (51.4) |
| Facebook-686 | 17.1 | UCoDe (20.1) |
| Facebook-698 | 47.1 | BigCLAM (47.7) |
| Facebook-1684 | 38.9 | Leiden (49.3) |
| Facebook-1912 | 35.9 | NOCD-G (39.6) |
| Facebook-3437 | 0.0 | DGCluster (2.7) |
| MAG-Eng | **33.5** | AOCD (31.3) |
| MAG-CS | 40.1 | UCoDe (42.5) |
| MAG-Chem | 41.1 | NOCD-X (42.4) |
| MAG-Med | 29.2 | DGCluster (33.9) |

- **Overall:** DSF-OCD has the best average rank (3.54; next best NOCD-X at 4.54) and the best mean ONMI over the 13 networks (29.9, against 27.0 for NOCD-X). It is the best method on 3 networks and among the top three on 8.
- **Robust to the selection rule:** DSF-OCD also has the highest mean ONMI with default configurations and with oracle-selected configurations (`results/tune.jsonl`, Table 8 of the paper).
- **Significance:** after Holm correction (Wilcoxon signed-rank), DSF-OCD is significantly better than LPA, SC-GMM, BigCLAM, DMoN and DPCNCM. Against the NOCD variants, UCoDe, DGCluster and AOCD its advantage is positive on average but **not** significant after correction.
- **Ablations:** the gains come from the structural encoding and the late fusion of the two streams. The node-wise gate adds nothing over a fixed average of the two streams.

## Repository layout

```
ocd/
  data.py          dataset loaders (13 overlapping + 5 disjoint benchmarks)
  models.py        structural encoding, encoders (NOCD-GCN, GAT/AOCD, DSF dual-stream), BerPo loss, training
  baselines.py     Louvain, Leiden, LPA, SC-GMM, BigCLAM, DMoN, k-means, SGC+k-means, spectral clustering
  recent.py        ports of UCoDe (MLJ 2023), DGCluster (AAAI 2024) and DPCNCM (Chinese Physics B 2025)
  metrics.py       overlapping NMI (McDaid et al.), F1, Jaccard, conductance, coverage, overlapping modularity
download_data.py   downloads all public datasets into ./data
run_tuned.py       tuned benchmark: label-free grid search + multi-seed runs (resumable; writes results/tune.jsonl, final.jsonl)
run_tuned_all.sh   runs the complete tuned benchmark (all 14 methods, 13 networks)
analysis_v2.py     regenerates the tables, figures and numbers of the tuned benchmark into ./outputs
run_main.py        default-configuration benchmark used by the controlled studies (ablation etc.)
run_extra.py       robustness and sensitivity studies
run_scale.py       synthetic scalability study
analysis.py        regenerates every table, figure and number of the paper into ./outputs
results/           raw per-seed results used in the paper
figures/           figures used in the paper
```

> **Note on naming.** The method was called *AGF-OCD* during development, so inside the code and the raw result files its key is still `AGF-OCD`. `analysis.py` renames it to **DSF-OCD** in every table and figure.

## Installation

```bash
git clone https://github.com/SajidHossainKhan01/DSF-OCD.git
cd DSF-OCD
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python download_data.py
```

All experiments in the paper ran on a CPU-only machine (2 vCPU, 7 GB RAM) with Python 3.13 and PyTorch 2.14. A GPU is not required.

## Reproducing the experiments

```bash
# 1. Tuned benchmark (main results): every method, label-free tuning, 3-10 seeds
./run_tuned_all.sh                      # or e.g.: python run_tuned.py fb_348 AGF-OCD,UCoDe,DGCluster 10
python analysis_v2.py                   # main tables, statistics, tuning tables -> outputs/

# 2. Controlled studies around the default configuration
python run_main.py overlap fb_348,fb_414 abl-S-only,abl-concat,abl-mean,abl-scalar,abl-mod 10
python run_extra.py robust fb_348,fb_414,fb_698,fb_1684,mag_eng 3
python run_extra.py sens fb_348,fb_414,fb_698,fb_1684,fb_1912 3
python run_scale.py AGF-OCD 100000 100
python run_main.py disjoint Cora,CiteSeer,PubMed,amazon_electronics_photo,ms_academic_cs AGF-OCD,NOCD-X,SGC-KMeans,Leiden 3
python analysis.py                      # ablation, sensitivity, robustness, scalability, disjoint
```

### Tuning grids

| Method | Grid |
|---|---|
| NOCD-X/-G/-X+G, DSF-OCD | hidden width {64, 128, 256} x threshold {0.3, 0.5, 0.7} |
| AOCD | hidden width {64, 128} x threshold {0.3, 0.5, 0.7} |
| UCoDe | input {X, A} x threshold {0.5, 0.7, 0.9} |
| DGCluster | Birch radius {0.3, 0.5, 0.7}, or radius 0.5 with K clusters |
| DPCNCM | (t,k,l) {(4,4,4), (7,7,7), (10,10,8)} x CCA order {asc, desc} |
| DMoN | collapse weight {0.5, 1, 2} |
| BigCLAM | learning rate {0.01, 0.05, 0.1} x threshold {delta, 0.5} |
| SC-GMM | posterior threshold {default, 0.1, 0.3} |
| Louvain, Leiden | resolution {0.5, 1, 2} |

All other BerPo-model settings follow NOCD: Adam lr 1e-3, weight decay 1e-2, dropout 0.5, 20,000 sampled edges and non-edges per step, at most 500 steps, early stopping on the full BerPo loss. The structural encoding uses L=3 and d_s=128.

## Datasets

All datasets are public and are downloaded by `download_data.py`:

- **Facebook ego-networks** (Leskovec & McAuley, NIPS 2012) and **MAG co-authorship graphs**, in the versions released with NOCD: <https://github.com/shchur/overlapping-community-detection>
- **Cora, CiteSeer, PubMed**: <https://github.com/kimiyoung/planetoid>
- **Amazon-Photo, Coauthor-CS**: <https://github.com/shchur/gnn-benchmark>

## Citation

If you use this code, please cite the manuscript (citation details will be updated after publication):

```bibtex
@article{khan2026dsfocd,
  title   = {{DSF-OCD}: Dual-stream fusion of node attributes and random-projection structural encodings for overlapping community detection in social networks},
  author  = {Khan, Sajid Hossain and Rana, Md. Shohel and Kadir, Shah Md. Rafiul and Khan, Nusrat Kaniz},
  note    = {Under review},
  year    = {2026}
}
```

## Acknowledgements

The overlapping-NMI implementation and the NOCD baseline follow the reference implementation of Shchur & Günnemann (MIT License).

## License

Released under the MIT License. See [LICENSE](LICENSE).
