# DC-FNCD-Flower — Federated Nonlinear Causal Discovery with Flower

Flower port of **DC-FNCD** (Guo et al., *Federated Nonlinear Causal Discovery via
Divide-and-Conquer Learning*, KDD '26, doi:10.1145/3770855.3818073). The port follows
Guo's reference code (`Code_DC_FNCD/dc_fncd_speed.py`) step by step and gives the same
graphs (checked on Guo's example data and on our own data).

DC-FNCD learns a causal DAG from **continuous, nonlinear** data spread over several
clients. Clients only send averaged statistics, never their data. Three phases:

1. **Phase 1:** for every variable, find its neighbours with federated CI tests
   (characteristic functions, p-value from a permutation test).
2. **Phase 2:** keep the edges both variables agree on; for the others, keep the edge
   if one direction fits clearly better (additive noise model, ANM).
3. **Phase 3:** orient every edge with ANM.

> ⚠️ **Flower version:** pinned to `flwr==1.29.0`; all results and tests were
> produced with it.

---

## Install

```bash
conda create -n dc-fncd python=3.10 -y
conda activate dc-fncd
cd DC-FNCD-Flower
pip install -e ".[test]"
```

## Data

Generate synthetic data (paper Appendix B; IID or Non-IID, d variables, K clients):

```bash
python -m dc_fncd.generate --setting iid --d 20 --K 10 --seed 108 --out data/dc_fncd/iid_d20_K10_seed108
```

A data folder holds `B_true.txt` (true DAG), one `client_<k>.txt` per client
(comma-separated) and `metadata.json` (generator settings). Own data works the same
way: put `B_true.txt` and `client_0.txt`, `client_1.txt`, … in one folder.

## Run

Flower 1.29 reads the simulation connection from `~/.flwr/config.toml` (created once
per machine):

```toml
[superlink]
default = "local-sim"

[superlink.local-sim]
address = ":local:"
options.num-supernodes = 10
```

Then (use absolute paths; `num-supernodes` = number of clients in the data):

```bash
flwr run . --stream --federation-config "num-supernodes=10" --run-config "data-dir='C:/path/to/data/dc_fncd/iid_d20_K10_seed108' output-dir='C:/path/to/results/dc_fncd_out'"
```

> **Windows PowerShell:** set `$env:PYTHONUTF8 = "1"` before `flwr run` to avoid
> `UnicodeEncodeError` on Flower's output.

Output in `output-dir`: `B_est.txt` (`B_est[i, j] = 1` means i → j) and
`dc_fncd_result.txt` (SHD, F1, TPR, FDR, CI tests, rounds, time).

## Settings (`pyproject.toml` → `[tool.flwr.app.config]`)

Defaults = paper Table 2; Guo's code defaults in brackets.

| Key | Default | Meaning |
|---|---|---|
| `data-dir` | `""` | data folder (absolute path) |
| `output-dir` | `.` | where the results are written |
| `dc-alpha` | 0.05 (0.01) | significance level of the CI tests |
| `max-k` | 3 | max conditioning-set size |
| `n-frequencies` | 100 (200) | L, number of random frequencies |
| `n-neighbors` | 5 (15) | k_nn for the KNN residuals |
| `n-permutations` | 200 | B, permutations per CI test |
| `random-state` | 123 | seed for the frequencies (+ client index for the permutations) |

## Batch mode (fewer Flower rounds)

The plain port sends one Flower round per CI test, like Guo's code (hundreds to
thousands of rounds). Batch mode packs several requests into one round. All keys are
off by default.

| Key | Values | What it does |
|---|---|---|
| `dc-batch` | `none` \| `parallel-c1` \| `parallel-c2` | phase 1: all variables search side by side, one test per variable per round. `parallel-c2` computes marginal tests in Guo's direction (**recommended**) |
| `dc-anm-batch` | `false` \| `true` | phases 2 and 3: all ANM tests of a phase in one round (always the same result) |
| `dc-anm-one-round` | `false` \| `true` | phases 2 and 3 together in one round (needs `dc-anm-batch = true`) |
| `dc-marginal-cap` | `0` (off) \| N | all marginal tests first, at most N per round |

Recommended: `dc-batch='parallel-c2' dc-anm-batch=true`. On 90 synthetic datasets
(IID + Non-IID, d = 10–40, K = 3–30) this gave the same SHD and F1 as the plain port
on 85, with 12–36 % of the rounds and 7–28 % less time (Hydra HPC cluster).

Why `parallel-c1` differs: Guo's code caches "X vs Y" and "Y vs X" as one test, but the
test is not symmetric. In `parallel-c1` most marginal tests are asked the other way
round, which changes some p-values; `parallel-c2` fixes this. Remaining differences
come from conditional tests shared by two variables (order of the shared cache).

## Tests

```bash
python -m pytest tests -q
```

15 tests, a few seconds, no Flower needed (clients are simulated in-process): plain
mode finds the true graph of a tiny dataset, B / B' / A never change the plain result,
the batch modes give the same graph with fewer rounds, marginal-test directions, round
counts, wrong settings rejected.

## Project structure

```
DC-FNCD-Flower/
├── dc_fncd/
│   ├── server_search.py   # the DC-FNCD search (phases 1–3, batch modes), no Flower
│   ├── server_app.py      # Flower ServerApp: turns requests into rounds, evaluation, output
│   ├── client_app.py      # Flower ClientApp: answers CI / ANM requests
│   ├── client_stats.py    # client maths (characteristic functions, KNN residuals, ANM)
│   └── generate.py        # synthetic data (paper Appendix B)
├── tests/test_dc_fncd.py
└── pyproject.toml
```

## Reference

Xianjie Guo et al. *Federated Nonlinear Causal Discovery via Divide-and-Conquer
Learning.* KDD '26. doi:10.1145/3770855.3818073
