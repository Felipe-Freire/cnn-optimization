"""Generates notebooks/03_pes_statistical_analysis.ipynb (PES analyses of the Ringer rings).

Sections: statistical characterization and dimensionality reduction of the rings; the Neyman-Pearson /
Fisher reference detectors evaluated on the holdout; generalization of the quantized CNN1D (uncertainty
of P_D, P_FA and SP, McNemar and equivalence tests against the reference models); final summary.
"""

import os

import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []

cells.append(nbf.v4.new_markdown_cell(r"""# Processamento Estatístico de Sinais nos Anéis do Ringer
## Caracterização e Redução de Dimensionalidade · Detector de Neyman-Pearson · Generalização da CNN1D Quantizada (`iet=5`, `ieta=0`)

Extensão do projeto de otimização (notebook 01): mesma região, mesmos eventos balanceados, mesma normalização $L_1$ e mesma divisão desenvolvimento/*holdout*, lidas de `src.pes.data`. Os resultados da otimização são apenas **lidos** (`src.pes.artifacts`), e as saídas desta análise ficam em `results/<prefix>/PES_Ringer/iet5/ieta0/v{0,2}/`, separadas das do notebook 01.

**A Seção 1 usa só o conjunto de desenvolvimento** (80 %), com os mesmos 5 *folds* estratificados do notebook 01. O *holdout* é usado nas Seções 2 e 3, com o protocolo do notebook 01: ajuste no treino de cada *fold*, limiar na validação do *fold* e avaliação no *holdout*.

| Seção | Pergunta |
| :--- | :--- |
| 0 | Os dados e a divisão são os mesmos da otimização? Que alocação de bits foi confirmada? |
| 1.1 | Como se distribui a energia por anel (massa em zero, valores negativos, momentos)? |
| 1.2 | A Gama (ou a Beta) descreve a parte positiva de cada anel? |
| 1.3 | Como os anéis se correlacionam dentro e entre camadas? |
| 1.4 | Quão singular é a covariância e como a regularização de Tikhonov a estabiliza? |
| 1.5 | Os anéis mantidos na `v2` são os de maior poder de discriminação entre os 100? |
| 1.6 | PCA × PCD: quantas componentes são necessárias para separar elétrons de jatos? |
| 1.7 | Para 25 dimensões, o fatiamento físico `v2` está perto do ótimo linear? |
| 2.1 | No *holdout*, quanto SP a CNN1D ganha sobre os detectores de referência (Fisher, logística, QDA)? |
| 2.2 | A ROC teórica $P_D = Q(Q^{-1}(P_{FA}) - d)$ descreve o detector de Fisher? |
| 2.3 | A estatística $T(\mathbf{x})$ é gaussiana com variância comum? Onde a hipótese falha? |
| 2.4 | Qual o $P_{FA}$ de cada detector nos *working points* Tight, Medium e Loose? |
| 3.1 | As previsões por evento da CNN1D reproduzem o notebook 01? |
| 3.2 | Qual a incerteza de $P_D$, $P_{FA}$ e SP no *holdout* (CRLB, Método Delta, Beta, *bootstrap*)? |
| 3.3 | Nos *working points*, quanto vale o $P_{FA}$ da CNN1D e qual sua distribuição a posteriori? |
| 3.4 | A quantização KKT preserva as decisões do FP32 (McNemar e equivalência)? E o detector linear? |
| 4 | Tabela consolidada, ROC final e conclusões |
"""))

cells.append(nbf.v4.new_code_cell(r"""import json
import os
import sys

repo_root = os.path.abspath(os.path.join(os.getcwd(), ".."))
if not os.path.exists(os.path.join(repo_root, "src")):
    repo_root = os.path.abspath(os.getcwd())
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)

os.environ["TF_USE_LEGACY_KERAS"] = "1"
from src.device import select_device
DEVICE = select_device()

from functools import partial

import numpy as np
import pandas as pd
from IPython.display import display

from src.pes import covariance as cov
from src.pes import descriptive as desc
from src.pes import detection as det
from src.pes import plots
from src.pes import benchmark as bm
from src.pes import hypothesis as hyp
from src.pes import reduction as red
from src.pes import uncertainty as unc
from src.pes.predictions import EPOCHS_CV, load_or_reproduce, prediction_config, reproduction_check
from src.pes.artifacts import load_optimization_artifacts, pes_export_dirs
from src.pes.sp import WORKING_POINTS, sp_index
from src.pes.data import DEFAULT_DATASET_PREFIX, dev_folds, layer_boundaries, load_region, ring_layers, version_indices_in_v0

# ==============================================================================
# PARÂMETROS
# ==============================================================================
DATASET_PREFIX = DEFAULT_DATASET_PREFIX
IET = int(os.environ.get("RINGER_IET", 5))
IETA = int(os.environ.get("RINGER_IETA", 0))
VERSION = int(os.environ.get("RINGER_VERSION", 2))
V_TAG = f"v{VERSION}"
N_RINGS = len(ring_layers(VERSION))
VERSIONS = [VERSION] if VERSION == 0 else [0, VERSION]
SEED = 42
DATA_DIR = os.environ.get("RINGER_DATA_DIR", os.path.join(repo_root, "data"))
RESULTS_DIR = os.environ.get("PES_RESULTS_DIR", os.path.join(repo_root, "results"))

TIKHONOV_ALPHAS = np.logspace(-12, -1, 23)   # regularização relativa: eps = alpha * tr(C) / M
D2_TOLERANCE = 1e-3                          # alpha adotado: maior alpha com d^2 >= (1 - 1e-3) d^2_pinv
KS_V0 = [1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30, 40, 50, 60, 80, 99]
if VERSION == 2:
    KS_V = list(range(1, 25))
elif VERSION == 1:
    KS_V = [1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30, 35, 40, 45, 49]
else:
    KS_V = KS_V0
LOGISTIC_PCD_MAX_V = None if VERSION == 2 else 30  # a PCD logística é sequencial (1 regressão por componente)
LOGISTIC_PCD_MAX_V0 = 30                           # a PCD logística no v0 é sequencial (1 regressão por componente)
N_FIT_RINGS = 6                                    # anéis exibidos nos ajustes Gama/Beta

pd.set_option("display.float_format", lambda v: f"{v:.4g}")
out = {v: pes_export_dirs(v, RESULTS_DIR, DATASET_PREFIX, IET, IETA) for v in VERSIONS}
print("Dados:", DATA_DIR)
print("Saídas:", out[VERSION].base_dir, "|", out[0].base_dir)
"""))

# ------------------------------------------------------------------------------ Section 0
cells.append(nbf.v4.new_markdown_cell(r"""# 0. Dados e Contrato com a Otimização

`load_region` repete a ingestão do notebook 01: colunas `trig_L2_cl_ring_*` em ordem numérica, os primeiros $n_s = \min(N_e, N_j)$ eventos de cada classe e a divisão estratificada 80/20 com `random_state=42`, sorteada sobre os índices dos eventos (a mesma para `v0` e `v2`). As estatísticas usam a visão em `float64`: com $\sum_i x_i = 1$ em dupla precisão, o autovalor nulo da covariância aparece como zero numérico ($\sim 10^{-18}$), e não como o ruído de arredondamento do `float32`.

A alocação de bits é lida de `kkt_allocation_results.json` (`cv_confirmation.w_bits`): é a alocação confirmada pela validação cruzada pareada, e é ela que as Seções 2 e 3 comparam com o FP32 e o 8 bits uniforme.
"""))

cells.append(nbf.v4.new_code_cell(r"""region = load_region(DATA_DIR, DATASET_PREFIX, IET, IETA, seed=SEED)
summary = region.summary()
display(pd.DataFrame([summary]))
if (IET, IETA) == (5, 0):
    expected = {"n_events": 77126, "n_holdout": 15426, "n_holdout_electrons": 7713}
    for key, value in expected.items():
        status = "ok" if summary[key] == value else f"DIFERENTE (esperado {value})"
        print(f"{key}: {summary[key]:,} -> {status}")

opt = load_optimization_artifacts(version=VERSION, dataset_prefix=DATASET_PREFIX, iet=IET, ieta=IETA)
print(f"\nAlocação confirmada na CV pareada ({V_TAG}): w = {opt.allocation_label} bits {opt.w_bits} | "
      f"ativações {opt.a_bits} | entrada {opt.input_bits} bits | confirmada: {opt.cv_confirmed}")
display(opt.paired_cv)

data = {v: region.split(v) for v in VERSIONS}
layers = {v: ring_layers(v) for v in VERSIONS}
bounds = {v: layer_boundaries(v) for v in VERSIONS}
y_dev = data[VERSION]["y_dev"]
folds = dev_folds(y_dev, seed=SEED)

census = {f"v{v}": desc.event_sum_census(data[v]["X_dev"]) for v in VERSIONS}
display(pd.DataFrame(census).T)

with open(out[VERSION].metadata("region_and_contract.json"), "w", encoding="utf-8") as f:
    json.dump({"summary": summary, "event_sum_census": census, "allocation": opt.w_bits,
               "activation_bits": opt.a_bits, "input_bits": opt.input_bits, "seed": SEED,
               "iet": IET, "ieta": IETA, "version": VERSION}, f, indent=2)
"""))

# ------------------------------------------------------------------------------ Section 1.1
cells.append(nbf.v4.new_markdown_cell(r"""# 1. Caracterização Estatística e Redução de Dimensionalidade

## 1.1 Momentos por Anel e Massa em Zero

Para cada anel $i$ e classe ($\mathcal{H}_1$: elétrons, $\mathcal{H}_0$: jatos): média $\hat\mu_i$, variância $\hat\sigma_i^2$ ($n-1$), assimetria e curtose em excesso (estimadores corrigidos de viés), e as frações de eventos com $x_i = 0$ e $x_i < 0$. A fração $\pi_{0,i} = P(x_i \le 0)$ é a massa pontual do modelo *hurdle* da Seção 1.2: a Gama só tem suporte em $x > 0$, então os zeros (anéis vazios) e os negativos (ruído das células) ficam fora dela.
"""))

cells.append(nbf.v4.new_code_cell(r"""moments = {v: desc.ring_moments(data[v]["X_dev"], y_dev, layers[v]) for v in VERSIONS}
for v in VERSIONS:
    moments[v].to_csv(out[v].metadata("ring_moments.csv"), index=False)

nonpos = moments[VERSION].pivot(index=["ring", "layer"], columns="class", values="frac_nonpositive")
print(f"Fração de eventos com x <= 0 por anel ({V_TAG}):")
display(nonpos.T)
print(f"Anéis da {V_TAG} com valores negativos: "
      f"{sorted(moments[VERSION].loc[moments[VERSION]['frac_negative'] > 0, 'ring'].unique().tolist())}")

plots.plot_event_census(moments[VERSION], bounds[VERSION], f"Massa em zero e valores negativos por anel - {V_TAG} ({N_RINGS} anéis)",
                        save_path=out[VERSION].plot(f"ring_census_{V_TAG}.png"), show=True)
plots.plot_ring_moments(moments[VERSION], bounds[VERSION], f"Momentos amostrais por anel - {V_TAG} ({N_RINGS} anéis)",
                        save_path=out[VERSION].plot(f"ring_moments_{V_TAG}.png"), show=True)
if VERSION != 0:
    plots.plot_ring_moments(moments[0], bounds[0], "Momentos amostrais por anel - v0 (100 anéis)",
                            save_path=out[0].plot("ring_moments_v0.png"), show=True)
"""))

# ------------------------------------------------------------------------------ Section 1.2
cells.append(nbf.v4.new_markdown_cell(r"""## 1.2 Ajuste Paramétrico: Gama e Beta pelo Método dos Momentos e Máxima Verossimilhança

Modelo *hurdle* por anel: $p(x) = \pi_0\,\delta(x) + (1-\pi_0)\,f(x;\boldsymbol\theta)$, $x > 0$.

* **Gama** $f(x; k, \theta)$: momentos $\hat k = \hat\mu^2/\hat\sigma^2$, $\hat\theta = \hat\sigma^2/\hat\mu$; máxima verossimilhança (MV) com localização fixa em 0.
* **Beta** $f(x; a, b)$ em $(0, 1)$, alternativa natural para dados no simplex: se as energias brutas dos anéis fossem Gamas independentes de mesma escala, o vetor normalizado seria Dirichlet e cada anel, Beta.

Com $\sim 3 \times 10^4$ eventos por classe, o *p*-valor do teste KS rejeita qualquer família (e, com parâmetros estimados nos mesmos dados, nem é calibrado), por isso a comparação usa a distância KS $D$ e o AIC (as duas famílias têm 2 parâmetros e são ajustadas aos mesmos eventos).
"""))

cells.append(nbf.v4.new_code_cell(r"""fits = desc.fit_ring_distributions(data[VERSION]["X_dev"], y_dev, layers[VERSION])
fits.to_csv(out[VERSION].metadata("ring_distribution_fits.csv"), index=False)

cols = ["ring", "layer", "class", "pi0", "gamma_k_mom", "gamma_k_mle", "gamma_theta_mle", "gamma_ks",
        "beta_a_mle", "beta_b_mle", "beta_ks", "best_family"]
display(fits[cols])
print("Família de menor AIC por classe:")
display(fits.groupby(["class", "best_family"]).size().unstack(fill_value=0))

disc_v = desc.ring_discrimination(data[VERSION]["X_dev"], y_dev, layers[VERSION])
top_rings = disc_v.sort_values("gini", ascending=False)["ring"].head(N_FIT_RINGS).tolist()
names = [f"anel {r} ({layers[VERSION][r]})" for r in top_rings]
plots.plot_ring_fits(data[VERSION]["X_dev"], y_dev, fits, top_rings, names,
                     f"Parte positiva dos anéis mais discriminantes da {V_TAG}: Gama e Beta (MV)",
                     save_path=out[VERSION].plot(f"ring_gamma_beta_fits_{V_TAG}.png"), show=True)
"""))

# ------------------------------------------------------------------------------ Section 1.3
cells.append(nbf.v4.new_markdown_cell(r"""## 1.3 Dependência Linear entre Anéis: Matrizes de Correlação

Correlação de Pearson por classe. A restrição $\sum_i x_i = 1$ força correlações negativas: o anel que concentra a energia "rouba" dos demais.
"""))

cells.append(nbf.v4.new_code_cell(r"""corr = {}
for v in ([VERSION] if VERSION == 0 else [VERSION, 0]):
    X = data[v]["X_dev"]
    corr[v] = {"Elétrons ($\\mathcal{H}_1$)": desc.correlation_matrix(X[y_dev == 1]),
               "Jatos ($\\mathcal{H}_0$)": desc.correlation_matrix(X[y_dev == 0])}
    np.savez_compressed(out[v].evaluation("ring_correlation.npz"),
                        electron=list(corr[v].values())[0], jet=list(corr[v].values())[1])
    plots.plot_correlation_matrices(corr[v], bounds[v], f"Correlação entre anéis - v{v} ({X.shape[1]} anéis)",
                                    save_path=out[v].plot(f"ring_correlation_v{v}.png"), show=True)
"""))

# ------------------------------------------------------------------------------ Section 1.4
cells.append(nbf.v4.new_markdown_cell(r"""## 1.4 Covariância Singular e Regularização de Tikhonov

Como $\mathbf{1}^\top \mathbf{x} = 1$ para todo evento, $\mathbf{1}^\top(\mathbf{x} - \boldsymbol\mu) = 0$ e $\mathbf{C}\mathbf{1} = \mathbf{0}$: a covariância tem posto $M - 1$ e $\det(\mathbf{C}) = 0$ **exatamente**. Usamos $\mathbf{C}_{\text{reg}} = \mathbf{C} + \varepsilon\mathbf{I}$ com $\varepsilon = \alpha\,\operatorname{tr}(\mathbf{C})/M$.

As médias das duas classes também somam 1, logo $\Delta\mathbf{s} = \mathbf{s}_1 - \mathbf{s}_0 \perp \mathbf{1}$ está na imagem de $\mathbf{C}$. Na base de autovetores,

$$d^2(\varepsilon) = \sum_{i<M} \frac{(\mathbf{u}_i^\top \Delta\mathbf{s})^2}{\lambda_i + \varepsilon} \xrightarrow{\varepsilon \to 0} \Delta\mathbf{s}^\top \mathbf{C}^{+} \Delta\mathbf{s},$$

pois o termo de $\mathbf{u}_M = \mathbf{1}/\sqrt{M}$ tem numerador nulo. A regularização não altera o detector na direção nula; ela só encolhe as direções de autovalor pequeno. Adotamos o maior $\alpha$ com $d^2(\alpha) \ge (1 - 10^{-3})\, d^2_{\text{pinv}}$.
"""))

cells.append(nbf.v4.new_code_cell(r"""cond_rows, sweeps, alpha_chosen = [], {}, {}
for v in ([VERSION] if VERSION == 0 else [VERSION, 0]):
    X = data[v]["X_dev"]
    C1, C0 = cov.class_covariances(X, y_dev)
    Cp = cov.pooled_covariance(X, y_dev)
    for name, C in [("elétrons", C1), ("jatos", C0), ("combinada", Cp)]:
        rep = cov.conditioning_report(C)
        cond_rows.append({"versão": f"v{v}", "matriz": name, **{k: rep[k] for k in
                          ["dimension", "numerical_rank", "lambda_max", "lambda_min", "condition_number", "ones_residual"]}})
    s1, s0 = cov.class_means(X, y_dev)
    delta = s1 - s0
    sweeps[v] = det.d2_regularization_sweep(delta, Cp, TIKHONOV_ALPHAS)
    ok = sweeps[v][sweeps[v]["ratio_to_pinv"] >= 1 - D2_TOLERANCE]
    alpha_chosen[v] = float(ok["alpha"].max()) if len(ok) else float(TIKHONOV_ALPHAS.min())
    sweeps[v].to_csv(out[v].metadata("tikhonov_d2_sweep.csv"), index=False)
    w = det.fit_fisher(X, y_dev, alpha_chosen[v]).w
    print(f"v{v}: |Δs·1| = {abs(delta.sum()):.2e} | cos(w, 1) = {abs(w.sum()) / (np.linalg.norm(w) * np.sqrt(len(w))):.2e} | "
          f"d²_pinv = {sweeps[v]['d2_pinv'].iloc[0]:.3f} | alpha adotado = {alpha_chosen[v]:.1e}")
    plots.plot_covariance_conditioning(
        {"Elétrons": cov.conditioning_report(C1)["eigenvalues"], "Jatos": cov.conditioning_report(C0)["eigenvalues"],
         "Combinada": cov.conditioning_report(Cp)["eigenvalues"]},
        sweeps[v], alpha_chosen[v], f"Condicionamento da covariância - v{v} ({X.shape[1]} anéis)",
        save_path=out[v].plot(f"covariance_conditioning_v{v}.png"), show=True)

cond_df = pd.DataFrame(cond_rows)
cond_df.to_csv(out[VERSION].metadata("covariance_conditioning.csv"), index=False)
display(cond_df)
ALPHA = alpha_chosen
"""))

# ------------------------------------------------------------------------------ Section 1.5
cells.append(nbf.v4.new_markdown_cell(r"""## 1.5 Poder de Discriminação de Cada Anel (100 anéis) e o Fatiamento `v2`

A `v2` mantém os primeiros $1/4$ dos anéis de cada camada (os mais internos). Medimos a separação univariada de cada um dos 100 anéis — $|2\,\mathrm{AUC} - 1|$, razão de Fisher $(\mu_e - \mu_j)^2/(\sigma_e^2 + \sigma_j^2)$ e distância KS — e verificamos onde caem os anéis mantidos.
"""))

cells.append(nbf.v4.new_code_cell(r"""v_idx = version_indices_in_v0(VERSION)
disc_v0 = desc.ring_discrimination(data[0]["X_dev"], y_dev, layers[0])
disc_v0[f"kept_in_{V_TAG}"] = disc_v0["ring"].isin(v_idx)
disc_v0.to_csv(out[0].metadata("ring_discrimination_v0.csv"), index=False)
disc_v.to_csv(out[VERSION].metadata(f"ring_discrimination_{V_TAG}.csv"), index=False)

top_k = disc_v0.nsmallest(N_RINGS, "rank_gini")
print(f"Dos {N_RINGS} anéis mais discriminantes do v0 (|2 AUC - 1|), {int(top_k[f'kept_in_{V_TAG}'].sum())} estão na {V_TAG}.")
display(top_k[["ring", "layer", "gini", "fisher_ratio", "ks", f"kept_in_{V_TAG}"]])
plots.plot_ring_discrimination(disc_v0, v_idx, bounds[0], f"Discriminação univariada dos 100 anéis (v0) e anéis mantidos na {V_TAG}",
                               highlight_label=f"anéis mantidos na {V_TAG}",
                               save_path=out[0].plot("ring_discrimination_v0.png"), show=True)
"""))

# ------------------------------------------------------------------------------ Section 1.6
cells.append(nbf.v4.new_markdown_cell(r"""## 1.6 PCA × PCD: Separação em Função do Número de Componentes

* **PCA**: autovetores de $\mathbf{C}$ total, em ordem de variância; não usa os rótulos.
* **PCD (Fisher, Foley-Sammon)**: a componente $k$ maximiza $J(\mathbf{w}) = (\mathbf{w}^\top\Delta\mathbf{s})^2 / \mathbf{w}^\top\mathbf{S}_w\mathbf{w}$ ortogonal às anteriores, em forma fechada; $\mathbf{w}_1$ é a direção de Fisher.
* **PCD (logística)**: deflação com uma regressão logística por componente, versão linear da PCD neural do Ringer (um neurônio sigmoide por componente).

Para cada $k$, um discriminante de Fisher é ajustado nas $k$ componentes do treino de cada *fold* e avaliado na validação do *fold* (limiar do SP escolhido no treino). As projeções também são ajustadas só no treino do *fold*.
"""))

cells.append(nbf.v4.new_code_cell(r"""curves, summaries = {}, {}
run_specs = [(VERSION, KS_V, LOGISTIC_PCD_MAX_V)] if VERSION == 0 else [(VERSION, KS_V, LOGISTIC_PCD_MAX_V), (0, KS_V0, LOGISTIC_PCD_MAX_V0)]
for v, ks, logistic_max in run_specs:
    fitters = {
        "PCA": red.fit_pca,
        "PCD (Fisher)": partial(red.fit_pcd_fisher, alpha=ALPHA[v]),
        "PCD (logística)": (lambda X, y, k, cap=logistic_max, a=ALPHA[v]:
                            red.fit_pcd_logistic(X, y, k if cap is None else min(k, cap), alpha=a)),
    }
    curves[v] = red.cross_validated_reduction(data[v]["X_dev"], y_dev, fitters, ks, folds, alpha=ALPHA[v])
    curves[v].to_csv(out[v].metadata("reduction_cv_curves.csv"), index=False)
    summaries[v] = red.summarize_folds(curves[v], ["method", "k"])

full = pd.concat([red.evaluate_representations({f"v{v}": (data[v]["X_dev"], None, None)}, y_dev, folds, alpha=ALPHA[v])
                  for v in VERSIONS])
full_sp = full.groupby("representation")["sp_eval"].mean()
panel_name = {v: f"v{v} ({len(layers[v])} anéis)" for v in VERSIONS}
panels = {panel_name[v]: summaries[v] for v in ([VERSION] if VERSION == 0 else [VERSION, 0])}
reference = {panel_name[v]: full_sp[f"v{v}"] for v in VERSIONS}
plots.plot_reduction_curves(summaries[VERSION], panels, "Fisher sobre as k primeiras componentes: PCA × PCD (5 folds)",
                            reference=reference, save_path=out[VERSION].plot("reduction_sp_vs_k.png"), show=True)
plots.plot_reduction_curves(summaries[VERSION], panels, "Fisher sobre as k primeiras componentes: deflexão d² na validação",
                            metric="d2_eval", ylabel="Deflexão $d^2$ na validação", scale=1.0,
                            save_path=out[VERSION].plot("reduction_d2_vs_k.png"), show=True)

for v in ([VERSION] if VERSION == 0 else [VERSION, 0]):
    s = summaries[v]
    for method, d in s.groupby("method", sort=False):
        target = 0.99 * reference[panel_name[v]]
        reach = d[d["sp_eval_mean"] >= target]["k"]
        print(f"v{v} | {method:16s}: SP(k=1) = {d.iloc[0]['sp_eval_mean']*100:.2f}% | "
              f"menor k com 99% do SP de todos os anéis: {int(reach.min()) if len(reach) else '—'}")

pca_v, pcd_v = red.fit_pca(data[VERSION]["X_dev"]), red.fit_pcd_fisher(data[VERSION]["X_dev"], y_dev, alpha=ALPHA[VERSION])
plots.plot_component_scores({f"PCA ({V_TAG})": pca_v.score, f"PCD Fisher ({V_TAG})": pcd_v.score},
                            {f"PCA ({V_TAG})": pca_v.score_name, f"PCD Fisher ({V_TAG})": pcd_v.score_name},
                            "O que cada método maximiza", save_path=out[VERSION].plot(f"component_scores_{V_TAG}.png"), show=True)
"""))

# ------------------------------------------------------------------------------ Section 1.7
cells.append(nbf.v4.new_markdown_cell(r"""## 1.7 Representações de 25 Dimensões a partir dos 100 Anéis

Dois detectores lineares (um MAC por entrada), nos mesmos *folds*:

* **Fisher**: $\mathbf{w} = \mathbf{C}_{\text{reg}}^{-1}\Delta\mathbf{s}$, ótimo de Neyman-Pearson **se** as classes forem gaussianas com covariância comum;
* **Logística**: ajustada por máxima verossimilhança dos rótulos, sem essa hipótese. A distância entre os dois mede quanto custa a hipótese gaussiana nestes dados (curtoses de dezenas a milhares na Seção 1.1).

Representações:

* **v0 completo (100)**: referência superior (para a população, $d^2$ não diminui ao acrescentar anéis);
* **v2 nativo (25)**: fatiamento + renormalização $L_1$ sobre os 25 anéis (entrada da CNN1D);
* **v0 fatiado como v2 (25, sem renormalizar)**: os mesmos 25 anéis normalizados sobre os 100. Como $\mathbf{x}^{(v0)}_{\text{v2}} = f\,\mathbf{x}^{(v2)}$, com $f = \sum_{i \in \text{v2}} x^{(v0)}_i$ a **fração da energia nos anéis mantidos**, a diferença para a v2 nativa isola o que a renormalização descarta;
* **v2 nativo + fração mantida (26)**: a v2 nativa com $f$ como 26ª entrada;
* **PCA-25** e **PCD-25** ajustadas nos 100 anéis.

A linha tracejada é o SP de validação da CNN1D FP32 nos mesmos *folds* (`paired_cv_comparison.csv` do notebook 01). Esse SP usa o joelho da **própria** validação, o que o favorece frente aos detectores lineares, cujo limiar vem do treino.
"""))

cells.append(nbf.v4.new_code_cell(r"""X0_v = data[0]["X_dev"][:, v_idx]
frac_kept = X0_v.sum(axis=1, keepdims=True)
print(f"Fração da energia (100 anéis) nos {N_RINGS} anéis da {V_TAG}: elétrons {frac_kept[y_dev == 1].mean():.3f} ± {frac_kept[y_dev == 1].std():.3f} | "
      f"jatos {frac_kept[y_dev == 0].mean():.3f} ± {frac_kept[y_dev == 0].std():.3f}")

reps = {
    "v0 completo (100)": (data[0]["X_dev"], None, None),
    f"{V_TAG} nativo ({N_RINGS})": (data[VERSION]["X_dev"], None, None),
    f"v0 fatiado como {V_TAG} ({N_RINGS}, sem renormalizar)": (X0_v, None, None),
    f"{V_TAG} nativo + fração mantida ({N_RINGS + 1})": (np.hstack([data[VERSION]["X_dev"], frac_kept]), None, None),
    f"PCA-{N_RINGS} do v0": (data[0]["X_dev"], red.fit_pca, N_RINGS),
    f"PCD-{N_RINGS} (Fisher) do v0": (data[0]["X_dev"], partial(red.fit_pcd_fisher, alpha=ALPHA[0]), N_RINGS),
}
rep_df = red.evaluate_representations(reps, y_dev, folds, alpha=ALPHA[0], classifiers=("Fisher", "Logística"))
rep_summary = red.summarize_folds(rep_df, ["representation", "classifier"], metrics=("sp_eval", "auc_eval", "d2_eval", "d2_train"))
rep_df.to_csv(out[0].metadata(f"representations_{N_RINGS}d_folds.csv"), index=False)
rep_summary.to_csv(out[0].metadata(f"representations_{N_RINGS}d_summary.csv"), index=False)

cnn_sp = opt.paired_cv[["sp_val_fp32", "sp_val_u8", "sp_val_kkt"]].agg(["mean", "std"])
print("CNN1D do notebook 01 (mesmos folds, joelho na própria validação) [%]:")
display((cnn_sp * 100).round(2))
display(rep_summary.pivot(index="representation", columns="classifier", values="sp_eval_mean").mul(100).round(2))
plots.plot_representation_comparison(
    rep_summary, "Detectores lineares em representações dos anéis (5 folds)",
    references={"CNN1D FP32": float(cnn_sp.loc["mean", "sp_val_fp32"])},
    save_path=out[0].plot(f"representations_{N_RINGS}d.png"), show=True)
"""))

# ------------------------------------------------------------------------------ Summary
cells.append(nbf.v4.new_markdown_cell(r"""## 1.8 Síntese da Caracterização
"""))

cells.append(nbf.v4.new_code_cell(r"""best = fits.groupby(["class", "best_family"]).size().unstack(fill_value=0).to_dict()
summary_characterization = {
    "event_sum_census": census,
    f"rings_with_negative_values_{V_TAG}": sorted(moments[VERSION].loc[moments[VERSION]["frac_negative"] > 0, "ring"].unique().tolist()),
    "best_family_counts": best,
    "covariance": cond_df.to_dict(orient="records"),
    "tikhonov_alpha": ALPHA,
    "d2_pinv": {f"v{v}": float(sweeps[v]["d2_pinv"].iloc[0]) for v in VERSIONS},
    f"top{N_RINGS}_v0_rings_kept_in_{V_TAG}": int(top_k[f"kept_in_{V_TAG}"].sum()),
    "fisher_sp_all_rings": {k: float(v) for k, v in full_sp.items()},
    f"energy_fraction_in_{V_TAG}_rings": {"electron": float(frac_kept[y_dev == 1].mean()), "jet": float(frac_kept[y_dev == 0].mean())},
    "cnn_sp_val_same_folds": {k: float(v) for k, v in cnn_sp.loc["mean"].items()},
    f"representations_{N_RINGS}d": rep_summary.to_dict(orient="records"),
}
with open(out[VERSION].metadata("pes_characterization_summary.json"), "w", encoding="utf-8") as f:
    json.dump(summary_characterization, f, indent=2, default=float)
print(json.dumps({k: summary_characterization[k] for k in ["tikhonov_alpha", "d2_pinv", f"top{N_RINGS}_v0_rings_kept_in_{V_TAG}", "fisher_sp_all_rings",
                                    f"energy_fraction_in_{V_TAG}_rings", "cnn_sp_val_same_folds"]},
                 indent=2, default=float))
"""))

# ------------------------------------------------------------------------------ Reference detectors
cells.append(nbf.v4.new_markdown_cell(r"""# 2. Detector de Neyman-Pearson e Filtro Casado como Referência

Modelo: $\mathbf{x} = \mathbf{s}_i + \mathbf{n}$ sob $\mathcal{H}_i$, com $\mathbf{n} \sim \mathcal{N}(\mathbf{0}, \mathbf{C})$ comum às duas hipóteses. A razão de verossimilhança de Neyman-Pearson reduz-se ao **filtro casado após o branqueamento** $\mathbf{W} = \mathbf{C}_{\text{reg}}^{-1/2}$, isto é, ao discriminante de Fisher:

$$T(\mathbf{x}) = (\mathbf{W}\Delta\mathbf{s})^\top(\mathbf{W}\mathbf{x}) = \Delta\mathbf{s}^\top\mathbf{C}_{\text{reg}}^{-1}\mathbf{x} \;\gtrless_{\mathcal{H}_0}^{\mathcal{H}_1}\; \gamma, \qquad P_D = Q\big(Q^{-1}(P_{FA}) - d\big), \quad d^2 = \Delta\mathbf{s}^\top\mathbf{C}_{\text{reg}}^{-1}\Delta\mathbf{s}.$$

Detectores de referência, cada um nas duas entradas da Seção 1.7 (**v2 nativa**, entrada da CNN1D, e **v2 normalizada sobre os 100 anéis**):

| Detector | Hipótese | MACs ($M = 25$) |
| :--- | :--- | ---: |
| Fisher (NP / filtro casado branqueado) | gaussianas, covariância comum | $M = 25$ |
| Logística | nenhuma sobre a distribuição (máxima verossimilhança dos rótulos) | $M = 25$ |
| QDA (NP com covariâncias distintas) | gaussianas, $\mathbf{C}_1 \ne \mathbf{C}_0$ | $M^2 + 2M = 675$ |
| CNN1D (notebook 01) | — | 1.376 |

**Protocolo (o do notebook 01):** em cada um dos 5 *folds*, o detector é ajustado no treino do *fold*, o limiar (joelho do SP e *working points*) é escolhido na validação do *fold* e o resultado é medido no *holdout*. Assim cada detector é comparado à CNN1D treinada **nos mesmos dados**, *fold* a *fold*. Da CNN1D usamos os resultados já exportados pelo notebook 01: SP no *holdout* do FP32, do 8 bits e da alocação KKT, e $P_D$/$P_{FA}$ da KKT. As previsões por evento da CNN1D (ROC completa e *working points*) são reproduzidas na Seção 3.
"""))

cells.append(nbf.v4.new_markdown_cell(r"""## 2.1 Avaliação no *Holdout*
"""))

cells.append(nbf.v4.new_code_cell(r"""y_ho = data[VERSION]["y_holdout"]
INPUTS = {
    f"{V_TAG} nativa": (data[VERSION]["X_dev"], data[VERSION]["X_holdout"]),
    f"{V_TAG} normalizada sobre 100 anéis": (data[0]["X_dev"][:, v_idx], data[0]["X_holdout"][:, v_idx]),
}
ref_fitters = {
    "Fisher": partial(det.fit_fisher, alpha=ALPHA[VERSION]),
    "Logística": det.fit_logistic,
    "QDA": partial(det.fit_qda, alpha=ALPHA[VERSION]),
}
FAMILY = {"Fisher": "Linear", "Logística": "Linear", "QDA": "Quadrático"}
ref_detectors = {f"{clf} | {inp}": (Xd, Xh, fit) for inp, (Xd, Xh) in INPUTS.items() for clf, fit in ref_fitters.items()}
ev = bm.evaluate_on_holdout(ref_detectors, y_dev, y_ho, folds, WORKING_POINTS)

cnn_ref = bm.cnn_holdout_reference(opt.paired_cv, opt.cv_results, opt.cnn_macs, opt.allocation_label)
kkt_label = f"CNN1D KKT {opt.allocation_label}"
knee_all = pd.concat([ev.knee, cnn_ref], ignore_index=True)
ref_summary = (knee_all.groupby(["detector", "n_macs"], sort=False)[["sp_holdout", "pd_holdout", "fa_holdout", "d_eq_holdout"]]
            .agg(["mean", "std"]))
ref_summary.columns = [f"{m}_{s}" for m, s in ref_summary.columns]
ref_summary = ref_summary.reset_index()
ref_summary["family"] = [FAMILY.get(d.split(" | ")[0], "CNN1D") for d in ref_summary["detector"]]
knee_all.to_csv(out[VERSION].evaluation("holdout_detectors_per_fold.csv"), index=False)
ref_summary.to_csv(out[VERSION].evaluation("holdout_detectors_summary.csv"), index=False)

show_cols = ["detector", "n_macs", "sp_holdout_mean", "sp_holdout_std", "pd_holdout_mean", "fa_holdout_mean", "d_eq_holdout_mean"]
display(ref_summary[show_cols].assign(**{c: ref_summary[c] * 100 for c in show_cols[2:6]}).round(3))

paired = pd.concat([bm.paired_against(knee_all, "CNN1D FP32"), bm.paired_against(knee_all, kkt_label)], ignore_index=True)
paired.to_csv(out[VERSION].evaluation("holdout_paired_vs_cnn.csv"), index=False)
print("Diferença pareada de SP no holdout (detector − referência), em p.p. (5 folds):")
display(paired.assign(mean=paired["mean"] * 100, std=paired["std"] * 100, se=paired["se"] * 100).round(3))

plots.plot_detector_comparison(ref_summary, "Detectores de referência × CNN1D no holdout (protocolo do notebook 01)",
                               save_path=out[VERSION].plot("holdout_detectors_sp.png"), show=True)
"""))

cells.append(nbf.v4.new_markdown_cell(r"""## 2.2 ROC Teórica × Empírica do Detector de Fisher

A curva tracejada é $P_D = Q(Q^{-1}(P_{FA}) - d)$ com o $d$ estimado no treino (média dos *folds*); as curvas cheias são as ROCs do *holdout* (média vertical dos 5 *folds*, faixa = $\pm 1\sigma$). Sob o modelo gaussiano de covariância comum, a curva do Fisher coincidiria com a teórica; a distância entre elas mede o quanto o modelo falha nos anéis.
"""))

cells.append(nbf.v4.new_code_cell(r"""PFA_GRID = np.logspace(-3, np.log10(0.3), 150)
d_model = {inp: float(np.sqrt(np.mean([m.d2 for m in ev.models[f"Fisher | {inp}"]]))) for inp in INPUTS}
roc_panels = {inp: {clf: ev.mean_roc(f"{clf} | {inp}", y_ho, PFA_GRID) for clf in ref_fitters} for inp in INPUTS}
kkt_rows = cnn_ref[cnn_ref["detector"] == kkt_label]
cnn_points = {f"{V_TAG} nativa": {f"{kkt_label} (joelho, 5 folds)": (kkt_rows["fa_holdout"].to_numpy(), kkt_rows["pd_holdout"].to_numpy())}}
plots.plot_roc_theory(roc_panels, PFA_GRID, d_model, cnn_points,
                      "ROC no holdout: detectores de referência e a ROC gaussiana $Q(Q^{-1}(P_{FA}) - d)$",
                      save_path=out[VERSION].plot("roc_theory_vs_empirical.png"), show=True)

rows = []
for inp in INPUTS:
    for fa in (0.01, 0.02, 0.05):
        i = int(np.argmin(np.abs(PFA_GRID - fa)))
        rows.append({"entrada": inp, "P_FA": fa, "d do modelo": d_model[inp],
                     "P_D teórico": float(det.theoretical_roc(d_model[inp], PFA_GRID[i])),
                     "P_D Fisher (holdout)": float(roc_panels[inp]["Fisher"][0][i]),
                     "P_D logística (holdout)": float(roc_panels[inp]["Logística"][0][i]),
                     "P_D QDA (holdout)": float(roc_panels[inp]["QDA"][0][i])})
theory_df = pd.DataFrame(rows)
theory_df.to_csv(out[VERSION].evaluation("roc_theory_vs_empirical.csv"), index=False)
display(theory_df.round(4))
"""))

cells.append(nbf.v4.new_markdown_cell(r"""## 2.3 Gaussianidade da Estatística de Teste e o $d$ Equivalente

Se $T \mid \mathcal{H}_k \sim \mathcal{N}(\mu_k, \sigma_k^2)$ (modelo **binormal**), a ROC em eixos de desvio normal é uma reta de inclinação $\sigma_0/\sigma_1$, e

$$d_{eq}(P_{FA}) = Q^{-1}(P_{FA}) - Q^{-1}(P_D)$$

é constante e igual a $d$ só quando $\sigma_0 = \sigma_1$. Medimos, no *holdout*, a razão $\sigma_0/\sigma_1$ e a assimetria e curtose de $T$ sob cada hipótese, e traçamos $d_{eq}$ ao longo da ROC de cada detector: $d_{eq}$ coloca na mesma escala os pontos de operação de detectores diferentes (inclusive o joelho da CNN1D KKT). Pontos com menos de 5 eventos numa das caudas ($P_D \to 1$ ou $P_{FA} \to 0$) não são estimáveis e ficam de fora das curvas.
"""))

cells.append(nbf.v4.new_code_cell(r"""from scipy import stats as sstats

gauss_rows = []
for inp in INPUTS:
    for fold, s_ho in enumerate(ev.holdout_scores[f"Fisher | {inp}"], start=1):
        b = det.fit_binormal(y_ho, s_ho)
        gauss_rows.append({"entrada": inp, "fold": fold, "sigma0/sigma1": b.slope, "d_a": b.d_a,
                           "assimetria H1": float(sstats.skew(s_ho[y_ho == 1])), "assimetria H0": float(sstats.skew(s_ho[y_ho == 0])),
                           "curtose H1": float(sstats.kurtosis(s_ho[y_ho == 1])), "curtose H0": float(sstats.kurtosis(s_ho[y_ho == 0]))})
gauss_df = pd.DataFrame(gauss_rows)
gauss_df.to_csv(out[VERSION].evaluation("fisher_statistic_gaussianity.csv"), index=False)
display(gauss_df.groupby("entrada", sort=False).mean(numeric_only=True).drop(columns="fold").round(3))

fold1 = {inp: (y_ho, ev.holdout_scores[f"Fisher | {inp}"][0], det.fit_binormal(y_ho, ev.holdout_scores[f"Fisher | {inp}"][0]))
         for inp in INPUTS}
plots.plot_statistic_distributions({f"Fisher, {inp}": v for inp, v in fold1.items()},
                                   "Estatística de Fisher no holdout sob $\\mathcal{H}_1$ e $\\mathcal{H}_0$ (fold 1)",
                                   save_path=out[VERSION].plot("fisher_statistic_distributions.png"), show=True)

n1_ho, n0_ho = int(np.sum(y_ho == 1)), int(np.sum(y_ho == 0))
deq_panels = {inp: {clf: det.equivalent_d_curve(roc_panels[inp][clf][0], PFA_GRID, n1_ho, n0_ho) for clf in ref_fitters}
              for inp in INPUTS}
binormal_curves = {inp: fold1[inp][2].equivalent_d(PFA_GRID) for inp in INPUTS}
deq_points = {f"{V_TAG} nativa": {f"{kkt_label} (joelho, 5 folds)": (kkt_rows["fa_holdout"].to_numpy(), kkt_rows["d_eq_holdout"].to_numpy())}}
plots.plot_equivalent_d_curves(deq_panels, PFA_GRID, d_model, binormal_curves, deq_points,
                               "$d$ equivalente ao longo da ROC no holdout",
                               save_path=out[VERSION].plot("equivalent_d_along_roc.png"), show=True)
"""))

cells.append(nbf.v4.new_markdown_cell(r"""## 2.4 *Working Points* do ATLAS (Tight 96 %, Medium 97,5 %, Loose 98,5 %)

Para cada *fold*, o limiar de cada *working point* é o maior limiar que mantém o $P_D$ alvo **na validação do *fold***; o $P_D$ e o $P_{FA}$ são medidos no *holdout*. Os *working points* da CNN1D estão na Seção 3.3, com as previsões por evento.
"""))

cells.append(nbf.v4.new_code_cell(r"""wp = ev.working_point_summary()
wp.to_csv(out[VERSION].evaluation("working_points_detectors.csv"), index=False)
ev.working_points.to_csv(out[VERSION].evaluation("working_points_detectors_per_fold.csv"), index=False)
wp_table = wp.pivot(index="detector", columns="working_point", values="fa_holdout_mean")[list(WORKING_POINTS)] * 100
pd_table = wp.pivot(index="detector", columns="working_point", values="pd_holdout_mean")[list(WORKING_POINTS)] * 100
print("P_FA no holdout [%] (média dos 5 folds):")
display(wp_table.round(2))
print("P_D no holdout [%] (alvo escolhido na validação):")
display(pd_table.round(2))
"""))

cells.append(nbf.v4.new_markdown_cell(r"""## 2.5 Síntese dos Detectores de Referência
"""))

cells.append(nbf.v4.new_code_cell(r"""def sp_of(name):
    return float(ref_summary.set_index("detector").loc[name, "sp_holdout_mean"])

best_linear = {inp: max(["Fisher", "Logística"], key=lambda c: sp_of(f"{c} | {inp}")) for inp in INPUTS}
gain_rows = paired[(paired["reference"] == "CNN1D FP32") & (~paired["detector"].str.startswith("CNN1D"))]
summary_detection = {
    "d_model": d_model,
    "sp_holdout_mean": {r.detector: float(r.sp_holdout_mean) for r in ref_summary.itertuples()},
    "best_linear_per_input": best_linear,
    "nonlinear_gain_sp_pp": {inp: (sp_of("CNN1D FP32") - sp_of(f"{best_linear[inp]} | {inp}")) * 100 for inp in INPUTS},
    "quantization_retention_sp_pp": (sp_of(kkt_label) - sp_of("CNN1D FP32")) * 100,
    "paired_detector_minus_cnn_fp32_pp": {r.detector: {"mean": r.mean * 100, "se": r.se * 100} for r in gain_rows.itertuples()},
    "fisher_sigma0_over_sigma1": gauss_df.groupby("entrada")["sigma0/sigma1"].mean().to_dict(),
    "fa_working_points_pct": wp_table.round(4).to_dict(),
}
with open(out[VERSION].metadata("pes_detection_summary.json"), "w", encoding="utf-8") as f:
    json.dump(summary_detection, f, indent=2, default=float)
print(json.dumps({k: summary_detection[k] for k in ["d_model", "best_linear_per_input", "nonlinear_gain_sp_pp",
                                       "quantization_retention_sp_pp", "fisher_sigma0_over_sigma1"]}, indent=2, default=float))
"""))

# ------------------------------------------------------------------------------ CNN1D generalization
cells.append(nbf.v4.new_markdown_cell(r"""# 3. Generalização da CNN1D Quantizada e Quantificação de Incerteza

## 3.1 Previsões por Evento da CNN1D

O notebook 01 exporta as métricas por *fold*, mas não as saídas de cada modelo para cada evento (os modelos FP32 e 8 bits dos *folds* não são salvos). `src.pes.predictions` refaz a validação cruzada pareada com as mesmas funções (`src.training`), dados `float32`, *folds*, sementes ($42 + k$), número de épocas e configuração de QAT, para FP32, 8 bits uniforme e a alocação KKT confirmada, e guarda as saídas de validação e *holdout* em `evaluation/cnn_predictions.npz` (o notebook só retreina quando os dados ou a alocação mudam).

Cada treino ressemeia Python/NumPy/TensorFlow com determinismo de operações, então na mesma máquina o resultado é reprodutível. Entre máquinas diferentes, os *kernels* oneDNN da CPU arredondam de forma diferente: os FP32 reproduzem o notebook 01 a $\sim 10^{-6}$, e os modelos quantizados, onde um peso perto de uma fronteira de quantização pode mudar de nível, ficam a até $\sim 0{,}1$ p.p. A tabela abaixo mostra a diferença; **todos os números da CNN1D desta seção vêm das previsões reproduzidas**, de forma autoconsistente.
"""))

cells.append(nbf.v4.new_code_cell(r"""d32 = region.split(VERSION, dtype=np.float32)          # entradas exatas do notebook 01
pred_cfg = prediction_config(d32["X_dev"], d32["X_holdout"], opt.w_bits, opt.a_bits, opt.input_bits,
                             opt.qat["learning_rate"], opt.qat.get("max_loss_ratio"), EPOCHS_CV, SEED, len(folds))
pred, from_cache = load_or_reproduce(
    out[VERSION].evaluation("cnn_predictions.npz"), pred_cfg,
    dict(X_dev=d32["X_dev"], y_dev=d32["y_dev"], X_holdout=d32["X_holdout"], folds=folds, w_bits=opt.w_bits,
         a_bits=opt.a_bits, input_bits=opt.input_bits, qat_learning_rate=opt.qat["learning_rate"],
         max_loss_ratio=opt.qat.get("max_loss_ratio"), epochs=EPOCHS_CV, seed=SEED, version=VERSION))
print("Previsões da CNN1D:", "cache" if from_cache else "retreinadas")
repro = reproduction_check(pred, y_dev, y_ho, folds, opt.paired_cv)
repro.to_csv(out[VERSION].evaluation("cnn_reproduction_check.csv"), index=False)
display(repro.assign(**{c: repro[c] * 100 for c in repro.columns if c.startswith(("sp_", "abs_"))}).round(4))
print(f"Maior diferença para o notebook 01: validação {repro['abs_diff_val'].max() * 100:.3f} p.p. | "
      f"holdout {repro['abs_diff_holdout'].max() * 100:.3f} p.p.")

CNN_NAMES = {"fp32": "CNN1D FP32", "u8": "CNN1D 8 bits", "kkt": kkt_label}
LINEAR_REFS = [f"Logística | {V_TAG} nativa", f"Fisher | {V_TAG} nativa", f"Logística | {V_TAG} normalizada sobre 100 anéis"]
SCORES = {name: {"val": pred.val_scores[key], "holdout": pred.holdout_scores[key], "n_macs": opt.cnn_macs, "family": "CNN1D"}
          for key, name in CNN_NAMES.items()}
for name in LINEAR_REFS:
    Xd_ref = ref_detectors[name][0]
    SCORES[name] = {"val": [m.scores(Xd_ref[va]) for m, (_, va) in zip(ev.models[name], folds)],
                    "holdout": ev.holdout_scores[name], "n_macs": ev.models[name][0].n_macs, "family": "Linear"}
THRESHOLDS = {name: bm.operating_thresholds(y_dev, folds, sc["val"], WORKING_POINTS) for name, sc in SCORES.items()}
OPS = ["Joelho"] + list(WORKING_POINTS)
"""))

cells.append(nbf.v4.new_markdown_cell(r"""## 3.2 Incerteza de $P_D$, $P_{FA}$ e SP no *Holdout*

Com o limiar fixado na validação, os eventos aceitos são binomiais: $k_1 \sim \mathcal{B}(N_1, P_D)$ e $k_0 \sim \mathcal{B}(N_0, P_{FA})$, independentes. Para $\hat P = k/N$:

* **CRLB**: $I(P) = N / (P(1-P))$ e $\operatorname{Var}\{\hat P\} = P(1-P)/N = 1/I(P)$; o estimador de máxima verossimilhança atinge o limitante.
* **Método Delta**: $\operatorname{Var}\{\widehat{SP}\} \approx (\partial SP/\partial P_D)^2\operatorname{Var}\{\hat P_D\} + (\partial SP/\partial P_{FA})^2\operatorname{Var}\{\hat P_{FA}\}$, com $\partial \ln SP/\partial u = \frac{1}{4u} + \frac{1}{2(u+v)}$, $u = P_D$, $v = 1 - P_{FA}$.
* **Bayes**: priori de Jeffreys $\text{Beta}(\tfrac12, \tfrac12)$, posteriori $\text{Beta}(k + \tfrac12, N - k + \tfrac12)$; o SP a posteriori sai por Monte Carlo.
* ***Bootstrap*** estratificado com limiar fixo, para checar a linearização do Delta.

Os 5 modelos de *fold* são avaliados nos **mesmos** eventos do *holdout*: a dispersão entre eles mede a variabilidade do modelo (treino e limiar), e o termo binomial mede a amostragem do *holdout*, comum a todos. A média dos *folds* tem erro padrão $\sqrt{\sigma_{\text{amostragem}}^2 + \sigma_{\text{folds}}^2/K}$.
"""))

cells.append(nbf.v4.new_code_cell(r"""N1, N0 = int(np.sum(y_ho == 1)), int(np.sum(y_ho == 0))
crlb = pd.DataFrame([{"working point": wp, "P_D": t, "N1": N1, "sigma_PD (CRLB) [p.p.]": float(unc.binomial_std(t, N1)) * 100}
                     for wp, t in WORKING_POINTS.items()])
print("Desvio-padrão de P_D estimado no holdout (CRLB), N1 =", N1)
display(crlb.round(4))

unc_rows = []
for name, sc in SCORES.items():
    for k, s_ho in enumerate(sc["holdout"], start=1):
        for op in OPS:
            unc_rows.append({"model": name, "family": sc["family"], "fold": k, "operating_point": op,
                             **unc.metric_uncertainty(y_ho, s_ho, THRESHOLDS[name][k - 1][op], seed=k)})
unc_df = pd.DataFrame(unc_rows)
unc_df.to_csv(out[VERSION].evaluation("holdout_uncertainty_per_fold.csv"), index=False)

knee = unc_df[unc_df["operating_point"] == "Joelho"]
comp_rows = []
for name, g in knee.groupby("model", sort=False):
    comp = unc.fold_variance_components(g["sp"], g["sp_std_delta"])
    comp_rows.append({"model": name, "family": SCORES[name]["family"], "n_macs": SCORES[name]["n_macs"], **comp,
                      "sp_std_bayes": g["sp_std_bayes"].mean(), "sp_std_boot": g["sp_std_boot"].mean(),
                      "pd_mean": g["pd"].mean(), "fa_mean": g["fa"].mean()})
sp_unc = pd.DataFrame(comp_rows)
sp_unc.to_csv(out[VERSION].evaluation("holdout_sp_uncertainty_summary.csv"), index=False)
pp = ["sp_mean", "sigma_folds", "sigma_sampling", "se_mean", "sp_std_bayes", "sp_std_boot", "pd_mean", "fa_mean"]
print("SP no joelho (limiar da validação), média dos 5 folds e componentes de incerteza [p.p.]:")
display(sp_unc.assign(**{c: sp_unc[c] * 100 for c in pp}).round(3))
plots.plot_sp_uncertainty(sp_unc, knee, "SP no holdout: amostragem do holdout × variação entre folds",
                          save_path=out[VERSION].plot("holdout_sp_uncertainty.png"), show=True)
"""))

cells.append(nbf.v4.new_markdown_cell(r"""## 3.3 *Working Points* da CNN1D e Posteriori de $P_{FA}$ nas Caudas da ROC

Nos *working points*, o número de jatos aceitos é pequeno (dezenas a centenas em $N_0 = 7.713$), região em que a aproximação normal do Delta é menos confiável. A posteriori de Jeffreys dá intervalos dentro de $[0, 1]$ com cobertura próxima da nominal mesmo com poucas contagens (teste `test_jeffreys_interval_edges_and_tail_coverage`).
"""))

cells.append(nbf.v4.new_code_cell(r"""wp_df = unc_df[unc_df["operating_point"].isin(list(WORKING_POINTS))]
wp_all = (wp_df.groupby(["model", "operating_point"], sort=False)
          .agg(pd_holdout=("pd", "mean"), fa_holdout=("fa", "mean"), fa_std_folds=("fa", "std"),
               fa_ci_low=("fa_ci_low", "mean"), fa_ci_high=("fa_ci_high", "mean"), k0=("k0", "mean")).reset_index())
wp_all.to_csv(out[VERSION].evaluation("working_points_all_models.csv"), index=False)
print("P_FA no holdout [%] por working point (média dos 5 folds; limiar da validação):")
display((wp_all.pivot(index="model", columns="operating_point", values="fa_holdout")[list(WORKING_POINTS)] * 100).round(2))
print("P_D no holdout [%]:")
display((wp_all.pivot(index="model", columns="operating_point", values="pd_holdout")[list(WORKING_POINTS)] * 100).round(2))

wp_fold1 = wp_df[wp_df["fold"] == 1]
show_models = ["CNN1D FP32", kkt_label, f"Logística | {V_TAG} nativa"]
post = {wp: {m: (int(r.k0), int(r.n0)) for m in show_models
             for r in wp_fold1[(wp_fold1["model"] == m) & (wp_fold1["operating_point"] == wp)].itertuples()}
        for wp in WORKING_POINTS}
plots.plot_fa_posteriors({f"{wp} ($P_D$ = {t * 100:g} %)": post[wp] for wp, t in WORKING_POINTS.items()},
                         "Posteriori de Jeffreys de $P_{FA}$ no holdout (fold 1)",
                         save_path=out[VERSION].plot("fa_posteriors_working_points.png"), show=True)
"""))

cells.append(nbf.v4.new_markdown_cell(r"""## 3.4 McNemar e Equivalência: a Quantização Preserva as Decisões?

Para cada *fold* e ponto de operação (joelho e *working points*), cada modelo decide no **seu** limiar de validação, e as decisões de A e B sobre os mesmos eventos do *holdout* formam uma tabela $2\times2$ por classe. O McNemar exato usa só os discordantes: $b$ (aceito só por A) e $c$ (aceito só por B), com $b \sim \mathcal{B}(b + c, \tfrac12)$ sob $H_0$. A correção de Holm cobre a família de testes de cada comparação (5 *folds* × 4 pontos × 2 classes).

Os 5 *folds* usam os mesmos eventos do *holdout*, então seus testes não são independentes e não podem ser combinados diretamente. Os **eventos** são independentes: com $d_i = \frac{1}{K}\sum_k (A_{ik} - B_{ik})$, a diferença de decisão média do evento $i$ nos $K$ modelos, o **teste agregado** usa $\bar d \pm z\,\hat\sigma_d/\sqrt{n}$, que média o ruído de treino e tem mais poder que qualquer *fold* isolado.

Não rejeitar $H_0$ não prova equivalência. Por isso testamos também a **equivalência (TOST, 5 %)**: o IC de 90 % de Agresti-Min da diferença pareada deve caber em $\pm\delta$, onde a margem vem da tolerância da otimização ($\varepsilon_{SP} = 0{,}1$ p.p.) pelo gradiente do SP: $\delta_{FA} = \varepsilon_{SP}/|\partial SP/\partial P_{FA}|$ e $\delta_{PD} = \varepsilon_{SP}/(\partial SP/\partial P_D)$, no ponto de operação do modelo B.

Comparações: **KKT × FP32** (proposta), **KKT × 8 bits** (critério da otimização) e **logística (25 MACs) × CNN1D FP32** (Seção 2).
"""))

cells.append(nbf.v4.new_code_cell(r"""COMPARISONS = [(kkt_label, "CNN1D FP32"), (kkt_label, "CNN1D 8 bits"), (f"Logística | {V_TAG} nativa", "CNN1D FP32")]
eps_sp = float(opt.sp_tolerance or 1e-3)
test_rows = []
for a_name, b_name in COMPARISONS:
    comp_label = f"{a_name} × {b_name}"
    rows = []
    for k in range(1, len(folds) + 1):
        s_a, s_b = SCORES[a_name]["holdout"][k - 1], SCORES[b_name]["holdout"][k - 1]
        for op in OPS:
            t_a, t_b = THRESHOLDS[a_name][k - 1][op], THRESHOLDS[b_name][k - 1][op]
            _, pd_b, fa_b = bm.sp_at_threshold(y_ho, s_b, t_b)
            res = hyp.compare_decisions(y_ho, s_a, t_a, s_b, t_b, hyp.equivalence_margins(pd_b, fa_b, eps_sp))
            res.insert(0, "operating_point", op)
            res.insert(0, "fold", k)
            res.insert(0, "comparison", comp_label)
            rows.append(res)
    comp_df = pd.concat(rows, ignore_index=True)
    comp_df["p_holm"] = hyp.holm(comp_df["p_exact"])
    test_rows.append(comp_df)
tests = pd.concat(test_rows, ignore_index=True)
tests.to_csv(out[VERSION].evaluation("mcnemar_equivalence_tests.csv"), index=False)

verdict = (tests.groupby(["comparison", "operating_point", "class"], sort=False)
           .agg(diff_mean_pp=("diff", lambda v: v.mean() * 100), margin_pp=("margin", lambda v: v.mean() * 100),
                rejeita_H0=("p_holm", lambda v: int((v < 0.05).sum())), equivalente=("equivalent", "sum"),
                discordantes=("n_discordant", "mean")).reset_index())
# Teste agregado nos 5 folds: diferença de decisão média por evento (os eventos são independentes; os folds não)
agg_rows = []
for a_name, b_name in COMPARISONS:
    for op in OPS:
        for label, cls in hyp.CLASS_KEYS.items():
            m = y_ho == label
            acc_a = [SCORES[a_name]["holdout"][k][m] >= THRESHOLDS[a_name][k][op] for k in range(len(folds))]
            acc_b = [SCORES[b_name]["holdout"][k][m] >= THRESHOLDS[b_name][k][op] for k in range(len(folds))]
            margin = float(tests[(tests["comparison"] == f"{a_name} × {b_name}") & (tests["operating_point"] == op)
                                 & (tests["class"] == cls)]["margin"].mean())
            res = hyp.fold_averaged_difference(acc_a, acc_b, margin)
            agg_rows.append({"comparison": f"{a_name} × {b_name}", "operating_point": op, "class": cls,
                             "agg_diff_pp": res["diff"] * 100, "agg_ci_low_pp": res["ci_low"] * 100,
                             "agg_ci_high_pp": res["ci_high"] * 100, "agg_p": res["p_value"],
                             "agg_equivalente": res["equivalent"]})
agg = pd.DataFrame(agg_rows)
for comp_label in agg["comparison"].unique():
    sel = agg["comparison"] == comp_label
    agg.loc[sel, "agg_p_holm"] = hyp.holm(agg.loc[sel, "agg_p"])
verdict = verdict.merge(agg, on=["comparison", "operating_point", "class"])
verdict.to_csv(out[VERSION].evaluation("mcnemar_equivalence_summary.csv"), index=False)
print("Por comparação, ponto e classe: Δ médio (A − B) [p.p.], margem [p.p.], nº de folds (de 5) em que o McNemar "
      "rejeita H0 após Holm e em que a equivalência (TOST) é aceita; e o teste agregado nos 5 folds (Δ, IC 95 %, p após Holm, TOST):")
show = ["comparison", "operating_point", "class", "diff_mean_pp", "margin_pp", "rejeita_H0", "equivalente",
        "agg_diff_pp", "agg_ci_low_pp", "agg_ci_high_pp", "agg_p_holm", "agg_equivalente"]
with pd.option_context("display.max_columns", 20, "display.width", 250):
    display(verdict[show].round(4))

jets = tests[tests["class"] == "jet"]
plots.plot_paired_differences(jets, "Diferença pareada de $P_{FA}$ no holdout (A − B) por ponto de operação e fold",
                              save_path=out[VERSION].plot("paired_fa_differences.png"), show=True)
"""))

# ------------------------------------------------------------------------------ Final summary
cells.append(nbf.v4.new_markdown_cell(r"""# 4. Síntese Final

Tabela consolidada no *holdout* (SP no joelho com limiar da validação; média dos 5 *folds* ± erro padrão total; $P_{FA}$ no *working point* Medium com o intervalo de Jeffreys médio), custo em MACs e, para a CNN1D, LUTs na VU13P do notebook 01 (8 bits: modelo de custo calibrado; KKT: modelo exportado com pesos treinados).
"""))

cells.append(nbf.v4.new_code_cell(r"""medium = wp_all[wp_all["operating_point"] == "Medium"].set_index("model")
knee_eq = knee.groupby("model", sort=False).apply(lambda g: float(np.mean(det.equivalent_d(g["pd"], g["fa"]))))
lut_of = {"CNN1D 8 bits": opt.lut.get("u8"), kkt_label: opt.lut.get("kkt")}
mc_fp32 = verdict[(verdict["comparison"].str.endswith("× CNN1D FP32")) & (verdict["operating_point"] == "Medium") & (verdict["class"] == "jet")]
final_rows = []
for r in sp_unc.itertuples():
    row = {"modelo": r.model, "família": r.family, "MACs": r.n_macs, "LUTs (VU13P)": lut_of.get(r.model),
           "SP holdout [%]": r.sp_mean * 100, "± EP total [p.p.]": r.se_mean * 100,
           "σ amostragem [p.p.]": r.sigma_sampling * 100, "σ folds [p.p.]": r.sigma_folds * 100,
           "P_FA Medium [%]": medium.loc[r.model, "fa_holdout"] * 100,
           "IC Jeffreys P_FA Medium [%]": f"[{medium.loc[r.model, 'fa_ci_low'] * 100:.2f}, {medium.loc[r.model, 'fa_ci_high'] * 100:.2f}]",
           "d_eq joelho": knee_eq[r.model]}
    m = mc_fp32[mc_fp32["comparison"].str.startswith(r.model + " ×")]
    if len(m):
        m = m.iloc[0]
        row["Δ P_FA vs FP32, Medium (agregado) [p.p.]"] = f"{m['agg_diff_pp']:+.2f} [{m['agg_ci_low_pp']:+.2f}, {m['agg_ci_high_pp']:+.2f}]"
        row["p Holm (agregado)"] = m["agg_p_holm"]
        row["equivalente (±δ)"] = "sim" if m["agg_equivalente"] else "não"
    final_rows.append(row)
final = pd.DataFrame(final_rows).sort_values("SP holdout [%]", ascending=False).fillna("—")
final.to_csv(out[VERSION].metadata("pes_final_summary.csv"), index=False)
display(final.round(3))

FINAL_MODELS = ["CNN1D FP32", kkt_label, f"Logística | {V_TAG} nativa", f"Fisher | {V_TAG} nativa"]
FINAL_GRID = np.logspace(np.log10(0.005), np.log10(0.3), 150)
final_roc = {m: (np.mean([bm.roc_at_pfa(y_ho, s, FINAL_GRID) for s in SCORES[m]["holdout"]], axis=0),
                 np.std([bm.roc_at_pfa(y_ho, s, FINAL_GRID) for s in SCORES[m]["holdout"]], axis=0, ddof=1)) for m in FINAL_MODELS}
plots.plot_roc_theory({f"Entrada {V_TAG} nativa ({N_RINGS} anéis)": final_roc}, FINAL_GRID, {}, None,
                      f"ROC no holdout: CNN1D (FP32 e KKT) × detectores lineares de {N_RINGS} MACs (média de 5 folds)",
                      pd_floor=0.9, save_path=out[VERSION].plot("final_roc_cnn_vs_linear.png"), show=True)
final_deq = {m: det.equivalent_d_curve(final_roc[m][0], FINAL_GRID, N1, N0) for m in FINAL_MODELS}
plots.plot_equivalent_d_curves({f"Entrada {V_TAG} nativa ({N_RINGS} anéis)": final_deq}, FINAL_GRID, {}, None, None,
                               "$d$ equivalente ao longo da ROC no holdout",
                               save_path=out[VERSION].plot("final_equivalent_d_cnn_vs_linear.png"), show=True)

def sp_mean(name):
    return float(sp_unc.set_index("model").loc[name, "sp_mean"])

kkt_fp32 = verdict[(verdict["comparison"] == f"{kkt_label} × CNN1D FP32")]
summary_final = {
    "iet": IET,
    "ieta": IETA,
    "version": VERSION,
    "allocation": opt.allocation_label,
    "cnn_reproduction_max_abs_diff_pp": {"val": float(repro["abs_diff_val"].max() * 100), "holdout": float(repro["abs_diff_holdout"].max() * 100)},
    "crlb_sigma_pd_pp": {wp: float(unc.binomial_std(t, N1) * 100) for wp, t in WORKING_POINTS.items()},
    "sp_holdout_pct": {r.model: {"mean": r.sp_mean * 100, "se_total_pp": r.se_mean * 100,
                                 "sigma_sampling_pp": r.sigma_sampling * 100, "sigma_folds_pp": r.sigma_folds * 100}
                       for r in sp_unc.itertuples()},
    "kkt_minus_fp32_sp_pp": (sp_mean(kkt_label) - sp_mean("CNN1D FP32")) * 100,
    f"logistic_{V_TAG}_minus_cnn_fp32_sp_pp": (sp_mean(f"Logística | {V_TAG} nativa") - sp_mean("CNN1D FP32")) * 100,
    "kkt_vs_fp32_tests": kkt_fp32.to_dict(orient="records"),
    "fa_working_points_pct": (wp_all.pivot(index="model", columns="operating_point", values="fa_holdout")[list(WORKING_POINTS)] * 100).round(4).to_dict(),
}
with open(out[VERSION].metadata("pes_final_summary.json"), "w", encoding="utf-8") as f:
    json.dump(summary_final, f, indent=2, default=float, ensure_ascii=False)
print(json.dumps({k: summary_final[k] for k in ["allocation", "cnn_reproduction_max_abs_diff_pp", "crlb_sigma_pd_pp",
                                              "kkt_minus_fp32_sp_pp", f"logistic_{V_TAG}_minus_cnn_fp32_sp_pp"]},
                 indent=2, default=float, ensure_ascii=False))
"""))

nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"},
}

out_path = os.path.join(os.path.dirname(__file__), "..", "notebooks", "03_pes_statistical_analysis.ipynb")
with open(out_path, "w", encoding="utf-8") as f:
    nbf.write(nb, f)
print(f"Notebook written to {os.path.abspath(out_path)}")
