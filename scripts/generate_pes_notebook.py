"""Generates notebooks/03_pes_statistical_analysis.ipynb (PES analyses of the Ringer rings).

Stage 1 (statistical characterization and dimensionality reduction) is implemented; the Fisher /
Neyman-Pearson detector and the uncertainty / McNemar sections will be appended by later phases.
"""

import os

import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []

cells.append(nbf.v4.new_markdown_cell(r"""# Processamento Estatístico de Sinais nos Anéis do Ringer
## Etapa 1: Caracterização Estatística e Redução de Dimensionalidade (`iet=5`, `ieta=0`)

Extensão do projeto de otimização (notebook 01): mesma região, mesmos eventos balanceados, mesma normalização $L_1$ e mesma divisão desenvolvimento/*holdout*, lidas de `src.pes.data`. Os resultados da otimização são apenas **lidos** (`src.pes.artifacts`), e as saídas desta análise ficam em `results/<prefix>/PES_Ringer/iet5/ieta0/v{0,2}/`, separadas das do notebook 01.

**Toda a Etapa 1 usa só o conjunto de desenvolvimento** (80 %), com os mesmos 5 *folds* estratificados do notebook 01. O *holdout* fica reservado para a avaliação final do detector de Neyman-Pearson e da CNN1D quantizada (etapas 2 e 3).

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
"""))

cells.append(nbf.v4.new_code_cell(r"""import json
import os
import sys

repo_root = os.path.abspath(os.path.join(os.getcwd(), ".."))
if not os.path.exists(os.path.join(repo_root, "src")):
    repo_root = os.path.abspath(os.getcwd())
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)

from functools import partial

import numpy as np
import pandas as pd
from IPython.display import display

from src.pes import covariance as cov
from src.pes import descriptive as desc
from src.pes import detection as det
from src.pes import plots
from src.pes import reduction as red
from src.pes.artifacts import load_optimization_artifacts, pes_export_dirs
from src.pes.data import DEFAULT_DATASET_PREFIX, dev_folds, layer_boundaries, load_region, ring_layers, version_indices_in_v0

# ==============================================================================
# PARÂMETROS
# ==============================================================================
DATASET_PREFIX = DEFAULT_DATASET_PREFIX
IET, IETA = 5, 0
SEED = 42
DATA_DIR = os.environ.get("RINGER_DATA_DIR", os.path.join(repo_root, "data"))
RESULTS_DIR = os.environ.get("PES_RESULTS_DIR", os.path.join(repo_root, "results"))

TIKHONOV_ALPHAS = np.logspace(-12, -1, 23)   # regularização relativa: eps = alpha * tr(C) / M
D2_TOLERANCE = 1e-3                          # alpha adotado: maior alpha com d^2 >= (1 - 1e-3) d^2_pinv
KS_V2 = list(range(1, 25))
KS_V0 = [1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30, 40, 50, 60, 80, 99]
LOGISTIC_PCD_MAX_V0 = 30                     # a PCD logística no v0 é sequencial (1 regressão por componente)
N_FIT_RINGS = 6                              # anéis exibidos nos ajustes Gama/Beta

pd.set_option("display.float_format", lambda v: f"{v:.4g}")
out = {v: pes_export_dirs(v, RESULTS_DIR, DATASET_PREFIX, IET, IETA) for v in (0, 2)}
print("Dados:", DATA_DIR)
print("Saídas:", out[2].base_dir, "|", out[0].base_dir)
"""))

# ------------------------------------------------------------------------------ Section 0
cells.append(nbf.v4.new_markdown_cell(r"""## 0. Dados e Contrato com a Otimização

`load_region` repete a ingestão do notebook 01: colunas `trig_L2_cl_ring_*` em ordem numérica, os primeiros $n_s = \min(N_e, N_j)$ eventos de cada classe e a divisão estratificada 80/20 com `random_state=42`, sorteada sobre os índices dos eventos (a mesma para `v0` e `v2`). As estatísticas usam a visão em `float64`: com $\sum_i x_i = 1$ em dupla precisão, o autovalor nulo da covariância aparece como zero numérico ($\sim 10^{-18}$), e não como o ruído de arredondamento do `float32`.

A alocação de bits é lida de `kkt_allocation_results.json` (`cv_confirmation.w_bits`): é a alocação confirmada pela validação cruzada pareada, e é ela que as etapas 2 e 3 comparam com o FP32 e o 8 bits uniforme.
"""))

cells.append(nbf.v4.new_code_cell(r"""region = load_region(DATA_DIR, DATASET_PREFIX, IET, IETA, seed=SEED)
summary = region.summary()
expected = {"n_events": 77126, "n_holdout": 15426, "n_holdout_electrons": 7713}
display(pd.DataFrame([summary]))
for key, value in expected.items():
    status = "ok" if summary[key] == value else f"DIFERENTE (esperado {value})"
    print(f"{key}: {summary[key]:,} -> {status}")

opt = load_optimization_artifacts(version=2, dataset_prefix=DATASET_PREFIX, iet=IET, ieta=IETA)
print(f"\nAlocação confirmada na CV pareada: w = {opt.allocation_label} bits {opt.w_bits} | "
      f"ativações {opt.a_bits} | entrada {opt.input_bits} bits | confirmada: {opt.cv_confirmed}")
display(opt.paired_cv)

data = {v: region.split(v) for v in (0, 2)}
layers = {v: ring_layers(v) for v in (0, 2)}
bounds = {v: layer_boundaries(v) for v in (0, 2)}
y_dev = data[2]["y_dev"]
folds = dev_folds(y_dev, seed=SEED)

census = {f"v{v}": desc.event_sum_census(data[v]["X_dev"]) for v in (0, 2)}
display(pd.DataFrame(census).T)

with open(out[2].metadata("region_and_contract.json"), "w", encoding="utf-8") as f:
    json.dump({"summary": summary, "event_sum_census": census, "allocation": opt.w_bits,
               "activation_bits": opt.a_bits, "input_bits": opt.input_bits, "seed": SEED}, f, indent=2)
"""))

# ------------------------------------------------------------------------------ Section 1.1
cells.append(nbf.v4.new_markdown_cell(r"""## 1.1 Momentos por Anel e Massa em Zero

Para cada anel $i$ e classe ($\mathcal{H}_1$: elétrons, $\mathcal{H}_0$: jatos): média $\hat\mu_i$, variância $\hat\sigma_i^2$ ($n-1$), assimetria e curtose em excesso (estimadores corrigidos de viés), e as frações de eventos com $x_i = 0$ e $x_i < 0$. A fração $\pi_{0,i} = P(x_i \le 0)$ é a massa pontual do modelo *hurdle* da Seção 1.2: a Gama só tem suporte em $x > 0$, então os zeros (anéis vazios) e os negativos (ruído das células) ficam fora dela.
"""))

cells.append(nbf.v4.new_code_cell(r"""moments = {v: desc.ring_moments(data[v]["X_dev"], y_dev, layers[v]) for v in (0, 2)}
for v in (0, 2):
    moments[v].to_csv(out[v].metadata("ring_moments.csv"), index=False)

nonpos = moments[2].pivot(index=["ring", "layer"], columns="class", values="frac_nonpositive")
print("Fração de eventos com x <= 0 por anel (v2):")
display(nonpos.T)
print(f"Anéis da v2 com valores negativos: "
      f"{sorted(moments[2].loc[moments[2]['frac_negative'] > 0, 'ring'].unique().tolist())}")

plots.plot_event_census(moments[2], bounds[2], "Massa em zero e valores negativos por anel - v2 (25 anéis)",
                        save_path=out[2].plot("ring_census_v2.png"), show=True)
plots.plot_ring_moments(moments[2], bounds[2], "Momentos amostrais por anel - v2 (25 anéis)",
                        save_path=out[2].plot("ring_moments_v2.png"), show=True)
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

cells.append(nbf.v4.new_code_cell(r"""fits = desc.fit_ring_distributions(data[2]["X_dev"], y_dev, layers[2])
fits.to_csv(out[2].metadata("ring_distribution_fits.csv"), index=False)

cols = ["ring", "layer", "class", "pi0", "gamma_k_mom", "gamma_k_mle", "gamma_theta_mle", "gamma_ks",
        "beta_a_mle", "beta_b_mle", "beta_ks", "best_family"]
display(fits[cols])
print("Família de menor AIC por classe:")
display(fits.groupby(["class", "best_family"]).size().unstack(fill_value=0))

disc_v2 = desc.ring_discrimination(data[2]["X_dev"], y_dev, layers[2])
top_rings = disc_v2.sort_values("gini", ascending=False)["ring"].head(N_FIT_RINGS).tolist()
names = [f"anel {r} ({layers[2][r]})" for r in top_rings]
plots.plot_ring_fits(data[2]["X_dev"], y_dev, fits, top_rings, names,
                     "Parte positiva dos anéis mais discriminantes da v2: Gama e Beta (MV)",
                     save_path=out[2].plot("ring_gamma_beta_fits_v2.png"), show=True)
"""))

# ------------------------------------------------------------------------------ Section 1.3
cells.append(nbf.v4.new_markdown_cell(r"""## 1.3 Dependência Linear entre Anéis: Matrizes de Correlação

Correlação de Pearson por classe. A restrição $\sum_i x_i = 1$ força correlações negativas: o anel que concentra a energia "rouba" dos demais.
"""))

cells.append(nbf.v4.new_code_cell(r"""corr = {}
for v in (2, 0):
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
for v in (2, 0):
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
cond_df.to_csv(out[2].metadata("covariance_conditioning.csv"), index=False)
display(cond_df)
ALPHA = alpha_chosen
"""))

# ------------------------------------------------------------------------------ Section 1.5
cells.append(nbf.v4.new_markdown_cell(r"""## 1.5 Poder de Discriminação de Cada Anel (100 anéis) e o Fatiamento `v2`

A `v2` mantém os primeiros $1/4$ dos anéis de cada camada (os mais internos). Medimos a separação univariada de cada um dos 100 anéis — $|2\,\mathrm{AUC} - 1|$, razão de Fisher $(\mu_e - \mu_j)^2/(\sigma_e^2 + \sigma_j^2)$ e distância KS — e verificamos onde caem os anéis mantidos.
"""))

cells.append(nbf.v4.new_code_cell(r"""v2_idx = version_indices_in_v0(2)
disc_v0 = desc.ring_discrimination(data[0]["X_dev"], y_dev, layers[0])
disc_v0["kept_in_v2"] = disc_v0["ring"].isin(v2_idx)
disc_v0.to_csv(out[0].metadata("ring_discrimination_v0.csv"), index=False)
disc_v2.to_csv(out[2].metadata("ring_discrimination_v2.csv"), index=False)

top25 = disc_v0.nsmallest(25, "rank_gini")
print(f"Dos 25 anéis mais discriminantes do v0 (|2 AUC - 1|), {int(top25['kept_in_v2'].sum())} estão na v2.")
display(top25[["ring", "layer", "gini", "fisher_ratio", "ks", "kept_in_v2"]])
plots.plot_ring_discrimination(disc_v0, v2_idx, bounds[0], "Discriminação univariada dos 100 anéis (v0) e anéis mantidos na v2",
                               save_path=out[0].plot("ring_discrimination_v0.png"), show=True)
"""))

# ------------------------------------------------------------------------------ Section 1.6
cells.append(nbf.v4.new_markdown_cell(r"""## 1.6 PCA × PCD: Separação em Função do Número de Componentes

* **PCA**: autovetores de $\mathbf{C}$ total, em ordem de variância; não usa os rótulos.
* **PCD (Fisher, Foley-Sammon)**: a componente $k$ maximiza $J(\mathbf{w}) = (\mathbf{w}^\top\Delta\mathbf{s})^2 / \mathbf{w}^\top\mathbf{S}_w\mathbf{w}$ ortogonal às anteriores, em forma fechada; $\mathbf{w}_1$ é a direção de Fisher.
* **PCD (logística)**: deflação com uma regressão logística por componente, versão linear da PCD neural do Ringer (um neurônio sigmoide por etapa).

Para cada $k$, um discriminante de Fisher é ajustado nas $k$ componentes do treino de cada *fold* e avaliado na validação do *fold* (limiar do SP escolhido no treino). As projeções também são ajustadas só no treino do *fold*.
"""))

cells.append(nbf.v4.new_code_cell(r"""curves, summaries = {}, {}
for v, ks, logistic_max in [(2, KS_V2, None), (0, KS_V0, LOGISTIC_PCD_MAX_V0)]:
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
                  for v in (0, 2)])
full_sp = full.groupby("representation")["sp_eval"].mean()
panel_name = {2: "v2 (25 anéis)", 0: "v0 (100 anéis)"}
panels = {panel_name[v]: summaries[v] for v in (2, 0)}
reference = {panel_name[v]: full_sp[f"v{v}"] for v in (2, 0)}
plots.plot_reduction_curves(summaries[2], panels, "Fisher sobre as k primeiras componentes: PCA × PCD (5 folds)",
                            reference=reference, save_path=out[2].plot("reduction_sp_vs_k.png"), show=True)
plots.plot_reduction_curves(summaries[2], panels, "Fisher sobre as k primeiras componentes: deflexão d² na validação",
                            metric="d2_eval", ylabel="Deflexão $d^2$ na validação", scale=1.0,
                            save_path=out[2].plot("reduction_d2_vs_k.png"), show=True)

for v in (2, 0):
    s = summaries[v]
    for method, d in s.groupby("method", sort=False):
        target = 0.99 * reference[panel_name[v]]
        reach = d[d["sp_eval_mean"] >= target]["k"]
        print(f"v{v} | {method:16s}: SP(k=1) = {d.iloc[0]['sp_eval_mean']*100:.2f}% | "
              f"menor k com 99% do SP de todos os anéis: {int(reach.min()) if len(reach) else '—'}")

pca2, pcd2 = red.fit_pca(data[2]["X_dev"]), red.fit_pcd_fisher(data[2]["X_dev"], y_dev, alpha=ALPHA[2])
plots.plot_component_scores({"PCA (v2)": pca2.score, "PCD Fisher (v2)": pcd2.score},
                            {"PCA (v2)": pca2.score_name, "PCD Fisher (v2)": pcd2.score_name},
                            "O que cada método maximiza", save_path=out[2].plot("component_scores_v2.png"), show=True)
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

cells.append(nbf.v4.new_code_cell(r"""X0_v2 = data[0]["X_dev"][:, v2_idx]
frac_kept = X0_v2.sum(axis=1, keepdims=True)
print(f"Fração da energia (100 anéis) nos 25 anéis da v2: elétrons {frac_kept[y_dev == 1].mean():.3f} ± {frac_kept[y_dev == 1].std():.3f} | "
      f"jatos {frac_kept[y_dev == 0].mean():.3f} ± {frac_kept[y_dev == 0].std():.3f}")

reps = {
    "v0 completo (100)": (data[0]["X_dev"], None, None),
    "v2 nativo (25)": (data[2]["X_dev"], None, None),
    "v0 fatiado como v2 (25, sem renormalizar)": (X0_v2, None, None),
    "v2 nativo + fração mantida (26)": (np.hstack([data[2]["X_dev"], frac_kept]), None, None),
    "PCA-25 do v0": (data[0]["X_dev"], red.fit_pca, 25),
    "PCD-25 (Fisher) do v0": (data[0]["X_dev"], partial(red.fit_pcd_fisher, alpha=ALPHA[0]), 25),
}
rep_df = red.evaluate_representations(reps, y_dev, folds, alpha=ALPHA[0], classifiers=("Fisher", "Logística"))
rep_summary = red.summarize_folds(rep_df, ["representation", "classifier"], metrics=("sp_eval", "auc_eval", "d2_eval", "d2_train"))
rep_df.to_csv(out[0].metadata("representations_25d_folds.csv"), index=False)
rep_summary.to_csv(out[0].metadata("representations_25d_summary.csv"), index=False)

cnn_sp = opt.paired_cv[["sp_val_fp32", "sp_val_u8", "sp_val_kkt"]].agg(["mean", "std"])
print("CNN1D do notebook 01 (mesmos folds, joelho na própria validação) [%]:")
display((cnn_sp * 100).round(2))
display(rep_summary.pivot(index="representation", columns="classifier", values="sp_eval_mean").mul(100).round(2))
plots.plot_representation_comparison(
    rep_summary, "Detectores lineares em representações dos anéis (5 folds)",
    references={"CNN1D FP32": float(cnn_sp.loc["mean", "sp_val_fp32"])},
    save_path=out[0].plot("representations_25d.png"), show=True)
"""))

# ------------------------------------------------------------------------------ Summary
cells.append(nbf.v4.new_markdown_cell(r"""## Síntese da Etapa 1
"""))

cells.append(nbf.v4.new_code_cell(r"""best = fits.groupby(["class", "best_family"]).size().unstack(fill_value=0).to_dict()
stage1 = {
    "event_sum_census": census,
    "rings_with_negative_values_v2": sorted(moments[2].loc[moments[2]["frac_negative"] > 0, "ring"].unique().tolist()),
    "best_family_counts": best,
    "covariance": cond_df.to_dict(orient="records"),
    "tikhonov_alpha": ALPHA,
    "d2_pinv": {f"v{v}": float(sweeps[v]["d2_pinv"].iloc[0]) for v in (0, 2)},
    "top25_v0_rings_kept_in_v2": int(top25["kept_in_v2"].sum()),
    "fisher_sp_all_rings": {k: float(v) for k, v in full_sp.items()},
    "energy_fraction_in_v2_rings": {"electron": float(frac_kept[y_dev == 1].mean()), "jet": float(frac_kept[y_dev == 0].mean())},
    "cnn_sp_val_same_folds": {k: float(v) for k, v in cnn_sp.loc["mean"].items()},
    "representations_25d": rep_summary.to_dict(orient="records"),
}
with open(out[2].metadata("pes_stage1_summary.json"), "w", encoding="utf-8") as f:
    json.dump(stage1, f, indent=2, default=float)
print(json.dumps({k: stage1[k] for k in ["tikhonov_alpha", "d2_pinv", "top25_v0_rings_kept_in_v2", "fisher_sp_all_rings",
                                    "energy_fraction_in_v2_rings", "cnn_sp_val_same_folds"]},
                 indent=2, default=float))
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
