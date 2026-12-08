# Otimização de CNN1D Quantizada e Análise Estatística para o ATLAS L0 Ringer

Projeto de **alocação heterogênea de bits por camada** e **validação estatística** de uma rede neural convolucional unidimensional (CNN1D) compacta aplicada à discriminação elétron $\times$ jato com os anéis concêntricos de calorimetria do algoritmo **Neural Ringer** no primeiro nível de *trigger* (L0 / *Global Trigger*) do experimento **ATLAS (HL-LHC)**, visando embarque na FPGA **AMD/Xilinx Virtex UltraScale+ VU13P** (`xcvu13p-flga2577-2-e`, 240 MHz).

**Autores:** Felipe Freire & Isaac Araujo — PPGEE / Grupo ATLAS-UFBA.

---

## 1. O que este projeto faz

O repositório reúne duas frentes integradas sobre os mesmos dados, mesma partição estratificada (80% desenvolvimento / 20% *holdout*), mesmos 5 *folds* e mesmas sementes (`42 + fold`):

1. **Otimização de quantização (Lagrange/KKT em dois níveis + QAT):**
   - **Problema:** minimizar o uso de LUTs da FPGA VU13P alocando larguras de bits inteiras $\mathbf{w} = (w_1, w_2, w_3) \in \{2, \dots, 8\}^3$ para os pesos das três camadas (`conv1d_1`, `dense_1`, `output_dense`), com entrada em `ufixed<8,0>` e ativações ReLU em `ufixed<8,2>`, preservando o **Índice Soma-Produto ($SP$)** dentro de uma tolerância $\varepsilon_{SP} = 0{,}1\text{ p.p.}$ em relação à referência de 8 bits uniforme (`8-8-8`), sob teto por instância de $\alpha = 1\%$ (`v2`) ou $\alpha = 2\%$ (`v1`) dos recursos do chip.
   - **Nível interno (subproblema convexo):** aproxima a perda de quantização pelo substituto de 2ª ordem $\Omega(\mathbf{w}) = \sum_l c_l 4^{-w_l}$ — com $\operatorname{Tr}(\mathbf{H}_{ll})$ estimado via sondas de Hutchinson (32 vetores de Rademacher por camada sobre os *kernels*) e faixa $\kappa_l = 2^{I_l+1}$ ajustada aos pesos FP32 —, constrói o **envelope convexo inferior linear por partes** $\hat{r}_{jl}(w)$ de um modelo estrutural de custo calibrado, resolve o dual Lagrangiano via **condições KKT** (*water-filling* por partes + ascensão dual multiplicativa escalada) e projeta para inteiros viáveis com certificado de dualidade fraca ($\Omega(\mathbf{w}_{\text{int}}) - q(\boldsymbol{\mu}^*) \ge 0$).
   - **Nível externo (laço com treino):** executa **bisseção geométrica em $\log B_{\text{LUT}}$** ($T_{\max} = 8$, parada quando $B_{\text{hi}}/B_{\text{lo}} < 1{,}03$), treinando cada candidato com *Quantization-Aware Training* (QAT, *warm-start* FP32, `QKeras`, *checkpoint* de maior $SP$ com `val_loss <= 1,2 * min_val_loss`), seguida de **confirmação em validação cruzada pareada (5 *folds*)**. Se nenhum candidato misto atingir $\bar{d} \ge -\varepsilon_{SP}$, aplica-se *fallback* para `8-8-8`.

2. **Processamento Estatístico de Sinais (PES):**
   - Caracterização dos anéis no simplex ($\sum_i x_i = 1$), massa em zero via modelo *hurdle* (Gama vs. Beta por AIC), covariância singular ($\mathbf{C}\mathbf{1} = \mathbf{0}$) e regularização de Tikhonov.
   - Redução de dimensionalidade comparando PCA e PCD (Foley-Sammon e deflação logística), além da análise da fração de energia retida $f$ perdida na renormalização `v0 -> v1/v2`.
   - Detectores de referência no *holdout* (Neyman-Pearson / Fisher, Regressão Logística e QDA) sob o mesmo protocolo de limiar na validação.
   - Quantificação de incerteza (CRLB, Método Delta, posteriori Beta de Jeffreys, *bootstrap* estratificado e decomposição $\sigma_{\text{amostragem}}$ vs. $\sigma_{\text{folds}}$) e **testes pareados de McNemar (correção de Holm) e equivalência TOST (Agresti-Min)** com margem $\delta = \varepsilon_{SP} / |\partial SP / \partial P|$ herdada da otimização.

### Topologias Ringer e arquitetura CNN1D

Arquitetura base: `Conv1D(8 filtros, kernel=3, padding="same") -> ReLU -> MaxPool1D(2) -> Flatten -> Dense(8) -> ReLU -> Dense(1) -> Sigmoid`.

| Versão | Anéis | Distribuição (PS / EM1 / EM2 / EM3 / HAD1–3) | Parâmetros | MACs | Teto padrão ($\alpha$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `v0` | 100 | 8 / 64 / 8 / 8 / 4+4+4 | — | — | Referência PES |
| `v1` | 50 | 4 / 32 / 4 / 4 / 2+2+2 | 1.649 | 2.808 | 2% da VU13P |
| `v2` | 25 | 2 / 16 / 2 / 2 / 1+1+1 | 817 | 1.376 | 1% da VU13P |

---

## 2. Modelo de custo de hardware e calibração externa

Em síntese totalmente paralela (`io_parallel`, estratégia `Latency`, `ReuseFactor = 1`, `ParallelizationFactor` da `Conv1D` igual à largura de saída), os pesos treinados viram constantes embutidas em lógica combinacional, de modo que o custo em FPGA depende dos dígitos não nulos na **representação canônica com sinal (CSD)**, e não apenas de MACs/BOPs:

- Pesos nulos não consomem lógica e potências de 2 viram deslocamentos de fios;
- Multiplicações constantes somam `adder_bits` (árvores de somadores CSD ponderadas pela largura efetiva do acumulador) e `relu_bits` (lógica pós-acumulador quando há ReLU);
- `DSP48E2` só é inferido quando $\max(w_l, a_{\text{in},l}) > 10$ e $\operatorname{csd}(k) \ge 3$ (portanto, `0 DSP` na busca `2..8` bits), e a única memória é `1 RAMB18` para a tabela da sigmoide.

Os coeficientes $(\beta_{\text{LUT}}, \gamma_{\text{LUT}})$ e $(\beta_{\text{FF}}, \delta_{\text{FF}}, \gamma_{\text{FF}})$ são ajustados por mínimos quadrados sobre **medições de utilização pós-rota obtidas externamente** com o fluxo `QKeras -> hls4ml (backend Vitis) -> Vitis HLS -> Vivado (síntese + place & route out-of-context)` na VU13P a 240 MHz. A pior subestimação *leave-one-out* (excluindo pontos de alta alavancagem $h_{ii} \ge 0{,}9$) define a margem de segurança $m_j$ aplicada ao orçamento:

$$B_j = \frac{\alpha \, B_j^{\text{chip}}}{1 + m_j}$$

Os arquivos de calibração incluídos em `src/calibration/` são:
- **`vu13p_hls4ml_synthesis.json` (`v2`, 25 anéis, padrão):** 7 pontos no domínio (`PF = 25`) + 1 ponto de referência fora de domínio (`PF = 1`).
- **`vu13p_v1_hls4ml_synthesis.json` (`v1`, 50 anéis):** 4 pontos pós-rota no domínio (`PF = 50`), usados automaticamente quando `RINGER_VERSION=1` (metodologia de recalibração em duas rodadas: extrapolação inicial `v2 -> v1`, síntese externa, refit dedicado em `v1` e reexecução com validação externa fora da amostra).

> **Observação sobre `v1`:** com apenas 4 pontos e 0 pontos com `DSP > 0` na calibração dedicada da `v1` (e o ponto `8-8-8` com alavancagem $h_{ii} \approx 0{,}98$), a margem LOO de LUT ($m_{\text{LUT}} \approx 2{,}0\%$) é naturalmente mais estreita que a da `v2` ($14{,}9\%$). Para reproduzir a Rodada 1 (extrapolação usando a calibração da `v2`), basta definir `RINGER_CALIBRATION_PATH=src/calibration/vu13p_hls4ml_synthesis.json`.

---

## 3. Base de dados

Os arquivos HDF5 (simulações Monte Carlo **MC21** a $\sqrt{s} = 13{,}6\text{ TeV}$ de elétrons $Z \to ee$ e jatos `JF17`) estão disponíveis publicamente no Google Drive:

- **Download dos dados:** <https://drive.google.com/drive/folders/1khV60Vyu42GYBNuUSBWmtCju92OmNIoN>

Coloque os arquivos no diretório `data/` (ou em qualquer pasta apontada por `RINGER_DATA_DIR`), seguindo o padrão de nomes esperado pelo pipeline:

```text
<RINGER_DATA_DIR>/mc21_13p6TeV.Zee.JF17.2sigma.5M.et<IET>_eta<IETA>.h5
```

Cada arquivo contém a chave HDF5 `data`, as 100 colunas de anéis `trig_L2_cl_ring_0` ... `trig_L2_cl_ring_99` e o rótulo binário `target` (`1` = elétron, `0` = jato). O fatiamento (`v1`/`v2`) é aplicado **antes** da normalização $\hat{x}_i = x_i / |\sum_m x_m|$, balanceando as classes pelos primeiros $n_s = \min(N_e, N_j)$ eventos.

Regiões analisadas em `iet=5` ($E_T \in [30, 40]\text{ GeV}$):
- `ieta=0`: Barril Central ($0{,}00 \le |\eta| < 0{,}80$) — 77.126 eventos balanceados
- `ieta=1`: Barril Estendido ($0{,}80 \le |\eta| < 1{,}37$) — 59.254 eventos balanceados
- `ieta=2`: *Crack* ($1{,}37 \le |\eta| < 1{,}54$) — 16.120 eventos balanceados
- `ieta=3`: Endcap Interno ($1{,}54 \le |\eta| < 2{,}37$) — 73.740 eventos balanceados
- `ieta=4`: Endcap Externo ($2{,}37 \le |\eta| < 2{,}50$) — 6.986 eventos balanceados

---

## 4. Estrutura do repositório

```text
cnn-optimization/
├── src/                                   # Código-fonte modular
│   ├── calibration/                       # Pontos de síntese pós-rota (obtidos externamente)
│   │   ├── vu13p_hls4ml_synthesis.json    # Calibração v2 (25 anéis, PF=25)
│   │   └── vu13p_v1_hls4ml_synthesis.json # Calibração v1 (50 anéis, PF=50)
│   ├── pes/                               # Módulo de Processamento Estatístico de Sinais
│   │   ├── data.py                        # Ingestão HDF5, split 80/20 e folds idênticos ao NB01
│   │   ├── artifacts.py                   # Leitura dos artefatos de otimização (contrato NB01 -> NB03)
│   │   ├── descriptive.py                 # Momentos, censo de zeros e ajustes hurdle Gama/Beta
│   │   ├── covariance.py                  # Covariância singular no simplex e condicionamento
│   │   ├── reduction.py                   # PCA, PCD (Foley-Sammon e logística) e representações
│   │   ├── detection.py                   # Detectores Fisher (NP), Logística e QDA + d_eq
│   │   ├── benchmark.py                   # Avaliação pareada no holdout e working points ATLAS
│   │   ├── predictions.py                 # Reprodução/cache por evento da CNN1D (cnn_predictions.npz)
│   │   ├── uncertainty.py                 # CRLB, Método Delta, Jeffreys, bootstrap e variância
│   │   ├── hypothesis.py                  # McNemar exato, correção de Holm e equivalência TOST
│   │   ├── sp.py                          # Índice SP e working points (Tight/Medium/Loose)
│   │   └── plots.py                       # Figuras estatísticas do PES
│   ├── device.py                          # Seleção automática GPU CUDA / CPU
│   ├── models.py                          # CNN1D FP32, QCNN1D (QKeras) e cálculo de I_l
│   ├── metrics.py                         # Fatiamento v0/v1/v2, norm1, índice SP e SPCallback
│   ├── hardware.py                        # Modelo CSD calibrado, QTools e orçamento VU13P
│   ├── kkt_allocator.py                   # Hutchinson Tr(H), envelope convexo, KKT e dual ascent
│   ├── training.py                        # Treino FP32/QAT, avaliação e diferença pareada
│   ├── exporter.py                        # Exportador hierárquico no padrão Jubiaba
│   └── visualization.py                   # Gráficos de otimização, KKT, ROC e VU13P
├── notebooks/
│   ├── 01_quantized_cnn1d_optimization.ipynb  # Pipeline principal: QKeras -> SP/VU13P -> KKT + CV
│   ├── 02_results_and_visualizations.ipynb    # Consolidação visual e auditoria de resultados
│   └── 03_pes_statistical_analysis.ipynb      # Análise estatística completa (PES)
├── scripts/
│   ├── generate_notebook.py               # Gera notebooks/01_quantized_cnn1d_optimization.ipynb
│   ├── generate_results_notebook.py       # Gera notebooks/02_results_and_visualizations.ipynb
│   ├── generate_pes_notebook.py           # Gera notebooks/03_pes_statistical_analysis.ipynb
│   └── generate_presentation_figures.py   # Consolida figuras de v1 (painel KKT e multi-ieta)
├── tests/                                 # Suíte de testes unitários (pytest)
├── docs/                                  # Documentação teórica e metodológica detalhada
│   ├── theory_and_formulation.md          # Formulação matemática completa (KKT, dualidade, SP)
│   ├── training_kkt_and_hardware_estimation.md  # Detalhes de QAT, Hutchinson e custo CSD
│   ├── pes_theory_and_methods.md          # Teoria de PES (simplex, PCD, NP, CRLB, TOST)
│   └── export_and_visualization_guide.md  # Contrato de artefatos e gráficos Jubiaba
├── results/                               # Artefatos exportados (árvore Jubiaba) e apresentação
│   ├── mc21_13p6TeV.Zee.JF17.2sigma.5M/
│   │   ├── QCNN1D_KKT/iet5/ieta{0..4}/v{1,2}/
│   │   └── PES_Ringer/iet5/ieta{0..4}/v{0,1,2}/
│   └── presentation/                      # Slides Beamer de referência e figuras
├── refs/                                  # Referências bibliográficas de apoio
├── conftest.py                            # Configuração do pytest
└── Notas.md                               # Diário técnico e anotações de experimentos
```

### Layout de saída (padrão Jubiaba)

Cada execução de região salva os resultados em:

```text
<export_dir>/<dataset_prefix>/<QCNN1D_KKT|PES_Ringer>/iet<IET>/ieta<IETA>/v<VERSION>/
├── saved_models/   # best_model.keras, model_v*_f*_r1.keras, best_model.onnx (fallback JSON sem tf2onnx)
├── metadata/       # kkt_allocation_results.json, reproducibility_metadata.json, CSVs de CV e hardware
├── evaluation/     # holdout_test_set.npz, holdout_predictions.npz, CSVs de resumo e workpoints
├── history/        # history.json, training_history.csv
└── plots/          # Figuras PNG da região
```

---

## 5. Instalação e ambiente

O projeto foi validado em **Python 3.11 / 3.12** (o TensorFlow 2.20 ainda não disponibiliza *wheels* para Python 3.14) com `QKeras 0.9.0`, que requer Keras legado (`TF_USE_LEGACY_KERAS=1`).

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install \
  tensorflow==2.20.0 tf_keras==2.20.1 qkeras==0.9.0 \
  numpy scipy pandas tables scikit-learn matplotlib \
  nbformat ipython jupyter pytest
```

> O módulo `src/device.py` seleciona GPU CUDA automaticamente caso esteja funcional; caso contrário, executa em CPU sem necessidade de alterações. A exportação ONNX via `tf2onnx` é opcional (sem ela, `src/exporter.py` grava um JSON de metadados em `best_model.onnx`).

---

## 6. Como executar

### Variáveis de ambiente suportadas

| Variável | Padrão | Descrição |
| :--- | :--- | :--- |
| `TF_USE_LEGACY_KERAS` | `1` | Obrigatório para compatibilidade entre `tensorflow 2.20` e `qkeras 0.9`. |
| `RINGER_DATA_DIR` | `./data` | Pasta contendo os arquivos `.h5` do dataset. |
| `RINGER_IET` | `5` | Índice da faixa de $E_T$. |
| `RINGER_IETA` | `0` | Índice da região de $|\eta|$ (`0..4`). |
| `RINGER_VERSION` | `2` | Topologia: `0` (100 anéis), `1` (50 anéis) ou `2` (25 anéis). |
| `RINGER_VU13P_FRACTION` | `0.01` | Fração $\alpha$ do chip VU13P (`0.01` para `v2`, `0.02` para `v1`). |
| `RINGER_EXPORT_DIR` | `./results` | Diretório raiz de saída do notebook 01 (útil para testes isolados). |
| `RINGER_CALIBRATION_PATH` | automático | Sobrescreve o JSON de calibração (`v1` usa `vu13p_v1_hls4ml_synthesis.json`; demais usam `vu13p_hls4ml_synthesis.json`). |
| `PES_RESULTS_DIR` | `./results` | Diretório raiz de saída do notebook 03 (PES). |

### 6.1 Otimização KKT (`notebook 01`)

**Exemplo — `v2` (25 anéis, teto de 1%, `ieta=0`):**
```bash
export TF_USE_LEGACY_KERAS=1
export RINGER_DATA_DIR=/caminho/para/mc21_13p6TeV.Zee.JF17.2sigma
RINGER_IET=5 RINGER_IETA=0 RINGER_VERSION=2 RINGER_VU13P_FRACTION=0.01 \
  jupyter nbconvert --to notebook --execute --inplace \
  notebooks/01_quantized_cnn1d_optimization.ipynb
```

**Exemplo — `v1` (50 anéis, teto de 2%, todas as regiões `ieta=0..4`):**
```bash
export TF_USE_LEGACY_KERAS=1
export RINGER_DATA_DIR=/caminho/para/mc21_13p6TeV.Zee.JF17.2sigma
for eta in 0 1 2 3 4; do
  RINGER_IET=5 RINGER_IETA=$eta RINGER_VERSION=1 RINGER_VU13P_FRACTION=0.02 \
    jupyter nbconvert --to notebook --execute --inplace \
    notebooks/01_quantized_cnn1d_optimization.ipynb
done
```

Para abrir interativamente no Jupyter Lab/Notebook, basta exportar as mesmas variáveis antes de executar `jupyter lab`.

### 6.2 Análise estatística PES (`notebook 03`)

Execute **após** o notebook 01 da respectiva região/versão (pois o PES lê a alocação confirmada em `results/.../QCNN1D_KKT/.../metadata/kkt_allocation_results.json`):

```bash
export TF_USE_LEGACY_KERAS=1
export RINGER_DATA_DIR=/caminho/para/mc21_13p6TeV.Zee.JF17.2sigma
RINGER_IET=5 RINGER_IETA=0 RINGER_VERSION=1 \
  jupyter nbconvert --to notebook --execute --inplace \
  notebooks/03_pes_statistical_analysis.ipynb
```

> As previsões por evento da CNN1D ficam em cache em `evaluation/cnn_predictions.npz` e são retreinadas automaticamente sempre que a alocação ou os dados mudam. Para forçar reprodução limpa na máquina atual, remova esse `.npz` antes de executar.

### 6.3 Consolidação de gráficos e regeneração de notebooks

Os arquivos `.ipynb` são gerados a partir de scripts Python versionados em `scripts/`. Sempre que alterar a lógica de um notebook, edite o script correspondente e regenere:

```bash
python scripts/generate_notebook.py           # atualiza notebooks/01_quantized_cnn1d_optimization.ipynb
python scripts/generate_results_notebook.py   # atualiza notebooks/02_results_and_visualizations.ipynb
python scripts/generate_pes_notebook.py       # atualiza notebooks/03_pes_statistical_analysis.ipynb
```

Para gerar as figuras consolidadas da `v1` (`sp_constrained_optimization_v1.png`, `v1_multi_ieta_summary.png` e cópias de `ieta=0`):

```bash
python scripts/generate_presentation_figures.py
```

*(O script grava em `presentation/figs/`; as figuras versionadas da apresentação ficam em `results/presentation/figs/`.)*

### 6.4 Testes unitários

```bash
TF_USE_LEGACY_KERAS=1 pytest -q
```

---

## 7. Reprodutibilidade

- Todas as etapas fixam `SEED = 42` (`42 + fold` na validação cruzada) e ativam `tf.config.experimental.enable_op_determinism()`.
- Na **mesma máquina e ambiente**, o notebook 01 e a reprodução do PES (notebook 03) coincidem até erro numérico de máquina (`0,000 p.p.`).
- Entre **CPUs ou versões de Python/oneDNN diferentes**, os modelos FP32 permanecem praticamente idênticos ($\sim 10^{-6}$), enquanto pesos próximos a fronteiras de quantização no QAT podem alternar de nível e deslocar o $SP$ discreto em poucos centésimos de ponto percentual (o que motiva a confirmação em CV pareada).

---

## 8. Documentação adicional

- [`docs/theory_and_formulation.md`](docs/theory_and_formulation.md): derivação formal do índice $SP$, substituto Hessiano $\Omega(\mathbf{w})$, envelope convexo, condições KKT e dualidade.
- [`docs/training_kkt_and_hardware_estimation.md`](docs/training_kkt_and_hardware_estimation.md): detalhes de implementação do QAT, estimador de Hutchinson, aritmética CSD e estimador calibrado da VU13P.
- [`docs/pes_theory_and_methods.md`](docs/pes_theory_and_methods.md): fundamentação estatística de simplex, regularização de Tikhonov, PCD, detectores NP, CRLB, Jeffreys, McNemar e TOST.
- [`docs/export_and_visualization_guide.md`](docs/export_and_visualization_guide.md): esquema dos arquivos exportados no padrão Jubiaba e catálogo de figuras.
