# PES: Fundamentação e Métodos das Análises Estatísticas dos Anéis

Extensão do projeto de otimização para a disciplina de Processamento Estatístico de Sinais. Código em `src/pes/`, notebook `notebooks/03_pes_statistical_analysis.ipynb` (gerado por `scripts/generate_pes_notebook.py`), testes em `tests/test_pes_*.py`. As saídas ficam em `results/<prefix>/PES_Ringer/iet5/ieta0/v{0,2}/`.

**Integração com a otimização.** A análise reutiliza `src.metrics` (fatiamento e normalização $L_1$), lê os resultados da otimização só por `src.pes.artifacts` e grava numa árvore própria de resultados.

| Seção | Conteúdo |
| :--- | :--- |
| 0 | Dados, divisão e alocação de bits avaliada |
| 1–3 | Caracterização estatística, covariância singular e redução de dimensionalidade |
| 4 | Detector de Neyman-Pearson / Fisher como referência |
| 5 | Generalização da CNN1D quantizada: incerteza, McNemar e equivalência |
| 6 | Resultados principais |

---

## 0. Dados e Protocolo

* Região $(\text{iet}=5, \text{ieta}=0)$, primeiros $n_s = \min(N_e, N_j)$ eventos de cada classe: $2 n_s = 77.126$ eventos.
* `v2` = primeiro $1/4$ dos anéis de cada camada (PS 2, EM1 16, EM2 2, EM3 2, HAD 1+1+1), **fatiado antes** da normalização $L_1$, de modo que os 25 anéis somam 1. A `v0` é normalizada sobre os 100 anéis.
* Divisão estratificada 80/20 (`random_state=42`) sorteada sobre os índices dos eventos: a mesma para `v0` e `v2`, e idêntica ao `X_dev`/`X_holdout` do notebook 01 (teste `test_region_v2_float32_view_equals_notebook_01`). *Holdout*: 15.426 eventos, $N_1 = 7.713$ elétrons.
* **As Seções 1–3 usam só o desenvolvimento**, com os 5 *folds* do notebook 01; o *holdout* é usado apenas na avaliação dos detectores (Seção 4) e da CNN1D (Seção 5).
* As estatísticas usam a visão `float64` (normalização em dupla precisão); a CNN usa a `float32` do notebook 01.

**Alocação avaliada.** A alocação comparada nas Seções 4 e 5 é lida de `kkt_allocation_results.json → cv_confirmation.w_bits` (a alocação confirmada pela validação cruzada pareada da otimização): `w = [5, 3, 6]` bits (`conv1d_1`, `dense_1`, `output_dense`), ativações de 8 bits e entrada `ufixed<8,0>`.

---

## 1. Caracterização Estatística

### 1.1 Momentos e massa em zero

Para cada anel $i$ e classe: $\hat\mu_i$, $\hat\sigma_i^2$ ($n-1$), assimetria $\hat\gamma_1$ e curtose em excesso $\hat\gamma_2$ (estimadores corrigidos de viés), e as frações de $x_i = 0$ e $x_i < 0$.

Observação sobre a normalização: `norm1` divide por $|\sum_j x_j|$ (e não por $\sum_j |x_j|$, como escrito na Seção 1 de `theory_and_formulation.md`). Com energias de células negativas (ruído), um anel pode ser negativo e um evento de soma negativa fica com $\sum_i x_i = -1$. `event_sum_census` conta esses casos.

### 1.2 Modelo *hurdle* com Gama ou Beta

A Gama tem suporte em $x > 0$, então cada anel é modelado como

$$p(x) = \pi_0\,\delta(x) + (1 - \pi_0)\, f(x; \boldsymbol\theta), \qquad \hat\pi_0 = \tfrac{1}{n}\#\{x \le 0\},$$

com $f$ ajustada aos valores positivos:

* **Gama**, momentos: $\hat k = \hat\mu^2/\hat\sigma^2$, $\hat\theta = \hat\sigma^2/\hat\mu$; máxima verossimilhança com localização 0 (resolve $\ln k - \psi(k) = \ln\bar x - \overline{\ln x}$).
* **Beta**, momentos: $c = \hat\mu(1-\hat\mu)/\hat\sigma^2 - 1$, $\hat a = \hat\mu c$, $\hat b = (1-\hat\mu)c$; máxima verossimilhança iniciada nos momentos.

A Beta é a alternativa natural no simplex: se as energias brutas $E_i \sim \text{Gama}(k_i, \theta)$ fossem independentes e de mesma escala, $\mathbf{x} = \mathbf{E}/\sum_j E_j \sim \text{Dirichlet}(\mathbf{k})$ e cada marginal $x_i \sim \text{Beta}(k_i, \sum_{j\ne i} k_j)$.

Qualidade do ajuste: distância KS $D$ e AIC $= 4 - 2\ln\hat L$. Com $\sim 3\times10^4$ eventos o *p*-valor do KS rejeita qualquer família, e com parâmetros estimados nos mesmos dados ele não é calibrado (Lilliefors), por isso não é usado como critério. O AIC só compara Gama e Beta quando ambas usam os mesmos eventos (nenhum $x \ge 1$).

### 1.3 Correlação

Correlação de Pearson por classe. Como $\sum_i x_i = 1$, a soma de cada linha da covariância é zero ($\sum_j C_{ij} = 0$), o que força correlações negativas entre os anéis que disputam a energia.

---

## 2. Covariância Singular e Regularização de Tikhonov

Para eventos no simplex, $\mathbf{1}^\top(\mathbf{x} - \boldsymbol\mu) = 0$, então

$$\mathbf{C}\,\mathbf{1} = \mathbb{E}\big[(\mathbf{x}-\boldsymbol\mu)(\mathbf{x}-\boldsymbol\mu)^\top\big]\mathbf{1} = \mathbf{0}, \qquad \operatorname{posto}(\mathbf{C}) = M - 1, \qquad \det(\mathbf{C}) = 0$$

exatamente, para as covariâncias de cada classe e para a combinada $\mathbf{C} = \frac{(n_1-1)\mathbf{C}_1 + (n_0-1)\mathbf{C}_0}{n_1+n_0-2}$. A regularização é $\mathbf{C}_{\text{reg}} = \mathbf{C} + \varepsilon\mathbf{I}$, com $\varepsilon = \alpha\,\operatorname{tr}(\mathbf{C})/M$ (relativa ao autovalor médio, independente de escala).

**Proposição.** Como $\mathbf{1}^\top\mathbf{s}_1 = \mathbf{1}^\top\mathbf{s}_0 = 1$, $\Delta\mathbf{s} = \mathbf{s}_1 - \mathbf{s}_0 \perp \mathbf{1}$. Com $\mathbf{C} = \sum_i \lambda_i \mathbf{u}_i\mathbf{u}_i^\top$ e $\mathbf{u}_M = \mathbf{1}/\sqrt{M}$, $\lambda_M = 0$:

$$d^2(\varepsilon) = \Delta\mathbf{s}^\top \mathbf{C}_{\text{reg}}^{-1}\Delta\mathbf{s} = \sum_{i<M}\frac{(\mathbf{u}_i^\top\Delta\mathbf{s})^2}{\lambda_i+\varepsilon} \;\xrightarrow{\;\varepsilon\to0\;}\; \Delta\mathbf{s}^\top\mathbf{C}^{+}\Delta\mathbf{s},$$

e $\mathbf{w} = \mathbf{C}_{\text{reg}}^{-1}\Delta\mathbf{s} \perp \mathbf{1}$ para todo $\varepsilon > 0$. Ou seja, $d^2$ é finito apesar de $\det(\mathbf{C}) = 0$, e a regularização não mexe no detector ao longo da direção nula; ela só encolhe as direções de autovalor pequeno ($d^2(\varepsilon)$ cresce monotonamente até o limite). No notebook, $\alpha$ é o maior valor com $d^2(\alpha) \ge (1-10^{-3})\,d^2_{\text{pinv}}$. Os testes verificam a convergência e a ortogonalidade em dados de Dirichlet.

---

## 3. Redução de Dimensionalidade: PCA × PCD

**PCA.** Autovetores de $\mathbf{C}_{\text{total}}$ por variância decrescente. Não usa rótulos: direções de grande variância podem ser dominadas pela flutuação dos jatos e carregar pouca informação discriminante.

**PCD linear (Foley-Sammon).** A componente $k$ maximiza o critério de Fisher

$$J(\mathbf{w}) = \frac{(\mathbf{w}^\top\Delta\mathbf{s})^2}{\mathbf{w}^\top\mathbf{S}_w\mathbf{w}} \quad \text{s.a.} \quad \mathbf{D}^\top\mathbf{w} = \mathbf{0},\ \mathbf{D} = [\mathbf{w}_1,\dots,\mathbf{w}_{k-1}].$$

Pelo Lagrangiano $(\mathbf{w}^\top\Delta\mathbf{s})^2 - \lambda(\mathbf{w}^\top\mathbf{S}_w\mathbf{w} - 1) - 2\boldsymbol\mu^\top\mathbf{D}^\top\mathbf{w}$, a estacionaridade dá $\mathbf{w} \propto \mathbf{S}_w^{-1}(\Delta\mathbf{s} - \mathbf{D}\boldsymbol\mu)$, e a restrição fixa $\boldsymbol\mu$:

$$\mathbf{w}_k \propto \mathbf{S}_w^{-1}\Big[\Delta\mathbf{s} - \mathbf{D}\,(\mathbf{D}^\top\mathbf{S}_w^{-1}\mathbf{D})^{-1}\mathbf{D}^\top\mathbf{S}_w^{-1}\Delta\mathbf{s}\Big],$$

com $\mathbf{w}_1 = \mathbf{S}_w^{-1}\Delta\mathbf{s}$ (direção de Fisher). Como cada passo maximiza sobre um subespaço contido no anterior, $J(\mathbf{w}_1) \ge J(\mathbf{w}_2) \ge \dots$. As direções ficam restritas à imagem de $\mathbf{S}_w$ (sem a direção $\mathbf{1}$), então há no máximo $M-1$ componentes.

**PCD por deflação (logística).** Versão linear da PCD neural do Ringer: em cada passo, uma regressão logística (um neurônio sigmoide) é ajustada aos dados projetados no complemento ortogonal das componentes anteriores, e o vetor de pesos é a próxima componente.

**Avaliação.** Para cada $k$, ajusta-se um discriminante de Fisher às $k$ componentes no treino do *fold* e mede-se, na validação do *fold*, o SP (limiar escolhido no treino), a AUC e a deflexão $d^2_{\text{val}} = (\bar T_1 - \bar T_0)^2/\hat\sigma_T^2$ (igual a $d^2$ para classes gaussianas de covariância comum). As projeções também são ajustadas só no treino do *fold*.

**Representações de 25 dimensões.** Comparando v0 completo (100), v2 nativo, v0 fatiado como v2 sem renormalizar, PCA-25 e PCD-25 dos 100 anéis, mede-se quanto o fatiamento físico perde frente à melhor projeção linear de mesma dimensão, e quanto vem da renormalização sobre 25 anéis.

**O que a renormalização descarta.** Seja $\mathbf{x}^{(0)}$ o evento normalizado sobre os 100 anéis e $S$ o conjunto dos 25 anéis da v2. Então

$$\mathbf{x}^{(0)}_S = f\,\mathbf{x}^{(2)}, \qquad f = \sum_{i\in S} x^{(0)}_i \in (0, 1],$$

isto é, os 25 anéis normalizados sobre os 100 são a v2 nativa multiplicada pela **fração da energia contida nos anéis mantidos** (a contenção do chuveiro nos anéis internos). A renormalização da v2 fixa $\sum_{i\in S} x^{(2)}_i = 1$ e apaga $f$. A experiência com $[\mathbf{x}^{(2)}, f]$ (26 entradas) testa diretamente se é $f$ que carrega a diferença.

**Dois detectores lineares.** Fisher (momentos de 1ª e 2ª ordem, ótimo de NP sob gaussianidade com covariância comum) e regressão logística (máxima verossimilhança dos rótulos, sem essa hipótese), ambos com um MAC por entrada. Sob o modelo gaussiano os dois estimam a mesma direção (teste `test_logistic_matches_fisher_on_gaussian_equal_covariance`); nos anéis, a distância entre eles mede o custo da hipótese gaussiana.

---

## 4. Detector de Neyman-Pearson como Referência

### 4.1 Do teste de razão de verossimilhança ao filtro casado

Pelo lema de Neyman-Pearson, o detector que maximiza $P_D$ para um $P_{FA}$ fixo compara a razão de verossimilhança $L(\mathbf{x}) = p(\mathbf{x}\mid\mathcal{H}_1)/p(\mathbf{x}\mid\mathcal{H}_0)$ com um limiar. Sob $\mathbf{x} = \mathbf{s}_i + \mathbf{n}$, $\mathbf{n} \sim \mathcal{N}(\mathbf{0}, \mathbf{C})$ comum,

$$\ln L(\mathbf{x}) = \Delta\mathbf{s}^\top\mathbf{C}^{-1}\mathbf{x} - \tfrac{1}{2}\big(\mathbf{s}_1^\top\mathbf{C}^{-1}\mathbf{s}_1 - \mathbf{s}_0^\top\mathbf{C}^{-1}\mathbf{s}_0\big),$$

e o termo constante vai para o limiar: $T(\mathbf{x}) = \Delta\mathbf{s}^\top\mathbf{C}^{-1}\mathbf{x}$. Com $\mathbf{W} = \mathbf{C}^{-1/2}$, $T = (\mathbf{W}\Delta\mathbf{s})^\top(\mathbf{W}\mathbf{x})$: o ruído branqueado $\mathbf{W}\mathbf{n}$ tem covariância $\mathbf{I}$ e $T$ é o **filtro casado** ao sinal branqueado. $T$ é gaussiana sob as duas hipóteses, com médias $\Delta\mathbf{s}^\top\mathbf{C}^{-1}\mathbf{s}_i$ e variância comum $d^2 = \Delta\mathbf{s}^\top\mathbf{C}^{-1}\Delta\mathbf{s}$, logo

$$P_{FA} = Q\!\left(\frac{\gamma - \mu_0}{d}\right), \qquad P_D = Q\!\left(\frac{\gamma - \mu_0 - d^2}{d}\right) = Q\big(Q^{-1}(P_{FA}) - d\big).$$

No simplex, usa-se $\mathbf{C}_{\text{reg}}$ (Seção 2): como $\Delta\mathbf{s}\perp\mathbf{1}$, o detector não depende de $\varepsilon$ ao longo da direção nula. Custo: $M = 25$ MACs.

### 4.2 Diagnóstico do modelo: binormal e $d$ equivalente

Se $T\mid\mathcal{H}_k \sim \mathcal{N}(\mu_k, \sigma_k^2)$ com $\sigma_0 \ne \sigma_1$ (modelo binormal), aceitar $T \ge \gamma$ dá $\gamma = \mu_0 + \sigma_0 Q^{-1}(P_{FA})$ e

$$P_D = Q\!\left(\frac{\sigma_0\,Q^{-1}(P_{FA}) - (\mu_1 - \mu_0)}{\sigma_1}\right),$$

uma reta de inclinação $\sigma_0/\sigma_1$ em eixos de desvio normal. O **$d$ equivalente** de um ponto de operação,

$$d_{eq} = Q^{-1}(P_{FA}) - Q^{-1}(P_D) = Q^{-1}(P_{FA})\Big(1 - \frac{\sigma_0}{\sigma_1}\Big) + \frac{\mu_1 - \mu_0}{\sigma_1}\quad\text{(binormal)},$$

é constante ($= d$) só sob variâncias iguais. Ele põe pontos de operação de detectores quaisquer (inclusive a CNN1D) na escala de separabilidade do modelo gaussiano. Pontos com menos de 5 eventos numa cauda ($P_D \to 1$, $P_{FA} \to 0$) são descartados.

### 4.3 Outros detectores de referência

* **QDA**: razão de verossimilhança para gaussianas com $\mathbf{C}_1 \ne \mathbf{C}_0$, $T(\mathbf{x}) = -\tfrac12(\mathbf{x}-\mathbf{s}_1)^\top\mathbf{C}_1^{-1}(\mathbf{x}-\mathbf{s}_1) + \tfrac12(\mathbf{x}-\mathbf{s}_0)^\top\mathbf{C}_0^{-1}(\mathbf{x}-\mathbf{s}_0) - \tfrac12\ln\frac{|\mathbf{C}_1|}{|\mathbf{C}_0|}$, com cada $\mathbf{C}_k$ regularizada. No simplex, $(\mathbf{x}-\mathbf{s}_k)^\top\mathbf{1} = 0$ e a direção nula regularizada só soma uma constante a $T$. Custo: $M^2 + 2M = 675$ MACs.
* **Logística**: $T = \mathbf{w}^\top\mathbf{x} + b$ por máxima verossimilhança dos rótulos, sem hipótese sobre $p(\mathbf{x}\mid\mathcal{H}_k)$; também $M$ MACs. Sob o modelo gaussiano de covariância comum, estima a mesma direção que o Fisher (teste `test_logistic_matches_fisher_on_gaussian_equal_covariance`).

### 4.4 Protocolo no *holdout*

O do notebook 01: em cada um dos 5 *folds*, ajuste no treino do *fold*, limiar escolhido na validação do *fold* (joelho do SP; *working points* pelo maior limiar que mantém o $P_D$ alvo: Tight 96 %, Medium 97,5 %, Loose 98,5 %), medida no *holdout*. Cada detector é comparado à CNN1D treinada nos mesmos dados pela diferença pareada por *fold* $\overline{\Delta SP} \pm \text{EP}$. Da CNN1D usam-se os resultados exportados pelo notebook 01 (SP no *holdout* do FP32, 8 bits e KKT; $P_D$/$P_{FA}$ da KKT); as previsões por evento são reproduzidas como descrito na Seção 5.1.

---

## 5. Generalização da CNN1D Quantizada

### 5.1 Previsões por evento

O notebook 01 não guarda as saídas por evento de todos os modelos. `src.pes.predictions` refaz a validação cruzada pareada (FP32 de *warm-start*, 8 bits uniforme e a alocação KKT confirmada, em cada *fold*) com as mesmas funções de `src.training`, entradas `float32`, *folds*, sementes ($42+k$), épocas e configuração de QAT, e guarda as saídas em cache (`evaluation/cnn_predictions.npz`). Na mesma máquina o resultado é determinístico; entre CPUs diferentes os *kernels* oneDNN arredondam de forma distinta, o que mantém os FP32 a $\sim10^{-6}$ do notebook 01 mas pode mover os modelos quantizados em até $\sim0{,}1$ p.p. (um peso perto de uma fronteira de quantização muda de nível). A tabela `cnn_reproduction_check.csv` registra a diferença, e todos os números da CNN1D desta seção vêm da reprodução.

### 5.2 Incerteza com limiar fixo

Com o limiar escolhido na validação, $k_1 \sim \mathcal{B}(N_1, P_D)$ e $k_0 \sim \mathcal{B}(N_0, P_{FA})$ independentes.

**CRLB.** Para $N$ ensaios de Bernoulli, $\ln p(k; P) = k\ln P + (N-k)\ln(1-P) + c$, $I(P) = -\mathbb{E}\big[\partial^2 \ln p/\partial P^2\big] = N/(P(1-P))$; o estimador $\hat P = k/N$ é não enviesado com $\operatorname{Var}\{\hat P\} = P(1-P)/N = I(P)^{-1}$, logo eficiente. Com $N_1 = 7.713$: $\sigma_{\hat P_D} = 0{,}223$; $0{,}178$; $0{,}138$ p.p. em $P_D = 96$; $97{,}5$; $98{,}5\,\%$.

**Método Delta.** Com $u = P_D$, $v = 1 - P_{FA}$, $SP = (uv)^{1/4}\big(\tfrac{u+v}{2}\big)^{1/2}$:

$$\frac{\partial SP}{\partial P_D} = SP\Big(\frac{1}{4u} + \frac{1}{2(u+v)}\Big), \qquad \frac{\partial SP}{\partial P_{FA}} = -SP\Big(\frac{1}{4v} + \frac{1}{2(u+v)}\Big),$$

$$\operatorname{Var}\{\widehat{SP}\} \approx \Big(\frac{\partial SP}{\partial P_D}\Big)^2\frac{P_D(1-P_D)}{N_1} + \Big(\frac{\partial SP}{\partial P_{FA}}\Big)^2\frac{P_{FA}(1-P_{FA})}{N_0}.$$

**Bayes (Jeffreys).** Com a priori $\text{Beta}(\tfrac12,\tfrac12)$, $P \mid k \sim \text{Beta}(k+\tfrac12, N-k+\tfrac12)$; o intervalo de credibilidade fica em $[0,1]$ e mantém cobertura próxima da nominal com poucas contagens (cauda da ROC), onde o intervalo normal (Wald) falha (teste `test_jeffreys_interval_edges_and_tail_coverage`). A posteriori do SP sai por Monte Carlo das duas Betas.

***Bootstrap*** estratificado com limiar fixo: as contagens reamostradas são $\mathcal{B}(N, k/N)$; confirma a linearização do Delta.

**Componentes de variância.** Os $K = 5$ modelos de *fold* são avaliados nos mesmos eventos do *holdout*: $\sigma_{\text{folds}}$ (dispersão entre modelos) mede a variabilidade de treino e de limiar; $\sigma_{\text{amostragem}}$ (Delta) mede a amostragem do *holdout*, comum aos $K$ modelos. Para a média dos *folds*, $\text{EP} = \sqrt{\sigma_{\text{amostragem}}^2 + \sigma_{\text{folds}}^2/K}$.

### 5.3 McNemar, Holm e equivalência

Para cada *fold* e ponto de operação (joelho e *working points*), A e B decidem nos seus próprios limiares de validação sobre os mesmos eventos. Por classe, só os discordantes importam: $b$ (aceito só por A), $c$ (aceito só por B); sob $H_0$, $b \sim \mathcal{B}(b+c, \tfrac12)$ e $p = \min\{1, 2P(X \le \min(b,c))\}$ (exato). Holm corrige a família de cada comparação (5 *folds* × 4 pontos × 2 classes).

Não rejeitar $H_0$ não demonstra equivalência. A diferença pareada $(b-c)/n$ recebe o intervalo de Agresti-Min (½ somado a cada célula), e A e B são **equivalentes (TOST, 5 %)** se o IC de 90 % couber em $\pm\delta$. A margem vem da tolerância da otimização, $\varepsilon_{SP} = 0{,}1$ p.p., pelo gradiente do SP no ponto de operação de B:

$$\delta_{FA} = \frac{\varepsilon_{SP}}{|\partial SP/\partial P_{FA}|} \approx 0{,}2 \text{ p.p.}, \qquad \delta_{PD} = \frac{\varepsilon_{SP}}{\partial SP/\partial P_D} \approx 0{,}2 \text{ p.p.}$$

**Agregação dos *folds*.** Os testes dos 5 *folds* não são independentes (mesmos eventos), mas os eventos são. Com $d_i = \frac1K\sum_k(A_{ik} - B_{ik})$, $\bar d$ é a média das diferenças por *fold* e $\text{EP}(\bar d) = \hat\sigma_d/\sqrt{n}$; esse teste agregado (z, TOST) média o ruído de treino e tem mais poder que um *fold* isolado.

---

## 6. Resultados Principais (`iet=5`, `ieta=0`, alocação KKT `w = [5, 3, 6]`)

Fontes: `results/mc21_13p6TeV.Zee.JF17.2sigma.5M/PES_Ringer/iet5/ieta0/v{0,2}/` (`metadata/pes_characterization_summary.json`, `pes_detection_summary.json`, `pes_final_summary.{csv,json}` e os CSVs de `evaluation/`). *Holdout*: SP no joelho com limiar da validação, média dos 5 *folds* ± erro padrão total.

| Modelo | MACs | LUTs VU13P | SP *holdout* [%] | $P_{FA}$ Medium [%] (IC Jeffreys) |
| :--- | ---: | ---: | ---: | ---: |
| Logística, v2 normalizada sobre 100 anéis | 25 | — | 98,94 ± 0,08 | 0,66 [0,50; 0,86] |
| Logística, v2 nativa | 25 | — | 98,04 ± 0,11 | 2,17 [1,86; 2,51] |
| CNN1D FP32 | 1.376 | — | 97,71 ± 0,13 | 2,48 [2,15; 2,85] |
| CNN1D 8 bits | 1.376 | 25.131 | 97,69 ± 0,14 | 2,50 [2,17; 2,87] |
| CNN1D KKT 5-3-6 | 1.376 | 10.242 | 97,68 ± 0,13 | 2,60 [2,26; 2,97] |
| QDA, v2 nativa¹ | 675 | — | 97,20 | 3,21 |
| Fisher, v2 nativa | 25 | — | 96,16 ± 0,16 | 5,14 [4,66; 5,65] |

¹ Avaliado só na comparação de detectores (Seção 4: média dos *folds*, sem a análise de incerteza da Seção 5).

**Caracterização.** Todos os eventos estão no simplex e nenhum anel é negativo; os anéis externos do EM1 são nulos em até 80 % dos elétrons e os hadrônicos em 97–99,6 %. A Gama tem o menor AIC em 19/25 (elétrons) e 21/25 (jatos) anéis. A covariância tem posto exatamente $M-1$ e $d^2$ converge para $\Delta\mathbf{s}^\top\mathbf{C}^+\Delta\mathbf{s}$ (11,1 na v2; 25,4 no v0). A renormalização da v2 apaga a fração de energia contida nos 25 anéis (elétrons 0,89, jatos 0,55): os mesmos 25 anéis normalizados sobre os 100 levam o Fisher de 96,1 % para 98,7 % de SP.

**Detectores de referência.** A estatística de Fisher tem $\sigma_0/\sigma_1 = 2{,}5$ (jatos muito mais espalhados) e caudas mais pesadas que a gaussiana na região de sobreposição; a ROC teórica $Q(Q^{-1}(P_{FA}) - d)$ prevê $P_D = 84\,\%$ em $P_{FA} = 1\,\%$ contra 65 % medidos. O QDA (NP gaussiano com covariâncias distintas) fica abaixo da logística: os anéis estão longe da gaussianidade. A CNN1D ganha +1,56 p.p. sobre o Fisher, mas perde 0,33 ± 0,05 p.p. para a logística na mesma entrada.

**Generalização da CNN1D.**
* CRLB: $\sigma_{\hat P_D} = 0{,}223$; $0{,}178$; $0{,}138$ p.p. em Tight, Medium e Loose ($N_1 = 7.713$). Para a CNN1D, a amostragem do *holdout* ($\sigma = 0{,}12$ p.p. no SP; Delta, Bayes e *bootstrap* concordam) e a variação entre *folds* ($0{,}12$ p.p.) têm o mesmo tamanho; os detectores lineares variam bem menos entre *folds* (0,02–0,07 p.p.).
* **KKT × FP32:** $\Delta SP = -0{,}03$ p.p.; teste agregado: equivalentes dentro de $\pm\delta \approx 0{,}2$ p.p. ($\varepsilon_{SP} = 0{,}1$ p.p.) em 7 dos 8 casos (pontos × classes); a exceção (Tight, elétrons) é inconclusiva, não diferente. Há um aumento de $P_{FA}$ detectável mas dentro da margem: +0,11 [+0,04; +0,19] p.p. no Medium ($p_{\text{Holm}} = 0{,}03$). **KKT × 8 bits:** equivalentes nos 8 casos.
* **Logística (25 MACs) × CNN1D FP32:** $P_{FA}$ menor em 0,25 a 0,58 p.p. em todos os pontos ($p_{\text{Holm}} \le 0{,}002$), sem diferença significativa em $P_D$.
* A reprodução da CNN1D difere do notebook 01 em até 0,024 p.p. (validação) e 0,11 p.p. (*holdout*), por arredondamento entre CPUs.

**Conclusões.** (1) A quantização KKT 5-3-6 preserva a generalização dentro da tolerância da otimização, agora com teste de equivalência, usando 59 % menos LUTs que o 8 bits uniforme. (2) Nesta região e com esta entrada, as camadas não lineares da CNN1D não trazem ganho sobre um detector linear bem ajustado; o Fisher subestima o melhor detector linear porque a hipótese gaussiana de covariância comum falha. (3) Normalizar sobre os 100 anéis antes de fatiar (mesmas 25 entradas) vale cerca de +1 p.p. de SP para os detectores lineares; fica como sugestão para a otimização.

---

## Referências

* D. H. Foley, J. W. Sammon, "An optimal set of discriminant vectors", *IEEE Trans. Computers*, C-24(3), 1975.
* S. M. Kay, *Fundamentals of Statistical Signal Processing*, Vols. I (estimação, CRLB) e II (detecção, Neyman-Pearson).
* Q. McNemar, "Note on the sampling error of the difference between correlated proportions or percentages", *Psychometrika* 12, 1947.
* A. Agresti, Y. Min, "Simple improved confidence intervals for comparing matched proportions", *Statistics in Medicine* 24, 2005.
* L. D. Brown, T. T. Cai, A. DasGupta, "Interval estimation for a binomial proportion", *Statistical Science* 16, 2001 (intervalo de Jeffreys).
* S. Holm, "A simple sequentially rejective multiple test procedure", *Scandinavian Journal of Statistics* 6, 1979.
* Componentes principais de discriminação e o Neural Ringer: trabalhos do grupo Ringer (UFRJ/COPPE) sobre extração de características por PCD neural.
