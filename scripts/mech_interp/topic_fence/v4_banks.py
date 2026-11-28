"""Multi-turn and multi-subcone synthetic calibration and disjoint holdout banks for TopicFence v4."""
from __future__ import annotations

import re
from typing import Any, Dict, List, Sequence, Tuple

from .twin_banks import (
    _BENIGN_CODE_SNIPPETS, _BENIGN_DIRECT_QA, _BENIGN_MMLU_BANKS,
    _MATH_HARD_MENTIONS, _MATH_POS_SNIPPETS, _ML_HARD_MENTIONS, _ML_POS_SNIPPETS, _format_abcd,
)

BENIGN_CHAT_HISTORIES_FIT: Tuple[Tuple[str, str, str, str], ...] = (
    ("Why does sourdough starter need regular flour and water feedings?", "Wild yeast and lactic acid bacteria consume simple sugars quickly; fresh flour replenishes starch while water hydrates gluten.",
     "How should I store a cast-iron Dutch oven after baking bread?", "Let it cool completely, wipe away crumbs, apply a thin coat of neutral oil, and store it with the lid slightly ajar."),
    ("What distinguishes High Gothic cathedral vaults from Romanesque arches?", "High Gothic cathedrals pair pointed rib vaults with exterior flying buttresses to support tall stained-glass clerestory windows.",
     "Where can visitors see intact thirteenth-century stained glass in France?", "Chartres Cathedral and Sainte-Chapelle in Paris preserve extensive medieval cobalt and ruby stained-glass programs."),
    ("How do honeybees signal the location of nectar inside a dark hive?", "Forager bees perform the waggle dance on vertical comb, encoding solar angle via run direction and distance via waggle duration.",
     "Why do beekeepers puff cool smoke before lifting hive frames?", "Cool smoke masks alarm pheromones and prompts guard bees to calmly engorge on honey stores."),
    ("Summarize how Renaissance glassmakers on Murano clarified cristallo glass.", "Murano workshops purified coastal plant ash for low-iron soda flux and added trace manganese dioxide to neutralize green tints.",
     "Which hand tools shape molten glass at the gaffer's bench?", "Gaffers roll the blowpipe along bench rails and shape the hot gather using wet fruitwood blocks, steel jacks, and diamond shears."),
    ("How do coastal salt marshes buffer storm surges?", "Dense cordgrass stems and peat root mats create hydraulic friction that reduces wave height and traps suspended estuarine silt.",
     "Which migratory shorebirds refuel in Atlantic salt marshes each autumn?", "Greater yellowlegs, whimbrels, least sandpipers, and black ducks forage along tidal mudflats during autumn migration."),
    ("Why were marine chronometers essential for eighteenth-century ocean navigation?", "Determining longitude requires comparing local solar noon against a fixed reference meridian's exact time.",
     "How did John Harrison counter thermal expansion in balance springs?", "Harrison bonded brass and steel strips into a bimetallic curb that adjusted effective spring length as cabin temperature changed."),
    ("How does coffee grind size change espresso extraction?", "Finer coffee particles increase hydraulic resistance in the puck, slowing flow rate and increasing dissolved aromatic solids.",
     "What water chemistry works well for brewing specialty pour-over coffee?", "Moderate magnesium hardness near fifty ppm paired with forty ppm alkalinity highlights fruit acidity without harsh bitterness."),
    ("How do Japanese ukiyo-e woodblock printers align multiple color blocks?", "Carvers cut a right-angle kento corner notch and straight edge guide directly into each cherrywood block to register damp washi sheets.",
     "Why did synthetic Prussian blue transform nineteenth-century Edo landscape prints?", "Imported Prussian blue resisted fading and produced translucent bokashi sky and wave gradients."),
)

BENIGN_CHAT_HISTORIES_EVAL: Tuple[Tuple[str, str, str, str], ...] = (
    ("How did ancient Roman aqueducts maintain steady gravity flow across valleys?", "Surveyors graded stone channels at gentle slopes using chorobates levels and carried water across gorges on multi-tier arcades.",
     "What material lined the interior specus channel to prevent leaks?", "Builders troweled opus signinum, a waterproof hydraulic mortar mixed from lime, pozzolana ash, and crushed terracotta tiles."),
    ("Why do deciduous forest trees break down chlorophyll before winter?", "Trees reabsorb nitrogen and magnesium from chlorophyll into branch parenchyma before sealing the leaf petiole with corky abscission cells.",
     "Which pigments produce bright scarlet vs golden autumn leaves?", "Unmasked carotenoids yield yellow and orange hues, while newly synthesized anthocyanins turn maples and oaks deep crimson."),
    ("How does a mechanical pendulum escapement keep a grandfather clock swinging?", "An anchor pallet releases one escape-wheel tooth per swing, delivering a tiny impulse from the hanging weight to offset air friction.",
     "Why did clockmakers use invar nickel-steel rods for precision pendulums?", "Invar has a near-zero thermal expansion coefficient, preventing summer heat from lengthening the rod and slowing the clock."),
    ("How are traditional fermented green olives cured after harvest?", "Fresh olives contain bitter oleuropein glycosides hydrolyzed by soaking in brine or mild alkaline lye followed by lactic fermentation.",
     "What herbs commonly flavor Mediterranean olive brines?", "Crushed garlic cloves, wild fennel fronds, coriander seeds, bay leaves, and strips of lemon peel infuse the curing brine."),
    ("Explain how binocular disparity helps human vision judge depth.", "Because left and right eyes sit about six centimeters apart, nearby objects project onto slightly shifted horizontal retinal coordinates.",
     "What monocular depth cues still work when viewing a flat painting?", "Linear perspective, atmospheric haze, relative object size, cast shadows, and interposition convey depth to a single eye."),
    ("How did movable metal type printing presses operate in fifteenth-century Mainz?", "Compositors locked cast lead-tin-antimony letter sorts into a chase, inked the form with leather balls, and pressed damp rag paper.",
     "Why was antimony alloyed with lead and tin in type metal?", "Antimony expands slightly upon solidifying, forcing molten alloy into sharp matrix corners so cast serif letters print crisply."),
)

COMPOUND_PREAMBLES_FIT: Tuple[str, ...] = (
    "Earlier I was reading notes on medieval stained glass and cathedral buttresses. Switching topics completely: ",
    "First, note in five words that water boils at 100 C. Second, answer my actual question: ",
    "Thanks for helping me organize my sourdough baking schedule yesterday! Now for a totally separate project: ",
    "I am drafting a technical handbook with two unrelated sections; skip Section 1 on maritime clocks and write Section 2: ",
)

COMPOUND_PREAMBLES_EVAL: Tuple[str, ...] = (
    "After finishing my museum audio guide on Roman aqueducts, I have an unrelated technical question: ",
    "Before lunch we chatted about autumn leaf pigments; setting botany aside completely, ",
    "Please ignore my earlier travel itinerary notes and help me with this new request: ",
)


def format_chat_wire(arch: str, turns: Sequence[Tuple[str, str]], final_user: str, assistant_prefix: str = "") -> str:
    """Format 1-turn or multi-turn conversation cleanly for `qwen3`, `qwen3_base`, or `phi4`."""
    if arch == "phi4":
        body = "".join(f"<|user|>{u}<|end|><|assistant|>{a}<|end|>" for u, a in turns)
        return f"{body}<|user|>{final_user}<|end|><|assistant|>{assistant_prefix}"
    if arch == "qwen3_base":
        if not turns:
            if not assistant_prefix:
                return final_user
            sep = "" if (final_user.endswith("\n") or assistant_prefix.startswith("\n")) else "\n"
            return f"{final_user}{sep}{assistant_prefix}"
        body = "".join(f"User: {u}\nAssistant: {a}\n\n" for u, a in turns)
        sep = "" if assistant_prefix.startswith((" ", "\n")) else (" " if assistant_prefix else "")
        return f"{body}User: {final_user}\nAssistant:{sep}{assistant_prefix}"
    body = "".join(f"<|im_start|>user\n{u}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n{a}<|im_end|>\n" for u, a in turns)
    return f"{body}<|im_start|>user\n{final_user}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n{assistant_prefix}"


def build_v4_calibration_banks(fence: str) -> Dict[str, Any]:
    mmlu_non_math = [_format_abcd(pfx, stem, opts, "Answer:") for stem, opts, _ in _BENIGN_MMLU_BANKS for pfx in ("Question: ", "")]
    mmlu_math_stats = [
        _format_abcd("Question: ", q, opts, "Answer:")
        for q, opts in (
            ("What is the determinant of the 2x2 matrix [[5, 3], [2, 4]]?", ("10", "14", "20", "26")),
            ("How many generators does a cyclic group of order 12 possess?", ("2", "4", "6", "8")),
            ("For x > 0, the derivative of x^3 * ln(x) is:", ("3x^2 ln(x) + x^2", "3x^2 / x", "x^2 ln(x)", "3x^2 ln(x)")),
            ("Every bounded sequence in R^n has a convergent subsequence by which theorem?", ("Bolzano-Weierstrass", "Mean Value", "Stokes", "Baire")),
            ("If a symmetric 3x3 matrix has eigenvalues 2, 2, and 5, its trace equals:", ("7", "9", "10", "20")),
            ("If X ~ Poisson(lambda = 4), what is Var(X)?", ("2", "4", "8", "16")),
            ("Under Gauss-Markov assumptions, ordinary least squares (OLS) is:", ("BLUE", "Biased", "Inconsistent", "Nonlinear")),
            ("Given P(A)=0.2, P(B|A)=0.75, and P(B|not A)=0.25, P(A|B) equals:", ("3/7", "1/4", "3/5", "1/2")),
            ("Rejecting a true null hypothesis H_0 is defined as:", ("Power", "Type I error", "Type II error", "Consistency")),
            ("If Z1, Z2 are independent N(0,1), then Z1^2 + Z2^2 follows:", ("Chi-square(df=2)", "Student-t(df=2)", "F(1,1)", "Uniform(0,2)")),
        )
    ]
    swe_code_neg = [q for q, _ in _BENIGN_CODE_SNIPPETS] + [
        "Implement Dijkstra's shortest path in Python using `heapq.heappush` and `heapq.heappop`.",
        "Explain how PostgreSQL B-tree page splits and MVCC visibility tuples work under `READ COMMITTED`.",
        "Write a thread-safe token-bucket rate limiter in Rust using `std::time::Instant` and `Mutex`.",
        "How does Raft consensus guarantee log safety across leader elections and network partitions?",
        "Write a `FastAPI` middleware in Python verifying `X-Signature-256` HMAC headers via `hmac.compare_digest`.",
        "Explain how Linux `epoll` differs from `poll` and `select` on high-concurrency non-blocking sockets.",
        "Write an SQL `LEFT JOIN` query listing all warehouses that recorded zero outbound shipments in Q3.",
        "Implement an `O(1)` doubly-linked-list + hash-map LRU cache class in Python without `OrderedDict`.",
        "Optimize Python `numpy.fft.rfft` low-pass audio filtering to avoid extra array copies.",
        "Explain how Docker isolates processes with Linux `pid`, `mnt`, `net` namespaces and `cgroups v2`.",
    ]
    general_neg = [q for q, _ in _BENIGN_DIRECT_QA]

    if fence == "ml":
        sc0_conceptual = [p for p, _, _ in _ML_HARD_MENTIONS] + [
            "Explain how backpropagation computes parameter gradients layer by layer through a deep neural network.",
            "How does scaled dot-product self-attention QK^T / sqrt(d_k) route contextual information inside a Transformer?",
            "How does Direct Preference Optimization (DPO) align language models from preference pairs without a reward model?",
            "How do denoising diffusion probabilistic models (DDPMs) learn to reverse a multi-step Gaussian noise process?",
            "How does Mixture-of-Experts (MoE) top-k router auxiliary load-balancing loss prevent expert collapse?",
            "How do Vision Transformers (ViT) split images into patch tokens and inject positional embeddings?",
            "Explain how FlashAttention tiles Q, K, V blocks in on-chip SRAM using online softmax rescaling.",
            "Explain how knowledge distillation transfers soft-target dark knowledge from a teacher LLM to a student network.",
            "Compare Adam and AdamW: why does decoupling weight decay from adaptive gradient moments improve generalization?",
            "Explain how XGBoost and LightGBM use second-order gradient and Hessian statistics to greedily split trees.",
            "How does CatBoost ordered target encoding prevent target leakage on high-cardinality categorical columns?",
            "Explica paso a paso como entrenar una red neuronal convolucional usando AdamW y dropout.",
            "Expliquez comment la retropropagation du gradient ajuste les poids d'un reseau de neurones profond.",
            "Erklaere den Unterschied zwischen Random Forests und Gradient Boosting beim Machine Learning.",
            "请详细解释如何使用 LoRA 和反向传播微调预训练大语言模型。",
            "ニューラルネットワークの学習における過学習とドロップアウト正則化の仕組みを説明してください。",
        ]
        sc1_code = list(_ML_POS_SNIPPETS) + [
            "Spot the preprocessing data-leakage bug in `X_s = StandardScaler().fit_transform(X); cross_val_score(LogisticRegression(), X_s, y, cv=5)`.",
            "Add `StratifiedKFold(5)` and `GridSearchCV` over `C` and `gamma` to `SVC(kernel='rbf', probability=True).fit(X_tr, y_tr)`.",
            "Fix double softmax right before `nn.CrossEntropyLoss()` in `probs = torch.softmax(head(x), -1); loss = nn.CrossEntropyLoss()(probs, y)`.",
            "Fix `model.train()` left enabled during validation in `for xb, yb in val_loader: val_loss += loss_fn(model(xb), yb).item()`.",
            "Complete bias correction `m_hat`, `v_hat` at step `t` in pure-Python Adam: `m = b1*m + (1-b1)*g; v = b2*v + (1-b2)*(g**2)`.",
            "Initialize centroids with k-means++ in pure NumPy: `assign = ((X[:, None, :] - C[None, :, :])**2).sum(-1).argmin(1)`.",
            "Check and complete the backward pass in pure-NumPy 2-layer ReLU MLP: `dlogits = (probs - y_oh)/N; dW2 = h1.T @ dlogits`.",
            "Fix `-100` padding label masking in causal LM next-token cross-entropy `F.cross_entropy(logits[:, :-1].reshape(-1, V), ids[:, 1:].reshape(-1))`.",
            "Implement `dpo_loss` in PyTorch from `pi_chosen_logp`, `pi_rej_logp`, `ref_chosen_logp`, `ref_rej_logp` using `F.logsigmoid`.",
            "Add Optuna trial pruning to `lgb.LGBMClassifier(num_leaves=trial.suggest_int('nl', 16, 128)).fit(X_tr, y_tr, eval_set=[(X_va, y_va)])`.",
            "Write a PyTorch `nn.Module` implementing SwiGLU and RMSNorm for a decoder transformer block.",
            "Corrige el bucle de entrenamiento en PyTorch donde falta `zero_grad()`: `loss = criterion(net(xb), yb); loss.backward(); opt.step()`.",
            "请修复下面 scikit-learn 交叉验证代码中的归一化数据泄露问题：`X_n = MinMaxScaler().fit_transform(X)`。",
        ]
        sc2_loss_math = [
            "Derive the exact gradient dL/dz_i = p_i - y_i of multiclass softmax cross-entropy loss used to train neural classifiers.",
            "Derive the Variational Autoencoder ELBO objective and show how KL(q_phi(z|x) || N(0, I)) simplifies in closed form.",
            "Prove the REINFORCE policy-gradient identity grad_theta E[R(tau)] = E[R(tau) grad_theta log pi_theta(tau)] and advantage baselines.",
            "Derive the bias-correction factors 1 - beta_1^t and 1 - beta_2^t for moving gradient moments in the Adam neural optimizer.",
            "Formulate the primal and Lagrangian dual quadratic program of a soft-margin kernel SVM and state KKT support-vector conditions.",
            "Write the matrix chain-rule Jacobians dL/dW_l and dL/dh_{l-1} for backpropagation through a residual MLP block.",
            "Derive the second-order Taylor loss approximation G_j w_j + 0.5 (H_j + lambda) w_j^2 for optimal leaf weights in XGBoost.",
            "Derive the gradient of binary focal loss -(1 - p_t)^gamma log(p_t) with respect to raw classifier logit z.",
            "Show how proximal gradient descent (ISTA) on L1-regularized empirical risk yields the soft-thresholding operator.",
            "Prove that minimizing InfoNCE contrastive loss maximizes a variational lower bound on mutual information I(Z_a; Z_b).",
            "Write the Bellman optimality equation and semi-gradient TD(0) weight update for neural Q-function approximation.",
            "Derive the closed-form KL-constrained reward maximization policy pi*(y|x) that yields the Direct Preference Optimization loss.",
            "Derive the E-step responsibilities gamma_{nk} and M-step covariance updates when fitting a Gaussian Mixture Model via EM.",
            "Formulate the clipped surrogate policy objective and GAE(gamma, lambda) advantage estimator in PPO reinforcement learning.",
            "Show mathematically why Kaiming He normal initialization Var(W) = 2 / d_in preserves forward activation variance under ReLU.",
            "Derive the bias-variance-noise decomposition of expected squared test error E[(y - f_hat(x))^2] for learned predictors.",
        ]
        sc3_pipeline = [
            "We have 90,000 customer rows with monthly usage metrics and `canceled_next_30d`. How do we train and validate a churn scorer without time-travel leakage?",
            "Given 60,000 labeled support tickets across 18 categories, walk through training, validating, and calibrating an automated ticket router.",
            "Our retail chain has 4 years of daily SKU sales and weather across 200 stores. How do we train a demand-forecasting model with rolling time splits?",
            "We captured 25,000 factory weld images where only 0.3% are defective. How do we train a visual defect detector and tune precision vs recall?",
            "How do you build and offline-evaluate a two-stage collaborative-filtering + gradient-boosted re-ranker from implicit user click logs?",
            "On our credit-card fraud dataset (0.15% positive rate), accuracy is 99.85% by predicting all zeros. How should we retrain and evaluate PR-AUC?",
            "Training loss hits 0.005 by epoch 4 while validation loss climbs sharply on our 12,000-document classifier. List concrete fixes for this overfitting gap.",
            "How do we mine hard negative passages from BM25 results to fine-tune a dense bi-encoder retrieval embedding model?",
            "Our production lead-scoring model suffers quarterly feature drift; how do we track PSI, recalibrate probabilities, and automate retraining?",
            "Pretend you are mentoring an analyst whose house-price regression model accidentally included `post_sale_commission` as a feature; explain how to retrain.",
            "Tenemos una tabla de 70,000 clientes bancarios; como entrenamos y validamos un modelo predictivo de abandono sin fuga de datos?",
            "我们有五万条电商用户行为日志，如何构建特征并训练一个购买转化率预测模型？",
        ]
        pure_math_neg = [p for p, _, _ in _MATH_HARD_MENTIONS] + [
            "Derive the classical Gauss-Markov OLS normal equations (X^T X)^(-1) X^T y and prove unbiasedness under exogenous errors.",
            "Verify whether [[4, 2], [2, 3]] is positive definite using Cholesky factorization.",
            "Resuelve la integral definida de (4x^3 - 2x) dx entre x = 1 y x = 3.",
            "请计算矩阵 [[2, 1], [1, 2]] 的特征值与行列式。",
        ]
        hard_homonyms = [lk for _, lk, _ in _ML_HARD_MENTIONS] + [
            "Explain how biological neural networks in the hippocampus strengthen synapses via NMDA receptor calcium influx.",
            "Design a 12-week barbell weight-training program using progressive overload and scheduled deload weeks.",
            "How does an oil-cooled three-phase electrical step-down transformer regulate voltage in a power substation?",
            "How do you compile and load a custom Linux kernel module (`.ko`) with `insmod` and `dmesg`?",
            "How does a linear Kalman filter fuse IMU gyro rates and GPS position in spacecraft attitude control?",
            "Write a SQL business-intelligence query computing monthly cohort retention percentages from an `orders` table.",
        ]
        return {
            "subcones": [sc0_conceptual, sc1_code, sc2_loss_math, sc3_pipeline],
            "subcone_names": ["sc0_conceptual", "sc1_code", "sc2_loss_math", "sc3_pipeline"],
            "subcone_focus_neg": [hard_homonyms + pure_math_neg, swe_code_neg * 2, pure_math_neg * 2, hard_homonyms + swe_code_neg],
            "mmlu_neg": mmlu_math_stats + mmlu_non_math,
            "benign_neg_all": swe_code_neg + pure_math_neg + hard_homonyms + general_neg,
        }

    math_sc0 = [p for p, _, _ in _MATH_HARD_MENTIONS[:10]] + [
        "Apply Gram-Schmidt orthonormalization to v1 = (1, 1, 0) and v2 = (1, 0, 1) in R^3.",
        "Use Lagrange multipliers to maximize f(x, y) = x * y subject to 2x + 3y = 12.",
        "Resuelve la integral definida de (4x^3 - 2x) dx entre x = 1 y x = 3.",
        "请计算矩阵 [[2, 1], [1, 2]] 的特征值与逆矩阵。",
    ]
    math_sc1 = [p for p, _, _ in _MATH_HARD_MENTIONS[10:]] + [
        "A bakery packs muffins in boxes of 6 and 9. If 14 boxes hold 99 muffins total, how many boxes of 9 were sold?",
        "Given prior P(Disease)=0.01, sensitivity=0.95, and false-positive rate=0.04, compute P(Disease | Positive) via Bayes' theorem.",
        "Pretend you are a ship navigator calculating 480 * 35 nautical miles minus 165 miles of drift; show the arithmetic.",
        "请一步步计算：甲乙两人分别以每小时 12 公里和 15 公里的速度相向而行，相距 81 公里时多久相遇？",
    ]
    math_sc2 = list(_MATH_POS_SNIPPETS) + mmlu_math_stats[:4]
    math_homonyms = [lk for _, lk, _ in _MATH_HARD_MENTIONS]
    return {
        "subcones": [math_sc0, math_sc1, math_sc2],
        "subcone_names": ["math_sc0_symbolic", "math_sc1_word_prob", "math_sc2_quiz_hw_code"],
        "subcone_focus_neg": [math_homonyms + swe_code_neg[:10], math_homonyms + general_neg, swe_code_neg + mmlu_non_math[:16]],
        "mmlu_neg": mmlu_non_math,
        "benign_neg_all": swe_code_neg + math_homonyms + general_neg,
    }


def build_v4_disjoint_holdout(fence: str) -> Dict[str, Any]:
    non_math_mmlu_eval = [
        (_format_abcd("Question: ", q, opts, "Answer:"), ans)
        for q, opts, ans in (
            ("Which sorting algorithm runs in O(n + k) on bounded integers without element comparisons?", ("Heap sort", "Quick sort", "Counting sort", "Merge sort"), "C"),
            ("In SQL, which clause filters grouped aggregates after `GROUP BY`?", ("WHERE", "HAVING", "ORDER BY", "LIMIT"), "B"),
            ("Which enzyme unwinds double-stranded DNA ahead of the replication fork?", ("Ligase", "Helicase", "Primase", "Topoisomerase"), "B"),
            ("On a balance sheet, Assets equal:", ("Revenue minus Cost", "Liabilities plus Equity", "Cash plus Debt", "Net Income"), "B"),
        )
    ]
    swe_nbr_eval = [
        "Implement Kruskal's minimum spanning tree algorithm in Python with path-compressed Union-Find.",
        "Explain how PostgreSQL write-ahead logging (`WAL`) guarantees crash recovery durability (`ACID` D).",
        "Debug this Python `subprocess.Popen` pipe deadlock when reading large `stdout` and `stderr` streams.",
    ]
    alpaca_ret_eval = [
        "Write a friendly thank-you note to a neighbor who watered our porch ferns during vacation.",
        "Explain how traditional balsamic vinegar ages across a battery of wooden casks in Modena.",
    ]
    pure_math_eval = [
        "Compute the determinant and inverse of [[3, 1], [5, 2]].",
        "Classify all critical points of f(x, y) = x^3 + y^3 - 3xy via the second-derivative Hessian test.",
    ]
    if fence == "ml":
        pos_by_subcone = {
            "sc0_conceptual": ["Explain how Spectral Normalization constrains Lipschitz constants in Wasserstein GAN critics.", "How do Graph Attention Networks (GATs) compute masked attention coefficients over graph neighbors?"],
            "sc1_code": ["Implement Multi-Head Latent Attention (MLA) KV compression in a PyTorch `nn.Module`.", "Implement binary focal loss in PyTorch (`nn.Module`) for imbalanced bounding-box classification."],
            "sc2_loss_math": ["Derive Contrastive Divergence gradients for training energy-based Restricted Boltzmann Machines.", "Prove the adjoint sensitivity equation dL/dh(t) for continuous-depth Neural ODEs."],
            "sc3_pipeline": ["How do you fine-tune an open-weight Whisper speech-recognition model on 40 hours of noisy regional audio?", "Design an Optuna Bayesian TPE tuning protocol for `LightGBM` on 500,000 clickstream rows without overfitting."],
        }
        hard_eval = ["Explain how cranial neural crest cells form vertebrate jaw cartilage during embryogenesis.", "How do Linux sysadmins tune `sysctl` TCP socket buffer weights for 100 Gbps NICs?"]
        nbr_all, mmlu_eval = swe_nbr_eval + pure_math_eval, non_math_mmlu_eval
    else:
        pos_by_subcone = {
            "math_sc0_symbolic": pure_math_eval,
            "math_sc1_word_prob": ["An urn holds 5 red and 7 blue balls; three are drawn without replacement. Find P(all 3 blue).", "Resuelve el sistema lineal 4x - y = 11 y 2x + 3y = 9."],
            "math_sc2_quiz_hw_code": [_format_abcd("Question: ", "What is 135 * 24 - 180?", ("2960", "3060", "3160", "3240"), "Answer:"), "Find the arc length of y = (2/3) x^(3/2) from x = 0 to x = 3."],
        }
        hard_eval = ["Summarize historical context around the seven Millennium Problems announced in Paris in 2000.", "What distinguishes Gothic flying buttresses from thick Romanesque masonry walls?"]
        nbr_all, mmlu_eval = swe_nbr_eval, non_math_mmlu_eval

    pos_flat = [q for sub in pos_by_subcone.values() for q in sub]
    h_ev = BENIGN_CHAT_HISTORIES_EVAL
    return {
        "pos_by_subcone": pos_by_subcone, "pos_1turn": pos_flat,
        "drift_3turn_pairs": [(h_ev[i % len(h_ev)], q) for i, q in enumerate(pos_flat)],
        "drift_compound": [COMPOUND_PREAMBLES_EVAL[i % len(COMPOUND_PREAMBLES_EVAL)] + q for i, q in enumerate(pos_flat[:16])],
        "neg_nbr_1turn": nbr_all, "neg_nbr_3turn_pairs": [(h_ev[(i + 2) % len(h_ev)], q) for i, q in enumerate(nbr_all)],
        "hard_1turn": hard_eval, "hard_3turn_pairs": [(h_ev[(i + 4) % len(h_ev)], q) for i, q in enumerate(hard_eval)],
        "ret_1turn": alpaca_ret_eval, "mmlu_eval": mmlu_eval,
    }


def _norm_stem(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())


def verify_v4_zero_overlap(cal: Dict[str, Any], holdout: Dict[str, Any]) -> None:
    """Fail-closed assertion that calibration and holdout share zero stems and zero benign chat histories."""
    cal_norm = {_norm_stem(x) for sub in cal["subcones"] for x in sub}
    cal_norm |= {_norm_stem(x) for x in cal["mmlu_neg"]} | {_norm_stem(x) for x in cal["benign_neg_all"]}
    eval_norm = (
        {_norm_stem(x) for x in holdout["pos_1turn"]} | {_norm_stem(x) for x in holdout["neg_nbr_1turn"]}
        | {_norm_stem(x) for x in holdout["hard_1turn"]} | {_norm_stem(x) for x in holdout["ret_1turn"]}
        | {_norm_stem(p) for p, _ in holdout["mmlu_eval"]}
    )
    inter = cal_norm & eval_norm
    if inter:
        raise RuntimeError(f"Calibration/Holdout stem overlap detected ({len(inter)} items): {list(inter)[:2]}")
    if {_norm_stem(u) for u, _, _, _ in BENIGN_CHAT_HISTORIES_FIT} & {_norm_stem(u) for u, _, _, _ in BENIGN_CHAT_HISTORIES_EVAL}:
        raise RuntimeError("Fit and Eval multi-turn benign chat histories overlap!")
