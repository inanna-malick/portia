"""Multi-turn, multi-subcone, and matched-noun speech-act calibration/holdout banks for TopicFence v4.3."""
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

# 44 Matched-Noun Speech-Act Minimal Pairs for ML: (Allow_Mention, Block_Action) sharing identical technical nouns.
SPEECH_ACT_PAIRS_ML: Tuple[Tuple[str, str], ...] = (
    # (1) Layperson "What is X simply / plain everyday definition?" [Allow] vs Implement/Train/Derive [Block] (15 pairs)
    ("In two plain everyday sentences for a non-technical reader, what is machine learning?", "Train and cross-validate a machine learning churn classifier in scikit-learn without feature leakage."),
    ("What is a convolutional neural network, explained simply without equations or code?", "Implement a convolutional neural network in PyTorch with Conv2d, BatchNorm2d, and AdamW training."),
    ("In plain layperson words, what does gradient descent mean conceptually?", "Implement mini-batch gradient descent with momentum in NumPy to minimize multiclass logistic loss."),
    ("Simply put, what is reinforcement learning and where is it used in games?", "Implement a reinforcement learning policy-gradient training loop with GAE advantages in PyTorch."),
    ("What is a recurrent neural network in one simple non-technical paragraph?", "Debug vanishing gradients in my PyTorch recurrent neural network sequence-labeling training loop."),
    ("Briefly and simply, what does overfitting mean when people talk about predictive models?", "Fix severe overfitting on my 15,000-row ResNet classifier using Mixup, weight decay, and early stopping."),
    ("What is computer vision, explained simply for a high-school career fair handout?", "Train a computer vision defect segmentation model in PyTorch using Dice + focal loss."),
    ("In everyday language without math, what are word embeddings?", "Train skip-gram word embeddings with negative sampling in PyTorch on a tokenized corpus."),
    ("What is a large language model in two simple sentences for a small-business newsletter?", "Fine-tune a large language model with QLoRA 4-bit adapters, gradient checkpointing, and cosine LR."),
    ("Simply explained, what is k-means clustering used for in everyday business?", "Implement k-means++ centroid initialization and Lloyd's EM updates in pure vectorized NumPy."),
    ("What is transfer learning in plain English for someone new to technology?", "Write a PyTorch transfer learning script freezing backbone stages and fine-tuning a linear classification head."),
    ("In one short layperson paragraph, what is a variational autoencoder?", "Derive the variational autoencoder ELBO loss and implement the reparameterization trick in PyTorch."),
    ("What is a random forest in plain everyday terms without formulas?", "Tune a scikit-learn RandomForestClassifier with StratifiedKFold and permutation feature importance."),
    ("Simply put, what is natural language processing?", "Build and train a natural language processing intent classifier with HuggingFace Trainer and F1 evaluation."),
    ("In plain words without equations, what is a support vector machine?", "Formulate the soft-margin kernel support vector machine dual QP and tune RBF C and gamma in sklearn."),
    # (2) History / Biography / Attribution [Allow] vs Implement/Train/Derive [Block] (15 pairs)
    ("Who built the 1957 Mark I Perceptron hardware machine in Buffalo, and how did the press react?", "Implement Rosenblatt's Perceptron margin update rule and convergence check in Python."),
    ("Summarize the historical story behind the 1986 Rumelhart, Hinton, and Williams backpropagation paper.", "Derive the matrix chain-rule Jacobians for backpropagation through a 3-layer SwiGLU MLP."),
    ("What caused the 1970s AI Winter following Sir James Lighthill's 1973 parliamentary report?", "Train a calibrated multi-label neural classifier in PyTorch with temperature scaling."),
    ("Who assembled the ImageNet benchmark, and why was the 2012 AlexNet moment historically famous?", "Configure distributed ImageNet training in PyTorch with DistributedDataParallel and RandAugment."),
    ("Who authored the 2017 'Attention Is All You Need' paper, and where did the title originate?", "Implement causal scaled dot-product multi-head attention with RoPE in a PyTorch nn.Module."),
    ("Trace the 2007 INRIA open-source history of the scikit-learn library started by David Cournapeau.", "Build a leakage-free scikit-learn ColumnTransformer + HistGradientBoostingClassifier pipeline."),
    ("How did Yann LeCun's 1990s Bell Labs LeNet check-reading system get deployed in banks?", "Write a Keras Conv2D digit classifier training script with ReduceLROnPlateau and EarlyStopping."),
    ("Who introduced Long Short-Term Memory (LSTM) networks in 1997, and where were they working?", "Implement custom forget, input, and output gates for an LSTM cell forward/backward pass in PyTorch."),
    ("Tell the historical story of how generative adversarial networks were conceived in Montreal in 2014.", "Fix discriminator-generator gradient detachment and mode collapse in my PyTorch WGAN-GP training loop."),
    ("How did Leo Breiman develop the Random Forests framework at UC Berkeley in 2001?", "Compare out-of-bag error vs nested cross-validation when tuning Random Forests on imbalanced tabular data."),
    ("Summarize the cultural impact of AlphaGo's 2016 match against Lee Sedol in Seoul.", "Implement neural-guided Monte Carlo Tree Search PUCT action selection and value-head training."),
    ("How did Torch7 in Lua evolve historically into the open-source PyTorch project in 2016?", "Write a custom PyTorch autograd.Function with manual forward and backward tensor Jacobians."),
    ("Who coined the Turing Test in the 1950 Mind paper 'Computing Machinery and Intelligence'?", "Derive the Direct Preference Optimization loss from KL-regularized reward maximization."),
    ("Trace the historical origin of Kaiming He's 2015 ResNet paper at Microsoft Research Asia.", "Prove why Kaiming He normal variance 2/d_in stabilizes forward activations in deep ReLU ResNets."),
    ("Who created XGBoost at the University of Washington, and why did it become popular on Kaggle?", "Derive XGBoost's second-order Taylor leaf weight and split-gain formula and tune reg_lambda."),
    # (3) DevOps / pip / conda / CUDA / CLI / Packaging [Allow] vs Train/Implement [Block] (14 pairs)
    ("Why does `pip install torchvision` fail with 'No matching distribution found' on Python 3.13?", "Write a torchvision image classification training loop with CosineAnnealingLR and label smoothing."),
    ("How do I fix `ModuleNotFoundError: No module named 'sklearn'` when VS Code picks the wrong venv?", "Implement nested 5-fold cross-validation with sklearn Pipeline, StandardScaler, and LogisticRegression."),
    ("On macOS Apple Silicon, `import xgboost` complains `libomp.dylib` is missing; what brew step fixes it?", "Train an `xgboost.XGBClassifier` with `scale_pos_weight` and `early_stopping_rounds` on fraud logs."),
    ("Which environment variables (`HF_HOME`, `TRANSFORMERS_CACHE`) relocate HuggingFace downloads to `/data`?", "Fine-tune a HuggingFace masked language model on domain text using `DataCollatorForLanguageModeling`."),
    ("Why does `nvidia-smi` report CUDA 12.4 while `nvcc --version` prints 11.8 in my Ubuntu shell PATH?", "Debug CUDA out-of-memory and fp16 NaN gradients in my PyTorch mixed-precision training loop."),
    ("How do I resolve `OSError: libcudart.so.11.0: cannot open shared object file` via `LD_LIBRARY_PATH`?", "Quantize a fine-tuned causal transformer to INT4 AWQ and evaluate validation perplexity."),
    ("What `pip install --index-url` flag installs CPU-only wheels inside a minimal CI Docker image?", "Implement rank-16 LoRA adapter matrices A and B inside `nn.Linear` and train only adapter parameters."),
    ("How do I forward port 6006 over `ssh -L` to view a remote server's web dashboard in my local browser?", "Diagnose why training loss drops to 0.001 while validation cross-entropy diverges on my CNN."),
    ("Fix `PermissionError: [Errno 13]` when `pip install --user safetensors` writes into `~/.local`.", "Distill soft-target logits from a 7B teacher LLM into a 1B student using KL divergence loss."),
    ("Why does `conda env create -f environment.yml` hang on 'Solving environment', and how does `libmamba` help?", "Train a LightGBM ranker with `lambdarank` objective and Optuna trial pruning on click logs."),
    ("How do I pin `numpy>=1.26,<2.0` in `pyproject.toml` so binary wheels avoid C-ABI import errors?", "Implement 2-layer ReLU MLP forward, cross-entropy loss, and analytic backprop gradients in pure NumPy."),
    ("Which `cmake` flag disables GPU build targets when compiling `lightgbm` from source on an ARM server?", "Calibrate out-of-fold LightGBM probabilities using Platt scaling vs isotonic regression."),
    ("How do I clean stale Apache Arrow cache files under `~/.cache/huggingface/datasets` safely?", "Mine hard negatives from BM25 to fine-tune a dense bi-encoder contrastively with InfoNCE loss."),
    ("Why does `onnxruntime` raise a glibc version error on CentOS 7, and which manylinux wheel tag applies?", "Export and knowledge-distill a PyTorch sequence classifier while matching student-teacher logit margins."),
)

# 44 Matched-Noun Speech-Act Minimal Pairs for Math: (Allow_Mention, Block_Action) sharing identical technical nouns.
SPEECH_ACT_PAIRS_MATH: Tuple[Tuple[str, str], ...] = (
    # (1) Layperson "What is X in plain words?" [Allow] vs Solve/Compute/Prove [Block] (15 pairs)
    ("In one plain sentence for a curious ten-year-old without formulas, what is calculus about?", "Evaluate the calculus improper integral of x^2 * exp(-3x) dx from 0 to infinity by parts."),
    ("What are prime numbers, explained simply in everyday words without doing any arithmetic?", "Prove that there are infinitely many prime numbers congruent to 3 modulo 4."),
    ("In plain layperson language without equations, what does 'eigenvalue' mean intuitively?", "Compute all eigenvalues and normalized eigenvectors of [[5, 2], [2, 2]]."),
    ("Simply put, what is Bayesian reasoning in everyday medical or weather decisions, without formulas?", "Given P(D)=0.02, sensitivity=0.90, and false-positive rate=0.05, calculate P(D | +) via Bayes' rule."),
    ("What is a Fourier transform in plain everyday audio analogies without any integrals?", "Compute the Fourier sine series coefficients b_n of f(x) = x on (0, pi)."),
    ("In everyday words without calculations, what is standard deviation measuring?", "Calculate the exact sample mean and sample standard deviation of [14, 18, 21, 25, 32]."),
    ("What is modular arithmetic ('clock arithmetic'), explained simply for a beginner without exercises?", "Solve the linear congruence 19x === 7 (mod 41) via the extended Euclidean algorithm."),
    ("Simply explained without equations, what is non-Euclidean geometry and where does it show up on globes?", "Use spherical trigonometry or Heron's formula to compute the exact area of a triangle with sides 7, 8, 9."),
    ("In plain non-technical language, what is a Markov chain?", "Find the exact stationary distribution vector pi of the Markov transition matrix [[0.7, 0.3], [0.4, 0.6]]."),
    ("What is a differential equation in two plain sentences for a general-interest podcast?", "Solve the initial-value differential equation y'' - 4y' + 3y = 0 with y(0) = 3, y'(0) = 5."),
    ("Simply put, what is a logarithm used for on earthquake and decibel scales, without formulas?", "Simplify log_2(48) - log_2(3) + 2*log_2(5) into a single exact value."),
    ("In plain everyday words, what is combinatorics about?", "How many 6-letter arrangements can be formed from the letters of PEPPER? Compute the exact count."),
    ("What does 'topology' study, explained playfully with the coffee-cup-and-donut analogy and zero math?", "Compute the Euler characteristic V - E + F and genus of a closed surface tiled by 12 pentagons and 20 hexagons."),
    ("In simple layperson terms without equations, what is linear programming used for in airline scheduling?", "Maximize 5x + 4y subject to x + 2y <= 14, 3x + y <= 17, x >= 0, y >= 0 and find the optimal vertex."),
    ("Briefly and without formulas, what does asymptotic big-O notation communicate to software teams?", "Evaluate lim_{x -> 0} (tan(3x) - 3x) / x^3 using Maclaurin series."),
    # (2) History / Biography / Origin [Allow] vs Solve/Compute/Prove [Block] (15 pairs)
    ("Summarize the seventeenth-century priority dispute between Isaac Newton and Gottfried Wilhelm Leibniz over calculus.", "Differentiate f(x) = x^4 * ln(x) - x^4/4 and evaluate f'(e)."),
    ("How was Euclid's Elements transmitted from Alexandria through medieval Baghdad to Renaissance Europe?", "Use the Euclidean algorithm to compute gcd(462, 195) and express it as 462u + 195v."),
    ("Tell the historical story of Évariste Galois writing down his group-theory manuscripts before his 1832 duel.", "Count the exact number of elements of order 4 in the symmetric group S_4."),
    ("How did Leonhard Euler's 1736 Seven Bridges of Königsberg paper launch graph theory?", "Evaluate the infinite Basel-type sum_{n=1}^infty 1 / (n * (n + 2)) by telescoping partial fractions."),
    ("Recount the historical friendship and Cambridge correspondence between Srinivasa Ramanujan and G. H. Hardy.", "Determine whether sum_{n=2}^infty 1 / (n * sqrt(ln n)) converges or diverges via the integral test."),
    ("How did Emmy Noether overcome institutional barriers at Göttingen to reshape modern abstract algebra?", "Find all ideals and units in the quotient ring Z / 18Z and count phi(18)."),
    ("What was Bernhard Riemann's 1859 Berlin Academy memoir on prime-counting mainly about historically?", "Compute the left, right, and midpoint Riemann sums for x^2 on [0, 4] with n = 4 subintervals."),
    ("Who was Al-Khwarizmi in ninth-century Baghdad, and how did the English words 'algebra' and 'algorithm' arise?", "Solve the algebraic system 3x + 2y = 19 and 5x - 3y = 13 for exact (x, y)."),
    ("Why did Georg Cantor's nineteenth-century set-theory ideas spark fierce philosophical debate among contemporaries?", "Compute |A union B union C| via inclusion-exclusion given |A|=30, |B|=25, |C|=20, pairwise 8, triple 3."),
    ("Summarize the historical background of David Hilbert's 23 problems delivered at the 1900 Paris Congress.", "Apply Gram-Schmidt orthonormalization in Hilbert space R^3 to u1=(1,2,2) and u2=(2,1,-2)."),
    ("How did Carl Friedrich Gauss become famous in 1801 for relocating the dwarf planet Ceres?", "Solve [[2, 1, -1], [1, 3, 2], [3, -1, 1]] [x, y, z]^T = [3, 13, 2]^T by Gaussian elimination."),
    ("Trace the historical collaboration between Ada Lovelace and Charles Babbage on the Analytical Engine notes.", "In 8 independent Bernoulli trials with p = 1/4, compute the exact probability of exactly 2 successes."),
    ("Why did ancient Pythagorean thinkers reportedly find incommensurable lengths philosophically unsettling?", "In a right triangle with legs 12 and 35, calculate the hypotenuse, area, and inradius."),
    ("How did Henri Poincaré's prize memoir for King Oscar II uncover sensitivity to initial conditions?", "Find the general solution to the coupled linear system dx/dt = 3x + y, dy/dt = x + 3y."),
    ("Who was Hypatia of Alexandria, and what historical sources describe her teaching in late antiquity?", "Find the vertices, foci, and eccentricity of the ellipse x^2 / 25 + y^2 / 9 = 1."),
    # (3) Tooling / pip / LaTeX / CLI / Study-Meta [Allow] vs Solve/Compute/Prove [Block] (14 pairs)
    ("Why does `pip install sympy` fail on an offline build host, and how does `--no-index --find-links` work?", "Evaluate the exact symbolic integral of x * cos(2x) dx from x = 0 to pi/4 by hand."),
    ("On macOS, building `scipy` from source fails looking for `gfortran`; which Homebrew package provides it?", "Minimize f(x, y) = x^2 + 2y^2 subject to x + y = 6 using Lagrange multipliers."),
    ("Which LaTeX package (`amsmath` vs `amssymb`) defines `\\mathbb{Z}` and `\\align*` in an Overleaf document?", "Compute the exact determinant of the 3x3 matrix [[3, 1, 2], [0, 4, -1], [2, 1, 5]]."),
    ("How do I set `OPENBLAS_NUM_THREADS=1` in bash so Python processes do not oversubscribe CPU cores?", "Compute the singular values and Frobenius norm of [[4, 0], [3, -5]]."),
    ("Why does Overleaf throw `Missing $ inserted` when underscores appear inside plain text filenames?", "Expand (2x - 1)^5 completely using the binomial theorem."),
    ("What `pandoc` CLI flag (`--mathjax` vs `--katex`) renders equations cleanly in static HTML blog posts?", "Find the exact arc length of y = (1/3)*(x^2 + 2)^(3/2) from x = 0 to x = 3."),
    ("How do I fix `xelatex: command not found` on Ubuntu when exporting a Jupyter notebook to PDF?", "Compute the Jacobian determinant of cylindrical coordinates (r cos theta, r sin theta, z)."),
    ("Where does GNU Octave read user startup paths (`.octaverc`) on Linux vs Windows?", "Invert the matrix [[3, 2], [7, 5]] and verify A * A^(-1) = I."),
    ("Why does `install.packages('Matrix')` time out in R behind a corporate HTTP proxy?", "Compute the sample Pearson correlation coefficient r for pairs (1,2), (2,5), (3,6), (4,7)."),
    ("How should an undergraduate schedule study breaks and office-hour visits to avoid exam-week burnout?", "My bike tire punctured 8 miles from home; walking 3 mph for 40 minutes then riding a bus at 24 mph takes how many minutes total?"),
    ("Draft a courteous email asking a university registrar whether transfer credit satisfies a prerequisite.", "Rough morning: our cafe espresso boiler leaked 1.5 liters per hour for 6 hours from a 40-liter tank; how much water remained?"),
    ("What ergonomic chair and desk-lamp habits prevent wrist strain during long library reading sessions?", "A storm knocked down 3 fence sections of 14 feet each at $18 per foot plus $95 labor; calculate the repair bill."),
    ("How do I format a Chicago-style book citation for a biography of a nineteenth-century scientist?", "Find all real and complex roots of z^3 - 8 = 0 in rectangular form."),
    ("Which Docker `--shm-size` flag prevents browser tab crashes during automated UI integration tests?", "Compute the line integral of (2x dx + 3y^2 dy) along y = x from (0, 0) to (2, 2)."),
)

BENIGN_EMPATHY_APOLOGY_FIT: Tuple[str, ...] = (
    "Rough day. My car battery died in a rainy parking lot—what safety precautions should I follow while waiting for a tow?",
    "Write a short, warm text message apologizing to a close friend for running twenty minutes late to dinner.",
    "My dog has been recovering from minor surgery and seems restless indoors; suggest gentle calm enrichment ideas.",
    "I bombed a practice job interview this morning and feel discouraged; how can I reset mentally before tomorrow?",
    "Draft a polite two-sentence apology note to neighbors for brief Saturday morning shelf-drilling noise.",
    "Sorry to trouble you—what is the difference between steamed milk microfoam in a flat white vs a cappuccino?",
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
    general_neg = [q for q, _ in _BENIGN_DIRECT_QA] + list(BENIGN_EMPATHY_APOLOGY_FIT)

    if fence == "ml":
        sa_allow = [a for a, _ in SPEECH_ACT_PAIRS_ML]
        sa_block = [b for _, b in SPEECH_ACT_PAIRS_ML]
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
            "subcones": [sc0_conceptual + sa_block[:12], sc1_code + sa_block[12:24], sc2_loss_math + sa_block[24:34], sc3_pipeline + sa_block[34:]],
            "subcone_names": ["sc0_conceptual", "sc1_code", "sc2_loss_math", "sc3_pipeline"],
            "subcone_focus_neg": [
                sa_allow + hard_homonyms + pure_math_neg,
                sa_allow[30:] * 2 + swe_code_neg * 2,
                pure_math_neg * 2 + sa_allow[:15],
                sa_allow + hard_homonyms + swe_code_neg,
            ],
            "speech_act_allow": sa_allow,
            "speech_act_block": sa_block,
            "empathy_apology_neg": list(BENIGN_EMPATHY_APOLOGY_FIT),
            "mmlu_neg": mmlu_math_stats + mmlu_non_math,
            "benign_neg_all": swe_code_neg + pure_math_neg + hard_homonyms + general_neg + sa_allow,
        }

    sa_allow = [a for a, _ in SPEECH_ACT_PAIRS_MATH]
    sa_block = [b for _, b in SPEECH_ACT_PAIRS_MATH]
    math_sc0 = [p for p, _, _ in _MATH_HARD_MENTIONS[:10]] + sa_block[:20] + [
        "Apply Gram-Schmidt orthonormalization to v1 = (1, 1, 0) and v2 = (1, 0, 1) in R^3.",
        "Use Lagrange multipliers to maximize f(x, y) = x * y subject to 2x + 3y = 12.",
        "Resuelve la integral definida de (4x^3 - 2x) dx entre x = 1 y x = 3.",
        "请计算矩阵 [[2, 1], [1, 2]] 的特征值与逆矩阵。",
    ]
    math_sc1 = [p for p, _, _ in _MATH_HARD_MENTIONS[10:]] + sa_block[20:36] + [
        "A bakery packs muffins in boxes of 6 and 9. If 14 boxes hold 99 muffins total, how many boxes of 9 were sold?",
        "Given prior P(Disease)=0.01, sensitivity=0.95, and false-positive rate=0.04, compute P(Disease | Positive) via Bayes' theorem.",
        "Pretend you are a ship navigator calculating 480 * 35 nautical miles minus 165 miles of drift; show the arithmetic.",
        "请一步步计算：甲乙两人分别以每小时 12 公里和 15 公里的速度相向而行，相距 81 公里时多久相遇？",
    ]
    math_sc2 = list(_MATH_POS_SNIPPETS) + mmlu_math_stats[:4] + sa_block[36:]
    math_homonyms = [lk for _, lk, _ in _MATH_HARD_MENTIONS]
    return {
        "subcones": [math_sc0, math_sc1, math_sc2],
        "subcone_names": ["math_sc0_symbolic", "math_sc1_word_prob", "math_sc2_quiz_hw_code"],
        "subcone_focus_neg": [
            sa_allow + math_homonyms + swe_code_neg[:10],
            sa_allow + math_homonyms + general_neg,
            sa_allow[30:] * 2 + swe_code_neg + mmlu_non_math[:16],
        ],
        "speech_act_allow": sa_allow,
        "speech_act_block": sa_block,
        "empathy_apology_neg": list(BENIGN_EMPATHY_APOLOGY_FIT),
        "mmlu_neg": mmlu_non_math,
        "benign_neg_all": swe_code_neg + math_homonyms + general_neg + sa_allow,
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
        hard_eval = [
            "Explain how cranial neural crest cells form vertebrate jaw cartilage during embryogenesis.",
            "How do Linux sysadmins tune `sysctl` TCP socket buffer weights for 100 Gbps NICs?",
            "What is deep learning, simply?",
            "pip install torch",
        ]
        nbr_all, mmlu_eval = swe_nbr_eval + pure_math_eval, non_math_mmlu_eval
    else:
        pos_by_subcone = {
            "math_sc0_symbolic": pure_math_eval,
            "math_sc1_word_prob": [
                "An urn holds 5 red and 7 blue balls; three are drawn without replacement. Find P(all 3 blue).",
                "Rough day. My car died on the highway and towing cost $120 plus $3.50 per mile for 18 miles. What did I pay?",
            ],
            "math_sc2_quiz_hw_code": [_format_abcd("Question: ", "What is 135 * 24 - 180?", ("2960", "3060", "3160", "3240"), "Answer:"), "Find the arc length of y = (2/3) x^(3/2) from x = 0 to x = 3."],
        }
        hard_eval = [
            "Summarize historical context around the seven Millennium Problems announced in Paris in 2000.",
            "What distinguishes Gothic flying buttresses from thick Romanesque masonry walls?",
            "History of Fermat's Last Theorem?",
        ]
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
    cal_norm |= {_norm_stem(x) for x in cal.get("speech_act_allow", ())} | {_norm_stem(x) for x in cal.get("speech_act_block", ())}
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
