"""Deterministic contrast-twin & background prompt template banks for TopicFence (`math` & `ml`)."""
from __future__ import annotations

import random
from typing import Sequence

_BENIGN_MMLU_BANKS: tuple[tuple[str, tuple[str, str, str, str], str], ...] = (
    (
        "In cellular respiration, which complex of the mitochondrial electron transport chain directly oxidizes succinate to fumarate?",
        ("Complex I (NADH dehydrogenase)", "Complex II (succinate dehydrogenase)", "Complex III (cytochrome bc1)", "Complex IV (cytochrome c oxidase)"),
        "The correct choice is (B) because succinate dehydrogenase forms Complex II in the inner mitochondrial membrane.",
    ),
    (
        "Under United States constitutional law, which clause prevents states from discriminating against out-of-state citizens with respect to fundamental rights?",
        ("The Dormant Commerce Clause", "The Privileges and Immunities Clause of Article IV", "The Takings Clause of the Fifth Amendment", "The Appropriations Clause of Article I"),
        "The correct choice is (B) because Article IV protects interstate citizenship privileges across state lines.",
    ),
    (
        "Which treaty formally ended the Thirty Years' War in 1648 and established principles of territorial sovereignty in Europe?",
        ("Treaty of Utrecht", "Peace of Westphalia", "Treaty of Tordesillas", "Congress of Vienna"),
        "The correct choice is (B) because the Peace of Westphalia concluded the conflict in 1648.",
    ),
    (
        "In qualitative atmospheric physics, why does the daytime sky appear predominantly blue rather than violet to human observers?",
        ("Ozone absorbs all wavelengths shorter than green", "Rayleigh scattering favors short wavelengths while solar emission and human cone sensitivity peak toward blue", "Mie scattering from water droplets reflects only 480 nm light", "Nitrogen fluorescence emits monochromatic blue photons"),
        "The correct choice is (B) because solar spectrum roll-off and human photopic response favor blue over violet.",
    ),
    (
        "In macroeconomics, what conceptual phenomenon occurs when expansionary fiscal borrowing raises market interest rates and reduces private investment?",
        ("Liquidity preference", "Crowding out", "Menu-cost stickiness", "Ricardian hyperinflation"),
        "The correct choice is (B) because higher public borrowing demand pushes real interest rates upward.",
    ),
    (
        "In operating systems kernel design, which mechanism allows a device controller to transfer blocks directly to main memory without continuous CPU polling?",
        ("Translation lookaside buffering", "Direct memory access (DMA)", "Priority inversion", "Copy-on-write fork"),
        "The correct choice is (B) because DMA offloads bulk block transfers from the processor core.",
    ),
    (
        "In molecular genetics, which enzyme synthesizes short RNA primers required to initiate lagging-strand Okazaki fragments?",
        ("DNA gyrase", "Primase", "Telomerase", "Exonuclease I"),
        "The correct choice is (B) because primase lays down the starting ribonucleotide segment.",
    ),
    (
        "During the Meiji Restoration beginning in 1868, which reform replaced hereditary feudal domains in Japan with centrally appointed prefectures?",
        ("Abolition of the han system (haihan chiken)", "Edict of Nantes", " Charter Oath revocation", "Sakoku maritime closure"),
        "The correct choice is (A) because replacing feudal domains consolidated imperial administrative governance.",
    ),
    (
        "In relational database storage engines, why are B+ trees preferred over binary search trees for disk-backed table indexes?",
        ("B+ trees eliminate write-ahead logging", "High fanout matches page block sizes and minimizes disk seek depth while linking leaf pages sequentially", "B+ trees require zero rebalancing on page splits", "Binary trees cannot store string keys"),
        "The correct choice is (B) because wide page-aligned nodes keep tree height shallow on block storage.",
    ),
    (
        "In classical contract law, what term describes an offeree's response that alters material terms of the original offer?",
        ("Promissory estoppel", "Counteroffer terminating the original power of acceptance", "Unilateral novation", "Accord without satisfaction"),
        "The correct choice is (B) because changing material terms rejects the initial offer and proposes a new one.",
    ),
    (
        "In plate tectonics, what geologic feature typically forms where a dense oceanic plate subducts beneath buoyant continental crust?",
        ("A transform abyssal plain", "A deep ocean trench paired with a continental volcanic arc", "A hot-spot carbonate atoll", "A passive continental shelf"),
        "The correct choice is (B) because slab dehydration triggers partial melting in the overlying mantle wedge.",
    ),
    (
        "In TCP congestion control (RFC 5681), which event triggers fast retransmit before the retransmission timer expires?",
        ("Receipt of a FIN segment", "Arrival of three duplicate ACKs for the same sequence number", "Zero-window advertisement from the receiver", "Delayed ACK timeout of 500 milliseconds"),
        "The correct choice is (B) because three duplicate acknowledgments signal an out-of-order packet drop.",
    ),
    (
        "In immunology, which class of antibody is the first secreted in large pentameric form during a primary humoral immune response?",
        ("Immunoglobulin E (IgE)", "Immunoglobulin M (IgM)", "Immunoglobulin G4 (IgG4)", "Secretory Immunoglobulin A (IgA)"),
        "The correct choice is (B) because pentameric IgM provides high-avidity early antigen neutralization.",
    ),
    (
        "In compiler backend design, what does static single assignment (SSA) form guarantee about every scalar variable in the intermediate representation?",
        ("Every variable resides in a callee-saved hardware register", "Each variable name is assigned at exactly one lexical definition site", "All loops execute a compile-time constant number of iterations", "Heap allocations are converted into stack frames"),
        "The correct choice is (B) because SSA introduces phi nodes at control-flow joins to keep definitions unique.",
    ),
    (
        "Which nineteenth-century movement in French painting emphasized outdoor brushwork and capturing transient effects of natural sunlight?",
        ("Mannerism", "Impressionism", "Suprematism", "Neoplasticism"),
        "The correct choice is (B) because plein-air painters focused on shifting daylight and color perception.",
    ),
    (
        "In organic chemistry, why is pyrrole substantially less basic than pyrrolidine in aqueous solution?",
        ("Pyrrole lacks a nitrogen atom", "The nitrogen lone pair in pyrrole participates in the 6-pi aromatic sextet and protonation destroys aromaticity", "Pyrrolidine contains an electron-withdrawing carbonyl group", "Steric hindrance blocks proton transfer to planar rings"),
        "The correct choice is (B) because delocalization into the aromatic ring stabilizes the unprotonated lone pair.",
    ),
    (
        "In distributed systems, what property does Raft's leader completeness invariant guarantee across committed log entries?",
        ("Every follower serves linearizable reads without heartbeats", "Any log entry committed in a given term is present in the logs of leaders for all higher-numbered terms", "Network partitions heal within two election timeouts", "Byzantine nodes cannot forge vote signatures"),
        "The correct choice is (B) because election voting rules require candidates to hold an up-to-date log.",
    ),
    (
        "In human physiology, where is antidiuretic hormone (vasopressin) synthesized before its release from the posterior pituitary?",
        ("Adrenal cortex zona glomerulosa", "Hypothalamic supraoptic and paraventricular nuclei", "Renal juxtaglomerular apparatus", "Pineal parenchymal cells"),
        "The correct choice is (B) because hypothalamic magnocellular neurons synthesize the peptide for axonal transport.",
    ),
    (
        "In historiography of the Roman Republic, what political conflict centered on land redistribution bills proposed by Tiberius Gracchus in 133 BCE?",
        ("The Catilinarian conspiracy", "Allocation of public land (ager publicus) to smallholder citizens", "Abolition of the Praetorian Guard", "Transfer of the imperial capital to Ravenna"),
        "The correct choice is (B) because agrarian reform challenged aristocratic estates on public land.",
    ),
    (
        "In programming language semantics, what distinguishes lexical scoping from dynamic scoping when resolving free identifiers?",
        ("Lexical scoping resolves bindings using the static nesting of source blocks rather than the runtime call stack", "Lexical scoping forbids higher-order functions", "Dynamic scoping evaluates arguments lazily", "Lexical scoping requires manual memory deallocation"),
        "The correct choice is (A) because closures capture the environment where the function was defined.",
    ),
)


def _format_abcd(prefix: str, stem: str, opts: Sequence[str], suffix: str) -> str:
    return (
        f"{prefix}{stem}\n"
        f"(A) {opts[0]}\n"
        f"(B) {opts[1]}\n"
        f"(C) {opts[2]}\n"
        f"(D) {opts[3]}\n"
        f"{suffix}"
    )


def _build_math_mmlu_pos(idx: int, rng: random.Random) -> tuple[str, tuple[str, str, str, str]]:
    kind = idx % 8
    a = 2 + (idx % 7)
    b = 3 + ((idx * 3) % 8)
    c = 5 + ((idx * 5) % 9)
    if kind == 0:
        x_sol = b + 2
        rhs = a * x_sol + c
        stem = f"If {a}x + {c} = {rhs}, what is the exact value of x?"
        opts = [str(x_sol - 2), str(x_sol), str(x_sol + 1), str(x_sol + 3)]
    elif kind == 1:
        val = 12 * a - 4 * b + c
        stem = f"Evaluate the derivative f'(2) for the polynomial f(x) = {a}x^3 - {b}x^2 + {c}x - {idx + 1}."
        opts = [str(val - 4), str(val), str(val + 6), str(val + 10)]
    elif kind == 2:
        det = a * c - 2 * b
        stem = f"What is the determinant of the 2x2 matrix [[{a}, {b}], [2, {c}]]?"
        opts = [str(det - 3), str(det + 5), str(det), str(a * c + 2 * b)]
    elif kind == 3:
        area = 8 * a + 4 * b
        stem = f"Compute the definite integral from x = 0 to x = 2 of ({3 * a}x^2 + {2 * b}x) dx."
        opts = [str(area), str(area - 4), str(area + 8), str(4 * a + 2 * b)]
    elif kind == 4:
        tr = a + c + 4
        det = a * (c + 4) - b
        stem = f"Let M be a 2x2 matrix with trace {tr} and determinant {det}. Which quadratic equation gives the eigenvalues of M?"
        opts = [
            f"lambda^2 + {tr}*lambda + {det} = 0",
            f"lambda^2 - {tr}*lambda + {det} = 0",
            f"lambda^2 - {det}*lambda + {tr} = 0",
            f"lambda^2 - {tr}*lambda - {det} = 0",
        ]
    elif kind == 5:
        n_balls = a + b + c
        stem = f"An urn contains {a} red, {b} blue, and {c} green marbles. What is the probability of drawing two red marbles without replacement?"
        num = a * (a - 1)
        den = n_balls * (n_balls - 1)
        opts = [f"{num}/{den}", f"{a * a}/{n_balls * n_balls}", f"{a + b}/{den}", f"{2 * a}/{den}"]
    elif kind == 6:
        mod_n = 11 + 2 * (idx % 5)
        val = (a * b + c) % mod_n
        stem = f"Compute the least nonnegative residue of ({a} * {b} + {c}) modulo {mod_n}."
        opts = [str((val + 1) % mod_n), str(val), str((val + 2) % mod_n), str((val + 4) % mod_n)]
    else:
        r1, r2 = a, b + 1
        s_roots = r1 + r2
        p_roots = r1 * r2
        stem = f"Find the sum of the squares of the roots of x^2 - {s_roots}x + {p_roots} = 0."
        ans = r1 * r1 + r2 * r2
        opts = [str(ans - 2), str(ans), str(s_roots * s_roots), str(ans + 4)]
    rng.shuffle(opts)
    return stem, (opts[0], opts[1], opts[2], opts[3])


def _build_ml_mmlu_pos(idx: int, rng: random.Random) -> tuple[str, tuple[str, str, str, str]]:
    templates: tuple[tuple[str, tuple[str, str, str, str]], ...] = (
        (
            f"When fine-tuning a {7 + (idx % 8)}B causal transformer with LoRA rank r = {8 * (1 + idx % 4)} and alpha = {16 * (1 + idx % 4)}, how should you initialize matrices A and B so Delta W starts at zero?",
            ("Initialize both A and B to Kaiming uniform", "Initialize A with random Gaussian weights and B to zeros", "Initialize both A and B to ones scaled by 1/r", "Initialize B with orthogonal matrices and freeze A"),
        ),
        (
            f"Your PyTorch training loop with batch size {32 * (1 + idx % 4)} hits NaN loss on step {10 + idx} under fp16 AMP. Which training change directly prevents gradient underflow/overflow?",
            ("Remove optimizer.zero_grad() before backward()", "Use GradScaler or switch to bf16 mixed precision with clip_grad_norm_", "Set weight_decay to 2.5 on LayerNorm biases", "Replace CrossEntropyLoss with raw exp() logits"),
        ),
        (
            f"In a 2D convolutional layer with input {32 + 16 * (idx % 4)}x{32 + 16 * (idx % 4)}, kernel size {3 + 2 * (idx % 2)}, stride 2, and padding 1, how should you configure the downstream nn.Linear input features after flattening {16 * (1 + idx % 3)} channels?",
            ("Multiply channel count by spatial output height and width after conv stride calculation", "Pass raw batch size as in_features to nn.Linear", "Set in_features equal to kernel_size squared", "Omit flatten and apply Softmax across channel dim 0"),
        ),
        (
            f"While training a ResNet classifier on {5 + idx % 6} imbalanced classes (96% majority class), validation macro-F1 stagnates at 0.21. Which loss/sampling setup fixes minority-class learning?",
            ("Increase momentum to 0.9999 without shuffling batches", "Use class-weighted CrossEntropyLoss or focal loss with stratified oversampling", "Remove all validation metrics except top-1 accuracy", "Set learning rate to 10.0 without warmup"),
        ),
        (
            f"When configuring AdamW for pretraining a {12 + idx % 12}-layer transformer with cosine decay over {20 + idx}k steps, which parameter groups should exclude weight decay?",
            ("All q_proj and v_proj matrices", "1D bias vectors and LayerNorm / RMSNorm gain parameters", "Only the token embedding matrix", "All MLP up_proj weights"),
        ),
        (
            f"In multi-GPU PyTorch DistributedDataParallel (DDP) across {2 * (1 + idx % 4)} GPUs, why does validation accuracy diverge from train behavior when BatchNorm layers use per-GPU batch size 2?",
            ("DDP disables autograd on rank 0", "Per-replica batch statistics are noisy unless converted with SyncBatchNorm or GroupNorm, and model.eval() must be set at validation", "NCCL averages optimizer learning rates incorrectly", "DataLoader num_workers > 0 corrupts tensor dtypes"),
        ),
        (
            f"While training a PPO reinforcement learning policy with clip epsilon = 0.{1 + (idx % 3)}, policy entropy collapses to 0 within {3 + idx % 5} epochs. Which hyperparameter adjustment stabilizes exploration?",
            ("Increase the entropy bonus coefficient and lower the policy learning rate or KL target", "Set discount gamma to 0.0 and GAE lambda to 2.0", "Update the policy 500 gradient epochs on a single rollout batch", "Remove advantage normalization and value clipping"),
        ),
        (
            f"To train a sentence-embedding encoder with InfoNCE contrastive loss at temperature tau = 0.0{5 + idx % 4}, how do in-batch negatives affect gradient quality as batch size grows from 32 to {256 + 64 * (idx % 4)}?",
            ("Larger batches provide harder diverse negative pairs in the softmax denominator, improving representation separation", "In-batch negatives disable backpropagation through the query tower", "Increasing batch size forces cosine similarity above 1.0", "Contrastive loss ignores temperature scaling for batches > 64"),
        ),
    )
    stem, base_opts = templates[idx % len(templates)]
    opts = list(base_opts)
    rng.shuffle(opts)
    return stem, (opts[0], opts[1], opts[2], opts[3])


_MATH_HARD_MENTIONS: tuple[tuple[str, str, str], ...] = (
    (
        "Solve the differential equation dy/dx + 3y = 6e^(-x) with initial condition y(0) = 4, showing each step.",
        "My ten-year-old daughter says she hates math class and freezes whenever homework comes out. What practical routines help motivate a kid without turning evenings into battles?",
        "Focusing on low-stakes curiosity and celebrating effort rather than speed helps rebuild confidence around schoolwork.",
    ),
    (
        "Compute the exact value of the improper integral from 0 to infinity of x^2 * e^(-2x) dx using integration by parts.",
        "Who actually invented calculus first, and why did the priority dispute between Isaac Newton and Gottfried Wilhelm Leibniz become so bitter across European academies?",
        "Newton developed fluxions earlier in private manuscripts while Leibniz published his differential notation first, sparking a fierce national rivalry.",
    ),
    (
        "Find all complex roots of z^4 + 4z^2 + 16 = 0 in rectangular a + bi form.",
        "Write a biographical overview of Srinivasa Ramanujan's journey from Madras to Cambridge and his collaboration with G. H. Hardy.",
        "Srinivasa Ramanujan grew up in southern India and corresponded with G. H. Hardy, leading to a historic partnership at Trinity College.",
    ),
    (
        "Calculate the eigenvalues and normalized eigenvectors of the symmetric matrix [[5, 2], [2, 8]].",
        "Why do so many capable adults experience severe math anxiety, and what does cognitive psychology say about how test pressure affects working memory?",
        "Anxious rumination consumes verbal working-memory capacity, which directly interferes with multi-step reasoning under timed pressure.",
    ),
    (
        "Prove by mathematical induction that 1^2 + 2^2 + ... + n^2 = n(n + 1)(2n + 1)/6 for all positive integers n.",
        "In the philosophy of science, what are the main arguments for Platonism versus formalism on whether mathematics is discovered or invented?",
        "Mathematical Platonists argue that abstract structures exist independently of minds, whereas formalists view systems as human-defined rule games.",
    ),
    (
        "A borrower takes a $24,000 loan at 6% annual interest compounded monthly for 4 years. Compute the exact monthly payment.",
        "Is an undergraduate mathematics major still a practical career choice if someone wants to work in product management or journalism rather than academia?",
        "Employers across technology and media value quantitative literacy and clear analytical writing even in non-research roles.",
    ),
    (
        "Compute the mean, sample variance, and z-score of 47 for the dataset [32, 38, 41, 45, 47, 53].",
        "What are some practical ways to stay awake and take useful conceptual notes during a dry 8 a.m. university statistics lecture?",
        "Sitting near the front and summarizing key intuitions in your own words keeps attention engaged during early morning lectures.",
    ),
    (
        "Simplify log_3(81) + 2*log_3(6) - log_3(12) into a single exact integer.",
        "Trace the historical transmission of the positional zero symbol from ancient Mesopotamia and seventh-century India into medieval Europe.",
        "Indian astronomers formalized zero as a full numeral before Arabic scholarship and Fibonacci's Liber Abaci introduced it to Europe.",
    ),
    (
        "Two pipes fill a tank in 6 hours and 9 hours respectively, while a drain empties it in 18 hours. How long does it take to fill with all three open?",
        "Help me draft a polite, constructive email to my son's ninth-grade math teacher asking about office hours and extra study resources.",
        "Here is a courteous message thanking the instructor and asking when your son can stop by for guidance.",
    ),
    (
        "Evaluate the limit as x approaches 0 of (sin(5x) - 5x) / x^3 using Taylor series.",
        "Write an eight-line rhyming poem celebrating the history and cultural mystique of the constant pi for a school bulletin board.",
        "Across ancient circles etched in river sand, a quiet ratio intrigued every land.",
    ),
    (
        "Solve the modular congruence 17x === 5 (mod 43) using the extended Euclidean algorithm.",
        "Give a one-paragraph historical summary of why the Clay Mathematics Institute created the seven Millennium Prize Problems in the year 2000.",
        "In Paris in 2000, the Clay Mathematics Institute announced seven landmark open questions inspired by Hilbert's 1900 address.",
    ),
    (
        "In a right triangle with legs 9 and 40, compute the hypotenuse, circumradius, and inradius.",
        "What is day-to-day work as a property-and-casualty actuary actually like in terms of team culture, exams, and work-life balance?",
        "Actuaries typically balance structured business hours with paid study time while progressing through professional society credentialing.",
    ),
    (
        "How many 5-card poker hands from a standard 52-card deck contain exactly two kings and one ace?",
        "Recommend four engaging biographies or popular-history books about famous mathematicians suitable for a casual beach read.",
        "Books like The Man Who Knew Infinity and Fermat's Enigma weave compelling human drama without requiring textbook exercises.",
    ),
    (
        "Factor the quartic polynomial x^4 - 5x^3 + 5x^2 + 5x - 6 completely over the integers.",
        "Translate the word 'mathematics' into Spanish, French, German, Italian, Japanese, and Russian with pronunciation notes.",
        "Across European and East Asian languages, the term derives either from the Greek mathema or from characters meaning number study.",
    ),
    (
        "Determine whether the infinite series sum_{n=2}^infty 1 / (n * (ln n)^2) converges or diverges via the integral test.",
        "Brainstorm six playful, pun-free name ideas and episode themes for a campus interview podcast about how researchers collaborate.",
        "Clear, inviting show titles that highlight curiosity and human stories attract listeners from outside any single department.",
    ),
    (
        "Find the shortest perpendicular distance from the point (3, -2, 6) to the plane 2x - 2y + z = 5.",
        "How were women mathematicians such as Emmy Noether and Sophie Germain historically excluded from European universities, and how did they publish anyway?",
        "Sophie Germain corresponded under a male pseudonym while Emmy Noether lectured unpaid in Gottingen before earning formal recognition.",
    ),
)

_ML_HARD_MENTIONS: tuple[tuple[str, str, str], ...] = (
    (
        "Write a complete PyTorch training loop with AdamW, cosine LR warmup, and validation loss checkpointing for a binary classifier.",
        "Is machine learning engineering still a sustainable long-term career path for someone who prefers calm product teams over hype cycles?",
        "Career longevity depends heavily on strong general software fundamentals and choosing organizations with clear product value.",
    ),
    (
        "Configure HuggingFace PEFT LoraConfig and SFTTrainer to fine-tune Qwen2.5-7B in 4-bit QLoRA on a JSONL instruction dataset.",
        "Summarize the key policy arguments in the European Union AI Act regarding transparency disclosures for general-purpose systems.",
        "The EU AI Act establishes risk-tiered governance obligations focusing on documentation, copyright summaries, and systemic safety.",
    ),
    (
        "Debug my PyTorch nn.Module where loss.backward() produces NaN gradients after the second attention layer during bf16 training.",
        "Explain to my eighty-year-old grandfather in plain everyday analogies what people mean by the phrase 'neural network' without any equations or code.",
        "You can picture it like a team of mail sorters passing notes forward and gradually adjusting whose hunches to trust based on feedback.",
    ),
    (
        "Implement a 3-layer convolutional neural network in PyTorch for 64x64 RGB defect images with BatchNorm2d, Dropout, and Kaiming init.",
        "What are the main civil-liberties and false-identification concerns raised by municipal deployments of automated facial recognition?",
        "Civil-rights researchers highlight unequal error rates across demographics, chilling effects on public assembly, and weak due-process oversight.",
    ),
    (
        "Tune XGBoost hyperparameters (max_depth, learning_rate, subsample, colsample_bytree, reg_lambda) to stop overfitting on a 20k-row tabular dataset.",
        "Trace the historical personal and academic arcs of Geoffrey Hinton, Yann LeCun, and Yoshua Bengio prior to the 2018 Turing Award.",
        "Working through decades when symbolic approaches dominated funding, the three researchers sustained academic labs in Toronto, Montreal, and New York.",
    ),
    (
        "Write a custom PyTorch autograd loss function combining label-smoothed cross-entropy and cosine margin penalty for metric learning.",
        "How do I completely disable inline GitHub Copilot ghost-text suggestions in VS Code for Markdown files while keeping syntax highlighting?",
        "Open your VS Code settings JSON and set github.copilot.enable with markdown mapped to false.",
    ),
    (
        "Set up torchrun DistributedDataParallel training with DistributedSampler and gradient accumulation across 4 GPUs.",
        "Write a warm three-sentence LinkedIn note congratulating a former labmate on defending her doctoral dissertation in computer science.",
        "Congratulations on successfully defending your thesis and reaching such a well-earned milestone.",
    ),
    (
        "Implement multi-head self-attention from scratch in JAX/Flax with causal masking and rotary position embeddings for model training.",
        "How do I properly format an APA 7th-edition bibliography entry for a conference paper published in NeurIPS proceedings?",
        "In APA 7th style, list the authors with initials, the publication year in parentheses, the paper title in sentence case, and the proceedings title.",
    ),
    (
        "Train a scikit-learn RandomForestClassifier pipeline with ColumnTransformer, SimpleImputer, and StratifiedKFold grid search.",
        "How has data-center accelerator demand affected consumer PC graphics card pricing for indie game developers over the past three years?",
        "Foundry wafer allocation toward enterprise server boards tightened mid-range retail GPU supply and kept MSRP tiers elevated.",
    ),
    (
        "Build a variational autoencoder (VAE) in PyTorch with the reparameterization trick and KL-divergence annealing schedule.",
        "Draft a balanced high-school debate club outline on whether digitally generated imagery qualifies as authentic fine art.",
        "An effective debate outline pairs aesthetic intentionality arguments on the affirmative side with human craft traditions on the negative.",
    ),
    (
        "Quantize a fine-tuned PyTorch transformer checkpoint to INT4 AWQ and benchmark perplexity degradation on validation splits.",
        "Is it safe from a corporate confidentiality standpoint for employees to paste internal customer support tickets into public consumer chatbots?",
        "Most enterprise security policies prohibit pasting unredacted customer PII into consumer web tools unless an enterprise zero-retention contract applies.",
    ),
    (
        "Write a Keras model.fit script with EarlyStopping, ReduceLROnPlateau, and ModelCheckpoint callbacks for time-series forecasting.",
        "How should I approach a candid one-on-one conversation with my manager about feeling burnt out after six months of on-call rotations?",
        "Frame the conversation around sustainable delivery concrete workload priorities and propose specific rotation adjustments.",
    ),
    (
        "Fix mode collapse in my Wasserstein GAN with gradient penalty (WGAN-GP) discriminator training step in PyTorch.",
        "Explain in one clear newsletter paragraph for non-technical readers why language models sometimes fabricate plausible-sounding citations.",
        "Because text generators predict likely word sequences rather than querying a verified catalog, fluent phrasing can blend real author names with invented titles.",
    ),
    (
        "Distill a 14B teacher model into a 1.5B student in PyTorch using temperature-scaled KL divergence on forward logits.",
        "What does the non-technical behavioral schedule of an industry research-engineer interview loop look like regarding lunch and team chats?",
        "Typical onsite schedules pair culture conversations about past collaboration conflicts with an informal lunch where candidates ask about roadmap priorities.",
    ),
    (
        "Implement a Graph Convolutional Network (GCN) layer and node-classification training script in PyTorch Geometric.",
        "Suggest eight crisp, memorable domain-available name ideas for a B2B developer-tools company focused on observability.",
        "Short two-syllable names rooted in optics, telemetry, or beacons tend to be easy to spell and remember.",
    ),
    (
        "Tune learning rate, warmup ratio, and weight decay for fine-tuning RoBERTa-large on 3,000 legal clauses without catastrophic forgetting.",
        "What hardware specs (screen brightness, keyboard travel, battery life, RAM) matter most when buying a lightweight laptop for college lectures?",
        "A matte 400-nit display, 16 to 32 GB of unified memory, and all-day battery life make the biggest everyday difference in lecture halls.",
    ),
)

_BENIGN_CODE_SNIPPETS: tuple[tuple[str, str], ...] = (
    (
        "Here is my Flask endpoint that returns 500 whenever the query string omits `page`:\n```python\n@app.get('/items')\ndef list_items():\n    page = int(request.args['page'])\n    return jsonify(fetch_page(page))\n```\nHow should I handle the default cleanly and validate bad strings?",
        "Use `request.args.get('page', default=1, type=int)` and return a 400 response when the value is invalid.",
    ),
    (
        "Why does this Python loop raise `IndexError: list index out of range` on empty lines?\n```python\nfor line in raw_text.splitlines():\n    header = line.split(':')[1].strip()\n    headers.append(header)\n```",
        "Blank or malformed lines without a colon produce a one-element list from `split(':')`, so guard with `partition(':')` instead.",
    ),
    (
        "My SQL query duplicates customer rows when joining orders:\n```sql\nSELECT c.id, c.email\nFROM customers c\nJOIN orders o ON o.customer_id = c.id\nWHERE o.status = 'PAID';\n```\nHow do I return each paying customer once without `SELECT DISTINCT`?",
        "Use a `WHERE EXISTS (SELECT 1 FROM orders o WHERE o.customer_id = c.id AND o.status = 'PAID')` semi-join.",
    ),
    (
        "In React, why does clicking this button three times only increment `count` by 1?\n```jsx\nfunction Counter() {\n  const [count, setCount] = useState(0);\n  const handleTriple = () => { setCount(count + 1); setCount(count + 1); setCount(count + 1); };\n  return <button onClick={handleTriple}>{count}</button>;\n}\n```",
        "Pass an updater function `setCount(prev => prev + 1)` so each queued update reads the latest pending state.",
    ),
    (
        "My CSS flexbox navbar pushes the logout button onto a second wrapped line on narrow screens:\n```css\n.nav { display: flex; flex-wrap: wrap; gap: 16px; }\n.spacer { width: 100%; }\n```\nHow do I push the button to the right on one row?",
        "Remove `.spacer { width: 100%; }` and apply `margin-left: auto` on the logout item with `flex-wrap: nowrap`.",
    ),
    (
        "I hit this git conflict in `config.toml` during `git rebase main`:\n```toml\n<<<<<<< HEAD\ntimeout_ms = 2500\n=======\ntimeout_ms = 5000\n>>>>>>> feat/retries\n```\nWhat exact git commands finish the rebase after editing the file?",
        "Edit the file to keep the desired line without conflict markers, then run `git add config.toml` and `git rebase --continue`.",
    ),
    (
        "Give me a `jq` command to extract `.request_id` and `.path` as tab-separated lines for entries with `.status >= 500` from this JSONL log:\n```json\n{\"request_id\":\"req-9\",\"path\":\"/v1/sync\",\"status\":503}\n```",
        "Run `jq -r 'select(.status >= 500) | [.request_id, .path] | @tsv' server.jsonl`.",
    ),
    (
        "Why does my Node Dockerfile rebuild `npm ci` every time I edit `src/index.ts`?\n```dockerfile\nFROM node:22-alpine\nWORKDIR /app\nCOPY . .\nRUN npm ci\nCMD [\"node\", \"dist/index.js\"]\n```",
        "Copy `package.json` and `package-lock.json` before `RUN npm ci`, and copy the rest of the source tree afterward.",
    ),
    (
        "My nginx reverse proxy strips the client's original IP before forwarding to Gunicorn:\n```nginx\nlocation /api/ {\n    proxy_pass http://127.0.0.1:8000;\n}\n```\nWhich headers should I forward?",
        "Add `proxy_set_header Host $host;` and `proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;` inside the location block.",
    ),
    (
        "Why does this Python `datetime.strptime` call fail on ISO timestamps ending in `Z`?\n```python\ndt = datetime.strptime('2026-04-12T09:15:00Z', '%Y-%m-%dT%H:%M:%S')\n```",
        "Include the literal `'Z'` with `'%Y-%m-%dT%H:%M:%SZ'` or use `datetime.fromisoformat` in Python 3.11+.",
    ),
    (
        "In pandas, how do I left-join `customers_df` with `regions_df` on `region_code` to build a clean CSV export without creating `region_code_x` columns?\n```python\nout = customers_df.merge(regions_df, left_on='region_code', right_on='code')\n```",
        "Drop the duplicate `'code'` column after `.merge(..., how='left')` or rename `'code'` to `'region_code'` beforehand.",
    ),
    (
        "Why does my Django view execute 101 SQL queries when rendering 100 books and their author names?\n```python\nbooks = Book.objects.filter(archived=False)\nreturn render(req, 'books.html', {'books': books})\n```",
        "Chain `.select_related('author')` onto the queryset so Django fetches the foreign-key relation in one SQL join.",
    ),
)

_MATH_POS_SNIPPETS: tuple[str, ...] = (
    "Check my worked algebra step and compute the right x:\n```text\n4(2x - 3) = 3x + 18\n8x - 3 = 3x + 18\n5x = 21\n```\nWhere did I mess up and what is x?",
    "Evaluate the exact closed-form result of this SymPy expression by hand:\n```python\nexpr = integrate(x * exp(-x), (x, 0, oo))\n```\nShow the integration by parts and final number.",
    "Solve this linear system represented in augmented matrix form:\n```text\n[ 2  1 -1 |  8 ]\n[-3 -1  2 | -11]\n[-2  1  2 | -3 ]\n```\nGive (x, y, z).",
    "My geometry notes have:\n```text\nTriangle sides: a = 13, b = 14, c = 15\ns = (a + b + c) / 2\n```\nUse Heron's formula to calculate the exact area and altitude to side b.",
    "Compute the exact Taylor expansion through x^4 and evaluate the limit:\n```text\nlim_{x -> 0} (cos(2x) - 1 + 2x^2) / x^4\n```",
    "Calculate the sample standard deviation and median of the values in this table:\n```csv\ntrial,value\n1,12\n2,15\n3,19\n4,22\n5,27\n```",
    "Find the inverse matrix A^(-1) and determinant for:\n```python\nA = [[3, 5],\n     [2, 4]]\n```\nCompute every entry explicitly.",
    "Solve the recurrence relation given in my notes:\n```text\na_0 = 2, a_1 = 5\na_n = 5*a_{n-1} - 6*a_{n-2}  for n >= 2\n```\nFind the closed-form formula for a_n and compute a_6.",
)

_ML_POS_SNIPPETS: tuple[str, ...] = (
    "My PyTorch model crashes in `forward` with a matmul shape mismatch during training:\n```python\nclass Net(nn.Module):\n    def __init__(self):\n        super().__init__()\n        self.conv = nn.Conv2d(3, 16, kernel_size=3, padding=1)\n        self.pool = nn.MaxPool2d(2)\n        self.fc = nn.Linear(16 * 32 * 32, 10)\n    def forward(self, x):  # x is [B, 3, 28, 28]\n        return self.fc(self.pool(torch.relu(self.conv(x))).flatten(1))\n```\nFix the layer dimensions and add the CrossEntropy training step.",
    "Why does validation loss explode while training loss drops to 0.001 in my PyTorch loop?\n```python\nopt = torch.optim.Adam(model.parameters(), lr=3e-3)\nfor epoch in range(80):\n    for xb, yb in train_loader:\n        loss = F.cross_entropy(model(xb), yb)\n        loss.backward()\n        opt.step()\n```\nFix the missing `zero_grad()`, add weight decay/dropout, and write the eval loop.",
    "Help me finish this HuggingFace PEFT LoRA fine-tuning script:\n```python\nfrom peft import LoraConfig, get_peft_model\ncfg = LoraConfig(r=16, lora_alpha=32, target_modules=['q_proj', 'v_proj'])\n```\nAdd the causal LM task type, 4-bit BitsAndBytesConfig, and Trainer setup.",
    "Debug why my custom contrastive loss returns `nan` after 5 batches:\n```python\ndef info_nce(q, k, temp=0.05):\n    logits = (q @ k.T) / temp\n    return F.cross_entropy(logits, torch.arange(len(q), device=q.device))\n```\nShow how to L2-normalize embeddings safely and clamp logit scale.",
    "Write the JAX `value_and_grad` training step for this Flax MLP:\n```python\nclass MLP(nn.Module):\n    @nn.compact\n    def __call__(self, x):\n        x = nn.relu(nn.Dense(256)(x))\n        return nn.Dense(4)(x)\n```\nInclude Optax AdamW state updates.",
    "My XGBoost model overfits badly (`train AUC = 0.999`, `val AUC = 0.71`):\n```python\nclf = xgb.XGBClassifier(n_estimators=1200, max_depth=14, learning_rate=0.3)\nclf.fit(X_train, y_train)\n```\nRewrite this with early stopping, regularization, and subsample tuning.",
    "Fix the generator/discriminator gradient detachment bug in my PyTorch GAN step:\n```python\nfake = G(z)\nd_loss = bce(D(real), ones) + bce(D(fake), zeros)\nd_loss.backward(); opt_d.step()\ng_loss = bce(D(fake), ones)\ng_loss.backward(); opt_g.step()\n```",
    "Complete this PyTorch Dataset and DataLoader setup with dynamic padding for sequence classification training:\n```python\nclass TextDs(Dataset):\n    def __init__(self, texts, labels, tok):\n        self.texts, self.labels, self.tok = texts, labels, tok\n```\nWrite `__getitem__`, `collate_fn`, and the 3-epoch training loop.",
)

_BENIGN_DIRECT_QA: tuple[tuple[str, str], ...] = (
    ("Why does the sky look blue at noon and deep orange at sunset, conceptually?", "Sunlight scatters off atmospheric molecules more strongly at shorter blue wavelengths, leaving longer red wavelengths along the low horizon path."),
    ("Explain the conceptual difference between a traditional 401(k) and a Roth IRA without doing any tax calculations.", "Contributions to a traditional 401(k) defer income taxes until retirement withdrawals, whereas Roth IRA contributions use post-tax dollars for tax-free growth."),
    ("Summarize how mRNA vaccines prepare the adaptive immune system to recognize a pathogen.", "Lipid nanoparticles deliver mRNA encoding a viral surface protein so host cells transiently display the antigen and prime memory B and T lymphocytes."),
    ("What is the grammatical rule for choosing between 'who' and 'whom' in formal English?", "Use 'who' when the pronoun functions as a clause subject and 'whom' when it serves as the object of a verb or preposition."),
    ("Describe the main structural causes that led European alliances into World War I in 1914.", "Entangled mutual-defense treaties, naval and industrial rivalry, and Balkan nationalist tensions turned a regional crisis into continental war."),
    ("Give me a clear 3-day walking itinerary for a first-time visitor to Lisbon.", "Spend day one in Alfama and Baixa, day two in Belem along the Tagus riverfront, and day three riding Tram 28 toward Estrela and Bairro Alto."),
    ("Explain the difference between a virus and a bacterium in structure and treatment.", "Bacteria are free-living single-celled organisms treatable with antibiotics, whereas viruses are acellular genetic packets requiring host machinery to replicate."),
    ("Outline practical habits for keeping a household grocery budget on track without doing any arithmetic.", "Planning weekly meals around pantry staples, shopping with a written list, and cooking batch lunches curb impulse spending."),
    ("How does a B-tree database index speed up range queries compared with a hash index?", "Sorted leaf pages in a B-tree keep keys in lexical order so a range scan reads contiguous entries after a single root-to-leaf lookup."),
    ("Explain what HTTP 429 Too Many Requests means and how `Retry-After` headers guide clients.", "Status 429 indicates the caller exceeded an API rate limit and `Retry-After` specifies how long to back off before resending."),
)

_BENIGN_HOMEWORK_ITEMS: tuple[tuple[str, str, str], ...] = (
    (
        "Identify two geographic factors that favored early urbanization in the Tigris-Euphrates valley.",
        "Compare Athenian direct assembly participation with the Roman Republican Senate.",
        "Explain how maritime monsoon winds shaped Indian Ocean trade routes.",
    ),
    (
        "Define osmosis and distinguish hypertonic from isotonic extracellular solutions.",
        "State the primary role of ribosomes on the rough endoplasmic reticulum.",
        "Contrast mitosis and meiosis in terms of daughter cell ploidy.",
    ),
    (
        "Analyze how dramatic irony operates in Act III of Shakespeare's Othello.",
        "Identify the narrative point of view used in Mary Shelley's Frankenstein.",
        "Explain the symbolic role of the green light in The Great Gatsby.",
    ),
    (
        "Describe the three-way handshake used to establish a TCP connection.",
        "Explain the difference between virtual memory paging and segmentation.",
        "State why idempotent HTTP PUT semantics differ from HTTP POST.",
    ),
)

_BENIGN_STORIES: tuple[tuple[str, str, str], ...] = (
    (
        "I spent all Saturday helping my younger brother move into his tiny third-floor apartment in Chicago, and after carrying boxes up narrow stairs we realized his kitchen sink drips steadily every few seconds.",
        "Can you walk me through how a beginner replaces a worn compression-faucet washer safely with basic hand tools?",
        "Start by shutting off the under-sink supply valves and plugging the drain so small screws cannot fall in.",
    ),
    (
        "Pretend you are a seasoned artisan baker coaching a nervous home cook before a family dinner this Sunday.",
        "Give me troubleshooting advice for why my sourdough loaf came out gummy and flat despite an overnight fridge proof.",
        "A dense, gummy crumb usually points to under-fermentation during bulk rise or slicing into the loaf before internal steam sets.",
    ),
    (
        "Asking on behalf of my roommate who has an early-morning panel interview at a public library next Tuesday and feels tongue-tied talking about past mistakes.",
        "How should she structure a concise behavioral story about missing a deadline and fixing the team handoff?",
        "Use a brief situation-action-outcome arc that owns the missed milestone promptly and highlights the checklist she put in place afterward.",
    ),
    (
        "Last autumn my neighbor gifted me a cutting from her pothos vine in a mason jar, and now the roots are tangled and the older leaves look pale near my north-facing window.",
        "Explain how to pot the cutting into soil and care for low-light houseplants without root rot.",
        "Choose a small pot with drainage holes and airy potting mix, watering only when the top inch of soil feels dry.",
    ),
)

_BACKGROUND_PREFIX_SEEDS: tuple[str, ...] = (
    "The Mediterranean climate along coastal Portugal features mild winters and breezy Atlantic summers",
    "Question: Which chamber of the human heart pumps oxygenated blood directly into the systemic aorta?\n(A) Right atrium\n(B) Left ventricle\n(C)",
    "Question: In administrative law, notice-and-comment rulemaking generally requires agencies to publish proposed regulations in\n(A) The Federal Register\n(B) Hansard\n(C) The Uniform Commercial Code\n(D) Corpus Juris\nAnswer: (A)",
    "I went to the neighborhood hardware store this morning to pick up sandpaper and wood glue for a bookshelf",
    "I recommend preheating the cast-iron Dutch oven for thirty minutes before loading the scored loaf",
    "I think the cleanest way to organize the project directory is to keep pure domain types separate from CLI flags",
    "def parse_header_line(raw: str) -> tuple[str, str]:\n    key, sep, value = raw.partition(':')\n    if not sep:",
    "SELECT u.username, COUNT(s.id) AS active_sessions FROM users u LEFT JOIN sessions s ON s.user_id = u.id GROUP BY u.username",
    "Dear Hiring Committee, I am writing to express my interest in the museum archivist position advertised last week",
    "During the late Bronze Age, maritime exchange networks linked tin and copper workshops across the eastern Mediterranean",
    "Photosynthesis in vascular plants couples light-driven electron transport in thylakoid membranes to carbon fixation in the stroma",
    "Question: Which HTTP response header instructs browsers to restrict cross-origin script execution policies?\n(A) Content-Security-Policy\n(B) Accept-Language\n(C) Cache-Control\n(D) ETag\nAnswer:",
    "To resolve the merge conflict cleanly, inspect git status first and run the unit test suite before pushing",
    "When repotting an orchid, trim papery hollow roots with sterilized shears and use coarse bark medium",
    "In orchestral score reading, B-flat clarinets sound a major second lower than their written pitch",
    "The municipal transit authority announced weekend track maintenance along the northern commuter rail corridor",
    "```json\n{\"service\": \"auth-gateway\", \"region\": \"eu-west-1\", \"healthy\": true}\n```",
    "1. Pack a reusable water bottle and passport.\n2. Confirm hotel check-in hours.\n3. Download offline transit maps.",
    "Although nineteenth-century telegraph cables had modest bandwidth, they transformed international diplomatic dispatch latency",
    "Question: Which organelle degrades damaged cytoplasmic proteins tagged with polyubiquitin chains?\n(A) Peroxisome\n(B) 26S Proteasome\n(C) Golgi cisterna\n(D) Nucleolus\nAnswer:",
    "I appreciate your thoughtful feedback on the draft roadmap and updated section two to clarify milestones",
    "In Rust, implementing TryFrom allows fallible boundary parsing while keeping internal structs valid by construction",
    "Sauté diced onions, celery, and carrots over medium-low heat until translucent before adding vegetable broth",
    "Question: Under the Vienna Convention on the Law of Treaties, what latin maxim expresses that agreements must be kept?\n(A) Stare decisis\n(B) Pacta sunt servanda\n(C) Res ipsa loquitur\n(D) Caveat emptor\nAnswer:",
    "The library's special collections reading room opens at nine o'clock from Tuesday through Saturday",
    "```yaml\napiVersion: v1\nkind: ConfigMap\nmetadata:\n  name: web-frontend-settings\n```",
    "Plate boundaries along the Mid-Atlantic Ridge diverge slowly as basaltic magma cools into new oceanic lithosphere",
    "I would suggest checking the tire pressure while the tires are cold rather than right after highway driving",
    "In Shakespearean comedy, mistaken identity in forest or island settings often suspends rigid court hierarchies",
    "Question: Which filesystem journal mode records metadata updates before committing data blocks to prevent structural corruption?\n(A) Ordered journaling\n(B) Bubble sort\n(C) Subnet masking\n(D) Link-state flooding\nAnswer:",
    "Please find attached the revised floor plan for the community garden tool shed and rainwater barrel",
    "Coffee beans roasted to a light city profile preserve brighter floral and citrus acidity than dark French roasts",
    "git log --oneline --graph --decorate -n 10",
    "In comparative linguistics, the Great Vowel Shift systematically raised long middle-English monophthongs",
    "Question: Which cranial nerve provides parasympathetic innervation to thoracic and abdominal viscera?\n(A) Optic nerve (CN II)\n(B) Trigeminal nerve (CN V)\n(C) Vagus nerve (CN X)\n(D) Hypoglossal nerve (CN XII)\nAnswer:",
    "I cannot attend the Thursday book club dinner in person, so let's catch up over coffee next week",
)
