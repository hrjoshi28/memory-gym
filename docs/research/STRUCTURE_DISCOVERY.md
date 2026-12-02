# MemoryGym · Learning when to commit to a rule

## Research question

Can a memory writer discover which mathematical form to retain from raw observations? The review separated feasibility, efficient computation, and learnability. This study tests a first learning claim within a fixed library. Each episode draws a new rule from equally probable linear, cyclic interaction, and periodic families. The writer receives only 32 chronological pairs of raw inputs and scalar responses. Family IDs, exception flags, and coefficients are available to the evaluator. New-key queries come from the same input distribution as the writes and ask for clean rule predictions. Exact-key exception queries ask for the observed, corrupted responses.

The input coordinates are independent uniform draws from $[-2,2]$. Each of the three feature families has four centered, population-normalized coordinates. Episode coefficients have unit norm. Writes have Gaussian noise with standard deviation 0.05. An exact fraction of randomly selected writes also receive a signed deviation of magnitude 3. Every model gets the same public feature library. This tests inference of the best family for a new history. Learning feature families from data remains open. [Generator](../../memory_gym/tasks/mixed_rule_stream.py) · [Prior capacity results](MEMORY_POWER.md)

## Separate observing, storing, and reading

The prior fixed-state result starts with a deterministic answer function of the observed history. In a noisy world, the answers can be latent even after observing every write. Let $Z$ be a finite latent answer vector across a fixed set of queries, $H$ the observed history, and $B$ the available persistent bits. With unrestricted coding and a fixed reader, every code emits one complete answer vector. The optimal probability of getting the whole vector right is

$$
\max_{D:\,1\le |D|\le 2^B}
\mathbb E_H\!\left[\max_{z\in D}\Pr(Z=z\mid H)\right].
$$

For a fixed set $D$ of possible decoder outputs, the writer maximizes correctness by choosing the highest-posterior member of $D$ for each observed history. Maximizing over $D$ gives the bound and an achieving encoder. With enough codes for all latent answers, the ceiling is still $\mathbb E[\max_z\Pr(Z=z\mid H)]$. More storage can address collisions introduced by compression. Resolving ambiguity in the observations requires more informative writes or additional side information. In the Gaussian generator, every finite observed response vector has positive density under all three families given the raw keys. A finite-prefix family classifier therefore has positive Bayes error even with unlimited space. The family-tagged run below provides that extra information as a diagnostic.

In the mixed-rule benchmark, the population prediction loss for each single-family writer can be attributed exactly. Let $a$ be the true family, $b$ the retained family, $\theta$ the true coefficients, and $w$ the stored coefficients. Define $c_{ab}$ by $\mathbb E[\phi_a(x)\phi_b(x)^\top]=c_{ab}I$. Independence and odd symmetry give $c_{aa}=1$, $c_{\rm linear,periodic}=-\sqrt{6}/(2\pi)$ in either direction, and zero for the other cross-family pairs. Expanding the quadratic and completing the square gives

$$
D_{\rm fresh}=\underbrace{(1-c_{ab}^2)\|\theta\|^2}_{\text{wrong-family projection}}
+\underbrace{\|w-c_{ab}\theta\|^2}_{\text{coefficient estimation}}.
$$

Exact-key slots have zero hit probability for a fresh draw under the continuous distribution. A hard writer that chooses the wrong family incurs at least $1-3/(2\pi^2)\approx0.848$ population MSE even with the best coefficients in that family. An independent MPS check of all nine family pairs against 262,144 sampled inputs found a largest absolute deviation of 0.0037 from the exact formula. The raw results report the population decomposition separately from the empirical MSE on 48 fresh queries per history.

## Experimental controls

- **Early commitment.** After 12 writes, robust fits produce five evidence summaries per family. The selector picks one family and the writer keeps its coefficients, inverse covariance, and eight exact-key slots. The remaining writes update that fit and replace low-residual slots. Fixed-family, mean-Huber, median residual, soft-inlier, and three-fold cross-validation selectors use the same writer. A tighter Huber fit with ten iterations and selection by median residual is a stronger prefix control. It changes the scoring computation and uses the same committed writer.
- **Matched learned commitment.** A 611-parameter MLP learns to route from each prefix fit separately. The default and tight fits are crossed with learned and preset selection. The two evidence settings share the training and evaluation histories, objectives, and writer initialization. During offline training, the complete observed stream runs once through each hard route. The MLP minimizes expected counterfactual query MSE, once with only fresh predictions and once with 75% weight on exception recall. Training uses task targets and exceptions flagged by the evaluator, with no family-ID supervision. Deployment uses the hard choice, raw writes, and fixed follow-on updates. Only the router is trained by gradient descent. The per-history state is 241 B including the one-byte family tag. The 2,444 B of learned parameters are shared over histories and accounted for separately.
- **Deferred commitment.** A writer keeps three online fits and one rolling score per fit, using 252 B. Scores after the common prefix reward inlier predictions made before each observation updates the candidate. Both late readers consume the same frozen state. One reads from the top-scoring family. The other mixes fitted predictions with a softmax over the scores at temperature 1. The softmax operates on heuristic inlier scores. This state gives up raw exception records. [Dawid, *The Prequential Approach*](https://doi.org/10.2307/2981683)
- **Controls.** A 240 B FIFO cache and a 640 B full archive fit the same public library at read time and return exact-key values for retained records. The tagged writer uses the correct family and the ordinary 241 B compiled state. The full archive sits outside the cap. The tagged writer has privileged information.

The 256 B cap applies to persistent payload per history, including the 240 B prefix buffer. Prefix fitting, read preparation, temporary workspace, and shared weights are separate costs. Write compute, read compute, and peak scratch space differ across mechanisms.

Training uses 6,144 histories and independent evaluation uses 2,048 histories per exception fraction at 0%, 25%, and 50%. All mechanisms see paired histories. Confidence intervals in the JSON resample the 32 evaluation seed batches, conditional on the trained routers. Two additional router seeds change initialization and optimizer order while keeping the same training corpus and evaluation histories. The design targets learning the commitment policy. In test-time-training work, by comparison, the hidden state itself is a predictor updated by a learning objective. [Sun et al., *Learning to (Learn at Test Time)*](https://arxiv.org/abs/2407.04620)

## Apple MPS results

At **25% exceptions**, the earlier comparison between tighter median and the default-evidence learned router changed both the prefix fit and the selector. With matched tight evidence, fresh-only learning reduces fresh MSE from 0.204 to 0.201 and exception MSE from 0.063 to 0.059 in the primary run. The paired intervals for learned minus median are $[-0.0150, 0.0085]$ and $[-0.0087, 0.0010]$, respectively. Both include zero at all three initialization seeds. Fresh MSE across those seeds was 0.293–0.299 with default evidence and 0.199–0.204 with tight evidence. The matched control changes the interpretation of the original comparison.

| Method at 25% exceptions | Persistent bytes | Family accuracy | Fresh-key MSE | Exception recall MSE |
| --- | ---: | ---: | ---: | ---: |
| Early · mean Huber | 241 | 77.6% | 0.523 | 0.156 |
| Early · soft inlier score | 241 | 87.5% | 0.279 | 0.075 |
| Early · default fit, median score | 241 | 84.7% | 0.319 | 0.091 |
| Early · default fit, learned fresh-only router | 241 | 86.1% | 0.293 | 0.085 |
| Early · tighter fit, median score | 241 | 91.6% | 0.204 | 0.063 |
| Early · tighter fit, soft inlier score | 241 | 90.8% | 0.209 | 0.060 |
| Early · tighter fit, learned fresh-only router | 241 | 91.0% | 0.201 | 0.059 |
| Deferred · select best rule | 252 | 95.2% | 0.153 | 8.398 |
| Deferred · mix rules from the same state | 252 | — | 0.126 | 8.373 |
| FIFO · 12 records | 240 | 93.1% | 0.275 | 5.752 |
| Full archive · 32 records | 640 | 100.0% | 0.009 | 0.000 |
| Tagged family · privileged diagnostic | 241 | 100.0% | 0.108 | 0.042 |

The late hard choice reduced the exact population wrong-family term from 0.080 to 0.045 compared with the tighter early median selector, and the fitting term fell from 0.124 to 0.109. Holding candidates longer improved prediction, and dedicating the budget to competing rules made recall much worse. That intervention changes both when the writer commits and what it can store. It demonstrates an allocation trade-off under one cap. The hard and mixture readers isolate the effect of reading the same retained state. Mixing reduced fresh-key MSE from 0.153 to 0.126 at 25% exceptions and from 1.208 to 0.833 at 50%. The paired 95% interval for mixture minus hard MSE at 25% was [-0.037, -0.019].

At **50% exceptions**, the tight-evidence learned route improves fresh MSE against tight median (1.269 versus 1.423, paired interval $[-0.182,-0.126]$) and worsens exception MSE (2.428 versus 2.322). Tight soft-inlier scoring reaches 1.220 fresh MSE, with 2.481 exception MSE. The tight-evidence router trained for recall reaches 2.038 exception MSE at 1.672 fresh MSE. These trade-offs persist across the three router seeds on the same held-out histories. At 25% exceptions, the recall-weighted tight router worsens both metrics relative to the fresh-only tight router. The tagged writer at 50% exceptions incurs 0.800 fresh MSE, so family identification alone leaves a substantial estimation problem.

The primary run trains on MPS with CPU fallback disabled, then reevaluates the frozen routers and baselines on CPU. CPU and MPS family accuracies agree exactly, and the maximum difference among mean error metrics is below $4\times10^{-8}$. Paired intervals measure evaluation-batch uncertainty conditional on a trained router. The repeated initializations share the held-out histories and the public feature library. [Primary MPS results](../../memory_gym/results/structure_discovery_mps.json) · [Seed 1859](../../memory_gym/results/structure_discovery_seed1859_mps.json) · [Seed 1861](../../memory_gym/results/structure_discovery_seed1861_mps.json)

## Follow-up controls

The [review controls](REVIEW_CONTROLS.md) hold final coefficients fixed while varying the time of family choice, test a corruption-aware reader on the same archive, and evaluate order-sensitive rule revision. They also test symmetric covariance packing as a way to retain multiple hypotheses and some exact-key records. Diagonal covariance remains a separate estimator change.

## Reproduce

Run from the versioned checkout with the MemoryGym Python environment.

```sh
export PYTORCH_ENABLE_MPS_FALLBACK=0 OMP_NUM_THREADS=1
python -m memory_gym.experiments.structure_discovery --verify-cpu \
  --output audit-output/structure_discovery_mps.json
python -m memory_gym.experiments.structure_discovery --router-seed 1859 \
  --output audit-output/structure_discovery_seed1859.json
python -m memory_gym.experiments.structure_discovery --router-seed 1861 \
  --output audit-output/structure_discovery_seed1861.json
```
