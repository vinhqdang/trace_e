## E1
The repository was reorganized for this revision, and we confirm that it reproduces every table and figure that reports a computational result.

- Data: all ten networks of the main benchmark and the four small networks of the decomposition study are included as files. The two large networks used only for the scalability study are downloaded by a script from their public source, because of their size. Sources and preprocessing (direction ignored, self-loops and parallel edges removed) are documented.
- Generators: the synthetic networks and the heterogeneous probabilities are produced by the included code from a recorded generator name, parameters and seed.
- Configurations and seeds: every experiment of Sections 5.3 to 5.6 is defined in one file. Each result file stores its complete configuration, and all random seeds derive from one recorded master seed. The studies of Sections 5.2, 5.7 and 5.8 are defined, with their seeds, in one further script.
- Solver settings and dependencies: solver, time limit and optimality gap are stated in the guide, and the dependencies are listed with version numbers.
- Instructions: a step-by-step guide lists, for every table and figure, the command that generates it. One command rebuilds all tables and figures from the included raw results. The commands that repeat the runs from scratch are also given. Wall-clock times and the decomposition runs that end at the time limit depend on the machine; all other numbers are deterministic.
- Tests: an automated test suite compares our implementation with independent reference implementations, exhaustive enumeration and closed-form results.

The availability statement now has one wording in the manuscript, on the title page and in Editorial Manager. An anonymized copy of the repository is supplied as supplementary material, so that reviewers can use it without seeing the authors' names.

## E2
We chose the first option and give a guarantee that is valid for the criterion as implemented. The new Theorem 2 (Section 4.4, proof in Appendix A) makes no assumption that accepted replacements are truly better.

- Part (a) bounds the probability that the held-out test accepts a replacement that is worse by δ: at most sd²/(sd² + θδ²), where sd is the standard deviation of one held-out difference and θ the number of held-out samples. An exponential bound holds as well when the difference is bounded.
- Part (b) bounds the total expected loss of a whole run: E[spread of DEFER] ≤ E[spread of the initial one-shot plan] + (1/(2√θ)) E[Σ sd_t], where the sum is over the rounds in which a test is made.

The text after the theorem states what this does and does not mean: at finite θ DEFER can be worse than its initial plan, by at most the second term. The statement of weak dominance is now only the limit for θ → ∞, and it is labelled as such. Table 4 lists, for every variant, whether it has a guarantee or is a heuristic. We also measured the quantities in the theorem: Section 5.6 reports how often an inferior replacement was accepted and what it cost. The abstract, introduction, discussion and conclusion were revised accordingly.

## E3
The statistical analysis was redone from the beginning, on new and larger experiments.

- Grouped sampling: cascades that share a seed set are not independent, so the seed set is now the unit of analysis. Spreads are averaged over the cascades of a seed set before any test, and there are 60 independent seed sets in every cell.
- Tests: we use a two-sided paired sign-flip permutation test of the studentized mean, a 95% bootstrap interval that resamples seed sets, and the standardized paired effect size. The former criterion of two standard errors is gone.
- Multiple comparisons: p-values are adjusted by Holm's method within each family of comparisons, and discoveries at a false discovery rate of 5% are counted as well. The word "significant" is used only for Holm-adjusted results.
- Primary and exploratory analyses: the primary analysis (DEFER against three reference methods, pooled over networks and budgets within five probability models, 15 tests) was fixed before the runs. Comparisons in single cells are labelled secondary, and the analysis of network structure in Section 5.4 is labelled exploratory. Pilot runs used other random seeds and do not enter any result.
- Disclosure: Section 5.1 lists the five analyses that were added after results had been seen. It also reports that a first start of the final runs was stopped after one cell, because the price equation was not solved accurately enough for large prices; the solver was corrected, that result was deleted and all runs were restarted with new seeds.

Result: 11 of the 15 primary tests are significant after correction, all in favor of DEFER. In the three supercritical models it prevents 3.6 to 11.6 percentage points more of the spread than source-integrated sampling and 1.4 to 2.7 points more than the best one-shot plan. In the weighted cascade model no primary test is significant. In 150 single settings DEFER is never significantly worse. All claims in the abstract, introduction, results, discussion and conclusion were rewritten to match these analyses.

## A1
Section 2.2 and the new Table 2 compare DEFER with Shi et al. (2019) in problem formulation, diffusion model, information, decision policy, theoretical guarantee and complexity. We no longer present adaptivity itself as new. What is new is the decision rule and its guarantee. In the policies of Shi et al. the amount spent per round is set in advance and nodes are ranked by their marginal gain if blocked now. DEFER prices a unit of budget, propagates this price through the network by a fixed-point equation, and thereby decides when a block is worth making (Section 4.1, Theorem 1). Their guarantee compares with the best policy of the same installment form under the linear threshold model; ours compares with an arbitrary one-shot plan under the independent cascade model.

Both policies of Shi et al. were implemented for the independent cascade model with the same sampling engine and sampling budget, and they are included in all benchmarks. DEFER prevents 2.8 to 5.6 percentage points more of the spread than the better of the two policies in the supercritical models, all significant. If the best of nine parameter versions is chosen in hindsight for every setting, including the original tolerance rule, the advantage is still 2.6 to 5.2 points in every model except the weighted cascade, where it is not significant.

## A2
The former Theorem 1 was replaced by a finite-sample result for the implemented rule (now Theorem 2). It bounds the probability of accepting an inferior replacement and the expected regret of the whole run (see our reply to the Editor-in-Chief, point 2).

The Associate Editor is right that, in the first submission, dominance and the unbounded gap held for different variants. We resolved this instead of only stating it. The revised algorithm uses price policies as challengers, and the same algorithm now satisfies both Theorem 2 (finite-sample guarantee) and Theorem 3 (unbounded gain on the star of paths). Table 4 states which claims apply to which variant.

## A3
The local push-down rule is no longer part of DEFER. It is kept as an ablation (DEFER-L), and Section 4.5 explains why it fails when several deferred targets compete for the same units (Remark 1).

Its replacement is global and aware of the budget. All exposed vertices are ranked by one index that contains the price of a unit used elsewhere or later. The price is not estimated from the plan: it is chosen from a grid by simulating the whole remaining process with the budget that is actually left, so contention is part of the comparison. The choice is accepted only after a test on fresh samples. Theorem 1 shows that the policy has an explicit cost bound on every graph, is optimal for the priced problem on forests with at most one seed per tree, and there yields a lower bound on the spread of every adaptive policy with the same budget. The paragraph "Budget and feasibility" in Section 4.2 states how the budget is managed when several targets are exposed at once. On the 156 stars with budget contention DEFER is never below the best one-shot plan, whereas the old rule is below it in 39. On 1,800 tree instances its mean spread is 3% above the lower bound that holds for every adaptive policy.

## A4
Proposition 1 gives conditions in terms of the number of exposed alternatives per unit of budget, the activation probability, the fan-out and the length of the process behind a gateway, also for unequal probabilities. It removes the contradiction in the first submission: a frontier that touches many alternatives favors waiting, whereas a likely gateway with many children favors blocking at once. This suggests, but does not prove for general graphs, that sparse networks without hubs gain more than hub-dominated ones. Section 5.4 examines this on six families of synthetic networks, four levels of R0 and three budgets. The data do not confirm the suggestion, and we say so. Gains over the best one-shot plan are small on synthetic networks (0.9 percentage points on average, significant in 5 of 144 settings, never significantly negative); on average they are largest on scale-free networks, which have the strongest hubs, and none of five structural predictors is significant. We therefore withdrew the claim that structure tells in advance where adapting pays.

Structural failures of vertices and edges, random and targeted at hubs, are studied in Section 5.5. With random failures DEFER prevents 6.8 to 11.7 percentage points more of the spread than source-integrated sampling, and 3.0 to 5.7 points more than the best one-shot plan (significant for 20% failed vertices). When the hubs fail, all methods prevent only about a third of the spread, and DEFER does not differ significantly from the best one-shot plan.

## A5
- Existing adaptive methods: both policies of Shi et al. (2019) are in all benchmarks, and Section 5.3 also varies their parameters.
- Sampling budgets: all methods share one sampling engine, and all adaptive methods draw 800 samples per round. In addition, two one-shot baselines (AG-E and GR-E) receive as many samples as the most demanding DEFER run on the same instance, and BEST-1 is also computed with 20,000 samples and 65,536 sampled targets. At R0 = 1.5 these one-shot plans use about 14,700 samples instead of 1,000 and do not improve measurably. DEFER still prevents 12.9 percentage points more than AG-E and 6.1 points more than GR-E, and 6.2 points more than BEST-1 with 20,000 samples.
- Strongest one-shot plan: DEFER is compared with the best of three one-shot plans, which is also the plan it starts from. This comparison isolates the value of adapting.
- Computation and stopping: all methods run on the same machine with one thread per run and stop when the cascade dies out or the budget is spent.

## A6
See our reply to the Editor-in-Chief, point 3, for the tests, intervals, effect sizes and corrections. The main benchmark now has 50 cells (ten networks, five probability models) with three budgets, 60 seed sets and two cascades per seed set. Probabilities are no longer chosen after looking at results: they follow from fixed values of R0, and the design was fixed before the runs. Sensitivity to sample size, test margin, policy class, seed selection and number of seeds is reported in Section 5.6, and to probability level, density, topology and budget in Sections 5.3 and 5.4.

## A7
The evaluation now covers ten empirical networks (infrastructure, collaboration, social, e-mail, peer-to-peer and Internet topology) that differ widely in degree heterogeneity, clustering and community structure (Table 5). Section 5.5 studies misspecified probabilities (half, double, noisy, heterogeneous but unknown), correlated propagation, incomplete observation, delayed interventions, and failures of vertices and edges. DEFER keeps its advantage under wrong probabilities and random failures: if the assumed probabilities are twice the true ones, it prevents 22.0 percentage points more of the spread than source-integrated sampling and 12.8 points more than the best one-shot plan. With incomplete observation the advantage disappears. An unknown delay is the critical case: DEFER then prevents 14 to 22 points less than source-integrated sampling and the k-R policy, which we report openly. If the delay is known, planning can take it into account; this version prevents 18 to 19 points more than source-integrated sampling without that knowledge, and 1.6 to 1.9 points more than the best one-shot plan with the same knowledge.

## A8
Theorem 4 now contains all steps of a round: the price equation, the simulation of candidate policies and the held-out test, plus memory. Section 5.8 reports measured time and memory as functions of network size, sample size, budget and number of rounds. On com-DBLP (317,080 vertices) the adaptive part of DEFER takes 64 seconds for a whole cascade, compared with 11 seconds for its three initial plans, and needs 395 MB. The text states that DEFER is always more expensive than a one-shot plan and that solving the price equation dominates in large networks.

The conclusions on integer programming were withdrawn. Section 5.7 compares DEFER with a decomposition method that solves the sampled one-shot problem to proven optimality where possible, reports every instance that stopped at the time limit, and uses the exact plan also as a starting point for DEFER. We do not claim that DEFER is better than exact or bilevel optimization. Of 840 instances, 788 were solved to proven optimality within 60 seconds and 52 stopped at the limit. DEFER prevents significantly more spread than the exact one-shot plan on three of seven networks and does not differ significantly on the others.

## A9
We separated three kinds of statements throughout: worst-case theory (Section 4), measured performance with its scope (Section 5) and implications (Section 6). The abstract and the conclusion state in which regime DEFER improves on one-shot plans and in which it does not. The organizational section no longer claims benefits. It lists four operational conditions under which the results apply, and Table 18 assesses for each application whether these conditions are plausible. Where they are not, we recommend a one-shot plan.

## A10
For the repository see our reply to the Editor-in-Chief, point 1. The notation is collected in Table 3 and used consistently; Algorithm 1 was rewritten line by line with explicit budget updates; Table 4 labels every variant as guaranteed or heuristic; and all tables were regenerated from the raw results by one program, so that numbers in different tables agree.

## R1.1
We agree that this was a serious gap. We implemented both policies of Shi et al. (2019), the k-R installment policy and the α-T tolerance policy, for the independent cascade model, with the same sampling engine and the same number of samples per round as DEFER. They are included in all benchmarks (Sections 5.2 to 5.5), and their parameters are varied in Section 5.3. During our own checks we noticed that our first version of the α-T rule can never wait in round 0, because its tolerance is relative to the initial expected spread. We therefore added the original rule, whose tolerance is a fraction of the reachable vertices, with seven tolerances on the same seed sets and cascades. The primary analysis compares DEFER with the better of the two. DEFER prevents 2.8 to 5.6 percentage points more of the spread than the better of the two policies in the supercritical models, all significant. If the best of nine parameter versions is chosen in hindsight for every setting, including the original tolerance rule, the advantage is still 2.6 to 5.2 points in every model except the weighted cascade, where it is not significant. Section 2.2 and Table 2 give the technical comparison.

## R1.2
The reviewer's observation is correct for the first submission, and it led us to change the algorithm.

- One algorithm, both results: the push-down rule was replaced by price policies, which put one price on every unit of budget and are accepted only after a test on fresh samples. The resulting algorithm satisfies the finite-sample guarantee (Theorem 2) and also attains the unbounded gap on the star of paths (Theorem 3).
- Bounded test error: Theorem 2 bounds the probability of accepting a replacement that is worse by δ by sd²/(sd² + θδ²), and the total expected loss of a run by (1/(2√θ)) E[Σ sd_t].
- Clear labels: Table 4 states which claims hold for which variant. The variant without price policies (DEFER-P) still equals the one-shot plan on the star of paths, and the old push-down rule (DEFER-L) still has no guarantee; both are kept as ablations only.

## R1.3
We followed this suggestion and went one step further.

- Equal budget: AG-E and GR-E are the AG and GR plans computed from as many samples as the most demanding DEFER run on the same instance (up to 40,000). At R0 = 1.5 these one-shot plans use about 14,700 samples instead of 1,000 and do not improve measurably. DEFER still prevents 12.9 percentage points more than AG-E and 6.1 points more than GR-E, and 6.2 points more than BEST-1 with 20,000 samples.
- Larger base sample: AG and GR now plan with 1,000 samples in all experiments.
- Stronger reference: the main reference is no longer AG but the best of three one-shot plans (AG, GreedyReplace and the most recent method, source-integrated sampling), chosen on fresh samples. DEFER starts from exactly this plan, so the difference is due to adapting.
- Proximity: this simple baseline remains in the main benchmark. DEFER prevents 2.9 to 23.3 percentage points more of the spread, significantly in all five probability models.

## R1.4
The reviewer is right, and the old criteria were removed.

- Theory: Proposition 1 shows that the effect of fan-out is not what we had written. A frontier with many exposed alternatives per unit of budget favors waiting, but a likely gateway with many children (a hub) favors blocking at once, because reacting later would require blocking all its children. This is consistent with the observation that grids and Watts-Strogatz networks gain more than Barabási-Albert graphs. The proposition covers stars only, so for general graphs we present this as an explanation supported by experiments, not as a theorem.
- Evidence: Section 5.4 examines this on six network families, four levels of R0 and three budgets. The data do not confirm the suggestion, and we say so. Gains over the best one-shot plan are small on synthetic networks (0.9 percentage points on average, significant in 5 of 144 settings, never significantly negative); they are largest on random trees, followed by scale-free networks, and none of five structural predictors is significant. We therefore withdrew the claim that structure tells in advance where adapting pays.
- Text: the claim about high-fan-out gatekeepers was deleted, and the practical criteria in Section 6 are stated in terms of the quantities that the theory and the experiments support.

## R1.5
Section 5.5 now contains experiments with structural failures: 5% or 20% of the vertices fail at random, the 5% of vertices with the highest degree fail, or 20% of the edges fail. The controller does not know about the failures and plans on the intact network. With random failures DEFER prevents 6.8 to 11.7 percentage points more of the spread than source-integrated sampling, and 3.0 to 5.7 points more than the best one-shot plan (significant for 20% failed vertices). When the hubs fail, all methods prevent only about a third of the spread, and DEFER does not differ significantly from the best one-shot plan. Both suggested references, on robust and influential networks under structural failures, are cited and discussed in Section 2.2. They select networks or nodes with failures in mind, while we ask whether a containment policy remains reliable when failures occur unnoticed.

## R2.1
We thank the reviewer for this point and addressed it in theory and in experiments. Section 2.2 and Table 2 compare the two papers with respect to:

- Problem formulation: temporary immunization with release under the linear threshold model, against permanent blocks under the independent cascade model.
- Information structure: activations are observed round by round in both; we also test incomplete and delayed observation.
- Decision policies: an installment of k nodes per round or a tolerance on the expected spread, against a price of a unit of budget that is propagated through the network and decides when a block is worth making.
- Guarantees: an approximation factor relative to the best policy of the same installment form, against a finite-sample bound relative to any one-shot plan, together with a lower bound on the spread of every adaptive policy on forests with at most one seed per tree.
- Complexity: stated for both.

We state explicitly that adaptivity itself is not our contribution. Both policies of Shi et al. were implemented and are part of all benchmarks. DEFER prevents 2.8 to 5.6 percentage points more of the spread than the better of the two policies in the supercritical models, all significant. If the best of nine parameter versions is chosen in hindsight for every setting, including the original tolerance rule, the advantage is still 2.6 to 5.2 points in every model except the weighted cascade, where it is not significant.

## R2.2
We derived the two bounds that the reviewer asks for (Theorem 2, proof in Appendix A).

- Probability of accepting an inferior replacement: at most sd²/(sd² + θδ²) for a replacement that is worse by δ, where sd is the standard deviation of a single held-out difference and θ the number of held-out samples.
- Expected regret: at most sd_t/(2√θ) in a round and at most (1/(2√θ)) E[Σ sd_t] over the run, relative to the initial one-shot plan.

The bounds hold for the rule as implemented, for any sample size, and the text distinguishes them from the idealized limit θ → ∞. The held-out samples are drawn independently of the samples that select the challenger, so there is no residual selection bias in the test. Section 5.6 compares the bound with the observed frequency and cost of wrong replacements. At the default sample size, 3.6% of the accepted replacements appear inferior on 4,000 independent check samples, and they cost less than 0.1 vertices per run. The bound, 5.3 vertices, holds but is conservative.

## R2.3
We developed the global, budget-aware formulation that the reviewer proposes, and it replaces the push-down rule in DEFER.

- Formulation: relaxing the budget with one price λ per block leads to a fixed-point equation for the capped cost of every arc, and to an index that ranks all exposed vertices on one scale (Section 4.1).
- Theory: Theorem 1 gives a cost bound for this policy on every graph, and, on forests with at most one seed per tree, optimality for the priced problem and a lower bound on the spread of any adaptive policy with the same budget.
- Contention: the price is chosen by simulating the remaining process with the budget that is actually left, so several deferred targets that call on the same units are part of the comparison.
- When push-down helps or hurts: Section 4.5 analyses the old rule (Lemma 2, Remark 1), and Section 5.2 compares it with the exact optimum on 156 star instances with budget contention. On the 156 stars with budget contention DEFER is never below the best one-shot plan, whereas the old rule is below it in 39. On 1,800 tree instances its mean spread is 3% above the lower bound that holds for every adaptive policy.

## R2.4
- Theory: Proposition 1 relates the gain to activation probability, fan-out, the size of the region behind a gateway and the budget, and covers unequal probabilities. Waiting cannot help if the budget covers all exposed gateways, or if an exposed gateway needs at least one unit of budget on average after waiting.
- General topologies: parts (a) and (b) of Theorem 1 hold on every graph, and parts (c) and (d) on every forest with at most one seed per tree and arbitrary edge probabilities, so the results are not limited to stars.
- Heterogeneous probabilities: a heterogeneous model, in which most edges are much weaker or much stronger than the mean, is one of the five probability models of the main benchmark.
- Experiments: Section 5.2 varies all four quantities on stars and tests four kinds of trees, and Section 5.4 examines six network families. The data do not confirm the suggestion, and we say so. Gains over the best one-shot plan are small on synthetic networks (0.9 percentage points on average, significant in 5 of 144 settings, never significantly negative); they are largest on random trees, followed by scale-free networks, and none of five structural predictors is significant. We therefore withdrew the claim that structure tells in advance where adapting pays.

The text states that the unbounded gap is a worst-case result about a constructed family and says nothing about how often such structure occurs.

## R2.5
Both adaptive policies of Shi et al. (2019) are now implemented and compared on all networks, and their parameters are varied. The α-T rule is included in two versions, one of which uses the original scaling of the tolerance. DEFER prevents 2.8 to 5.6 percentage points more of the spread than the better of the two policies in the supercritical models, all significant. If the best of nine parameter versions is chosen in hindsight for every setting, including the original tolerance rule, the advantage is still 2.6 to 5.2 points in every model except the weighted cascade, where it is not significant.

We also strengthened the one-shot side. The comparison includes source-integrated sampling (2026), the most recent method we know of. It optimizes the same lower bound as the Sandwich family but computes the contribution of the first step in closed form, and we use it in place of the Sandwich method of the first submission. DEFER is compared with this method and with the best of all one-shot plans. We implemented the method from its published description, with a fixed sample size instead of the adaptive stopping rule, and say so in Sections 5.1 and 6.2. Result: 11 of the 15 primary tests are significant after correction, all in favor of DEFER. In the three supercritical models it prevents 3.6 to 11.6 percentage points more of the spread than source-integrated sampling and 1.4 to 2.7 points more than the best one-shot plan. In the weighted cascade model no primary test is significant. In 150 single settings DEFER is never significantly worse.

## R2.6
- Tests: the rule of two standard errors was replaced by a paired sign-flip permutation test with 50,000 permutations.
- Intervals and effect sizes: every comparison has a 95% bootstrap interval and a standardized paired effect size.
- Corrections: Holm's method controls the probability of any false positive within each family, and the numbers of discoveries at a false discovery rate of 5% are given as well.
- Replication: each cell of the main benchmark has 60 independent seed sets with two cascades each, and the primary analysis pools ten networks, that is, 600 seed sets per comparison. The seed set is the unit of analysis, because cascades that share a seed set are not independent.
- Wording: "significant" refers to Holm-adjusted results only.

Result: 11 of the 15 primary tests are significant after correction, all in favor of DEFER. In the three supercritical models it prevents 3.6 to 11.6 percentage points more of the spread than source-integrated sampling and 1.4 to 2.7 points more than the best one-shot plan. In the weighted cascade model no primary test is significant. In 150 single settings DEFER is never significantly worse.

## R2.7
The old synthetic experiments were discarded. In the new design probabilities are not chosen by hand: they follow from fixed values of the reproduction number R0 (0.8, 1.2 and 1.5 for the empirical networks; 0.9, 1.2, 1.5 and 2.0 for the synthetic ones). The networks, budgets, replications and the primary analysis were fixed before the reported runs, and pilot runs used different random seeds. Section 5.1 describes this procedure, including the pilots, a stopped first run and the five analyses that were added later.

Sensitivity is reported for the edge probability and the budget (Sections 5.3 and 5.4), density and topology (Section 5.4), the number and the selection of the seeds, and all parameters of the algorithm (Section 5.6). The gain over the best one-shot plan is stable for held-out samples between 100 and 1,600 (4.3 to 5.2 percentage points) and for all tested margins. It is smaller for 50 seeds (1.5 points) and not significant for high-degree seeds.

## R2.8
The main benchmark now has ten empirical networks (Table 5): a road network, a power grid, two collaboration networks, three online social networks, an e-mail network, a peer-to-peer network and the Internet at the level of autonomous systems. Degree heterogeneity, clustering and modularity are reported for each of them and cover a wide range. Two larger networks, soc-Epinions1 and com-DBLP, are used only for the measurements of time and memory in Section 5.8. The application claims were narrowed (see our reply to comment 14).

## R2.9
Section 5.5 contains the requested experiments. The controller plans with the standard model while the true process deviates from it: probabilities that are half or double the assumed ones, noisy, or heterogeneous but unknown; correlated transmission; activations that are detected with probability 0.8 or 0.5 per round; and blocks that take effect one or two rounds late. DEFER keeps its advantage under wrong probabilities and random failures: if the assumed probabilities are twice the true ones, it prevents 22.0 percentage points more of the spread than source-integrated sampling and 12.8 points more than the best one-shot plan. With incomplete observation the advantage disappears. An unknown delay is the critical case: DEFER then prevents 14 to 22 points less than source-integrated sampling and the k-R policy, which we report openly. If the delay is known, planning can take it into account; this version prevents 18 to 19 points more than source-integrated sampling without that knowledge, and 1.6 to 1.9 points more than the best one-shot plan with the same knowledge. The limitations section states the consequences for practice, and the claims in Section 6 are restricted accordingly.

## R2.10
Theorem 4 was rewritten. It includes solving the price equation, simulating all candidate policies, the held-out test, the number of rounds, and memory. The text states that the cost of adapting grows linearly with the number of rounds and the sample size and is not a constant factor on top of the one-shot plan.

Section 5.8 reports time and peak memory against network size, number of rounds, sample size and budget, measured on one core of the same machine for all methods. On com-DBLP (317,080 vertices) the adaptive part of DEFER takes 64 seconds for a whole cascade, compared with 11 seconds for its three initial plans, and needs 395 MB. The text states that DEFER is always more expensive than a one-shot plan and that solving the price equation dominates in large networks.

## R2.11
We agree and withdrew the conclusions about exact methods, together with the scenario-tree formulation ILP-S. Section 5.7 now uses a decomposition method for the sampled one-shot problem, in the spirit of the Benders and bilevel algorithms of Tanınmış et al. that we cite. It reports lower bounds, the number of instances solved to proven optimality and the running times, including those that stopped at the time limit. Of 840 instances, 788 were solved to proven optimality within 60 seconds and 52 stopped at the limit. DEFER prevents significantly more spread than the exact one-shot plan on three of seven networks and does not differ significantly on the others. The section states that these results concern the one-shot problem on small networks and do not show that DEFER is better than exact or bilevel optimization, which could also supply its starting plan.

## R2.12
- Transition between plans: DEFER now holds one standing policy, a feasible rule for spending the whole remaining budget. There is no separate leftover set. Algorithm 1 states when the standing policy is replaced and how the remaining budget is updated.
- Deferred vertices: a planned vertex that is not yet exposed stays in the plan; if it becomes active it is dropped and its unit returns to the budget; if it is never exposed it costs nothing. Lemma 1 shows that this deferral does not change the outcome of a fixed plan.
- Multiple exposed targets: they are ranked by the price index, and the budget is spent in this order. The number of blocks never exceeds the budget.
- Shadow price: the minimum marginal saving is no longer used in DEFER. Section 4.5 explains what it measures, the saving lost when a single unit is removed, and why it is the wrong price when several deferred targets call on the same units. The price is now chosen by simulation from a geometric grid.
- Sensitivity: Section 5.6 compares alternative price rules for the old algorithm (minimum, mean and median marginal saving, and the saving of the next unit) and the rule based on savings from dominator trees. The estimator makes little difference: averaged over three networks, the four versions of the old algorithm prevent 3.1 to 4.1 points more than the best one-shot plan, and none is significantly different from DEFER.

## R2.13
We agree with this reading of the first submission. The revised manuscript states, for each finding, where it holds.

- Attribution: Section 5.6 separates the contributions of deferral, re-planning and price policies.
- Empirical networks: Result: 11 of the 15 primary tests are significant after correction, all in favor of DEFER. In the three supercritical models it prevents 3.6 to 11.6 percentage points more of the spread than source-integrated sampling and 1.4 to 2.7 points more than the best one-shot plan. In the weighted cascade model no primary test is significant. In 150 single settings DEFER is never significantly worse.
- Conditions: The data do not confirm the suggestion, and we say so. Gains over the best one-shot plan are small on synthetic networks (0.9 percentage points on average, significant in 5 of 144 settings, never significantly negative); they are largest on random trees, followed by scale-free networks, and none of five structural predictors is significant. We therefore withdrew the claim that structure tells in advance where adapting pays.
- Wording: the unbounded gap is presented as a worst-case statement about a constructed family, and neither the abstract nor the conclusion uses it as evidence of general superiority.

## R2.14
Section 6.1 was rewritten. It now lists four conditions that the results presuppose: activations are observed before the next wave, interventions take effect before that wave, the network and rough probabilities are known, and more targets are threatened than can be treated. Table 18 assesses for cyber-security incidents, epidemic response, online misinformation and supply disruptions whether these conditions are plausible, and where they are not. For example, the timing is doubtful for misinformation unless throttling is automated, and vaccination acts too slowly. We say explicitly that we have no organizational data and that the assessments are judgments. Recommendations are restricted to settings that satisfy the conditions.

## R2.15
An anonymized copy of the repository is supplied as supplementary material with the revised submission, so that it is accessible to reviewers. It contains the code, the networks, the configuration and seeds of every experiment, the raw results and a step-by-step guide that maps every table and figure to a command (see also Section "Data and code availability"). Notation is collected in Table 3 and was checked for consistency; all tables are generated by one program from the raw results. Table 4 and the text label every statement as a theoretical guarantee, a heuristic or an empirical finding.
