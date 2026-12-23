## E1
We thank the Editor-in-Chief for this clear list of requirements. We have reorganized the repository for this revision, and we confirm that it reproduces every table and figure that reports a computational result. In detail, we did the following.

- Data: we include all ten networks of the main benchmark and the four small networks of the decomposition study as files. For the two large networks used only in the scalability study we provide a script that downloads them from their public source, because of their size. We document the sources and the preprocessing (direction ignored, self-loops and parallel edges removed).
- Generators: we include the code that produces the synthetic networks and the heterogeneous probabilities, and we record the generator name, the parameters and the seed.
- Configurations and seeds: we define every experiment of Sections 5.3 to 5.6, except the study of the number of sampled targets (Table B.11), in one file. Each of their result files stores its complete configuration, and we record all random seeds. We define that study and those of Sections 5.2, 5.7 and 5.8, with their seeds, in one further script.
- Solver settings and dependencies: we state the solver, the time limit and the optimality gap in the guide, and we list the dependencies with version numbers.
- Instructions: we wrote a step-by-step guide that lists, for every table and figure with computational results, the raw results and the command that generates it. One command rebuilds all tables and figures from the included raw results. We also give the commands that repeat the runs from scratch. Wall-clock times and the decomposition runs that end at the time limit depend on the machine; all other numbers are deterministic.
- Tests: we added an automated test suite that compares our implementation with independent reference implementations, exhaustive enumeration and closed-form results.

We have also aligned the statements in the manuscript, on the title page and in Editorial Manager, so that they describe the same contents; the blinded manuscript links to an anonymized copy instead of the authors' repository. We have deposited this copy on Zenodo (https://doi.org/10.5281/zenodo.25583740), so that the reviewers can use it without seeing the authors' names.

Please find the statement in the section "Data and code availability" of the revised manuscript and the anonymized repository at the link above.

## E2
We are grateful to the Editor-in-Chief for pointing out this inconsistency. Of the two options offered, we chose the first and now give a guarantee that is valid for the criterion as implemented, under the planning model of Section 3. The new Theorem 2 (Section 4.4, proof in Appendix A) makes no assumption that accepted replacements are truly better.

- Part (a) bounds the probability that the held-out test accepts a replacement that is worse by δ: at most sd²/(sd² + θδ²), where sd is the standard deviation of one held-out difference and θ the number of held-out samples. An exponential bound holds as well when the difference is bounded.
- Part (b) bounds the total expected loss of a whole run: E[spread of DEFER] ≤ E[spread of the initial one-shot plan] + (1/(2√θ)) E[Σ sd_t], where the sum is over the rounds in which a test is made.

After the theorem we explain what this does and does not mean: at finite θ DEFER can be worse than its initial plan in expectation, by at most the second term, and the bound presupposes a correct planning model. We now state weak dominance only as the limit for θ → ∞, and we label it as such. In Table 4 we list, for every variant, whether it has a guarantee or is a heuristic. We also measured the quantities in the theorem: in Section 5.6 we report how often an inferior replacement was accepted and what it cost. We revised the abstract, introduction, discussion and conclusion accordingly.

Please see Theorem 2 in Section 4.4, its proof in Appendix A, Table 4 and Section 5.6.

## E3
We thank the Editor-in-Chief for this important point. We have redone the statistical analysis from the beginning, on new and larger experiments.

- Grouped sampling: cascades that share a seed set are not independent, so we now use the seed set as the unit of analysis. We average spreads over the cascades of a seed set before any test, and we use 60 independent seed sets in every cell.
- Tests: we use a two-sided paired sign-flip permutation test of the studentized mean, a 95% bootstrap interval that resamples seed sets, and the standardized paired effect size. We no longer use the former criteria of two or three standard errors. In Section 5.2, where each instance has its own simulated cascades, we adjust the comparisons on single instances by Holm's method over the 156 instances. We have withdrawn the comparative claims of the first submission (18 of 18, 9 of 45 and 5 of 40 settings) together with those experiments.
- Multiple comparisons: we adjust p-values by Holm's method within each family of comparisons, and we also count the discoveries at a false discovery rate of 5%. We use the word "significant" only for Holm-adjusted results.
- Primary and exploratory analyses: we fixed the primary analysis (DEFER against three reference methods, pooled over networks and budgets within five probability models, 15 tests) before the runs. We label the comparisons in single cells as secondary and the analysis of network structure in Section 5.4 as exploratory. Pilot runs used other random seeds and do not enter any result.
- Disclosure: in Section 5.1 we list the six analyses that we added after we had seen results. We also report there that we stopped a first start of the final runs after one cell, because the price equation was not solved accurately enough for large prices; we corrected the solver, deleted that result and restarted all runs with new seeds.

In the new main benchmark 11 of the 15 primary tests are significant after correction, all in favor of DEFER. In the three supercritical models it prevents 3.6 to 11.6 percentage points more of the spread than our implementation of source-integrated sampling and 1.4 to 2.7 points more than the best one-shot plan. In the weighted cascade model no primary test is significant. In 150 single settings DEFER is never significantly worse. We have rewritten all claims in the abstract, introduction, results, discussion and conclusion to match these analyses.

Please see Section 5.1 for the design and the statistical analysis, and Sections 5.2 to 5.4 for the results.

## A1
We thank the Associate Editor for this comment, which helped us to state our contribution more precisely. In Section 2.2 and the new Table 2 we now compare DEFER with Shi et al. (2019) in problem formulation, diffusion model, information, decision policy, theoretical guarantee and complexity. We no longer present adaptivity itself as new. What is new is the decision rule and its guarantee. In the policies of Shi et al. the amount spent per round is set in advance and nodes are ranked by their marginal gain if blocked now. DEFER prices a unit of budget, propagates this price through the network by a fixed-point equation, and thereby decides when a block is worth making (Section 4.1, Theorem 1). Their guarantee compares with the best policy of the same installment form under the linear threshold model; ours compares with the one-shot plan from which DEFER starts, which may be any plan, under the independent cascade model.

We also implemented both policies of Shi et al. for the independent cascade model with the same sampling engine and the same number of samples in every round after round 0. We include both in the main benchmark, the synthetic networks and the star instances, and we use k-R also on the trees and in the experiments with violated assumptions. DEFER prevents 2.8 to 5.6 percentage points more of the spread than the better of the two policies in the supercritical models, all significant. If the best of nine parameter versions is chosen in hindsight for every setting, including the original tolerance rule, the advantage is still 2.6 to 5.2 points in every model except the weighted cascade, where it is not significant.

Please see Section 2.2 and Table 2 for the comparison of the two approaches, and Section 5.3 for the experiments.

## A2
We thank the Associate Editor for this suggestion, which we have followed. We replaced the former Theorem 1 by a finite-sample result for the implemented rule (now Theorem 2). It bounds the probability of accepting a replacement that is worse by δ by sd²/(sd² + θδ²), where sd is the standard deviation of one held-out difference and θ the number of held-out samples, and it bounds the expected regret of the whole run against the initial one-shot plan by (1/(2√θ)) E[Σ sd_t].

We also agree with the Associate Editor that, in the first submission, dominance and the unbounded gap held for different variants. We resolved this instead of only stating it. The revised algorithm uses price policies as challengers, and the same algorithm now satisfies both Theorem 2 (finite-sample guarantee) and Theorem 3 (unbounded gain on the star of paths, for large θ and an optimal initial plan). In Table 4 we state which claims apply to which variant.

Please see Section 4.4, Table 4 and the proofs in Appendix A.

## A3
We appreciate this comment, which led us to redesign this part of the algorithm. We have removed the local push-down rule from DEFER. We keep it only as an ablation (DEFER-L), and in Section 4.5 we explain why it fails when several deferred targets compete for the same units (Remark 1).

We replaced it by a rule that is global and aware of the budget. We rank all exposed vertices by one index that contains the price of a unit used elsewhere or later. We do not estimate the price from the plan; we choose it from a grid by simulating the whole remaining process with the budget that is actually left, so contention is part of the comparison. The choice is accepted only after a test on fresh samples. Theorem 1 shows that the policy without a hard budget limit has an explicit cost bound on every graph, is optimal for the priced problem on forests with at most one seed per tree, and there yields a lower bound on the spread of every adaptive policy with the same budget. In the paragraph "Budget and feasibility" in Section 4.2 we describe how the budget is managed when several targets are exposed at once. On 156 star instances DEFER is in no case significantly below the best one-shot plan, whereas the old rule is significantly below it in 39: in 36 of them the budget covers all gateways, and in 3 several deferred targets compete for the same units. On 1,800 random tree instances its mean spread is 3% above the lower bound that holds for every adaptive policy; the one-shot plans are equally close there, so adapting neither helps nor hurts on these trees.

Please see Sections 4.1, 4.2 and 4.5 for the new rule and its justification, and Section 5.2 for the experiments.

## A4
We thank the Associate Editor for raising this question, which we now address in theory and in experiments. In the new Proposition 1 we give conditions in terms of the number of exposed alternatives per unit of budget, the activation probability, the fan-out and the length of the process behind a gateway, also for unequal probabilities. It removes the contradiction in the first submission: a frontier that touches many alternatives favors waiting, whereas a likely gateway with many children favors blocking at once. This suggests, but does not prove for general graphs, that sparse networks without hubs gain more than hub-dominated ones. In Section 5.4 we examine this on six families of synthetic networks, four levels of R0 and three budgets. Our data do not confirm the suggestion, and we say so in the manuscript. Gains over the best one-shot plan are small on synthetic networks (0.9 percentage points on average, significant in 5 of 144 settings, never significantly negative); on average they are largest on scale-free networks, which have the strongest hubs, and five structural predictors together explain only 15% of the variance. We therefore withdrew the claim that structure tells in advance where adapting pays.

As requested, we also study structural failures of vertices and edges, random and targeted at hubs, in Section 5.5. With random failures DEFER prevents 6.8 to 11.7 percentage points more of the spread than source-integrated sampling, and 3.0 to 5.7 points more than the best one-shot plan (significant for 20% failed vertices). When the hubs fail, DEFER and the best one-shot plan prevent only about a third of the spread and do not differ significantly. These experiments use three networks with R0 = 1.5 and b = 20.

Please see Proposition 1 and Sections 5.4 and 5.5.

## A5
We agree that a fair comparison is essential, and we have taken the following steps.

- Existing adaptive methods: we added both policies of Shi et al. (2019) to the main and synthetic benchmarks and to the star instances, and we also vary their parameters in Section 5.3.
- Sampling budgets: all methods share one sampling engine, and all adaptive methods draw 800 samples per round after round 0. In round 0 only DEFER also computes and compares three initial plans and tests a first challenger, so the adaptive methods do not have equal total effort, and we say so in Section 5.1. In addition, we give two one-shot baselines (AG-E and GR-E) as many samples as the most demanding DEFER run on the same instance, and we also compute BEST-1 with 20,000 samples and 65,536 sampled targets. On five networks with R0 = 1.5 and b = 20 these one-shot plans use about 20,500 samples instead of 1,000 and do not improve measurably. DEFER still prevents 13.1 percentage points more than AG-E and 5.8 points more than GR-E, and 6.2 points more than BEST-1 with 20,000 samples.
- Strongest one-shot plan: we compare DEFER with the best of three one-shot plans, which is also the plan it starts from. This comparison isolates the value of adapting.
- Computation and stopping: we ran all methods on the same machine with one thread per run, and all of them stop when the cascade dies out or the budget is spent. We could equalize the number of samples but not the computing time: DEFER takes longer than the one-shot plans, and we report in Section 5.8 by how much.

Please see Section 5.1 for the sampling effort of every method, and Sections 5.3 and 5.8 for the results.

## A6
We thank the Associate Editor for these recommendations, and we have adopted all of them. We now use a two-sided paired sign-flip permutation test with the seed set as the unit of analysis, 95% bootstrap intervals that resample seed sets, and standardized paired effect sizes. We adjust p-values by Holm's method within each family of comparisons, and we also report the discoveries at a false discovery rate of 5%.

We also increased the number of replications. The main benchmark now has 50 cells (ten networks, five probability models) with three budgets, 60 seed sets and two cascades per seed set. We no longer choose probabilities after looking at results: they follow from fixed values of R0, and we fixed the design before the runs. We report the sensitivity to sample size, test margin, policy class, seed selection and number of seeds in Section 5.6, and to probability level, topology (including networks of different density) and budget in Sections 5.3 and 5.4.

Please see Section 5.1 for the full description of the design and the tests.

## A7
We thank the Associate Editor for this suggestion. We have extended the evaluation to ten empirical networks (infrastructure, collaboration, social, e-mail, peer-to-peer and Internet topology) that differ widely in degree heterogeneity, clustering and community structure (Table 5). In Section 5.5 we study misspecified probabilities (half, double, noisy, heterogeneous but unknown), correlated propagation, incomplete observation, delayed interventions, and failures of vertices and edges. These experiments use three networks with R0 = 1.5 and b = 20. With probabilities that are wrong by a factor of two DEFER keeps a significant advantage over source-integrated sampling and the best one-shot plan: if the assumed values are twice the true ones, it prevents 22.0 percentage points more of the spread than source-integrated sampling and 12.8 points more than the best one-shot plan. With random errors on every edge the differences are not significant. With correlated transmission DEFER is never significantly worse; it is significantly better than source-integrated sampling when the edges of one vertex are correlated (8.7 points), and not significantly different from the best one-shot plan. With incomplete observation the advantage disappears. An unknown delay is the critical case: DEFER then prevents 14 to 22 points less than source-integrated sampling and the k-R policy, which we report openly. If the delay is known, planning can take it into account. This version, added after the first results had been seen, prevents 18 to 19 points more than source-integrated sampling without that knowledge, and 1.6 to 1.9 points more than the best one-shot plan with the same knowledge.

Please see Table 5 for the networks and Section 5.5 for the experiments with violated assumptions.

## A8
We thank the Associate Editor for this comment. We have rewritten the complexity result, and Theorem 4 now contains all steps of a round: the price equation, the simulation of candidate policies and the held-out test, plus memory. In Section 5.8 we report measured time and memory as functions of network size, sample size and budget, together with the number of rounds. On com-DBLP (317,080 vertices) the adaptive part of DEFER takes 64 seconds for a whole cascade, compared with 10.7 seconds for its three initial plans; a run of all methods needs 395 MB beyond the loaded network. We state in the text that DEFER is always more expensive than a one-shot plan and that solving the price equation dominates in large networks.

We have reconsidered and withdrawn our earlier conclusions on integer programming. In Section 5.7 we now compare DEFER with a decomposition method that solves the sampled one-shot problem to proven optimality where possible. We report how many instances stopped at the time limit, and we also use the exact plan as a starting point for DEFER. We do not claim that DEFER is better than exact or bilevel optimization. Of 840 instances, 788 were solved to proven optimality within 60 seconds and 52 stopped at the limit. DEFER prevents significantly more spread than the exact one-shot plan on three of seven networks and does not differ significantly on the others.

Please see Theorem 4 and Sections 5.7 and 5.8.

## A9
We agree with the Associate Editor, and we have moderated our claims accordingly. We now separate three kinds of statements throughout: worst-case theory (Section 4), measured performance with its scope (Section 5) and implications (Section 6). In the abstract and the conclusion we state in which regime DEFER improves on one-shot plans and in which it does not. In the organizational section we no longer claim benefits. We list four operational conditions under which the results apply, and in Table 18 we assess for each application whether these conditions are plausible. Where they are not, we advise against waiting for the cascade.

Please see the revised abstract, Section 6 and Table 18.

## A10
We thank the Associate Editor for this request. We have reorganized and documented the repository. It now contains the code, the networks or the scripts that download them, the random seeds, the parameter configuration of every experiment, the sampling procedures, the raw results, and a step-by-step guide that gives the raw results and the command for every table and figure with computational results. We have deposited an anonymized copy for the reviewers on Zenodo (https://doi.org/10.5281/zenodo.25583740).

We have also improved the presentation. We collected the notation in Table 3 and use it consistently, and we rewrote Algorithm 1 line by line with explicit budget updates. In Table 4 we label every variant as guaranteed or heuristic. We regenerated all result tables from the raw results by one program, so that numbers in different tables agree.

Please see Tables 3 and 4, Algorithm 1 and the Zenodo archive.

## R1.1
We thank the reviewer for this comment and agree that this was a serious gap. We have now implemented both policies of Shi et al. (2019), the k-R installment policy and the α-T tolerance policy, for the independent cascade model, with the same sampling engine and the same number of samples per round as DEFER after round 0. We include both in the main benchmark, the synthetic networks and the star instances, and we use k-R also on the trees and in the experiments with violated assumptions. We vary their parameters in Section 5.3. During our own checks we noticed that our first version of the α-T rule can never wait in round 0, because its tolerance is relative to the initial expected spread. We therefore added the original rule, whose tolerance is a fraction of the reachable vertices, with seven tolerances on the same seed sets and cascades. In the primary analysis we compare DEFER with the better of the two. DEFER prevents 2.8 to 5.6 percentage points more of the spread than the better of the two policies in the supercritical models, all significant. If the best of nine parameter versions is chosen in hindsight for every setting, including the original tolerance rule, the advantage is still 2.6 to 5.2 points in every model except the weighted cascade, where it is not significant. In the pooled comparison DEFER is ahead of every parameter version. On single networks some versions prevent more (on LastFM-Asia by up to 4.3 points, on ca-GrQc by up to 0.8), but no single value is good on all networks. We also added a technical comparison in Section 2.2 and Table 2.

Please see Section 2.2, Table 2 and Section 5.3 for the details.

## R1.2
We are grateful to the reviewer for this careful observation. It is correct for the first submission, and it led us to change the algorithm.

- One algorithm, both results: we replaced the push-down rule by price policies, which put one price on every unit of budget and are accepted only after a test on fresh samples. The resulting algorithm satisfies the finite-sample guarantee (Theorem 2) and also attains the unbounded gap on the star of paths (Theorem 3, for large θ and an optimal initial plan).
- Bounded test error: in Theorem 2 we bound the probability of accepting a replacement that is worse by δ by sd²/(sd² + θδ²), and the total expected loss of a run by (1/(2√θ)) E[Σ sd_t].
- Clear labels: in Table 4 we state which claims hold for which variant. The variant without price policies (DEFER-P) still equals the one-shot plan on the star of paths, and the old push-down rule (DEFER-L) still has no guarantee; we keep both as ablations only.

Please see Section 4 and Table 4 for the revised algorithm and its guarantees.

## R1.3
We thank the reviewer for this helpful suggestion. We have followed it and gone one step further.

- Equal budget: we added AG-E and GR-E, the AG and GR plans computed from as many samples as the most demanding DEFER run on the same instance (up to 40,000). On five networks with R0 = 1.5 and b = 20 these one-shot plans use about 20,500 samples instead of 1,000 and do not improve measurably. DEFER still prevents 13.1 percentage points more than AG-E and 5.8 points more than GR-E, and 6.2 points more than BEST-1 with 20,000 samples.
- Larger base sample: we now let AG and GR plan with 1,000 samples in Sections 5.3 to 5.6, apart from the comparisons with still larger samples. In Section 5.7 all methods share a smaller sample so that the exact method can be solved.
- Stronger reference: we no longer use AG as the main reference but the best of three one-shot plans (AG, GreedyReplace and the most recent method, source-integrated sampling), chosen on fresh samples. DEFER starts from exactly this plan, so the difference is due to adapting.
- Proximity: we kept this simple baseline in the main benchmark. DEFER prevents 2.9 to 23.3 percentage points more of the spread, significantly in all five probability models.

Please see Sections 5.1 and 5.3 for the details.

## R1.4
We thank the reviewer for noticing this mismatch. The reviewer is right, and we have removed the old criteria.

- Theory: in the new Proposition 1 we show that the effect of fan-out is not what we had written. A frontier with many exposed alternatives per unit of budget favors waiting, but a likely gateway with many children (a hub) favors blocking at once, because reacting later would require blocking all its children. The proposition covers gateway instances only. It suggested that sparse networks without hubs gain more, as grids and Watts-Strogatz networks seemed to do in the first submission, but the new experiments do not confirm this (next point).
- Evidence: in Section 5.4 we examine this on six network families, four levels of R0 and three budgets. Our data do not confirm the suggestion, and we say so in the manuscript. Gains over the best one-shot plan are small on synthetic networks (0.9 percentage points on average, significant in 5 of 144 settings, never significantly negative); on average they are largest on scale-free networks (1.8 points), followed by Erdős-Rényi graphs (1.4), and five structural predictors together explain only 15% of the variance. We therefore withdrew the claim that structure tells in advance where adapting pays.
- Text: we deleted the claim about high-fan-out gatekeepers, and we now state the practical criteria in Section 6 in terms of the quantities that the theory and the experiments support.

Please see Proposition 1, Section 5.4 and Section 6 for these changes.

## R1.5
We thank the reviewer for this interesting question and for the two references. We have added experiments with structural failures to Section 5.5: 5% or 20% of the vertices fail at random, the 5% of vertices with the highest degree fail, or 20% of the edges fail. The controller does not know about the failures and plans on the intact network. With random failures DEFER prevents 6.8 to 11.7 percentage points more of the spread than source-integrated sampling, and 3.0 to 5.7 points more than the best one-shot plan (significant for 20% failed vertices). When the hubs fail, DEFER and the best one-shot plan prevent only about a third of the spread and do not differ significantly. These experiments use three networks with R0 = 1.5 and b = 20. We now cite and discuss both suggested references, on robust and influential networks under structural failures, in Section 2.2. They select networks or nodes with failures in mind, while we ask whether a containment policy remains reliable when failures occur unnoticed.

Please see Section 5.5 for the full results.

## R2.1
We thank the reviewer for finding the problem interesting and for asking us to establish the novelty more convincingly. We have addressed this point in theory and in experiments. In Section 2.2 and Table 2 we compare the two papers with respect to the following aspects.

- Problem formulation: temporary immunization with release under the linear threshold model, against permanent blocks under the independent cascade model.
- Information structure: activations are observed round by round in both; we also test incomplete and delayed observation.
- Decision policies: an installment of k nodes per round or a tolerance on the expected spread, against a price of a unit of budget that is propagated through the network and decides when a block is worth making.
- Guarantees: an approximation factor relative to the best policy of the same installment form, against a finite-sample bound relative to the initial one-shot plan, which may be any plan, together with a lower bound on the spread of every adaptive policy on forests with at most one seed per tree.
- Complexity: we state it for both.

We also state explicitly that adaptivity itself is not our contribution. We implemented both policies of Shi et al. and made them part of the main and synthetic benchmarks and the star instances. DEFER prevents 2.8 to 5.6 percentage points more of the spread than the better of the two policies in the supercritical models, all significant. If the best of nine parameter versions is chosen in hindsight for every setting, including the original tolerance rule, the advantage is still 2.6 to 5.2 points in every model except the weighted cascade, where it is not significant.

Please see Section 2.2 and Table 2 for the comparison, and Section 5.3 for the experiments.

## R2.2
We thank the reviewer for this precise criticism, with which we agree. We have derived the two bounds that the reviewer asks for (Theorem 2, proof in Appendix A).

- Probability of accepting an inferior replacement: at most sd²/(sd² + θδ²) for a replacement that is worse by δ, where sd is the standard deviation of a single held-out difference and θ the number of held-out samples.
- Expected regret: at most sd_t/(2√θ) in a round and at most (1/(2√θ)) E[Σ sd_t] over the run, relative to the initial one-shot plan.

The bounds hold for the rule as implemented, for any sample size, and we distinguish them in the text from the idealized limit θ → ∞. We draw the held-out samples independently of the samples that select the challenger, so there is no residual selection bias in the test. In Section 5.6 we compare the bound with the observed frequency and cost of wrong replacements. At the default sample size, 3.6% of the accepted replacements appear inferior on 4,000 independent check samples, and they cost less than 0.1 vertices per run. The bound, 5.3 vertices, holds but is conservative.

Please see Section 4.4, Appendix A and Section 5.6.

## R2.3
We thank the reviewer for this constructive proposal, which has improved the algorithm considerably. We have developed the global, budget-aware formulation that the reviewer proposes, and it replaces the push-down rule in DEFER.

- Formulation: we relax the budget with one price λ per block, which leads to a fixed-point equation for the capped cost of every arc, and to an index that ranks all exposed vertices on one scale (Section 4.1).
- Theory: in Theorem 1 we prove a cost bound for this policy without a hard budget limit on every graph, and, on forests with at most one seed per tree, optimality for the priced problem and a lower bound on the spread of any adaptive policy with the same budget.
- Contention: we choose the price by simulating the remaining process with the budget that is actually left, so several deferred targets that call on the same units are part of the comparison.
- When push-down helps or hurts: in Section 4.5 we analyze the old rule (Lemma 2, Remark 1), and in Section 5.2 we compare it with the exact optimum. On 156 star instances DEFER is in no case significantly below the best one-shot plan, whereas the old rule is significantly below it in 39: in 36 of them the budget covers all gateways, and in 3 several deferred targets compete for the same units. On 1,800 random tree instances its mean spread is 3% above the lower bound that holds for every adaptive policy; the one-shot plans are equally close there, so adapting neither helps nor hurts on these trees.

Please see Sections 4.1, 4.2 and 4.5 for the formulation and the analysis, and Section 5.2 for the experiments.

## R2.4
We thank the reviewer for this comment. We agree that a single constructed family says little about practical networks, and we have extended both the theory and the experiments.

- Theory: in the new Proposition 1 we relate the gain to activation probability, fan-out, the size of the region behind a gateway and the budget, and we also cover unequal probabilities. Waiting cannot help if the budget covers all exposed gateways, or if an exposed gateway needs at least one unit of budget on average after waiting.
- General topologies: parts (a) and (b) of Theorem 1 hold on every graph, and parts (c) and (d) on every forest with at most one seed per tree and arbitrary edge probabilities, so the results are not limited to stars.
- Heterogeneous probabilities: we added a heterogeneous model, in which most edges are much weaker or much stronger than the mean, as one of the five probability models of the main benchmark.
- Experiments: in Section 5.2 we vary the number of gateways, the activation probability, the path length and the budget on stars and report how the gain changes with each of them (the fan-out behind a gateway is one there and is treated only in Proposition 1). We also test four kinds of trees, and in Section 5.4 we examine six network families. Proposition 1 suggests that sparse networks without hubs gain more; our data do not confirm this, and we say so in the manuscript. Gains over the best one-shot plan are small on synthetic networks (0.9 percentage points on average, significant in 5 of 144 settings, never significantly negative); on average they are largest on scale-free networks (1.8 points), followed by Erdős-Rényi graphs (1.4), and five structural predictors together explain only 15% of the variance. We therefore withdrew the claim that structure tells in advance where adapting pays.

We now state in the text that the unbounded gap is a worst-case result about a constructed family and says nothing about how often such structure occurs.

Please see Theorem 1, Proposition 1 and Sections 5.2 and 5.4.

## R2.5
We thank the reviewer for this important remark. We have now implemented both adaptive policies of Shi et al. (2019), compared them with DEFER on all ten networks of the main benchmark and on the synthetic networks, and varied their parameters. In the pooled comparison DEFER is ahead of every parameter version. On single networks some versions prevent more (on LastFM-Asia by up to 4.3 points, on ca-GrQc by up to 0.8), but no single value is good on all networks. We include the α-T rule in two versions, one of which uses the original scaling of the tolerance. DEFER prevents 2.8 to 5.6 percentage points more of the spread than the better of the two policies in the supercritical models, all significant. If the best of nine parameter versions is chosen in hindsight for every setting, including the original tolerance rule, the advantage is still 2.6 to 5.2 points in every model except the weighted cascade, where it is not significant.

We also strengthened the one-shot side. We added source-integrated sampling (2026), the most recent method we know of. It optimizes the same lower bound as the Sandwich family but computes the contribution of the first step in closed form, and we use it in place of the Sandwich method of the first submission. We compare DEFER with this method and with the best of all one-shot plans. We implemented the method from its published description, with a fixed sample size instead of the adaptive stopping rule, and we say so in Sections 5.1 and 6.2. In the main benchmark 11 of the 15 primary tests are significant after correction, all in favor of DEFER. In the three supercritical models it prevents 3.6 to 11.6 percentage points more of the spread than source-integrated sampling and 1.4 to 2.7 points more than the best one-shot plan. In the weighted cascade model no primary test is significant. In 150 single settings DEFER is never significantly worse.

Please see Sections 5.1 and 5.3 for the methods and the results.

## R2.6
We thank the reviewer for these detailed recommendations. We agree with them, and we have replaced the statistical evaluation completely.

- Tests: we replaced the rule of two standard errors by a paired sign-flip permutation test with 50,000 permutations.
- Intervals and effect sizes: we give 95% bootstrap intervals for the pooled comparisons. We report standardized paired effect sizes for the primary comparisons (Table 7) and for the single settings (Tables 8 and B.9).
- Corrections: we use Holm's method, which controls the probability of any false positive within each family, and we also give the numbers of discoveries at a false discovery rate of 5%.
- Replication: we use 60 independent seed sets with two cascades each in every cell of the main benchmark, and the primary analysis pools ten networks, that is, 600 seed sets per comparison. The seed set is the unit of analysis, because cascades that share a seed set are not independent.
- Low-probability events: where fewer than two vertices are reached without blocking (the Internet topology under constant and heterogeneous probabilities with fixed R0) percentages are noise. We therefore leave these cells empty in the tables, and we show in Table B.2 that the primary conclusions hold without this network.
- Wording: we use "significant" for Holm-adjusted results only.

In the new main benchmark 11 of the 15 primary tests are significant after correction, all in favor of DEFER. In the three supercritical models it prevents 3.6 to 11.6 percentage points more of the spread than source-integrated sampling and 1.4 to 2.7 points more than the best one-shot plan. In the weighted cascade model no primary test is significant. In 150 single settings DEFER is never significantly worse.

Please see Section 5.1 for the statistical procedure and Tables 7, 8, B.2 and B.9 for the results.

## R2.7
We thank the reviewer for this justified criticism. We have discarded the old synthetic experiments. In the new design we do not choose probabilities by hand: they follow from fixed values of the reproduction number R0 (0.8, 1.2 and 1.5 for the empirical networks; 0.9, 1.2, 1.5 and 2.0 for the synthetic ones). We fixed the networks, budgets, replications and the primary analysis before the reported runs, and we used different random seeds for pilot runs. In Section 5.1 we describe this procedure, including the pilots, a stopped first run and the six analyses that we added later.

We also report the sensitivity to the edge probability and the budget (Sections 5.3 and 5.4), topology (six families of different density, Section 5.4), the number and the selection of the seeds, and the sample size, test margin, challenger classes and starting plan of the algorithm (Section 5.6). The gain over the best one-shot plan is stable for held-out samples between 100 and 1,600 (4.3 to 5.2 percentage points) and for all tested margins. It is smaller for 50 seeds (1.5 points) and not significant for high-degree seeds.

Please see Section 5.1 for the procedure and Sections 5.3, 5.4 and 5.6 for the sensitivity analyses.

## R2.8
We agree with the reviewer that the empirical evaluation was too narrow for the claims we made. We have extended the main benchmark to ten empirical networks (Table 5): a road network, a power grid, two collaboration networks, three online social networks, an e-mail network, a peer-to-peer network and the Internet at the level of autonomous systems. We report degree heterogeneity, clustering and modularity for each of them, and these cover a wide range. We use two larger networks, soc-Epinions1 and com-DBLP, only for the measurements of time and memory in Section 5.8. We have also narrowed the application claims: in Section 6.1 we now list the conditions that the results presuppose, assess four application settings against them, and restrict our recommendations to settings that satisfy them.

Please see Table 5 and Sections 5.3, 5.8 and 6.1.

## R2.9
We thank the reviewer for this valuable comment. We have carried out the requested experiments and report them in Section 5.5. The controller plans with the standard model while the true process deviates from it: probabilities that are half or double the assumed ones, noisy, or heterogeneous but unknown; correlated transmission; activations that are detected with probability 0.8 or 0.5 per round; and blocks that take effect one or two rounds late. These experiments use three networks with R0 = 1.5 and b = 20. With probabilities that are wrong by a factor of two DEFER keeps a significant advantage over source-integrated sampling and the best one-shot plan: if the assumed values are twice the true ones, it prevents 22.0 percentage points more of the spread than source-integrated sampling and 12.8 points more than the best one-shot plan. With random errors on every edge the differences are not significant. With correlated transmission DEFER is never significantly worse; it is significantly better than source-integrated sampling when the edges of one vertex are correlated (8.7 points), and not significantly different from the best one-shot plan. With incomplete observation the advantage disappears. An unknown delay is the critical case: DEFER then prevents 14 to 22 points less than source-integrated sampling and the k-R policy, which we report openly. If the delay is known, planning can take it into account. This version, added after the first results had been seen, prevents 18 to 19 points more than source-integrated sampling without that knowledge, and 1.6 to 1.9 points more than the best one-shot plan with the same knowledge. In Section 6.1 we discuss the consequences for practice, and we have restricted our claims accordingly.

Please see Sections 5.5 and 6.1 for the details.

## R2.10
We thank the reviewer for pointing this out. We have rewritten the complexity theorem (now Theorem 4). It includes solving the price equation, simulating all candidate policies, the held-out test, the number of rounds, and memory. We state in the text that the cost of adapting grows linearly with the number of rounds and the sample size and is not a constant factor on top of the one-shot plan.

In Section 5.8 we report time and peak memory against network size, sample size and budget, measured on one core of the same machine for all methods. We also report the number of rounds, which we did not vary. On com-DBLP (317,080 vertices) the adaptive part of DEFER takes 64 seconds for a whole cascade, compared with 10.7 seconds for its three initial plans; a run of all methods needs 395 MB beyond the loaded network. We state in the text that DEFER is always more expensive than a one-shot plan and that solving the price equation dominates in large networks.

Please see Theorem 4 and Section 5.8.

## R2.11
We agree with the reviewer, and we have withdrawn the conclusions about exact methods, together with the scenario-tree formulation ILP-S. In Section 5.7 we now use a decomposition method for the sampled one-shot problem, in the spirit of the Benders and bilevel algorithms of Tanınmış et al. that we cite. We report the number of instances solved to proven optimality, the median running times and the mean remaining gap of the instances that stopped at the time limit. For transparency, we note that we did not run the authors' implementations of the Benders or bilevel algorithms. Of 840 instances, 788 were solved to proven optimality within 60 seconds and 52 stopped at the limit. DEFER prevents significantly more spread than the exact one-shot plan on three of seven networks and does not differ significantly on the others. We state in the section that these results concern the one-shot problem on small networks and do not show that DEFER is better than exact or bilevel optimization, which could also supply its starting plan.

Please see Section 5.7 for the revised comparison.

## R2.12
We thank the reviewer for asking for these clarifications. We have rewritten the formulation and Algorithm 1, and we address each point below.

- Transition between plans: we now let DEFER hold one standing policy, a feasible rule for spending the whole remaining budget, so that there is no separate leftover set. In Algorithm 1 we state when the standing policy is replaced and how the remaining budget is updated.
- Deferred vertices: a planned vertex that is not yet exposed stays in the plan and is blocked when it is first exposed; if it is never exposed it costs nothing, and its unit can be used elsewhere. In Lemma 1 we show that this deferral does not change the outcome of a fixed plan.
- Multiple exposed targets: we rank them by the price index and spend the budget in this order. The number of blocks never exceeds the budget.
- Shadow price: we no longer use the marginal saving of the last greedy pick (the "minimum" of the first submission, which need not be the smallest) in DEFER. In Section 4.5 we explain what it measures, the saving lost when a single unit is removed, and why it is the wrong price when several deferred targets call on the same units. We now choose the price by simulation from a geometric grid.
- Sensitivity: in Section 5.6 we compare alternative price rules for the old algorithm (marginal saving of the last pick, mean, median, and the saving of the next unit; Table B.6) and the variant with savings thresholds from dominator trees (DEFER-S, Table 14). The estimator makes little difference: averaged over three networks, the four versions of the old algorithm prevent 3.1 to 4.1 points more than the best one-shot plan, and none is significantly different from DEFER.

Please see Algorithm 1 and Sections 4.2 and 4.5 for the formulation, and Section 5.6 for the sensitivity analysis.

## R2.13
We thank the reviewer for this careful reading of the first submission, with which we agree. In the revised manuscript we state, for each finding, where it holds.

- Attribution: the comparison with DEFER-P (Tables 7, 8 and 14) separates the price policies from deferral with re-planning, and COMMIT (Section 5.3) shows re-planning without deferral. Much of the gain over one-shot plans is already obtained by DEFER-P. The price policies add a significant amount only with heterogeneous probabilities (1.8 points), and we say so in the introduction and the conclusion. On synthetic networks DEFER is significantly worse than DEFER-P in 5 of 144 settings, by at most 1.2 points, and better in one.
- Empirical networks: in the main benchmark 11 of the 15 primary tests are significant after correction, all in favor of DEFER. In the three supercritical models it prevents 3.6 to 11.6 percentage points more of the spread than source-integrated sampling and 1.4 to 2.7 points more than the best one-shot plan. In the weighted cascade model no primary test is significant. In 150 single settings DEFER is never significantly worse.
- Conditions: Proposition 1 suggests that sparse networks without hubs gain more; our data do not confirm this, and we say so in the manuscript. Gains over the best one-shot plan are small on synthetic networks (0.9 percentage points on average, significant in 5 of 144 settings, never significantly negative); on average they are largest on scale-free networks (1.8 points), followed by Erdős-Rényi graphs (1.4), and five structural predictors together explain only 15% of the variance. We therefore withdrew the claim that structure tells in advance where adapting pays.
- Wording: we present the unbounded gap as a worst-case statement about a constructed family, and we do not use it in the abstract or the conclusion as evidence of general superiority.

Please see the revised abstract, Sections 5.3 and 5.4 and the conclusion.

## R2.14
We agree with the reviewer that the organizational implications went beyond our evidence. We have rewritten Section 6.1. We now list four conditions that the results presuppose: activations are observed before the next wave, interventions take effect before that wave, the network and rough probabilities are known, and more targets are threatened than can be treated. In Table 18 we assess for cyber-security incidents, epidemic response, online misinformation and supply disruptions whether these conditions are plausible, and where they are not. For example, the timing is doubtful for misinformation unless throttling is automated, and vaccination acts too slowly. We say explicitly that we have no organizational data and that the assessments are judgments. We restrict our recommendations to settings that satisfy the conditions.

Please see Section 6.1 and Table 18 for the revised discussion.

## R2.15
We apologize that the repository was not directly accessible in the first submission. We have now deposited an anonymized copy on Zenodo (https://doi.org/10.5281/zenodo.25583740), which is publicly accessible, and we give this link in the manuscript. It contains the code, the networks, the configuration and seeds of every experiment, the raw results and a step-by-step guide that maps every table and figure with computational results to its raw results and a command. We describe these contents in the section "Data and code availability" as well.

We have also collected the notation in Table 3 and checked it for consistency, and we generate all tables by one program from the raw results. In Table 4 we label every variant as guaranteed or heuristic, and in the text we separate theorems, exploratory analyses and empirical findings.

Please see Tables 3 and 4, the section "Data and code availability" and the Zenodo archive.
