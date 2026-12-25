# Submission log

## Networks (Wiley), submitted 2026-11-08

- Title: Adaptive Influence Minimization via Deferred Frontier Blocking
- Portal: https://authors.wiley.com/journal/NET (Free Format submission)
- Manuscript ID: NET-26-01040
- Outcome: rejected by the handling editor (Dr. Archetti) on 2026-11-18 without external review. Reasons given: the writing is hard to follow at several places, and the contributions are summarized so compactly that the results cannot be evaluated.
- Files: `paper/networks/defer_twig_networks.tex`, PDF, and the LaTeX package `paper/networks/submission/defer_twig_networks_latex.zip`; cover letter source in `paper/networks/cover_letter/`
- Repository state at submission: `main`, commit `8f672ee` (manuscript and package); this note added afterwards
- Format: Wiley `USG.cls` template; abstract 245 words (limit 250); 7 keywords; numbered references; appendices kept inside the main file; the sample-journal logo and open-access badge were removed from the local copy of the class
- Statements made on the author's behalf: no conflicts of interest; no external funding; data availability points to https://github.com/vinhqdang/trace_e (the repository must be public)

### Previous submission

INFORMS Journal on Computing, JOC-2026-09-OA-2569, rejected 2026-11-06 by the area editor on the associate editor's assessment that the paper did not fit the journal's scope. Points raised:

1. The literature on exact (ILP-based) and heuristic influence minimization and rumor blocking was neglected, in the review and in the computational part. Suggested starting points: Tanınmış et al., EJOR 297(1), 2022, and Tanınmış et al., Computers & Operations Research 167, 2024.
2. Presentation: the introduction needed more accessible motivation, the order of material needed fixing (the worked example used Theorem 2 before it was stated), and the results needed intuition, not just lists of lemmas and theorems.

### What changed after the rejection

- Introduction rewritten with plain-language motivation and a roadmap; the worked example now introduces its purpose before the formal result; each result has an intuition paragraph
- Related work extended with exact and optimization-based methods
- New experiments (all on the same realizations for every policy, paired comparisons):
  - time-indexed scenario-based ILP, one-shot and staged, and the ILP as the planner inside DEFER (`scripts/run_ilp_baseline.sh`, `scripts/run_defer_ilp.sh`, `trace_e/blocking/ilp.py`, `tests/test_ilp.py`)
  - regime scan over five graph families (`scripts/run_regime_scan.sh`, `scripts/regime_report.py`)
  - star-of-paths benchmark (`scripts/star_of_paths_bench.py`)

### Results to keep in mind when answering reviewers

- Exact ILP planning did not beat greedy on small networks (within 0.02 of AG's saved fraction in 13 of 19 cells) and was far slower; on the 327-node network many solves hit the time limit, so those numbers are not exactly reproducible
- The staged ILP did not beat DEFER; DEFER wrapped around the ILP matched the ILP alone
- Re-plan-and-commit (COMMIT) was often as good as or better than DEFER on small instances
- Regime scan (45 cells): DEFER significantly better than AG in 9, than COMMIT in 6, never significantly worse; wins concentrated in large-cascade regimes; the grid was chosen after seeing the small-instance results, so it is exploratory
- Star-of-paths (18 cells): DEFER saved 0.36 to 0.97 of spread and beat the best of AG, GR, COMMIT and the one-shot ILP by at least 0.27 in every cell; this is a constructed family, not evidence of how common the structure is
- Not done: the cut-based Benders and bilevel algorithms of Tanınmış et al. were not implemented; the related-work text says so. Their descriptions rest on the titles only.

### Fallbacks if rejected

Computers & Operations Research (closer to the editor's feedback; expect demands for stronger computational comparison), Journal of Combinatorial Optimization or Discrete Applied Mathematics (theory-leaning; the paper would need cutting), INFORMS Journal on Optimization or Decision Analysis (scope unchecked).


## After the Networks decision: split into two papers (2026-11-18)

The combined manuscript (`paper/ijoc`, `paper/networks`) is superseded. It is replaced by two stand-alone papers in a neutral `article` format, to be formatted for a journal once chosen:

- `paper/defer/defer.tex`: adaptive influence minimization (DEFER). Summary-of-results table in the introduction; star-of-paths, regime scan, empirical networks and integer-programming baselines in the main text.
- `paper/twig/twig.tex`: exact spread evaluation on bounded-pathwidth graphs (TWIG) and the optimality gap of greedy blocking.

An independent review of both drafts found that several numbers in the combined manuscript could not be reproduced. Do not reuse the old versions. Corrections made:

- TWIG optimality gap: the old 56 of 60, 2.2% and 84.6% had no script behind them. The reproducible study gives 287 of 300 optimal, mean excess 0.32%, largest 44.8% (`scripts/twig_optimality_gap.py`). Timings and widths are logged by `scripts/twig_feasibility.py`; karate 2.5 s, Iceland 55 s, dolphin exceeded an 8 GB limit.
- DEFER empirical-network tables: the old tables mixed runs made with different versions of the code. They were regenerated from one run with the current code (`scripts/run_snap_benchmark.sh`, tables and figure by `scripts/snap_tables.py` and `scripts/snap_figure.py`). The new picture is weaker than the old one: DEFER significantly better than AG in 5 of 40 settings, never significantly worse; the largest gain is 13.9 points (ca-HepTh, constant probability, budget 20).
- Push-down does not help on the empirical networks (two borderline settings where DEFER is slightly worse than DEFER-nopush); on the star-of-paths family it is the whole advantage.
- Statements about other authors' papers were softened to what the repository supports (Nakamura and Nishino, Xie et al., Tanınmış et al.); AdvancedGreedy and GreedyReplace are credited to both Xie et al. papers.


## Operations Research Perspectives (Elsevier): both papers submitted, 2026-11-19

Both papers were submitted to ORP (single-blind review, at least two referee reports, open access). Manuscript IDs: (fill in from the confirmation emails).

| | Paper A | Paper B |
|---|---|---|
| Title | Adaptive Influence Minimization via Deferred Frontier Blocking | Exact Spread Evaluation for Influence Minimization on Bounded-Pathwidth Graphs |
| Source | `paper/orp-defer/defer_orp.tex` | `paper/orp-twig/twig_orp.tex` |
| Package | `paper/orp-defer/submission/defer_orp_latex.zip` | `paper/orp-twig/submission/twig_orp_latex.zip` |
| Highlights | `paper/orp-defer/Highlights_defer.docx` | `paper/orp-twig/Highlights_twig.docx` |
| Neutral-format source | `paper/defer/defer.tex` | `paper/twig/twig.tex` |
| Abstract | 240 words | 228 words |

- Repository state at submission: `main`, commit `3fd290b` (ORP files and the self-contained revision); this note was added afterwards.
- Authors, in order: Quang-Vinh Dang (British University Vietnam), Dat Le (Ho Chi Minh City University of Economics and Finance), Minh Ngoc Dinh (Millennia Education, corresponding author). Quang-Vinh Dang holds the submission account.
- CRediT: Quang-Vinh Dang: conceptualization, methodology, software, validation, formal analysis, investigation, data curation, visualization, writing (original draft, review and editing); Dat Le and Minh Ngoc Dinh: writing, review and editing.
- Declarations in the manuscripts: no competing interests; no specific grant; generative AI declared (Claude, Anthropic) for writing support and for assistance with code, figures and diagrams, with the authors reviewing the content and taking responsibility.
- Format: Elsevier `elsarticle` class, single column; references numbered in order of first citation, with DOIs where verified; appendices numbered A, B, C with Table A.1 style numbering; manuscripts are self-contained (no references to code files or script names), with one data availability statement pointing to the repository.
- Items to confirm after submission: the archived data deposit (DOI) and the full postal address of the first author's affiliation were left to the submitting author.

### What the reviewers are likely to ask

- Paper A: comparison with the adaptive influence blocking algorithms of Shi et al. (ICDE 2019), which was not run; the Benders and bilevel algorithms of Tanınmış et al. were not implemented; the evidence on empirical networks is modest (DEFER significantly better than AdvancedGreedy in 5 of 40 settings, never significantly worse); the regime scan grid was chosen after seeing earlier results.
- Paper B: running-time comparison with Nakamura and Nishino (2026) and the preprint of Požar (2026), neither of which was run; the accuracy experiment has three instances and the planner experiment five graphs of at most 80 vertices with one planner; the vertex-order heuristic has no guarantee and dense networks (widths 37 to 44) remain out of reach; the practical relevance to the operations research audience.

### If a paper is rejected

For paper A: Computers & Operations Research or EJOR (the editorial agreements with ORP allow transfer of reviewed papers in the other direction); for paper B: Networks again with the new experiments, or Journal of Combinatorial Optimization.

## Desk rejections at ORP and resubmissions (2026-11-20)

Both papers were desk-rejected by Operations Research Perspectives and resubmitted the same day.

| Paper | New venue | Manuscript number |
|---|---|---|
| A: Adaptive Influence Minimization via Deferred Frontier Blocking | Decision Analytics Journal (Elsevier) | DAJOUR-D-26-00787 |
| B: Exact Spread Evaluation for Influence Minimization on Bounded-Pathwidth Graphs | Results in Control and Optimization (Elsevier) | not yet assigned |

Sources: `paper/dajour-defer/` (A) and `paper/rico-twig/` (B); the submission zips are in each `submission/` folder. Only the `\journal{}` line differs from the ORP versions.

Notes for B: the journal's scope excludes well-studied classical methods, so the paper is framed as a new exact method with benchmark results. Its checklist asks for a competing-interests statement and referee suggestions.

## Both papers resubmitted (2026-11-20)

| Paper | Venue | Manuscript number | Status |
|---|---|---|---|
| A: Adaptive Influence Minimization via Deferred Frontier Blocking | Decision Analytics Journal (Elsevier) | DAJOUR-D-26-00787 | submitted |
| B: Exact Spread Evaluation for Influence Minimization on Bounded-Pathwidth Graphs | Results in Control and Optimization (Elsevier) | not yet recorded | submitted |

- Paper A package: `paper/dajour-defer/submission/dajour_package/` (cover letter, title page with author details, blinded manuscript, highlights) and `paper/dajour-defer/submission/defer_dajour_latex_blinded.zip`. The unblinded source and zip are `paper/dajour-defer/defer_dajour.tex` and `paper/dajour-defer/submission/defer_dajour_latex.zip`.
- Paper A primary focus selected on the submission form: Prescriptive Analytics.
- Paper B package: `paper/rico-twig/twig_rico.tex`, `paper/rico-twig/submission/twig_rico_latex.zip`, `paper/rico-twig/Highlights_twig.docx`.
- The desk-rejection reasons from ORP were not shared with us.
- Open items: Paper B manuscript number; ORCIDs of the two co-authors if wanted on the title page; Paper B abstract is 228 words and RICO's limit was not verified.

## Paper A: Decision Analytics Journal asked for changes (2026-11-20)

The Editor-in-Chief sent the submission back (DAJOUR-D-26-00787) with five-day deadline. Requests and what was done:

- New title: "A Deferred Frontier Blocking Framework for Adaptive Influence Minimization and Network Decision-Making" (manuscript, title page, cover letter; the editorial system field must be changed by hand).
- New keywords: Influence minimization; Adaptive optimization; Sequential decision-making; Network analytics; Resource allocation; Stochastic optimization.
- Organizational decision-making: new Section 6.1 with a table of four settings (platform trust-and-safety, public health, cyber-security incident response, supply-chain disruption), decision makers, actions and what is observed, and a discussion of timing, allocation and outcomes. It states these are illustrations, not field studies.
- Conclusion: Section 6 renamed "Discussion, Limitations and Conclusion", with a new subsection 6.5 Conclusion.
- References: 57 (limit 40 to 60). Removed 6 conference papers (He 2012, Nguyen 2012, Wang 2013, Fan 2013, Tong 2012, Khalil 2014), added 13 journal papers including two from Decision Analytics Journal (Biswas 2024, Gomez-Rocha 2026). Checked: no author over 3 references, no journal over 3, no self-citations, no citation cluster over 3, every entry cited. 17 entries remain from conference proceedings.
- Highlights replaced with the five sentences supplied by the editor.
- Also fixed "Appendix Appendix C" in cross-references.
- Files: `paper/dajour-defer/defer_dajour.tex`, `paper/dajour-defer/package/`, `paper/dajour-defer/submission/`.

## Paper A: major revision requested (resubmission due 2027-01-11)

Decision on DAJOUR-D-26-00787: major revision, with comments from the Editor-in-Chief, the Associate Editor and two reviewers (33 comments). State of the revision:

- New algorithm (price policies instead of the local push-down rule), new theory (Theorems 1 to 4), all experiments designed and run again. Raw results in `results/adaptive3/`, guide in `REPRODUCE.md`. The pilot results of the former design (`results/adaptive2/`) were removed; they remain in the git history.
- Files to upload: `paper/dajour-defer/submission/revision_package/`, numbered in order. `0_Paste_in_box_Reviewer_1.txt` and `0_Paste_in_box_Reviewer_2.txt` hold the text for the one box per reviewer in the submission system (the replies to the editors are only in the PDF letter), `7_Data_statement_for_Editorial_Manager.txt` the text for the data statement field.
- Reproduction archive on Zenodo: doi 10.5281/zenodo.25583740, published anonymously; identical to `paper/dajour-defer/submission/zenodo_reproduction_archive.zip`. After acceptance, enter the real authors in the Zenodo record.
- The folder `paper/dajour-defer/submission/dajour_package/` belongs to the first submission and must not be uploaded.
- Highlights 2, 4 and 5 differ from the sentences supplied by the editor, because the former versions no longer match the results.

## Paper A: revision submitted to Decision Analytics Journal (2026-12-24)

- Manuscript number: DAJOUR-D-26-00787, first revision. Reported as submitted by Quang-Vinh Dang on 2026-12-24 (Vietnam time); the deadline was 2027-01-11.
- Title: A Deferred Frontier Blocking Framework for Adaptive Influence Minimization and Network Decision-Making. Abstract 249 words, 6 keywords, 60 references, 45 pages.
- Files prepared for this submission: `paper/dajour-defer/submission/revision_package/` at commit `9f6a7f0`.
- Reproduction archive: doi 10.5281/zenodo.25583740 (replaces the supplementary zip, which the submission system unpacked into single files).
- Corresponding author on the title page: Minh Ngoc Dinh. Quang-Vinh Dang holds the submission account.
- Status: awaiting the decision.
- After acceptance: enter the real authors in the Zenodo record and use the version with author names (`paper/dajour-defer/submission/defer_dajour_latex.zip`).

## Paper A: sent back by the Editor-in-Chief for editorial corrections (2026-12-25)

- Required within seven days, before the manuscript goes to the reviewers: corrections to references [2], [12], [24], [33], [44] and [50], and the Data and Code Availability statement (a note to the Production Team on the title page). No changes to title, keywords or highlights.
- Done: the six entries; further corrections found by comparing the reference list with the publishers' or indexing records ([23] year, [29] missing author, [55] issue number, DOIs for [15], [17], [22], [30], [55], [56]); the note on the title page; a reply to the editor (`0_Reply_to_editor.pdf`).
- Files to replace in Editorial Manager: `3_Title_page_with_author_details.pdf`, `4_Manuscript_without_author_details.pdf`, `6_LaTeX_source_blinded.zip`; new file `0_Reply_to_editor.pdf`. All in `paper/dajour-defer/submission/revision_package/`.
- Status: resubmitted, as reported by Quang-Vinh Dang on 2026-12-25 (Vietnam time); files prepared at commit `57863d4`. Awaiting the editor's check and the return to the reviewers.
- Paper B (`paper/rico-twig/twig_rico.tex`) has the same wrong page range in reference [1] (Xie et al. 2023; correct: 789-801). Correct it at the first revision.
