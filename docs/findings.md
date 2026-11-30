# VeriCite: findings and decisions log (for the report and presentation)

A running record of **what we found, what we decided and why**, with a pointer to the result files that hold each number. Update it after every run or decision.

- Numbers here are copied from `results/<run_id>/summary.md` and `metrics.json`; those files are the source of truth.
- Detailed dev tables: `results/dev_summary.md` (E0–E4, A1, τ).
- Prompts: `docs/prompts.md`.
- Plan and decisions: `docs/VeriCite_project_plan.md`.

**Status (29 Nov 2026):** everything below is on the **dev split** (316 citations, 10 articles); CIs are wide. Test-split runs (`--final`) come after the configuration is frozen. **Spend to date: $13.93.**

---

## 1. Headline findings (dev)

| # | Finding | Evidence | Report section / slide |
|---|---|---|---|
| F1 | The default tool (Haiku, retrieved evidence, re-search loop on) reaches **macro-F1 0.664 [0.59, 0.73]**. The published best on this corpus is 0.52 (on test, so not yet directly comparable). | `results/e5-dev-haiku-loopon` | Results; slide 8 |
| F2 | **Retrieval loses little.** Oracle (gold) evidence 0.619 vs retrieved 0.599 macro-F1 (+0.021, n.s.). Catch rate +0.079 [+0.010, +0.144] with gold. | `results/compare-dev`, `e2-dev-haiku-*` | E2; slide 8 |
| F3 | **RAG matches long context.** Whole paper in the prompt 0.593 vs retrieved 0.599 (n.s.). On dev the whole paper was even cheaper because ~30 citations share each paper's cached prefix (98% cache reads), which does not carry over to real drafts. | `e2-dev-haiku-fullpaper` | E2; slide 8 |
| F4 | **A paywall costs ~7 points.** Abstract-only 0.532 vs retrieved 0.599 (macro-F1 +0.073, accuracy +0.126, both significant). Abstract-only keeps 88% of retrieved macro-F1 (target ≥ 80% met), but flags 39% of accurate citations vs 17%. | `e2-dev-haiku-abstract`, `compare-dev` | E2; slide 8 |
| F5 | **Sonnet is not worth ~15× the cost.** Macro-F1 0.614 vs Haiku 0.599 (n.s.); catch rate 0.57 vs 0.48. Sonnet used **0 thinking tokens** at medium effort (adaptive thinking chose not to think); Haiku ~200–250, thinking on about half its calls. | `e3-dev-*`, pilot | E3; slide 9 |
| F6 | **Sampling 10 times does not make confidence reliable** (the feedback's question). The 10 samples are unanimous for most citations, so the vote share sits at 1.0 even when wrong: ECE 0.24 (Haiku) / 0.28 (Sonnet). A **single call's verbal confidence** is far better calibrated: ECE 0.05 / 0.08 (paired-bootstrap ΔECE −0.19 / −0.20, CIs exclude 0). It is no worse at choosing what to flag (Sonnet: +0.05 accuracy at 80% coverage, CI excludes 0; Haiku: tie). After isotonic recalibration on dev the vote share catches up. | `e4-dev-*`, `compare-dev` | E4; slide 10 (key slide) |
| F7 | **A model that is probabilistic by design fails here.** Zero-shot DeBERTa-v3 NLI: macro-F1 0.253 (≈ majority class 0.251). It calls almost everything "neutral" (→ IRRELEVANT: 187 predicted vs 24 gold), catches no contradictions, AUROC 0.50. Verified not to be a bug (label order, premise/hypothesis order, truncation, fp16 vs fp32). | `nli-check-dev`, `e4-dev-*` | E4; slide 10 |
| F8 | **The re-search agent helps.** Loop on vs off: macro-F1 **+0.066 [+0.015, +0.124]**, accuracy +0.035 (both significant), catch rate unchanged; +$0.02 per 50-citation draft (batch). It triggered on 42% of citations (0.69 extra rounds on average). Final-evidence recall 0.686 vs 0.592 for the first search; it rescued gold for 24 of the 104 citations whose first search missed it. Loop on (0.664) beats even the oracle arm (0.619). | `e5-dev-haiku-loopon` | E5; slide 8 |
| F9 | **Agent failures** (for §7): 60 premature "sufficient" answers while gold was missing (A2); 55 citations with bad queries (A1); the 10-passage cap dropped a found gold passage only 3 times. | `e5-dev-haiku-loopon` | Error analysis; slide 11 |
| F10 | **Which errors are hard (A1).** Contradictions suffer most from retrieval misses (caught 0.68 with gold evidence vs 0.45 retrieved). Oversimplification is hard for Haiku even with gold evidence (2/8) but Sonnet catches 5/8. ETIQUETTE (ambiguous citation style; 43% of test NOT_ACCURATE) is never recognised as such, only caught by accident. | `a1-dev` | Error analysis; slide 11 |
| F11 | **Embedder (E1):** bge-base is best (hybrid + reranker R@5 0.592, R@10 ~0.74); bge-large is no better and ~3× slower; the bge query instruction helps (0.580 vs 0.529 dense R@5). | `e1-dev-local` | Method; backup slide |
| F12 | **Abstention:** τ = 0.9 on the vote share gives coverage 0.83 at accuracy 0.74 and flags 57% of NOT_ACCURATE (48% without τ). No τ reaches the §1.4 target of accuracy ≥ 0.80 at 80% coverage (report as missed). | `tau-dev-haiku` | Results |
| F13 | **Cost is low.** Haiku, retrieved + loop, batch: about **$0.14 per 50-citation draft** ($0.28 standard). Pilot measured 2,817 input / 412 output tokens per Haiku call (assumed 2,000 / 950). Zero truncations, refusals or invalid JSON across ~17,000 calls. | pilot, all runs | Results; slide 9 |
| F14 | **Live pipeline, free dry runs (no verdicts).** Demo: 14 of 14 works resolved (12 by DOI, 1 by title search, 1 left for the agent by design), and **all 15 resolved citations fetched in full text** via Unpaywall. **Thesis: 32 of 33 works resolved by DOI** (1 needs the agent), but coverage is only **20 full text · 22 abstract only · 11 unverifiable** of 54 citations (37% / 41% / 20%). Finance/economics journals are mostly paywalled, and books / working papers often have no abstract either. Estimated cost of a full thesis check: $0.20 expected (standard API). | `graph` dry runs, 29 Nov | Practical evaluation; slide 12 |
| F15 | **Demo smoke test (live, end to end): 3/3 planted errors caught, 0 false alarms in 13 correct citations.** Wrong number → NOT_ACCURATE (`numeric`: "the paper estimates 6.4 days, not 8.4"); swapped key → IRRELEVANT (`not_addressed`); hamster→human overstatement → NOT_ACCURATE (`overstatement`). All 14 works resolved (12 DOI, 1 title search, 1 by the Haiku agent), 16/16 full text. Every verdict was unanimous (vote share 1.0), as F6 predicts. Cost $0.062, wall-clock 78 s for 16 citations (standard API). Saved to history as check 1. | `results/live-planted_errors-haiku.jsonl`, `data/demo/README.md` | Demo; slides 3/5 |
| F16 | **E1 on test: the reranker does not hold up.** The frozen pipeline (hybrid + bge-reranker, bge-base) reaches R@5 0.491 [0.45, 0.53]; plain dense bge-base 0.544 [0.50, 0.59] and hybrid without reranker 0.520. On dev the reranker was already only a tie at R@5 (0.592 vs 0.584 hybrid / 0.580 dense) and worse at R@1 and R@10, so D7's choice rested on a small dev edge. bge-base still beats bge-large (dense R@5 0.544 vs 0.503) and the bge query instruction still helps (0.544 vs 0.522). Indexing: bge-base 2.6 s/paper (MPS), 6.7 s on CPU. The test runs keep the frozen pipeline; whether the final tool drops the reranker is a post-test decision, reported as such. | `e1-test-local-final` | E1; method / limitations slide |
| F17 | **E1 on train settles the reranker: drop it in the final tool.** On the unused train split (2,139 citations, 1,697 with gold evidence, 70 articles) the frozen pipeline (hybrid + reranker, bge-base) reaches R@5 0.480, below hybrid 0.505 (paired diff −0.025 [−0.048, −0.001]; cluster [−0.049, −0.002]) and dense 0.509 (−0.029 [−0.052, −0.005]; cluster [−0.054, −0.002]). Same direction on test (F16: −0.029 / −0.053); on dev a tie (+0.008 / +0.012, CIs include 0). By the rule fixed beforehand, the final tool uses **dense bge-base without reranker** (dense > hybrid on train, 0.509 vs 0.505). The reranker also costs speed. | `e1-train-local` (`paired_r5.md`), `e1-test-local-final`, `e1-dev-local`; `scripts/e1_paired.py` | Method; limitations (a dev choice that did not generalise) |
| F18 | **Main test result: the tool beats the published fine-tuned system.** Default tool (Haiku, retrieved evidence, re-search loop, 10 samples): macro-F1 **0.647** [0.60, 0.69] on the 606 test citations, vs 0.52 for Sarol et al.'s fine-tuned MultiVerS pipeline and 0.259 for the majority class. Dev was 0.664, so the dev result holds up. Catch rate 0.48, accuracy 0.70; $0.13 per 50-citation draft (batch). | `e5-test-haiku-loopon-final`, `e0-test-local-final` | Results; slide 7 |
| F19 | **E2 on test.** Retrieval loses almost nothing in macro-F1 (oracle − retrieved +0.007 [−0.028, +0.041]), but gold evidence catches more errors (catch rate +0.059 [+0.000, +0.122], borderline). **RAG beats long context on test:** on the shared 300 citations the whole paper scores 0.567 vs 0.653 retrieved (−0.086 [−0.156, −0.024]); on dev it was a tie. **Paywall cost:** retrieved − abstract only +0.052 [−0.000, +0.101] (cluster CI [+0.005, +0.104]), similar to dev's ~7 points. | `e2-test-*`, `compare-test` | E2; slide 8 |
| F20 | **E3 on test: Sonnet catches clearly more errors, at ~15× the cost.** Catch rate 0.612 vs 0.471 (+0.141 [+0.056, +0.228]), accuracy +0.051 [+0.015, +0.087], macro-F1 +0.035 [−0.017, +0.083] (n.s.). Fewer false alarms on accurate citations (0.21 vs 0.26). Most of the extra catches are ETIQUETTE errors (0.71 vs 0.51); without ETIQUETTE 0.54 vs 0.44 (CIs overlap). Cost $1.77 vs $0.12 per 50-citation draft (batch); Sonnet again used 0 thinking tokens. The full test set settled what dev left open (dev catch-rate CI included 0). | `e3-test-*`, `a1-test`, `compare-test` | E3; slide 9 |
| F21 | **E4 on test repeats F6 (the feedback's question).** A single call's verbal confidence is far better calibrated than the 10-sample vote share: ECE 0.071 vs 0.264 (Haiku) and 0.071 vs 0.272 (Sonnet); paired ΔECE −0.193 [−0.213, −0.168] and −0.201 [−0.217, −0.180]. For Sonnet it is also better at choosing what to trust (accuracy at 80% coverage +0.046 [+0.026, +0.067]); Haiku tie. Ten samples add only +0.016 (Haiku) / +0.009 (Sonnet) macro-F1 over one call. After recalibration on dev all sources reach ECE ≈ 0.01–0.04. The NLI model (probability by design) stays far behind (macro-F1 0.257, ECE 0.476). | `e4-test-*`, `compare-test` | E4; slide 10 (key slide) |
| F22 | **E5 on test: the loop helps less than on dev.** Loop on − off: macro-F1 +0.029 [−0.008, +0.063] (n.s.; dev +0.066, significant), accuracy +0.033 [+0.008, +0.059]. The loop triggered for 41% of citations (0.67 extra rounds on average) and cost $0.96 for 606 citations. Kept on in the tool: cheap and never worse. | `e5-test-*`, `compare-test` | E5; slide 8 |
| F23 | **A1 on test (error types).** Oversimplification is the hardest type (caught 0.30 retrieved, 0.38 even with gold evidence; Sonnet 0.36). Contradictions suffer from retrieval misses (0.50 retrieved vs 0.75 oracle; Sonnet 1.00, n = 12). ETIQUETTE errors are flagged about half the time but never recognised as etiquette. Abstract-only falsely flags most INDIRECT citations (0.67): an abstract rarely shows where a claim comes from. | `a1-test` | Error analysis; slide 11 |

### Test results at a glance (606 test citations, frozen configuration, batch prices)

| System | macro-F1 [95% CI] | catch rate | accuracy | ECE vote / verbal | $ per 50 citations |
|---|---|---|---|---|---|
| Majority class (ACCURATE) | 0.259 | 0 | 0.637 | – | 0 |
| Published fine-tuned (Sarol et al., 2024) | 0.52 | – | – | – | – |
| NLI model (DeBERTa-v3, zero-shot) | 0.257 | – | – | 0.476 | 0 |
| Haiku, gold evidence (oracle) | 0.625 [0.57, 0.67] | 0.529 | 0.675 | 0.268 / 0.057 | 0.10 |
| Haiku, retrieved (frozen, loop off) | 0.617 [0.57, 0.67] | 0.471 | 0.667 | 0.264 / 0.069 | 0.12 |
| **Haiku, retrieved + re-search loop (tool)** | **0.647 [0.60, 0.69]** | 0.482 | 0.700 | 0.233 / 0.055 | 0.13 |
| Haiku, whole paper (n = 300) | 0.567 [0.50, 0.63] | 0.452 | 0.647 | – | 0.09 |
| Haiku, abstract only (n = 575) | 0.565 [0.52, 0.61] | 0.503 | 0.621 | – | 0.10 |
| Sonnet, retrieved (loop off) | 0.653 [0.60, 0.70] | 0.612 | 0.718 | 0.272 / 0.064 | 1.77 |

Test spend on 30 Nov: $26.43 (E2 $4.08, E3 Sonnet $21.39, E3 Haiku $0.004, E5 $0.96, rest free). November total $40.42 of $90.

## 2. Decisions taken (and why)

| Date | Decision | Why | Where |
|---|---|---|---|
| 29 Nov | ETIQUETTE → NOT_ACCURATE (paper's mapping); also report metrics without ETIQUETTE | Comparability with the published 0.52; ETIQUETTE is 43% of test NOT_ACCURATE and barely judgeable from one paper | plan §4.1 |
| 29 Nov | Context trimmed to ±1 sentence in experiments | Same input as the live tool | plan §4.1 |
| 29 Nov | Oracle arm: retrieved passages where no gold evidence exists (61 dev citations) | An empty evidence list would leak the IRRELEVANT label | session 3 |
| 29 Nov | Embedder bge-base-en-v1.5; reranker kept (D7) | E1 (F11) | `configs/base.yaml` |
| 29 Nov | `max_tokens` 2048 (was 4096) | Pilot max output 1,279 tokens; halves worst-case approvals | `configs/base.yaml` |
| 29 Nov | Passages without a section heading labelled "main text" (prompt v2) | Short-format papers have no headings; "no section" was misleading | `docs/prompts.md` |
| 29 Nov | τ = 0.9 (vote share) | Dev risk–coverage curve (F12) | `configs/base.yaml` |
| 29 Nov | Re-search loop on by default | E5 (F8) | `configs/base.yaml` |
| 29 Nov | App run_id = `live-<tex name>-<model>-<6 hex of the upload>` | The spend guard counts spend per run_id across its life; a hash tag gives an edited draft a fresh approval while the same draft keeps its run_id and cache (nothing to pay on a re-check) | `app_service.py` |
| 29 Nov | The app only *reads* approvals; it shows the approve command and a "Check again" button | CLAUDE.md: approvals are granted by the user in their own terminal; the UI must not be a way round it | `app_service.py`, D20 |
| 29 Nov | History keeps the citing sentence, not its ±1-sentence context; uploads go to a temp folder that is deleted; delete runs VACUUM | Privacy by default (D20, §8): the least draft text needed to read a verdict, and deleted text really leaves the file | `store/history.py` |
| 29 Nov | Shown rationale = the first sample agreeing with the majority label; "used" evidence = pids cited by the agreeing samples | One line per card (§9.1) that matches the shown verdict | `app_service.citation_view` |
| 29 Nov | Command-line checks go into history with `graph.py --execute --save-history` (or `store.history import` of an `--out` file) | The demo and thesis runs are launched from the terminal but should open in the app | `graph.py`, `store/history.py` |
| 30 Nov | **Configuration frozen** for the test runs (git tag `freeze-test-2026-11-30`): prompts `verifier-v2` / `evidence-check-v1`, bge-base + reranker, top 5 ±1, Haiku/Sonnet at effort medium, `max_tokens` 2048, τ = 0.9, re-search loop on (≤ 2 extra rounds, ≤ 10 passages) | Everything tuned on dev only; the test split is run once with these settings | `configs/`, `docs/prompts.md` |
| 30 Nov | Test runs use **N = 10** samples (as planned); the tool's default N (10 vs 1–3 with verbal confidence) is chosen *after* the test runs from E4's N = 1/3/5/10 subsets | You: stick to the experiments; a well-founded choice for the final tool | plan §6.2 E4 |
| 30 Nov | **E3 on the full test split** (606) instead of the n = 300 subset; E2 full-paper keeps n = 300 (contained in E3) | You: well-founded model decision; expected ~$21 (batch) fits the budget | `configs/experiments/e3.yaml` |
| 30 Nov | **How the final tool's settings are decided (rule fixed before the train result was seen).** (1) The test-split experiments keep the frozen configuration and are not rerun, whatever follows. (2) Reranker: re-checked with E1 on the **train split** (2,139 citations, 70 articles; unused so far because the method is zero-shot and nothing is trained). The final tool keeps hybrid + reranker only if, on train, it beats both hybrid and dense bge-base at R@5 with a paired-bootstrap 95% CI excluding 0; otherwise it uses whichever of those two has the higher R@5 on train. Test (F16) is not used for the choice. (3) N samples (10 vs 1–3 with verbal confidence): chosen from E4 and reported as a post-test choice. (4) The final tool is then used once, on your paper (A2). | Clean separation: dev and train choose, test reports; the train split is independent of test, so using it keeps the test numbers unbiased. Fixing the rule before the result avoids choosing to fit the outcome | this table; `results/e1-train-local` |
| 30 Nov | **Final tool retrieval: dense bge-base, no reranker** (applied to the live tool only; the test experiments keep the frozen hybrid + reranker) | Rule above, applied to E1 on train (F17) | `configs/base.yaml` (live section) |
| 30 Nov | **Final tool confidence (option A, your choice):** label = majority of 10 samples; confidence and the needs-review threshold use the **mean verbal confidence** of the agreeing samples, τ = 0.628 (dev, target coverage 0.80: coverage 0.807, accuracy 0.737) instead of the vote share with τ = 0.9 | E4 on test (F21): same F1 as the 10-vote label (0.617) with ECE 0.069 vs 0.264, best accuracy at 80% coverage (0.736); Haiku's 10 samples cost only cents. τ chosen on dev, reported as a post-test choice | `configs/base.yaml` (abstention), `verify/aggregate.status` |
| 30 Nov | Large runs are sent in chunks (`--batch-max-requests`); a chunk whose worst case does not fit the approval or monthly cap waits for earlier chunks to settle | Sonnet's worst case ($81, every answer at `max_tokens`) exceeds the month's remaining cap although the expected cost is ~$21; the guard's limits are unchanged | `verify/llm.py` |

## 3. Engineering notes worth a sentence in the report
- Every paid call goes through one guarded client with per-run approvals and a monthly cap. All calls are cached, and costs are logged per call (`~/.vericite/spend.jsonl`).
- Self-consistency samples are drawn once (10 per citation), and N = 1/3/5 are subsets, so E4 needs no extra calls.
- Prompt caching made the whole-paper arm cheap on this corpus (F3 caveat).
- The test split is locked behind `--final`, and every test run is logged (`results/test_runs.jsonl`).
- The app is a thin layout over a tested service module (`app_service.py`): upload handling, dry run, read-only approval check, execute + save, and the view helpers have unit tests without Streamlit, plus two `streamlit.testing` smoke tests (empty state; open and delete a stored check, with model loading forbidden).

## 4. Work log (what was done, how it was checked)

| Step | What | Checked by me | Cost | Commit |
|---|---|---|---|---|
| Plan | Feedback worked into plan v4.6; references in BibTeX | read through | – | `3b9fe19` |
| Harness | Spend guard, `vericite approve` (interactive only), agent hook, $90/month cap | tests; hook blocked a real attempt | – | `8eccd79` |
| S1 | Schemas, corpus loader (3,063 = paper's Table 1), splits, metrics + bootstrap | 59 tests, counts vs paper, test split locked | – | `6cb40e2` |
| S2 | Retrieval stack, **E1**, LaTeX extraction, thesis labelling sheet (54 rows) | 113 tests; cite count matched my grep | – | `aa67d79` |
| S3 | LLM client (cache, guard, batch), verifier, NLI, experiment runner | design reviewed; 176 tests; params have no temperature | – | `040dc42` |
| Style | PEP 8 (ruff E,W,F,I,N,UP,B + format), README rewrite | ruff clean | – | `b23c2b4` |
| Prompts | Prompt v2, `docs/prompts.md` for the report | you reviewed the prompt | – | `9994d64` |
| Pilot | 50 dev × 10 samples, Haiku + Sonnet | measured tokens; plan §15 updated | $1.90 | `a2c3cd4` |
| Dev runs | **E2** (4 arms), **E3**, **E4** | summaries read; estimates matched spend | $11.54 | `048c9c7` |
| S4 | **A1**, τ, NLI sanity check, paired comparisons, dev summary | 189 tests | – | `834bd09` |
| S5 | Evidence-check agent + loop, E5 runner | 206 tests; prompt read | – | `8069fa3` |
| E5 | **E5** on dev (loop on vs off) | results read; loop enabled by default | $0.49 | `11c92dd` |
| S6 | Live pipeline: resolution (code + agent), fetch chain, full graph, demo file with answer key | 259 tests; 2 test fixes for loop-on default; real dry runs on demo + thesis | – | `02fd720` |
| S7 | UI round 1: SQLite history, app service, plain Streamlit app (upload/zip → dry run → approval → check → results; history open/delete), `--save-history` / import | 275 tests (+16) incl. AppTest smoke tests; app launches headless | – | `26504f7` |
| UI 2 | UI round 2 per your notes: T3 Code-like dark theme; sidebar with search/new-check icons, time-ago rows, hover **Settle** → collapsed **Settled** list, delete-all and privacy at the bottom; result tiles + flag cards (your text, finding, agreement dots, confidence bar, source, match); **Quote (Free)** with coverage bar, cost range + month budget, paid-step cards, re-search toggle; details on click. Fixed: verbal confidence was shown on a 0–1 scale (now 0–100) | 281 tests; headless-browser screenshots of sidebar, results and a real free quote on the demo | – | `0057ce9` |
| UI 2b | Your second round of notes: "New verification"; VeriCite logo in Latin Modern (LaTeX typeface, C dropped as in the TeX logo); drafts (unfinished verifications and unconfirmed quotes) at the top of the sidebar with a yellow pencil, reopen with files, settings and quote restored, **Discard draft** on hover and in the form; "model not confident" under Needs review; no plan reference in the re-search help; quote explains what cannot be read (books, working papers without an open-access copy) | 283 tests; browser run: quote → open another check → draft row → reopen restored the quote | – | `a349a56` |
| UI 2c | Drafts start at the first input (a title or one file; stored files reopen as chips), fainter draft tint; after a quote the input folds into **Show input** and the quote shows a check mark (also on the free step); approval box is just "! Approve this run in your terminal"; shorter coverage note | 284 tests; browser run: one file → leave → reopen → add .bib → quote folds the input | – | `71c7351` |
| Test | Froze the configuration; **E1–E5, E0, A1 and paired comparisons on test**; E1 on train (reranker rule); final tool switched to dense retrieval | 287 tests; every estimate matched the bill (Sonnet $21.31 expected, $21.39 billed) | $26.43 | `68448fc` |
| A2 run | **Your paper, final tool, sealed** (`a2-thesis-haiku`): 54 citations, 42 judged by the model; output in git-ignored `data/thesis/a2-thesis-haiku.jsonl`, not in the app history, verdicts not shown to you before labelling. Counts only: 4 not accurate, 3 irrelevant, 24 accurate, 23 needs review (12 with no readable source, 11 below τ). Coverage 20 full text / 22 abstract / 12 none | wall clock 187 s (first run); counts computed without printing any verdict | $0.20 | `170ee11` |

## 5. Still to come
- Live pipeline (session 6) → smoke test on `data/demo/planted_errors` (score against its answer key).
- Plain UI built (session 7): try it on the demo once `live-planted_errors-haiku` has run (`--save-history`), then the thesis. UI round 2 (look and layout) done; still open from the round-2 list: rename in history, re-run and version comparison, CSV/Markdown export, the optional "keep a copy of my draft" setting (off by default).
- ~~Freeze the configuration → test runs~~ done 30 Nov (F16–F23).
- ~~Final tool confidence~~ decided: option A (10 samples, verbal-mean confidence, τ = 0.628 from dev).
- Thesis evaluation **A2**: run done and sealed (30 Nov); score after your labels: flags, false alarms, misses, review time saved. That run is also the presentation demo.
- Figures notebook; report (2,000 words); slides (15 min); individual note.
