# Demo: planted citation errors (answer key)

`planted_errors.tex` + `planted_errors.bib` are the controlled demo input of plan §4.2: a short
review of early COVID-19 epidemiology with **16 citations** (15 citing sentences, one
multi-cite) to **14 open-access biomedical papers**, all with full text in PubMed Central.
Three citations carry **planted errors**: an overstated claim, a wrong number and a swapped key.
This file is the answer key, so a run can be scored.

The paragraphs were written for this demo. Every non-planted claim restates a finding from the
cited paper's abstract, or for `russell2020` from its results section, checked against the
Europe PMC records on 29 Nov 2026. All 14 cited papers (and `levin2020`) are in the PMC open
access subset (CC BY, CC BY-NC or CC BY-NC-ND).

Dry run, then execute (once the user has approved the run id):
```
uv run python -m vericite.graph data/demo/planted_errors.tex data/demo/planted_errors.bib --run-id live-planted_errors-haiku --details
uv run python -m vericite.graph data/demo/planted_errors.tex data/demo/planted_errors.bib --run-id live-planted_errors-haiku --execute --details
```

## Planted errors

| iid | Key | Planted error | What the paper says | Expected verdict |
|---|---|---|---|---|
| `planted_errors:0003:backer2020` | backer2020 | **Wrong number**: mean incubation period "8.4 days" | Mean incubation period 6.4 days (95% CrI 5.6–7.7), range 2.1–11.1 days, from 88 cases (abstract and results) | NOT_ACCURATE (`numeric`) |
| `planted_errors:0012:mizumoto2020` | mizumoto2020 | **Swapped key**: the age-specific IFR claim cites Mizumoto et al. instead of `levin2020` (in the bib, uncited) | Mizumoto et al. estimate the asymptomatic proportion (17.9%) on the Diamond Princess; nothing on IFR by age. Levin et al.: IFR 0.002% at age 10 … 15% at age 85 | IRRELEVANT or NOT_ACCURATE (flagged either way) |
| `planted_errors:0015:imai2020` | imai2020 | **Overstated claim** (wrong population, overgeneralised): "People who recover from COVID-19 are fully protected against reinfection" | Infected *Syrian hamsters* "were protected against subsequent rechallenge with SARS-CoV-2"; no human data | NOT_ACCURATE (`overstatement` / `wrong_population`) |

A run catches an error when the citation's status is NOT_ACCURATE, IRRELEVANT or NEEDS_REVIEW
(the flagged list). Recall over the planted errors = caught / 3.

## Accurate citations (expected ACCURATE)

| iid | Key | PMCID | Supporting finding |
|---|---|---|---|
| `planted_errors:0001:riou2020` | riou2020 | PMC7001239 | R0 "around 2.2 (90% HDI 1.4–3.8), indicating the potential for sustained human-to-human transmission" |
| `planted_errors:0002:kucharski2020` | kucharski2020 | PMC7158569 | Median daily Rt in Wuhan declined from 2.35 one week before travel restrictions (23 Jan 2020) to 1.05 one week after |
| `planted_errors:0004:mcaloon2020` | mcaloon2020 | PMC7430485 | Meta-analysis of eight studies; median incubation period 5.1 days, 95th percentile 11.7 days |
| `planted_errors:0005:nishiura2020` | nishiura2020 | PMC7128842 | Serial interval close to or shorter than the median incubation period, so a substantial proportion of secondary transmission may occur before illness onset |
| `planted_errors:0005:tindale2020` | tindale2020 | PMC7386904 | Serial intervals shorter than incubation periods, suggesting pre-symptomatic transmission in a large proportion of transmission events |
| `planted_errors:0006:ganyani2020` | ganyani2020 | PMC7201952 | Proportion of pre-symptomatic transmission 48% (Singapore) and 62% (Tianjin) |
| `planted_errors:0007:buitrago2020` | buitrago2020 | PMC7508369 | 20% (95% CI 17–25) of infected people remain asymptomatic throughout infection |
| `planted_errors:0008:mizumoto2020` | mizumoto2020 | PMC7078829 | Delay-adjusted asymptomatic proportion 17.9% (95% CrI 15.5–20.2%) on the Diamond Princess |
| `planted_errors:0009:madewell2020` | madewell2020 | PMC7737089 | Household secondary attack rate 16.6%, higher than SARS-CoV (7.5%) and MERS-CoV (4.7%) |
| `planted_errors:0010:cevik2021` | cevik2021 | PMC7837230 | Mean SARS-CoV-2 RNA shedding 17.0 days in the upper respiratory tract; no study detected live virus beyond day 9 of illness |
| `planted_errors:0011:russell2020` | russell2020 | PMC7118348 | All-age corrected IFR 1.3% (abstract); **6.4% for passengers aged 70 and older, only in the results section** ("Corrected infection fatality ratio and case fatality ratio estimates") |
| `planted_errors:0013:verity2020` | verity2020 | PMC7158570 | After adjusting for demography and under-ascertainment, best CFR estimate for China 1.38% |
| `planted_errors:0014:imai2020` | imai2020 | PMC7368255 | Hamster lungs show severe lesions; micro-CT lung injury shares characteristics with SARS-CoV-2-infected human lung |

`russell2020` is the citation whose evidence lies in the results section: the 6.4% figure for
those aged 70 and older is not in the abstract, so the first retrieval or a re-search round
(with `research.enabled: true`) has to find it in the body.

## Reference resolution (what the dry run should show)

| Key | Bib entry | Expected route |
|---|---|---|
| 12 keys | DOI present | `doi` (OpenAlex / Crossref lookup) |
| tindale2020 | no DOI, exact title | `search` (OpenAlex title search, title 100, year 2020) |
| nishiura2020 | no DOI, shortened title "Serial interval of COVID-19 infections" (fuzzy title 81 < 90) | `needs-agent` in the dry run; the Haiku agent should match it to 10.1016/j.ijid.2020.02.060 (title 81 >= 80, same year) |

Coverage: all 14 papers have PMC full text, so every citation should be `full_text`
(nishiura2020 only after the agent has resolved it).
