# Recorded HTTP fixtures (live pipeline tests)

Recorded on 29 Nov 2026 with unauthenticated requests, then trimmed to the fields the code reads.
The tests serve them through `httpx.MockTransport`; no test touches the network.

| File | Source | Licence |
|---|---|---|
| `openalex_work_russell.json` | `api.openalex.org/works/doi:10.2807/1560-7917.ES.2020.25.12.2000256` (authors cut to 3, sources reduced to their names) | OpenAlex data, CC0 |
| `openalex_search_tindale.json` | `api.openalex.org/works?search=Evidence for transmission of COVID-19 prior to symptom onset` (first 2 results: the eLife article and a peer-review item) | CC0 |
| `crossref_work_russell.json` | `api.crossref.org/works/10.2807/1560-7917.ES.2020.25.12.2000256` (authors cut to 3) | Crossref metadata, CC0 |
| `europepmc_PMC7118348.xml` | Europe PMC `fullTextXML` of Russell et al. (2020), *Eurosurveillance* 25(12):2000256, with four body sections kept | Article CC BY 4.0 (© the authors) |
