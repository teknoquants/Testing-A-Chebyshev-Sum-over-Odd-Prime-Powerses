# Testing "A Chebyshev Sum over Odd Prime Powers": A Ready-to-Run Benchmark Protocol for Monte Carlo and Quantum Simulation Codes

Companion protocol to *A Chebyshev Sum over Odd Prime Powers: The Sharp Constant Σ_p log p/pˢ and the Linear Independence of 1/log p*. It tests that paper's model in simulation code.

**Roger Cooperman** (ORCID https://orcid.org/0009-0009-5011-2135) · **A.E. Petrunina V.V.** (ORCID https://orcid.org/0009-0002-4595-736X), XISOSIS Validation Protocol, Vienna, 26 December 2026

- GitHub: https://github.com/teknoquants/Testing-A-Chebyshev-Sum-over-Odd-Prime-Powerses
- DOI: https://doi.org/10.5281/zenodo.25692430
- alphaXiv: https://www.alphaxiv.org/abs/2612.chebyshev-prime-powers-simulation-benchmarks

## Quick start

```bash
pip install numpy scipy
python3 bouquet_benchmarks.py reference --tier C1 --s 2 --x 30 --L 2 > ref.json
python3 bouquet_benchmarks.py demo-z2 --sweeps 20000          # reference Metropolis run
python3 bouquet_benchmarks.py score ref.json measurements.csv  # z-scores, PASS/FAIL
python3 bouquet_benchmarks.py score-dist ref.json samples.txt --thin 10
```

Replace the demo with your own code: follow the tier's setup in `protocol.pdf`, then write `name,value,error` rows to a CSV file, using the observable names from `ref.json`.

## Tiers

| Tier | Tests | Exact targets |
|---|---|---|
| A | Arithmetic pipeline | ψ(x), Ḡ_s(x), vortex defect, prime-zeta constants |
| B | Samplers, error bars, rare events | Mean, variance and full distribution of G_U(x) |
| C1 | Gauge-field Monte Carlo (2D Z₂) | Same as B, realised exactly by a lattice gauge theory |
| C2 | SU(2) heat bath (2D) | Winding expectations from Bessel-function ratios |
| D | Eigensolvers, quantum hardware | Flip-averaged spectral moments, hub return amplitude |

## Files

- `protocol.pdf` / `protocol.tex`: the protocol white paper
- `bouquet_benchmarks.py`: reference generator, scorer and demo simulation (numpy, scipy)
- `CITATION.cff`, `LICENSE` (MIT)

## Related papers

- *From Quantum Mechanics to Prime Counting: SU(2) Wilson Loops and the Riemann Hypothesis*, DOI 10.5281/zenodo.25175854
- *A Chebyshev Sum over Odd Prime Powers: The Sharp Constant Σ_p log p/pˢ and the Linear Independence of 1/log p*, DOI 10.5281/zenodo.25682803 (https://github.com/teknoquants/-log-p; alphaXiv: https://www.alphaxiv.org/abs/2612.chebyshev-prime-powers-sharp-constant)

## License

MIT. See `LICENSE`.
