# Synthetic Population Generation (IPF, IPU, GAN, CTGAN)

Generates synthetic individual-level records for the joint distribution of
`age x gender x education x income` (UCI Adult, 32,561 records, 6 x 2 x 4 x 2 = 96 cells) and compares four methods:

| Method | Type | Uses |
|---|---|---|
| IPF | classical | uniform seed table, attribute totals (marginals) only |
| IPU | classical | reweights the real individuals to match the marginals |
| Vanilla GAN | neural | PyTorch one-hot MLP GAN, non-saturating loss |
| CTGAN | neural | conditional generator, Wasserstein loss with gradient penalty |

Each synthetic population is scored two ways:

* **TVD** - total variation distance, per attribute (averaged over the four attributes). Measures single attributes.
* **Joint KL** - KL(real || synthetic) over the 96-cell joint distribution, in **nats** (natural log). Measures the
  relationships between attributes.

The whole pipeline is in `Synthetic_Population_ML_Pipeline.ipynb`.

## Results

Three runs of the notebook with random seeds 42, 1 and 2 (CPU, PyTorch 2.2, CTGAN 0.13). Raw tables are in `results/`.

| Method | Mean TVD over attributes (min - max) | Joint KL, nats (min - max) |
|---|---|---|
| IPF | 0.0021 (0.0017 - 0.0027) | 0.1681 (0.1670 - 0.1698) |
| IPU | 0.0026 (0.0024 - 0.0028) | 0.0018 (0.0016 - 0.0019) |
| GAN | 0.5335 (0.4811 - 0.5798) | 18.83 (18.55 - 19.02) |
| CTGAN | 0.0736 (0.0499 - 0.0907) | 0.1723 (0.1329 - 0.2055) |

What the numbers show, and what they do not:

* **IPF** matches every attribute almost exactly but its joint KL (about 0.17) is the cost of ignoring every
  relationship: with a uniform seed and only marginal constraints, IPF returns the independence model, so this value is
  a property of the method, not a finding.
* **IPU** reaches about 0.002 only because the seed is the real population itself. In this notebook every individual
  keeps weight 1.0, so IPU returns the real records and its score reflects the seed, not learning.
* **CTGAN** scores about the same as IPF on the joint distribution (0.13 to 0.21 across seeds) and worse on single
  attributes, so it has learned little beyond independence on this data.
* **Vanilla GAN** collapses: in the seed-42 run 32,557 of 32,561 generated records are one combination.
  The very large joint KL (about 19 nats) comes from the 96 - 2 cells it never produces, which are floored at 1e-10.
* Results are from a single dataset and three seeds. Seed-to-seed spread for CTGAN is large, so differences of a few
  hundredths between CTGAN and IPF should not be over-read.

## Reproducing

Run the notebook top to bottom (Colab or local). The seed is the `SEED` constant in the imports cell. The numbers above
come from running the notebook cells as a script on CPU with `SEED` set to 42, 1 and 2; GPU runs differ slightly.
