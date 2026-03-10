# Raw data

Place the following files in this directory to run the pipeline:

| File | Description |
|------|-------------|
| `hea_cleaned_5677.csv` | Cleaned HEA dataset with composition (e.g. `Alloy` column), phase labels, and descriptor columns. Source: Peivaste et al. (see main paper / ML_HEAs_Phase_Dataset export). |
| `elemental_propertieses.csv` | Elemental properties (VEC, Pauling electronegativity, melting point, DFT total energy, atomic radius, etc.). Must include columns used by `descriptors/compute_descriptors.py`. |
| `Enthalpy_mix.csv` | Pairwise mixing enthalpy matrix (element symbols as index/columns). |

The dataset and descriptor formulas are described in Peivaste et al., *Data-driven phase mapping of high-entropy alloys* (or the corresponding dataset/export from the same study). After placing these files here, run from the repository root:

```bash
python run_stage1_data_prep.py
```

This generates `data/processed/train.csv`, `val.csv`, `active_elements.json`, and `data/held_out/test_set.csv`.
