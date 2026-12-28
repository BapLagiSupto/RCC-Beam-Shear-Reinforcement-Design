# RC beam shear design

A Streamlit app that solves a beam, draws its shear force diagram and works out stirrup spacing.

- Pin, roller and fixed supports; point loads and uniform loads; determinate or continuous beams
- Imperial (kip, ft, psi, in) and SI (kN, m, MPa, mm)
- Stirrup layout and a PDF report

`app_v2.py` is the current version, with an editable beam drawing. `app.py` is the first, simpler version.

## Run it

```bash
pip install -r requirements.txt
streamlit run app_v2.py
```

## Method and limits

The beam is solved with the direct stiffness method. Concrete shear strength is the ACI simplified value, 2√f'c·bw·d in lb and psi, or 0.17√f'c·bw·d in N and MPa. Spacing is Av·fy·d / Vs, for the largest shear in the beam.

The app does not check minimum shear reinforcement, the upper limit on Vs, the code maximum spacing or the ACI 318-19 size effect. It is a study aid. An engineer must check any real design.

**Fixed in December 2026:** the SI mode used the psi formula with MPa and gave a concrete shear strength about 12 times too high. Do not use SI results from earlier versions.

## Test

```bash
pip install pytest
pytest
```

MIT licence.
