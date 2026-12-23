# LO DGLAP Evolution of Proton PDFs

Numerical solution of the coupled leading-order DGLAP equations for the
gluon and quark-singlet PDFs, from Q = 1 to 10 GeV (fixed n_f = 3).

## Run
    pip install numpy scipy matplotlib
    python toy_dglap_evolution.py

## Results
![Evolved PDFs](lo_dglap_pdfs.png)
![Momentum fractions](lo_dglap_momentum.png)

Mellin moments (N = 2, 3, 4) at 10 GeV agree with the analytic
one-loop solution to within 0.004%.

## Limitations
Toy input PDFs, not fitted to data. No heavy-quark thresholds or NLO
corrections. The optional LHAPDF comparison (requires LHAPDF) has not
been tested with real PDF data.
