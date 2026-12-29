# Motorcycle riding and stop-line compliance in South Korea, 2018-2023

Analysis code for a study of helmet use and riding violations of commercial and private motorcycle riders, vehicle stop-line compliance at crosswalks and district traffic deaths.

Data: National Traffic Culture Survey microdata, Statistics Korea Microdata Integrated Service (https://mdis.kostat.go.kr). The data are not redistributed here.

Run:

    MDIS_DIR=/path/to/parquet OUT_DIR=results python run_analysis.py
    OUT_DIR=results FIG_DIR=figures python make_figures.py

Python 3.11; numpy, pandas, scipy, statsmodels, scikit-learn, matplotlib, pyarrow.
