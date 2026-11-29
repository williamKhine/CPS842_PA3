# CPS842 Programming Assignment 3

1. Install Python 3.11 and run `python -m pip install -r requirements.txt`, or `conda env create -f environment.yml` and `conda activate cps842-pa3`.
2. Download `pa3-data.zip` from D2L. After unpacking the assignment ZIP, **move the data ZIP inside `CPS842_PA3/`, beside the notebook**. The assignment ZIP and data ZIP being siblings is not sufficient.
3. Start `python -m jupyterlab` from this directory, open the notebook, and run cells in order. Empty student implementation blocks must be completed before their tests can pass.
4. Follow the course site for submission names, due dates and permitted team size. Submit requested source files and report/PDF.

Complete `pa3-ranking.ipynb` first. Restart the kernel before opening `pa3-learning-to-rank.ipynb`; keep its generated `submission/` files.

On macOS, pip-installed XGBoost also requires OpenMP (`brew install libomp`). If you do not use Homebrew, prefer the conda environment below, which installs XGBoost and OpenMP together. See [XGBoost installation guide](https://xgboost.readthedocs.io/en/stable/install.html).
