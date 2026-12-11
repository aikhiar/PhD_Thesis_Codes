# Deployed surrogates of Chapter 5

The study `chapter5` searches on the surrogates deployed in this folder: those of the runs of the
thesis, as reported in the chapter: `peak_load__kw.joblib` (XGBoost, deployed in place of the random
forest, the most accurate on held-out RMSE but slower to score than the real objective) and
`total_tardiness__h.joblib` (Gaussian process on standardised features). `model_card.json` lists the
feature map, the deployed models and the library versions under which these files were checked: with
them, the study reproduces bit for bit the runs of the engine of the thesis on these models.

`Frameworks/surrogate_trainer` (`python main.py chapter5`) reproduces the training data and the
model comparison of the chapter. A model it trains again may not be bit-identical to these files, and
the runs of the study on it may then differ slightly from those of the thesis. To deploy another model,
copy the `.joblib` files and `model_card.json` of
`runs/surrogate_chapter5_<key>/surrogate_export/best_models/` into this folder, under the file names of
`SURROGATE_FILES` in `problems/chapter5/parameters.py`. At start-up the study checks the number of
features and compares the library versions recorded in `model_card.json` with those installed.

Loading `peak_load__kw.joblib` prints a notice of XGBoost: the file was serialised by an older
XGBoost version. The predictions are unaffected (the runs of the engine of the thesis are reproduced bit for bit
with this file).
