# omega85_pacer_fix

Pacer units-bug fix (`argmax(q_hat - lam*c_adj/bscale)`), matched-spend addon, post-fix + real-price-replay notebooks, results summary, and novelty notes.

This folder is code and provenance only. It does not include raw result CSVs, `real_price_history.csv`, logs, zips, or thesis documents. The real-price table is embedded in `omega85_colab_FINAL.ipynb`. See `RESULTS_SUMMARY.md` for post-fix and real-replay numbers, and `SOURCES.md` for price-history provenance.

---

# Real-price replay notebook notes

Files: real_price_history.csv, SOURCES.md, omega85_fixed_colab_realreplay.ipynb (Colab-ready; embeds the price table), build_csv.py / make_nb.py (rebuild), smoke_test.py + smoke_test_output.txt (evidence). raw/ = downloaded source files.
Run: Colab GPU -> Run all. Afterwards upload addon_matched_spend_ci.py and `%run -i addon_matched_spend_ci.py`.
