# Upstream inspection v0.12

- AudioSet ontology, https://github.com/audioset/ontology/blob/master/ontology.json (blob cee2c5055a4778833dd165cae4010086e6d4bdc5): hierarchical sound labels and descriptions inspected. Local aliases are independently written, not a bundled ontology.
- scikit-learn text features, https://github.com/scikit-learn/scikit-learn/blob/main/sklearn/feature_extraction/text.py (blob 6cea2777b3608b2578fe29c1ce07bbe93f9c0334): text normalization and token matching concepts inspected. Local bounded intent parser is original code; no TF-IDF model integrated.
- SQLite FTS5 auxiliary source, https://github.com/sqlite/sqlite/blob/master/ext/fts5/fts5_aux.c (blob 4c489529a063ed38dcfe839285b8b43b00dce190): search implementation inspected. Local ledger uses standard SQLite indexed parameterized queries, not a vendored FTS implementation.

No third-party source files or checkpoints copied. No training. Optional Jev 1.14 researched through provider listings but not integrated.
