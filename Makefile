PYTHON ?= python

.PHONY: reviewer-demo reproduce test

reviewer-demo:
	$(PYTHON) -m aura.audit --task ckd
	$(PYTHON) -m bench.revision_r10.planted_advantage --demo

reproduce:
	$(PYTHON) reproduce_paper.py

test:
	$(PYTHON) -m pytest -q -p no:cacheprovider aura/tests/test_manuscript_tex_numbers.py aura/tests/test_doc_numbers.py
