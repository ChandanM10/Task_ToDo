# One command for the whole eval. Replays cached provider responses (results/cache/), so it
# costs nothing and needs no key unless a prompt or the data changed.
eval:
	python -m eval.audit_labels
	python -m eval.retrieval_eval
	python -m eval.validate_judge
	python -m eval.run --all
	python -m eval.spotcheck

# Same, guaranteed offline: fails instead of calling the provider if anything is not cached.
eval-offline:
	python -m eval.audit_labels
	python -m eval.retrieval_eval
	python -m eval.run --all --offline
	python -m eval.spotcheck

test:
	python -m pytest -q tests

# The bot on 8 test-set messages (replayed, no key). Your own: python demo.py "message"
demo:
	python demo.py

.PHONY: eval eval-offline test demo
