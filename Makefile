.PHONY: install sample train test clean

install:
	pip install -r requirements.txt && pip install -e .

sample:
	python -m fashion_studio.forecasting.sample_data --out data/raw/sample

train:
	python -m fashion_studio.forecasting.train

test:
	pytest -q

clean:
	rm -rf results/*.json results/*.md results/*.csv results/*.joblib data/processed/*.npy
