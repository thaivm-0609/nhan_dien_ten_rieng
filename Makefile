.PHONY: setup data train eval api ui test clean

setup:
	pip install -r requirements.txt

data:
	python src/data_loader.py

train:
	python src/trainer.py --config configs/config.yaml

eval:
	python src/evaluator.py --config configs/config.yaml

api:
	uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload

ui:
	streamlit run ui/app.py

test:
	pytest tests/

clean:
	rm -rf __pycache__ .pytest_cache checkpoints/*.pt
