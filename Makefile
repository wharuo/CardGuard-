
PY=python
PIP=pip

install:
	$(PIP) install -r requirements.txt
	@echo "Installed."

train:
	PYTHONPATH=src $(PY) -m cardguard.train --config configs/train_default.yaml

eval:
	PYTHONPATH=src $(PY) -m cardguard.evaluate --model_path models/latest.joblib --data_path data/creditcard.csv

predict:
	PYTHONPATH=src $(PY) -m cardguard.predict --model_path models/latest.joblib --input_csv data/sample.csv --output_csv reports/scored.csv

mlflow-ui:
	mlflow ui --backend-store-uri mlruns --host 0.0.0.0 --port 5000

docker-build:
	docker build -t cardguard:latest .

docker-run:
	docker run --rm -it -v $$(pwd):/app -p 5000:5000 cardguard:latest sh -c "$(CMD)"
