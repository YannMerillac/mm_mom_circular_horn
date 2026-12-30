.PHONY: modal benchmark compare docker-build docker-run clean

modal:
	python3 modal_reference.py

benchmark:
	python3 run_benchmark.py

compare:
	python3 compare_results.py

docker-build:
	docker compose build

docker-run:
	docker compose run --rm validation

clean:
	rm -rf output
