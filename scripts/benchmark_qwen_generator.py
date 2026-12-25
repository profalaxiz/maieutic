from functools import partial

from benchmark_generators import (
    main as run_benchmark,
    ROOT
)

from response_generator import (
    generate_response
)


MODEL = "qwen2.5:3b-instruct-q4_K_M"

RESULTS_PATH = (
    ROOT / "results/qwen_generator_benchmark.json"
)


GENERATORS = {
    "qwen": partial(
        generate_response,
        model=MODEL
    )
}


def main():

    print("=== Maieutic Qwen Generator Benchmark ===")
    print("Model:", MODEL)

    run_benchmark(
        generators=GENERATORS,
        results_path=RESULTS_PATH
    )


if __name__ == "__main__":
    main()