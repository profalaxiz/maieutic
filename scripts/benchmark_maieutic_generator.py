from functools import partial

from benchmark_generators import (
    main as run_benchmark,
    ROOT
)

from response_generator import (
    generate_response
)


MODEL = "maieutic:sft-v1"

RESULTS_PATH = (
    ROOT / "results/maieutic_local_benchmark.json"
)

GENERATORS = {
    "maieutic_sft": partial(
        generate_response,
        model=MODEL
    )
}


def main():

    print("=== Maieutic Local SFT Benchmark ===")
    print("Model:", MODEL)

    run_benchmark(
        generators=GENERATORS,
        results_path=RESULTS_PATH
    )


if __name__ == "__main__":
    main()