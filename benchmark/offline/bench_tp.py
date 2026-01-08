# Modified from bench.py to support Tensor Parallelism
# This version starts a server with TP and runs benchmark against it

import asyncio
import subprocess
import sys
import time
from random import randint, seed

import psutil
from minisgl.benchmark.client import benchmark_one_batch, generate_prompt, process_benchmark_results
from minisgl.utils import init_logger
from openai import AsyncOpenAI as OpenAI
from transformers import AutoTokenizer

logger = init_logger(__name__)


async def run_benchmark(model_path: str, tp_size: int, port: int = 1919):
    """Run benchmark with Tensor Parallelism"""

    # Start server with TP
    server_cmd = [
        sys.executable, "-m", "minisgl",
        "--model", model_path,
        "--tp", str(tp_size),
        "--port", str(port),
        "--max-seq-len-override", "4096",
        "--max-extend-tokens", "16384",
        "--cuda-graph-max-bs", "256"
    ]

    logger.info(f"Starting server with command: {' '.join(server_cmd)}")

    # Start server process
    server_process = subprocess.Popen(
        server_cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True
    )

    try:
        # Wait for server to be ready
        logger.info("Waiting for server to start...")
        time.sleep(10)  # Give server time to initialize

        # Test server connection
        async with OpenAI(base_url=f"http://127.0.0.1:{port}/v1", api_key="") as client:
            try:
                # Simple connection test
                models = await client.models.list()
                logger.info(f"Server ready, model: {models.data[0].id}")

                tokenizer = AutoTokenizer.from_pretrained(model_path)

                # Run benchmark
                seed(0)
                num_seqs = 256
                max_input_len = 1024
                max_output_len = 1024

                # Generate test prompts
                prompts = [
                    generate_prompt(tokenizer, randint(100, max_input_len))
                    for _ in range(num_seqs)
                ]

                # Generate random output lengths
                output_lengths = [randint(100, max_output_len) for _ in range(num_seqs)]

                logger.info(f"Running benchmark with {num_seqs} sequences, TP={tp_size}")

                # Run benchmark
                start_time = time.time()
                results = await benchmark_one_batch(client, prompts, output_lengths, model_path)
                end_time = time.time()

                # Calculate throughput
                total_output_tokens = sum(len(result.tics) - 1 for result in results)  # Exclude input token
                total_time = end_time - start_time
                throughput = total_output_tokens / total_time

                logger.info(".2f")
                logger.info(".2f")

                # Print detailed results
                process_benchmark_results(results)

            except Exception as e:
                logger.error(f"Benchmark failed: {e}")
                raise

    finally:
        # Clean up server process
        logger.info("Stopping server...")
        server_process.terminate()

        try:
            server_process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            logger.warning("Server didn't terminate gracefully, killing...")
            server_process.kill()

            # Kill any child processes (TP workers)
            parent = psutil.Process()
            for child in parent.children(recursive=True):
                if "minisgl" in child.name():
                    child.kill()

        logger.info("Server stopped")


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Run offline benchmark with Tensor Parallelism")
    parser.add_argument("--model", required=True, help="Model path")
    parser.add_argument("--tp", type=int, default=1, help="Tensor parallelism size")
    parser.add_argument("--port", type=int, default=1919, help="Server port")

    args = parser.parse_args()

    if args.tp < 1:
        logger.error("TP size must be >= 1")
        sys.exit(1)

    if args.tp == 1:
        logger.warning("TP=1, consider using the original bench.py for single GPU")

    asyncio.run(run_benchmark(args.model, args.tp, args.port))


if __name__ == "__main__":
    main()