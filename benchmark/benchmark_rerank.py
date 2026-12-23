# Copyright 2022-2026 Xinference Holdings Pte. Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import argparse
import asyncio
import logging
import random
import time
from typing import Dict, List, Optional

import aiohttp
import numpy as np
from benchmark_runner import ConcurrentBenchmarkRunner, RequestOutput

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class RerankBenchmarkRunner(ConcurrentBenchmarkRunner):
    def __init__(
        self,
        api_url: str,
        model_uid: str,
        input_requests: List[Dict],
        stream: bool,
        top_n: int,
        concurrency: int,
        api_key: Optional[str] = None,
        print_error: bool = False,
    ):
        if concurrency < 1:
            raise ValueError("concurrency must be at least 1")
        if not input_requests:
            raise ValueError("input_requests must not be empty")
        super().__init__(
            api_url,
            model_uid,
            input_requests,
            stream,
            concurrency,
            api_key,
            print_error,
        )
        self.top_n = top_n

    async def _run(self) -> None:
        self.outputs.clear()
        self.left = len(self.input_requests)
        tasks = [
            asyncio.create_task(self.worker())
            for _ in range(min(self.concurrency, self.left))
        ]
        try:
            await asyncio.gather(*(asyncio.shield(task) for task in tasks))
        finally:
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
        print()

    async def worker(self) -> None:
        while self.left > 0:
            # Claim the next query before yielding control to another worker.
            index = len(self.input_requests) - self.left
            self.left -= 1
            await self.send_request(self.input_requests[index])
            remaining = len(self.input_requests) - len(self.outputs)
            print("\rdone_request, left %d    " % remaining, end="")

    async def send_request(self, request: Dict, warming_up: bool = False) -> None:
        assert self._session is not None
        payload = {
            "model": self.model_uid,
            "top_n": self.top_n,
            "query": request["query"],
            "documents": request["positive"],
        }
        headers = {"User-Agent": "Benchmark Client"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        output = RequestOutput()
        start = time.perf_counter()
        try:
            async with self._session.post(
                self.api_url, headers=headers, json=payload
            ) as response:
                output.http_status = response.status
                if response.status != 200:
                    output.error = (
                        f"HTTP {response.status}: {(await response.text())[:1000]}"
                    )
                else:
                    data = await response.json()
                    if not isinstance(data, dict) or not isinstance(
                        data.get("results"), list
                    ):
                        output.error = f"Invalid rerank response: {str(data)[:1000]}"
                    elif data.get("error"):
                        output.error = str(data["error"])[:1000]
                    else:
                        output.success = True
        except (aiohttp.ClientError, asyncio.TimeoutError, ValueError) as exc:
            output.error = str(exc)
        output.latency = time.perf_counter() - start
        if not output.success:
            logger.error("Rerank request failed")
            if self.print_error:
                logger.error("%s", output.error)
        if not warming_up:
            self.outputs.append(output)

    def print_stats(self) -> None:
        successful = sum(output.success for output in self.outputs)
        duration = self.benchmark_time or 0.0
        throughput = successful / duration if duration > 0 else 0.0
        print(f"Successful requests: {successful}")
        print(f"Failed requests: {len(self.outputs) - successful}")
        print(f"Total time: {duration:.2f} s")
        print(f"Throughput: {throughput:.2f} requests/s")


def main(args: argparse.Namespace):
    from datasets import load_dataset

    random.seed(args.seed)
    np.random.seed(args.seed)

    api_url = f"http://{args.host}:{args.port}/v1/rerank"
    model_uid = args.model_uid

    logger.info("Preparing for benchmark.")
    dataset = load_dataset(args.dataset)
    input_requests = dataset["test"].remove_columns("negative").to_list()
    if args.num_query > 0:
        input_requests = input_requests[: args.num_query]

    logger.info("Benchmark starts.")

    benchmark = RerankBenchmarkRunner(
        api_url,
        model_uid,
        input_requests,
        args.stream,
        top_n=args.top_n,
        concurrency=args.concurrency,
        api_key=args.api_key,
        print_error=args.print_error,
    )
    asyncio.run(benchmark.run())

    benchmark.print_stats()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Stress test the rerank model.")
    parser.add_argument("--host", type=str, default="localhost")
    parser.add_argument("--port", type=int, default=9997)
    parser.add_argument(
        "--dataset",
        type=str,
        default="mteb/scidocs-reranking",
        help="Path to the dataset.",
    )
    parser.add_argument(
        "--concurrency",
        "-c",
        type=int,
        default=16,
        help="Set the concurrency of request to send",
    )
    parser.add_argument(
        "--top-n",
        "-n",
        type=int,
        default=5,
        help="Set the top n to the rerank",
    )
    parser.add_argument(
        "--num-query",
        "-q",
        type=int,
        default=-1,
        help="Set the query dataset count, default is all",
    )
    parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="Trust remote code from huggingface.",
    )
    parser.add_argument(
        "--model-uid", type=str, required=True, help="Xinference model UID."
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--stream", action="store_true", help="Enable streaming responses."
    )
    parser.add_argument(
        "--api-key",
        type=str,
        default=None,
        help="Authorization api key",
    )
    parser.add_argument(
        "--print-error",
        action="store_true",
        help="Print detailed error messages if any errors encountered.",
    )
    args = parser.parse_args()
    main(args)
