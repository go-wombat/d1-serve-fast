# d1-2B FP8 text inference on RTX PRO 2000 Blackwell

The worker now packs token IDs, positions, slot indices and segment offsets into one reusable buffer for a single transfer. For small shared answer tables it projects only the needed weights, caches the last projection and calibrates compact scores on the CPU. Large or mixed tables use the existing readout. On this GPU, 46 graph lengths reduce padding.

## Recommendation

For mixed short traffic, we selected a 0.5 ms collection window with at most four requests. With two continuously active clients the optimized worker went from 139.88 to 202.76 requests/s when only this wait changed. The single-client median rose from 7.26 to 7.82 ms. Four synchronized clients benefited more from 1 ms, reaching 256.13 requests/s. At eight clients the queue already supplied full batches. The 8 ms window doubled single-client latency with little benefit under load.

The RTX PRO 2000 Blackwell now defaults to 0.5 ms. Other GPUs retain zero wait. These measurements do not establish the best window for irregular arrivals over the VPN. The installed version was measured with zero wait only. Testing the window on that version would separate its scheduling gain from the code changes across versions.

## Single-instance HTTP experiment

All HTTP rows below used the same existing Docker container and image. One model worker served the variants sequentially. Each client reused its own loopback HTTP connection to POST /v1/systemone, issuing its next request as soon as the last response arrived. Each row covers 464 timed requests after five warmups per connection. The workload repeats 116 short synthetic texts four times with a single PII question. Results include local HTTP, queuing and inference. VPN latency and production traffic are outside this measurement. Each setting ran once.

- old is the installed 0.1.4 worker with zero collection delay.
- stock-0 uses the 0.1.9 reference packing and readout with the original bucket choices in the instrumented worker. Both paths share captured buffers.
- fast uses the candidate on 0.1.9. The suffix is the maximum collection wait in milliseconds. The benchmark switched paths inside one process. Background warmup was disabled for the trial.
- Comparing stock-0 with fast-0 isolates the short path more closely. Throughput rose by 2.9–5.1% across the four client counts. Comparing old with fast also includes the version change.

The exact column compares scores for each text with the installed run at the same concurrency. Version and batch composition both affect FP8 scores. No decision changed at the illustrative 0.5 cutoff on these texts. This measures agreement, not accuracy. In a separate fixed-input comparison inside the same worker, all 800 answers matched the 0.1.9 reference exactly across batch sizes 1–4 and mixed question types.


| Variant | Clients | Median ms | p95 ms | Requests/s | Exact vs installed | Max score delta | Threshold flips at 0.5 |
|---|---:|---:|---:|---:|---:|---:|---:|
| old | 1 | 7.732 | 10.745 | 126.25 | 464/464 | 0 | 0 |
| old | 2 | 14.888 | 18.278 | 130.36 | 464/464 | 0 | 0 |
| old | 4 | 19.96 | 22.898 | 197.9 | 464/464 | 0 | 0 |
| old | 8 | 32.38 | 36.194 | 250.4 | 464/464 | 0 | 0 |
| stock-0 | 1 | 7.579 | 10.555 | 128.92 | 140/464 | 0.019495 | 0 |
| stock-0 | 2 | 14.356 | 17.819 | 133.98 | 140/464 | 0.019495 | 0 |
| stock-0 | 4 | 18.665 | 23.818 | 203.17 | 124/464 | 0.019495 | 0 |
| stock-0 | 8 | 31.612 | 35.706 | 256.88 | 124/464 | 0.019495 | 0 |
| fast-0 | 1 | 7.26 | 9.762 | 133.57 | 140/464 | 0.019495 | 0 |
| fast-0 | 2 | 13.907 | 16.677 | 139.88 | 140/464 | 0.019495 | 0 |
| fast-0 | 4 | 17.945 | 22.799 | 209.0 | 116/464 | 0.019495 | 0 |
| fast-0 | 8 | 30.097 | 33.55 | 269.97 | 124/464 | 0.019495 | 0 |
| fast-0.5 | 1 | 7.817 | 10.134 | 124.77 | 140/464 | 0.019495 | 0 |
| fast-0.5 | 2 | 10.306 | 11.223 | 202.76 | 116/464 | 0.019495 | 0 |
| fast-0.5 | 4 | 17.862 | 22.675 | 216.28 | 124/464 | 0.019495 | 0 |
| fast-0.5 | 8 | 30.035 | 33.827 | 274.49 | 124/464 | 0.019495 | 0 |
| fast-1 | 1 | 8.43 | 10.663 | 115.79 | 140/464 | 0.019495 | 0 |
| fast-1 | 2 | 10.77 | 11.582 | 193.52 | 116/464 | 0.019495 | 0 |
| fast-1 | 4 | 15.722 | 18.942 | 256.13 | 124/464 | 0.019495 | 0 |
| fast-1 | 8 | 30.597 | 34.1 | 262.54 | 124/464 | 0.019495 | 0 |
| fast-8 | 1 | 15.821 | 17.95 | 62.09 | 140/464 | 0.019495 | 0 |
| fast-8 | 2 | 17.861 | 20.393 | 113.06 | 116/464 | 0.019495 | 0 |
| fast-8 | 4 | 15.664 | 18.861 | 257.28 | 124/464 | 0.019495 | 0 |
| fast-8 | 8 | 30.196 | 33.709 | 273.27 | 124/464 | 0.019495 | 0 |

## Other experiments

Pinned staging took 21–27 microseconds versus 19–25 with reusable pageable memory. Compact CPU calibration took 36–40 microseconds versus 61–68 with the tested GPU variant, including its temperature transfer. The simpler pageable and CPU paths won on this card.

## Long inputs

The separate trial split language MLPs into four chunks above 16,384 rows. At 24,616 input tokens the median of eight warm HTTP calls was 1,327 ms. The first call took 62 seconds with compilation and no background warmup. An earlier installed-version in-process run took 1,347 ms warm. The methods differ, so this is only a rough comparison. There is insufficient evidence to include this change in the patch.

## Adaptive batching

With four maximum slots on RTX PRO 2000 Blackwell, the optional adaptive policy tracks peak outstanding requests over the last six arrivals. It waits zero for one or more than four, 0.5 ms for two, and 1 ms for three or four. The window begins when the worker takes a request. This lets a returning client join a request that waited during the previous inference. Total queue time can exceed the collection window.

Local keep-alive throughput at 1, 2, 4 and 8 steady clients changed from 124/206/224/272 to 132/201/257/265 requests/s. Each row used 232 short requests. A changing workload cycled through 1, 4, 2, 8, 1, 2 and 4 clients every 48 requests. Across 1,344 measured requests after one warm cycle, throughput increased from 182.6 to 189.3 requests/s. Median latency rose from 10.60 to 10.84 ms and p95 from 29.91 to 30.02 ms. These are single runs. The fixed policy remains the default.

## Single-request follow-up

On RTX PRO 2000 Blackwell, each comparison used 116 short texts in two shuffled passes. Timings are warm in-process medians including tokenization, with one request at a time.

| Change | Reference, ms | Candidate, ms |
| --- | ---: | ---: |
| Custom gate/up projection through 64 rows | 6.7714 | 6.9945 |
| Finer graph sizes and less padding | 6.7745 | 6.7694 |

Both matched the reference scores on this set. Neither justified changing the runtime. A separate mixed NVFP4 MLP experiment failed during CUDA graph capture and has no valid timing.
