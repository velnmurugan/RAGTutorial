# Speculative Decoding: The Speedup That Shrinks the Moment You Actually Batch Requests

*10-min paper read · [Speculative Decoding: Performance or Illusion?](https://arxiv.org/abs/2601.11580), Xiaoxuan Liu, Jiaxiang Yu, Jongseok Park, Ion Stoica, Alvin Cheung (UC Berkeley) · MLSys 2026 Oral*

## TL;DR

Speculative decoding's reputation, a cheap draft model guesses several tokens ahead, the big model verifies them all in one parallel pass, free speedup, was built almost entirely on research-prototype benchmarks run one request at a time. This paper runs the first systematic study of speculative decoding on vLLM, the production engine most real deployments actually use, across four different speculation methods, five real models, and batch sizes that go all the way up to 128 concurrent requests. The headline finding: verification by the big model, not the drafting step, is what dominates execution time (42% to 95% of it), and the speedup you actually measure shrinks hard as batch size grows, in some cases down to barely any improvement at all, even though a theoretical ceiling the authors compute shows there's real headroom left on the table if the system predicted acceptance better.

## Where this fits in

The paper is explicit about what it's reacting to: prior evaluations of speculative decoding, including the original papers that introduced it and the newer EAGLE-family methods, "rely on research prototypes and unrealistically small batch sizes." That's a fair description of how most of this literature built its reputation. A method getting tested at batch size 1, on a custom harness built to showcase it, is a different experiment than the same method running inside vLLM, the engine real serving stacks actually run, competing for the same GPU with everything else vLLM is already doing: continuous batching, chunked prefill, CUDA graphs, paged KV-cache management.

So this isn't a paper proposing a new speculative decoding method. It's the first paper to take several already-popular methods and ask, honestly, how much of their reputation survives contact with a real deployment.

## How it actually works, and where it breaks down

Speculative decoding's basic idea is simple enough to state in one sentence: a small, fast "draft" model proposes a handful of candidate next tokens, and the big "target" model checks all of them in a single parallel forward pass, accepting whichever prefix of those tokens it agrees with and falling back to normal one-token-at-a-time generation the moment a guess is wrong. When it works, you get several tokens for roughly the price of one big forward pass instead of several.

The theoretical payoff has a clean formula, and the paper states it directly:

```
E(speedup) = (1 - α^(k+1)) / ((1 - α)(kc + 1))
```

where α is the token acceptance rate (how often the draft guesses right), k is how many tokens get proposed per step, and c is the cost ratio between one draft-model forward pass and one target-model forward pass. The formula has a load-bearing assumption baked into it, which the authors flag themselves: it assumes that verifying k+1 tokens in one batched pass costs about the same as generating a single token normally. That's true when the system is memory-bandwidth-bound, which is the normal situation at batch size 1, a single sequence doesn't come close to saturating a modern GPU's compute, so the hardware is mostly waiting on memory anyway, and checking a few extra tokens in that same pass is nearly free. It stops being true once the system becomes compute-bound instead, which is exactly what happens as you add more concurrent requests: now there's real work competing for the GPU's actual compute budget, and verifying k+1 tokens per sequence, across potentially 128 sequences at once, genuinely costs more.

The paper's measurements show this breakdown directly. Across their tested methods, the verification stage eats 42% to 95% of total execution time, and that share climbs with both model size and batch size. Drafting itself, by contrast, stays cheap, under 2% of total time for simple pattern-matching methods, single-digit to low-double-digit percentages for the learned methods. The bottleneck isn't the guessing, it's paying the big model to check the guesses.

## A worked example, straight from the paper's own numbers

On Llama3.1-8B with the GSM8K math dataset, using EAGLE (one of the strongest speculative methods tested): 1.73x speedup at batch size 1, falling to 1.21x by batch size 128. On ShareGPT-style conversational data, the same model goes from 1.68x down to 1.61x between batch sizes 1 and 32, a modest-looking 4.3% relative drop, but the larger Llama3-70B model drops from 1.96x to 1.72x over the same range, a 14% relative drop. The bigger the model, the harder the compute-bound wall hits.

Then there's the gap between what's actually achieved and what's theoretically possible. The authors built an "oracle" version that always proposes exactly as many tokens as will actually get accepted, information no real system has in advance, purely to measure the ceiling. On the InstructCoder dataset at batch size 1, that oracle hits roughly 2.75x, while the best realistic fixed-length setting they tested only reaches about 2.1x. Even in close to the best possible conditions for speculative decoding (single request, no competition for compute), real systems are leaving meaningful speedup on the table because they can't know in advance how many tokens to propose. That gap gets wider, not narrower, as batch size grows.

One more piece worth naming: no single speculation method wins everywhere. The paper found that different methods, n-gram pattern matching versus the learned EAGLE family, do better at different positions within the same generation. Combining them adaptively, picking whichever method would have worked best at each specific point, yields up to a further 2.2x on top of the single-method results in their combined-oracle experiment. That's the paper's real call to action: build a cheap, adaptive predictor of acceptance behavior, instead of picking one fixed method and one fixed proposal length and hoping it's right everywhere.

## An analogy that helped me get it

Think of a junior associate drafting several paragraphs of a legal brief at a time, while the senior partner is still reading the previous page, hoping the partner will approve most of the draft with only minor edits. At low caseload, one case at a time, this is close to a free win: the partner was going to spend that reading time anyway, so getting pre-written paragraphs to approve costs nothing extra.

Now the firm is running 128 cases in parallel. The partner's reading and reviewing capacity, which used to sit mostly idle, is now the actual bottleneck across every case simultaneously. Reviewing all those draft paragraphs isn't free anymore, it's competing directly with everything else the partner needs to get through. The associate's drafting didn't get worse. The partner's spare capacity, the thing the whole scheme was quietly relying on, just ran out.

## Where I'd push back

The paper is unusually direct about its own boundaries, and I noticed a couple of small internal inconsistencies worth flagging plainly rather than smoothing over:

- The introduction states that "across all workloads, every SD variant outperforms the no-SD baseline," while the results section itself says this holds "across most configurations." Those are different claims, and the weaker, more hedged one is the one backed by the detailed results.
- Everything here was measured on H100 80GB GPUs specifically. The paper doesn't claim these exact percentages generalize to other hardware, and the compute-bound-vs-memory-bound crossover point that drives the whole story is, by nature, hardware-dependent.
- Tree-based speculative decoding (proposing a branching tree of candidate continuations instead of one linear chain) was tested on a different serving engine entirely, SGLang, because the authors found vLLM's own tree-decoding implementation "not yet sufficiently optimized" at the time of testing. That's an honest disclosure, but it means part of the paper's method comparisons aren't apples-to-apples on the same engine.
- For one of the larger models, official EAGLE-3 weights weren't available, so a weaker baseline had to stand in, which the authors flag rather than paper over.
- The oracle and combined-method results are explicitly upper bounds, not things any real system achieves today. They're a measurement of headroom, not a method you can deploy as-is.

## Why this matters for RAG

A lot of RAG deployments reach for speculative decoding specifically because of its free-lunch reputation, and a lot of RAG systems are exactly the kind of workload this paper's findings apply to directly: a shared production service answering many concurrent users' queries, not a single local chat session. This paper's core finding, that the benefit shrinks hard as concurrent batch size grows, is a direct, practical warning: whatever speedup number you saw in a speculative decoding paper or blog post was very likely measured at batch size 1. Before counting on it in a production RAG deployment, it's worth benchmarking speculative decoding at the actual concurrent load you expect to serve, not the number someone else measured in isolation.

## My verdict

This isn't a paper arguing that speculative decoding is a scam, despite the provocative title. It's a careful, production-realistic measurement study from a credible systems group, and it's honest about its own scope in a way that makes its central finding more trustworthy, not less: verification cost dominates, the benefit is real but shrinks under realistic concurrent load, and there's a concrete, well-measured gap between what's achieved and what's theoretically possible that points toward a specific, actionable next step, an adaptive predictor instead of a fixed guess. If you're running speculative decoding in production today, or about to, the practical takeaway isn't "stop using it," it's "go measure it at your actual batch size before you trust someone else's number."
