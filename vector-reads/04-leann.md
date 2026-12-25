# LEANN: The Vector Index That Deletes Its Own Embeddings

*10-min paper read · [LEANN: A Low-Storage Vector Index](https://arxiv.org/abs/2506.08276), Yichuan Wang, Zhifei Li, Shu Liu, Yongji Wu, Ziming Mao, Yilong Zhao, Xiao Yan, Zhiying Xu, Yang Zhou, Ion Stoica, Sewon Min, Matei Zaharia, Joseph E. Gonzalez (UC Berkeley Sky Computing Lab) · Best Research Paper, MLSys 2026*

## TL;DR

Every RAG tutorial, including the ones on this blog, treats "build a vector index" as a solved, boring step: embed your chunks, dump the vectors into HNSW or a vector DB, done. LEANN's whole premise is that this step quietly becomes the most expensive part of the system. On a 76GB text corpus, a standard HNSW index balloons to 188GB, mostly because it's storing a full embedding vector for every single chunk, forever, whether or not you ever retrieve it again. LEANN's answer is almost rude in its simplicity: stop storing the embeddings. Recompute them, on the spot, only for the handful of chunks that actually matter for a given query. That shrinks the same 188GB index down to 4GB, with identical retrieval accuracy, at the cost of a few extra seconds of search time that mostly disappear once you remember an LLM still has to generate an answer afterward.

## Where this fits in

The paper positions itself directly against proximity-graph vector indices, the family that includes HNSW and DiskANN, which is what most production RAG stacks actually run today.

The standard design keeps two things on disk or in memory, permanently: the embedding vector for every chunk, and a graph of which chunks are "neighbors" of which, so a query can navigate the graph toward its nearest matches instead of scanning everything. The problem LEANN zeroes in on is that both halves of that are heavier than people assume. Storing a 768-dimensional float vector per chunk adds up fast. But there's a second, easier-to-miss cost: to search the graph quickly, every chunk has to remember a short list of which other chunks it's directly linked to, so a query can hop from neighbor to neighbor instead of scanning everything. That neighbor list isn't free either. The paper's own number: a chunk with 64 neighbors, each stored as a simple 4-byte ID, needs 256 bytes just for that list, a quarter the size of a typical 1KB text chunk, before you've stored a single embedding. Add that bookkeeping up across the whole graph and, citing prior work, the paper notes this kind of structural metadata alone can run past 30% of an index's total storage, separate from and on top of the vectors.

DiskANN-family systems already tried to shrink the vector side with product quantization (PQ), a lossy compression scheme that stores a cheap approximate version of each vector and only computes exact distances once, at the end, to re-rank a shortlist of candidates. LEANN's argument is that this doesn't actually work once you compress hard enough to get real storage savings: the approximate distances get noisy enough that graph traversal itself goes off the rails, taking "detours" through the wrong neighborhoods, and no amount of re-ranking at the finish line fixes a search that got lost in the middle.

## How it actually works

LEANN keeps the graph, but treats the embeddings as disposable. Nothing is stored per chunk by default. At query time, it recomputes the exact embedding for a chunk by running it back through the embedding model, but only for a small, carefully chosen slice of the graph it's currently exploring.

The paper's own system diagram lays out the whole pipeline in one picture, and it's worth sitting with before the prose below, because every piece in it maps directly to something described in this post:

![LEANN's pipeline, split into an offline stage and an online stage. Offline: the original ANN index and graph get PQ-compressed into index storage, while high-degree-preserving graph pruning produces a pruned graph alongside it. Online: a user query goes through two-level search, which runs approximate and exact search queues against the pruned graph and index storage, then hands a batch of candidates to a dynamic batching scheduler, which sends them to the local embedding generator (with an embedding cache in front of it for repeat lookups) to get back exact distances.](./images/paper_4/Fig_01.png)

The left half, the offline stage, is the one-time setup: the original index and graph get compressed into a small PQ codebook, and the high-degree-preserving pruning (Algorithm 3) runs separately to produce a slimmed-down graph. Neither of those steps touches a query. The right half, the online stage, is what happens per query: two-level search walks the pruned graph using the approximate and exact queues described below, and whenever it needs a batch of exact distances, dynamic batching groups those requests before sending them to the local embedding generator, with a cache in front to avoid redoing work for anything already recomputed recently.

The core piece is what the paper calls two-level search (Algorithm 2), and it runs two queues side by side instead of one:

- **EQ** holds nodes with their *exact*, recomputed distance to the query. This is the queue that actually drives which node gets expanded next, same as a normal best-first graph search.
- **AQ** holds every node the search has touched so far, each with a cheap *approximate* distance from a product-quantized codebook, one the paper says is 100 times smaller than storing full vectors.

At each step, the search pops the closest unvisited node out of EQ and looks at its neighbors. Every neighbor gets a fast, approximate PQ distance computed and dropped into AQ, basically free. Then, instead of recomputing all of them exactly, the search takes only the top slice of AQ, a tunable re-ranking ratio, and spends the expensive step, an actual embedding-model forward pass, on just that handful. Those get their real distance and move into EQ to steer the next round of exploration.

So the expensive work (recomputing an embedding) only ever happens for a small, prioritized set of candidates, chosen using a nearly-free approximate signal, and the search keeps re-checking its own approximate guesses against reality as it goes, instead of trusting them blindly until the very end like PQ-based re-ranking does.

The paper doesn't stop at the embeddings. It also prunes the graph's own structure (Algorithm 3), based on the observation that most of a graph's navigability comes from a small number of "hub" nodes with lots of connections. So LEANN keeps a high degree cap for roughly the top 2% of nodes by connectivity, and caps everyone else at a much lower degree, about a fifth as many neighbors in their reported setup. That shrinks the adjacency-list storage itself, on top of dropping the vectors.

One more piece worth naming: because "recompute the embedding" means an actual GPU forward pass, and GPUs like batches, LEANN deliberately loosens the strict step-by-step ordering of best-first search to let candidates pile up into a batch (64 in their setup) before firing off one batched recompute instead of many tiny ones. The authors are upfront that this introduces "slight staleness" in the exploration order; the ablations report it's worth roughly a 1.8x average speedup for that trade.

## A worked example, straight from the paper's own table

This is the comparison the paper leads with, on a 76GB text datastore (the Natural Questions benchmark), Qwen3-4B as the embedding model, running on an RTX 4090:

| | BM25 | HNSW | PQ | LEANN |
|---|---|---|---|---|
| Storage | 59 GB | 188 GB | 20 GB | **4 GB** |
| Downstream accuracy | 18.3% | 25.5% | 17.9% | **25.5%** |
| Search time | 0.03s | 0.05s | 4.53s | 2.48s |
| End-to-end latency | 21.36s | 20.95s | 25.45s | 23.34s |

The headline trade is right there. LEANN matches HNSW's accuracy exactly while using about 2% of its storage, roughly a 47x reduction, close to the paper's claimed "up to 50x." The honest cost is search time: 2.48 seconds versus HNSW's 0.05 seconds, which is a real, roughly 50x slowdown in the search step itself. But because the LLM still has to generate a response afterward, and that generation step takes 20+ seconds regardless of which index you used, the total end-to-end latency only grows from 20.95s to 23.34s, about 11% worse, for a 47x smaller index.

(One small accuracy note in the interest of not rounding things more favorably than the paper itself: the introduction describes this as "below 5% of the raw data storage," but 4GB out of 76GB is actually about 5.3%. Minor, but worth stating plainly rather than repeating the cleaner-sounding version.)

## An analogy that helped me get it

Picture a phone book where every single entry also includes a full passport photo of that person, so you can instantly confirm "yes, this is them" the moment you flip to the page. That's HNSW: fast confirmation, but the book is enormous because of all those photos, most of which nobody will ever look at again.

LEANN rips the photos out. It keeps the structure of the phone book, who's listed near whom, and for a small number of especially well-connected entries it keeps a photo anyway, because those pages get flipped to constantly and having a landmark on hand is worth the space. But for the rest, when you actually need to confirm a match, you don't pull a photo from a filing cabinet, because there isn't one. You go take a fresh one on the spot. That costs a few seconds of camera time per visit. It also means the filing cabinet that used to need its own room now fits in a drawer.

## Where I'd push back

The authors are reasonably upfront about most of this, which is worth crediting:

- Standalone search latency really is much worse than HNSW or DiskANN. The paper's own framing, that this is fine because "LLM generation dominates end-to-end latency," is true in their benchmark setup, but it's an assumption, not a universal fact. A fast small-model RAG pipeline, or a pure retrieval system with no generation step at all, would feel that 50x search-time hit directly, with nothing to absorb it.
- There's a small inconsistency in how the latency overhead gets described across the paper: the introduction says "about 10%" overhead, while the per-dataset results table I could read shows closer to 23% overhead on HotpotQA specifically. Not a huge deal, but numbers that move depending on which part of the paper you're reading are worth flagging rather than smoothing over.
- The dynamic batching trick explicitly trades exploration-order accuracy for GPU throughput, by the authors' own admission. It's a reasonable trade, but it is one.
- When LEANN has to merge index shards, the current approach randomly drops edges to keep the graph size in check, which the paper flags as a rough edge with better options left as future work.
- I'm relying on the paper's own abstract, introduction, and the sections I could pull in full (two-level search, the pruning algorithm, the headline comparison table), not every experimental appendix. Treat the specific personal-device storage-saving percentages (mentioned in secondary coverage as being in the 97-98% range on datasets like Enron and LAION) as reported-elsewhere rather than something I independently confirmed against the paper's full results tables.

## Why this matters for RAG

This is the most directly on-topic pick this series has had. Every interactive piece on this blog that talks about chunking, embedding, and retrieval quietly assumes a vector index sitting behind it, and most tutorials (including, so far, this one) treat that index as a free, invisible thing you spin up and forget about. LEANN is a pretty direct rebuttal to that assumption: for a real corpus, the index itself can be 2-3x bigger than the raw text it's built from, and that's before you've written a single line of retrieval code.

The practical unlock is that LEANN makes genuinely large personal RAG setups, your whole email archive, your Chrome history, a WeChat export, feasible to index and query on a laptop instead of needing a dedicated vector database server. That's reflected in how it actually ships: it's a real PyPI package (`leann`, MIT licensed), with working integrations for exactly that kind of personal data, plus an MCP server mode that lets it act as semantic search for coding agents like Claude Code. It's a good concrete answer to "why would I ever care about index storage," which is usually the point in a RAG tutorial where people's eyes glaze over.

## My verdict

This is a genuinely clever systems contribution to a part of the RAG stack that doesn't get much attention: the two-level search that keeps checking its own approximate guesses against spot-checked exact ones, instead of trusting a single compression pass until the end, is a real algorithmic idea, not just an engineering shortcut, and the high-degree-preserving graph pruning is a sensible, well-motivated piece to pair with it. The benchmark setup is realistic in a way that matters, an actual 76GB corpus, a real embedding model, both a workstation GPU and a Mac tested, rather than a toy dataset built to flatter the method. The honest cost is real too: you are trading away fast standalone search for a much smaller index, and that trade only looks free in a pipeline where something else (LLM generation) is already the bottleneck. For local-first and personal RAG, where storage is the actual constraint and nobody's measuring search latency in milliseconds, that's a trade worth making. For a high-throughput production serving path where search speed itself is the product, it's a much closer call. Worth building with, not worth assuming is a free lunch.
