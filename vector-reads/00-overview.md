# ◈ Vector Reads: 10-Minute LLM Paper Reads

One recent LLM paper a week, in about 10 minutes. Not a bullet-point
recap of the abstract: each post walks through the real mechanism with a
worked example, an analogy that actually made it click for me, the honest
limitations the authors admit to themselves, and where it connects back to
RAG.

::::{grid} 1 1 3 3

:::{card} Language Models Can Control Their Own Attention
:link: 01-declarative-attention.md

A model that tells the inference engine which parts of the context it can
skip, cutting attention cost by up to 52% for almost no accuracy loss.
:::

:::{card} Teaching an LLM to Write CUDA Kernels 2x Faster Than torch.compile
:link: 02-cuda-agent.md

An agent trained with large-scale RL to write CUDA kernels, beating
torch.compile's own output 96.8% of the time.
:::

:::{card} BDH-CQ: A Reasoning Model That Never Says a Word While It Thinks
:link: 03-bdh-cq.md

A 150M-parameter model that reasons silently in latent space, learns new
tasks from examples with no weight updates, and beats every prior
cost-accuracy point on ARC-AGI-1.
:::

:::{card} LEANN: The Vector Index That Deletes Its Own Embeddings
:link: 04-leann.md

A vector index that recomputes embeddings on the fly instead of storing
them, shrinking a 188GB index to 4GB with identical accuracy. MLSys 2026
Best Research Paper.
:::

:::{card} MiniMax Sparse Attention: Looking at 2,048 of a Million Tokens, and Still Matching Full Attention
:link: 05-minimax-sparse-attention.md

A learned indexer picks the 16 blocks of context (2,048 tokens) actually
worth attending to out of a million, cutting attention compute 28.4x
while matching full attention's quality.
:::

:::{card} Speculative Decoding: The Speedup That Shrinks the Moment You Actually Batch Requests
:link: 06-speculative-decoding.md

The first systematic study of speculative decoding on a production
serving engine finds the speedup you've seen in papers was measured at
batch size 1, and shrinks hard under real concurrent load.
:::

::::
