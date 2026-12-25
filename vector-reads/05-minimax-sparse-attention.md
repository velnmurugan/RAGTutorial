# MiniMax Sparse Attention: Looking at 2,048 of a Million Tokens, and Still Matching Full Attention

*10-min paper read · [MiniMax Sparse Attention](https://arxiv.org/abs/2606.13392), Xunhao Lai, Weiqi Xu, Yufeng Yang, Qiaorui Chen, Yang Xu, Lunbin Zeng, Xiaolong Li, Haohai Sun, Haichao Zhu, Vito Zhang, Jinkai Hu, Jiayao Li, Rui Gao, Zekun Li, Songquan Zhu, Jingkai Zhou, Pengyu Zhao (MiniMax)*

## TL;DR

2026 was the year most major LLM labs quietly stopped treating "attention over the full context" as free. Starting from DeepSeek's Sparse Attention work in late 2025, variants of the same basic idea showed up through the year in GLM-5, LongCat-2.0, Tencent's Hy4, Kimi K3.1 Pro, and even got retrofitted onto Mistral Large 4. MiniMax didn't adopt that lineage directly, they built their own version from scratch and published an unusually clear account of how and why it works. MiniMax Sparse Attention (MSA) looks at only the top 16 blocks of context per query, 128 tokens each, 2,048 tokens total, out of a context that can run to a million tokens, selected by a small learned mechanism trained separately from the main model. On a 109B-parameter model, the paper reports this cuts per-token attention compute by 28.4x at 1M context while performing "on par with" standard attention, and a co-designed kernel turns that into a measured 14.2x faster prefill and 7.6x faster decoding on real H800 hardware.

## Where this fits in

The honest version of this section has two parts, and I want to keep them separate rather than blur them together.

The first part is the 2026 industry story, which I've pieced together from coverage of the field rather than from this paper's own text: DeepSeek introduced a sparse attention mechanism (DSA) with DeepSeek-V3.2-Exp in September 2025, and through 2026 it was adopted, in some named form, across a run of major open-weight releases: Z.ai's GLM-5 in February, Meituan's LongCat-2.0 in June with its own "LSA" variant, Tencent's Hy4 with "Gated DSA," Moonshot's Kimi K3.1 Pro with "Gated DeepSeek Sparse Attention," and even Mistral Large 4, originally released without it, later adapted to use it. Against that backdrop, MiniMax and Alibaba's Qwen team are reported to be the two labs that built independent sparse-attention designs rather than adopting DSA's lineage directly.

The second part is what the paper in front of me actually says, and I want to be precise about the boundary. The portion of MSA's own text I could verify directly cites DeepSeek's prior work only generically, grouped with other attempts to "sparsify softmax attention," and does not name DSA specifically or run a head-to-head comparison against it in the sections I was able to read. The paper frames its own design philosophy as closer to minimalism than to competing with a specific predecessor: block-level selection with a small, shared indexing mechanism, "designed following Occam's razor," in the authors' own words. So take the "MSA vs. DSA" framing as the industry's story about 2026, not as a claim this paper makes about itself.

What MSA does position itself against directly is finer-grained alternatives. Per-token selection would, in principle, let a model pick exactly the right handful of tokens rather than a whole block of them, but the paper is blunt about why it doesn't go there: "such fine-grained computation is difficult to map efficiently to GPU matrix operations." Block granularity is a deliberate trade of some selection precision for something that actually runs fast on real hardware.

## How it actually works

MSA is built on top of Grouped Query Attention (GQA), the now-standard trick where several query heads share one set of key/value heads to save memory. It adds two things to that: a cheap way to decide what to look at, and a restricted version of normal attention that only looks there.

**Splitting the context into blocks.** The sequence gets cut into blocks of 128 tokens each (so a 1M-token context is about 8,000 blocks).

**The Index Branch decides what matters.** This is the clever, cheap part. MSA adds exactly two new projection matrices: one small "index query" head per GQA group, and a single "index key" head shared across every group. These compute a lightweight relevance score between the current query and every token in the context so far. The scores for every token inside a block get max-pooled down to a single block score, and then a hard top-k picks the best 16 blocks, with one guaranteed exception: the block containing the current token itself is always kept, so the model never accidentally loses its immediate neighborhood chasing distant matches. 16 blocks at 128 tokens each means every query ends up attending to exactly 2,048 tokens, no matter how long the actual context is.

**The Main Branch does the real work, but only on what got selected.** Once the 16 blocks are chosen, this is just ordinary multi-head attention, softmax and all, restricted to those 2,048 tokens instead of however many tokens actually came before. Per-query cost drops from scaling with the full context length to scaling with a fixed constant (16 blocks times 128 tokens), regardless of whether the context is 10K tokens or 1M.

**Training a selection step that isn't differentiable.** Top-k is a hard, discrete choice, which means you can't just backpropagate the model's actual language-modeling loss through it the normal way. MSA's answer is to train the Index Branch separately, with its own loss: run full, unrestricted attention in parallel during a brief warmup period, treat the resulting attention pattern (averaged across heads, with gradients explicitly blocked so it acts as a fixed target) as a "teacher" signal, and train the Index Branch's scoring to match which blocks that real attention pattern would have cared about. Only after this warmup does the model switch over to actually running sparse. The same recipe gets reused when retrofitting sparsity onto an already-pretrained, full-attention model rather than training sparse from scratch.

**Making the selection step itself fast.** Softmax is order-preserving, so if all you need is "which blocks rank highest," you don't need the expensive exponentials and normalization a real softmax requires, you just need the raw, un-normalized scores in the right order. MSA's kernel exploits this directly ("exp-free" selection) and pairs it with a custom top-k implementation tuned for exactly this shape of problem (many blocks, small k). The paper's own kernel benchmark, run on H800 hardware, is concrete about the payoff:

| Context | Blocks | Top-k | PyTorch's topk | TileLang kernel | MSA's kernel |
|---|---|---|---|---|---|
| 128K tokens | 1,024 | 16 | 3,970 μs | 2,864 μs | **779 μs** |
| 512K tokens | 4,096 | 16 | 33,810 μs | 17,779 μs | **7,880 μs** |

That's a 5.1x speedup over PyTorch's built-in top-k and 3.7x over a specialized existing kernel (TileLang) at 128K tokens, growing to 4.3x and 2.3x at 512K. This is the one part of the paper's performance story I can verify down to the exact numbers, since it's reported as a direct, isolated kernel benchmark rather than folded into an end-to-end system result.

## An analogy that helped me get it

Picture a research question answered against a library of a million index cards, one per word of context. A full-attention model is a research assistant who re-reads every single card, every time, to decide what's relevant, thorough, but it means re-reading a million cards for every question you ask.

MSA hires a second assistant whose only job is to skim the whole library fast and flag which 16 folders (2,048 cards) look worth a careful read for this particular question, always including whatever folder the question itself is sitting in. The careful assistant then only reads those flagged folders in real detail. The skimming assistant can't be trained the normal way, since "which folders did you flag" isn't a smooth, gradual kind of mistake you can nudge with ordinary feedback, it's a discrete yes-or-no choice. So instead, during a trial period, the skimming assistant watches over the careful assistant's shoulder on every question, and learns to predict which folders the careful assistant would have cared about anyway. Once that prediction gets good enough, the careful assistant stops double-checking and just trusts the skim.

## Where I'd push back

This is the section where I have to be more careful than usual, because of how my research for this post went. The fetch I used to pull the paper's full text returned the abstract, introduction, and the entire mechanism and training sections verbatim, but cut off partway through the kernel-design section, before reaching the actual experiments (Section 5), the related-work comparison (Section 6), and the conclusion (Section 7). So:

- The headline claims ("on par with GQA," 28.4x compute reduction, 14.2x prefill and 7.6x decoding speedups) come from the paper's own abstract and introduction, which I did read directly, but I was not able to verify the underlying per-benchmark accuracy numbers that would normally back up "on par." Treat the quality-preservation claim as the paper's own stated conclusion, not as a number I independently confirmed from its results tables.
- The technical detail I could verify in depth covers the sparse prefill kernel. The abstract also claims a 7.6x decoding speedup, but the decoding-specific kernel design wasn't in the portion of the paper I could read, so I can't describe its mechanism the way I can for prefill.
- Whether the paper discusses DeepSeek's DSA by name as a direct comparison point is something I genuinely don't know, since that would live in the Related Work section I couldn't reach. I'd rather say that plainly than imply a comparison the text I read doesn't actually make.
- The broader "2026 was the year of the sparse-attention wave" narrative, including which specific labs adopted which specific variant and when, comes from a third-party tracker summarizing model cards and blog posts, not something I checked against each lab's own announcement directly.

None of this undermines the mechanism itself, which is described in enough technical detail (the exact formulas for scoring, the gradient-detach trick, the warmup schedule) that I'm confident in how it works. It's specifically the "how well does it actually perform end-to-end" question where I have real confidence in the kernel-level numbers and more qualified confidence in the model-level headline claims.

## Why this matters for RAG

Long-context RAG setups, the kind that skip aggressive chunking and just stuff a large batch of retrieved documents directly into the context window, live or die on exactly the cost that MSA is attacking. If attention cost over a long context keeps scaling the way it does with standard GQA, "just retrieve more and let the model sort it out" stays an expensive strategy. A model built around genuinely cheap attention at million-token scale changes that calculus, not completely, retrieval and chunking choices still matter for other reasons, like keeping noise out of the context, but the pure compute argument for aggressive chunking gets noticeably weaker as this kind of mechanism becomes standard.

## My verdict

The mechanism itself is a clean, well-motivated piece of engineering: a tiny, separately-trained indexer deciding what the expensive attention computation gets to look at, with a sensible answer to the real problem of training a non-differentiable selection step (the detached-teacher KL loss plus warmup schedule), and a kernel that backs up its speed claims with numbers I could check directly against two real baselines. The part I can't fully vouch for yet is the accuracy side of the trade, "on par with GQA" is the paper's claim, and I wasn't able to pull the tables that would let me judge how close that really is, or under what conditions it might not hold. Worth taking seriously as a genuine alternative design in a year when sparse attention went from one lab's experiment to something close to an industry default, but I'd read the full results section before leaning on the quality numbers for anything that matters.
