"""
Synthetic dataset generator – NeuroRoute Phase 7A.

Deterministically composes the 600-query labelled dataset for training
the future complexity classifier.  No randomness, no network calls, no
dependence on the heuristic classifier: every label is decided by the
frame's construction, not by running backend code.

Composition strategy
--------------------
* Topic-pool frames: curated sentence templates crossed with domain
  topics, producing naturally varied phrasing.
* Hand-written items: specific numeric, coding and derivation tasks
  that cannot be templated meaningfully.
* Exclusion list: the manual Swagger demonstration queries and close
  paraphrases are filtered out (checked with difflib similarity).

Usage::

    python scripts/generate_dataset.py
    # writes data/query_complexity.csv
"""

import csv
import difflib
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

OUTPUT_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "data", "query_complexity.csv",
)

# ---------------------------------------------------------------------------
# Excluded demonstration queries (manual Swagger tests) — must not appear
# ---------------------------------------------------------------------------

EXCLUDED_QUERIES = [
    "What is RAM?",
    "What is TCP?",
    "Explain how neural networks work.",
    "Compare CNN, RNN and Transformers with mathematical reasoning.",
    "Explain how HTTP works.",
    "Who invented Python?",
    "What is the capital of France?",
    "Explain how a transformer model works.",
    "What is a compiler?",
    "Compare Python and JavaScript for web development.",
    "Explain how a convolutional neural network processes an image.",
    "How does a convolutional neural network process an image?",
    "How does a neural network learn from data during the training process?",
    "Explain how photosynthesis works.",
    "Write a Python function to reverse a string.",
    "What is RAM used for?",
]

# ---------------------------------------------------------------------------
# Topic pools (deliberately disjoint from the excluded queries)
# ---------------------------------------------------------------------------

# Tech / CS terms for factual and explanation frames.
TECH = [
    "a database index", "a load balancer", "a web socket", "a mutex",
    "a hash table", "a binary search tree", "a red-black tree", "a graph",
    "a queue", "a stack", "a compiler pass", "an interpreter loop",
    "a virtual machine", "a container image", "an ORM mapper",
    "a message queue", "a reverse proxy", "a content delivery network",
    "a TLS certificate", "an OAuth token", "a semaphore", "a memory leak",
    "garbage collection", "a cache eviction policy", "a B-tree",
    "a distributed hash table", "a bloom filter", "a consensus algorithm",
    "a cap theorem trade-off", "an idempotent operation",
    "a circuit breaker pattern", "a rate limiter", "a leader election",
    "a write-ahead log", "a column store", "a time-series database",
    "a vector space model", "a trie", "a suffix array", "a skip list",
]

# Everyday / science concepts for variety.
GENERAL = [
    "photosynthesis in desert plants", "the tides", "static electricity",
    "the water cycle", "plate tectonics", "the greenhouse effect",
    "coral bleaching", "jet streams", "the Doppler effect",
    "sonic booms", "surface tension", "osmosis",
    "fermentation", "vaccines", "antibiotic resistance",
    "the placebo effect", "melatonin", "circadian rhythms",
    "hypnosis", "the placebo response", "pinhole cameras",
    "sundials", "leap years", "the equinox", "auroras",
    "rainbows", "mirages", "echo location in bats", "migration in birds",
    "hibernation in bears", "coral reefs", "estuaries", "permafrost",
]

# ---------------------------------------------------------------------------
# LOW complexity — simple definitions, factual retrieval, basic calculations
# ---------------------------------------------------------------------------

LOW_FACTUAL_FRAMES = [
    ("What is {T}?",                          "factual"),
    ("What does {T} mean in plain English?",  "factual"),
    ("Can you define {T} in one sentence?",   "factual"),
    ("What is the main purpose of {T}?",       "factual"),
    ("Where is {T} typically used?",          "factual"),
    ("Is {T} still relevant today?",          "factual"),
    ("What category does {T} fall under?",    "factual"),
    ("Give a one-line definition of {T}.",    "factual"),
]

LOW_NUMERIC = [
    ("Calculate 15% of 240.", "mathematics"),
    ("What is the square root of 169?", "mathematics"),
    ("Convert 72 degrees Fahrenheit to Celsius.", "mathematics"),
    ("How many minutes are in a day and a half?", "mathematics"),
    ("What is 7 plus 5 times 3?", "mathematics"),
    ("Round 3.14159 to two decimal places.", "mathematics"),
    ("Convert 5 kilometers to miles.", "mathematics"),
    ("What is a 20% tip on a $45 meal?", "mathematics"),
    ("How many bytes are in 2 kilobytes?", "mathematics"),
    ("Simplify the fraction 18 over 24.", "mathematics"),
    ("What is 144 divided by 12?", "mathematics"),
    ("Add 3/4 and 1/2 and give the result as a decimal.", "mathematics"),
    ("Convert the binary number 1011 to decimal.", "mathematics"),
    ("What is 8 factorial?", "mathematics"),
    ("How many days are in a leap year?", "mathematics"),
    ("What is 30% of 90?", "mathematics"),
    ("Multiply 17 by 6.", "mathematics"),
    ("Convert 2.5 hours to minutes.", "mathematics"),
    ("What is the perimeter of a square with 5 cm sides?", "mathematics"),
    ("Subtract 348 from 1000.", "mathematics"),
]

LOW_HANDWRITTEN = [
    ("Who wrote the novel Pride and Prejudice?", "factual"),
    ("What is the chemical symbol for gold?", "factual"),
    ("In which country is the city of Marrakesh?", "factual"),
    ("What is the largest planet in the solar system?", "factual"),
    ("Name the longest river in Africa.", "factual"),
    ("What year did the Berlin Wall fall?", "factual"),
    ("How many continents are there?", "factual"),
    ("What is the boiling point of water at sea level in Celsius?", "factual"),
    ("Which planet is known as the Red Planet?", "factual"),
    ("What language is primarily spoken in Brazil?", "factual"),
    ("Tell me something interesting about octopuses.", "general"),
    ("Give me a quick fun fact about honey.", "general"),
    ("Why do cats purr, in simple terms?", "general"),
    ("Is it true that bananas are berries?", "general"),
    ("What is a common nickname for the city of New York?", "general"),
    ("I was wondering, purely as trivia, what the capital of Australia is — quick answer only please.", "factual"),
    ("Just double-checking something quickly: what color does a mixing of blue and yellow paint make?", "general"),
    ("As a quick side note, could you remind me what the abbreviation CPU stands for?", "factual"),
    ("Sorry to bother, but could you tell me in a sentence what a keyboard shortcut is?", "factual"),
    ("This is probably obvious, but what does the plus icon in a file manager usually do?", "general"),
    ("Odd question, but do penguins live at the North Pole?", "general"),
    ("Quick check: is a tomato botanically a fruit?", "factual"),
    ("Explain what a VPN is in one sentence.", "explanation"),
    ("Describe what a firewall does in the simplest possible terms.", "explanation"),
    ("Explain, in a single sentence, what an IP address is for.", "explanation"),
    ("Briefly describe what a keyboard does, as if to someone who has never used a computer.", "explanation"),
]

# ---------------------------------------------------------------------------
# MEDIUM — conceptual explanations, comparisons, intermediate coding
# ---------------------------------------------------------------------------

MEDIUM_FRAMES = [
    ("Explain how {T} works in practice.",                        "explanation"),
    ("Walk me through {T} step by step.",                         "explanation"),
    ("How does {T} handle errors or failures?",                  "explanation"),
    ("Explain the trade-offs involved when choosing {T}.",       "reasoning"),
    ("Compare {T} with its closest alternative and say when each is preferable.", "reasoning"),
    ("Summarize the key ideas behind {T}.",                      "summarization"),
    ("Describe the lifecycle of {T}.",                           "explanation"),
    ("What are the practical limitations of {T}, and how do engineers work around them?", "reasoning"),
]

MEDIUM_CODING = [
    ("Write a Python function that validates an email address using a regular expression.", "coding"),
    ("Implement a JavaScript debounce function for a search input.", "coding"),
    ("Show me a TypeScript interface for a user profile with optional fields.", "coding"),
    ("Write a SQL query that joins two tables and aggregates monthly sales.", "coding"),
    ("Create a Python class representing a bank account with deposit and withdraw methods.", "coding"),
    ("Write a function in Go that reads a file line by line and counts words.", "coding"),
    ("Implement binary search in Java with comments explaining each step.", "coding"),
    ("Write a bash script that backs up a directory with a timestamped filename.", "coding"),
    ("Refactor this idea: a function that fetches data with retry logic in Python.", "coding"),
    ("Write a Rust function that reverses a vector in place.", "coding"),
    ("Create a React component that toggles dark mode with a button.", "coding"),
    ("Write a Python decorator that measures function execution time.", "coding"),
    ("Implement a linked list in C with insert and delete operations.", "coding"),
    ("Write a CSS grid layout for a three-column responsive page.", "coding"),
    ("Create a Python unit test for a shopping cart total calculation.", "coding"),
    ("Write a function to parse ISO dates in Kotlin and handle invalid input.", "coding"),
    ("Show how to use a Python context manager to open and close a database connection.", "coding"),
    ("Implement a rate limiter in TypeScript using a token bucket.", "coding"),
    ("Write a Django model with a many-to-many relationship and a migration example.", "coding"),
    ("Create a simple express.js endpoint that returns JSON from a list.", "coding"),
    ("Write a Python generator that yields Fibonacci numbers up to a limit.", "coding"),
    ("Implement Dijkstra's shortest path in Python on a small graph.", "coding"),
    ("Write a small pytest suite for a string utility module.", "coding"),
    ("Create a HashMap from scratch in Python without using dict.", "coding"),
    ("Write a Vue component that validates a form before submission.", "coding"),
    ("Implement thread-safe counter in Java using atomic variables.", "coding"),
    ("Write an awk one-liner that prints the second column of a CSV, then explain it.", "coding"),
    ("Create a Makefile with separate build and test targets for a C project.", "coding"),
    ("Write a Python script that renames all files in a folder by pattern.", "coding"),
    ("Implement a basic LRU cache in TypeScript.", "coding"),
    ("Write a merge sort implementation in Ruby and add tests.", "coding"),
    ("Create a SQL view that hides sensitive columns from a customer table.", "coding"),
    ("Write a curl request with basic auth to a JSON API, then parse the response in Python.", "coding"),
    ("Implement a binary heap in Go with push and pop.", "coding"),
    ("Write a Python function that flattens a nested dictionary into dotted keys.", "coding"),
    ("Create a HTML form with client-side validation for a signup page.", "coding"),
    ("Write a Scala function to partition a list by a predicate.", "coding"),
    ("Implement a retry decorator with exponential backoff in Python.", "coding"),
    ("Write a small Swift struct for a coordinate with distance calculation.", "coding"),
]

MEDIUM_HANDWRITTEN = [
    ("Explain the difference between supervised and unsupervised learning with an example of each.", "explanation"),
    ("Describe the four steps of the scientific method in your own words.", "explanation"),
    ("What happens inside a computer between pressing the power button and seeing the login screen? Walk through the stages.", "explanation"),
    ("Explain why the sky appears blue during the day but red at sunset, without heavy math.", "explanation"),
    ("Compare diesel and petrol engines in terms of efficiency, torque and typical use.", "reasoning"),
    ("Summarize the plot of Romeo and Juliet in five sentences.", "summarization"),
    ("Give me a structured overview of how a bill becomes law in a parliamentary system.", "explanation"),
    ("What are the main differences between a virus and a bacterium? Structure your answer as a short table plus a paragraph.", "explanation"),
    ("Explain how a refrigerator keeps food cold, covering the refrigerant cycle.", "explanation"),
    ("Compare renting versus buying a home for a young professional, listing three factors for each side.", "reasoning"),
    ("Describe the water cycle with each stage named and one sentence per stage.", "explanation"),
    ("How does an operating system schedule processes on a single-core CPU? Explain the basic idea.", "explanation"),
    ("Outline the pros and cons of remote work for a software team of ten people.", "reasoning"),
    ("Explain what happens during a solar eclipse and why they are rare.", "explanation"),
    ("Summarize the key causes of World War I in a short structured overview.", "summarization"),
    ("Explain how vaccines train the immune system, mentioning memory cells.", "explanation"),
    ("I need to understand how a basic compiler turns source code into machine code — can you walk me through the main phases, one by one, with a small example?", "explanation"),
    ("My team is deciding between two cloud providers for a small project — can you explain what factors we should weigh, without deep technical detail?", "reasoning"),
]

# ---------------------------------------------------------------------------
# HIGH — derivations, complex coding, multi-constraint reasoning
# ---------------------------------------------------------------------------

HIGH_FRAMES = [
    ("Analyze {T} in depth: cover its theoretical basis, its practical failure modes, and where current research is heading. Justify each conclusion you draw.", "reasoning"),
    ("Critically evaluate {T} from the perspective of a senior engineer: what does it optimize for, what does it sacrifice, and under which concrete workload profiles would you advise against it? Reason through each claim.", "reasoning"),
    ("Construct a rigorous argument about {T}: state the assumptions, derive the implications step by step, and discuss at least two counterarguments a domain expert might raise.", "reasoning"),
    ("Given a production system that relies on {T}, analyze how it degrades under a 10x load increase, which guarantees are violated first, and what a principled mitigation plan would look like. Reason through the failure ordering.", "reasoning"),
    ("Assess {T} against three simultaneous engineering constraints: correctness under concurrency, operational cost, and observability. Derive where the constraints conflict and propose a defensible resolution.", "reasoning"),
]

HIGH_MATH = [
    ("Derive the quadratic formula by completing the square, showing every algebraic step and stating where each identity is used.", "mathematics"),
    ("Prove that the square root of two is irrational using proof by contradiction, and explain why the same argument fails for perfect squares.", "mathematics"),
    ("Derive the closed-form expression for the sum of the first n natural numbers, then verify it by induction.", "mathematics"),
    ("Starting from the definition of a derivative, derive the product rule and the quotient rule, and reconcile the two derivations.", "mathematics"),
    ("Derive the entropy formula for a discrete probability distribution and explain, term by term, why each component appears.", "mathematics"),
    ("Prove that the harmonic series diverges, then prove that the alternating harmonic series converges, and explain the apparent paradox.", "mathematics"),
    ("Derive the Black-Scholes equation's key assumptions and walk through the intuition of each, stating where the model breaks down.", "mathematics"),
    ("Prove by induction that the number of subsets of an n-element set is 2 to the power n, and explain the combinatorial meaning of each step.", "mathematics"),
    ("Derive the time complexity of merge sort using the recurrence relation, and justify the master-theorem case that applies.", "mathematics"),
    ("Prove that a strictly increasing bounded sequence converges, and give an example of a bounded sequence that does not.", "mathematics"),
    ("Derive the normal equation solution for linear regression from the least-squares objective, stating every matrix calculus rule you use.", "mathematics"),
    ("Prove the Cauchy-Schwarz inequality and give two distinct interpretations: one geometric, one probabilistic.", "mathematics"),
    ("Derive the eigenvectors of a 2x2 rotation matrix, discuss the complex case, and explain the geometric consequence.", "mathematics"),
    ("Starting from Bayes' theorem, derive the posterior update for a sequence of independent observations, and show the conjugacy for a Beta prior.", "mathematics"),
    ("Prove that the set of prime numbers is infinite, then explain the difference between Euclid's argument and modern analytic approaches.", "mathematics"),
    ("Derive the expected value and variance of a binomial random variable from first principles, not by citing known results.", "mathematics"),
    ("Prove that any finite group of prime order is cyclic, and explain where the proof would break for composite order.", "mathematics"),
    ("Derive the Laplace transform of an exponentially decaying function and verify the result against the definition integral.", "mathematics"),
    ("Prove the uncountability of the real numbers via Cantor's diagonal argument, then address the common objection about 'the number that is missed'.", "mathematics"),
    ("Derive the gradient and Hessian of the logistic loss with respect to the model weights, and explain the role of each term in optimization.", "mathematics"),
]

HIGH_CODING = [
    ("Implement a thread-safe in-memory rate limiter in Python supporting both fixed-window and sliding-window strategies, with a test suite that demonstrates a race condition the locking prevents.", "coding"),
    ("Build a minimal dependency-injection container in TypeScript that supports singleton and transient lifetimes, circular dependency detection, and lazy resolution. Include usage examples and tests.", "coding"),
    ("Implement a consistent hashing ring in Go with virtual nodes, node addition and removal, and a benchmark comparing key redistribution percentages against naive modulo hashing.", "coding"),
    ("Write a Python implementation of a treap with insert, delete and search, then empirically compare its height distribution against an unbalanced BST over 100k random insertions.", "coding"),
    ("Create a Rust program implementing a lock-free stack using compare-and-swap, including a stress test that would expose an incorrect memory ordering, and document the memory-ordering decisions.", "coding"),
    ("Implement a distributed key-value store simulator in Python with Raft-style leader election, log replication, and a partition-recovery test. Explain each consistency decision.", "coding"),
    ("Write a full JVM-style bytecode interpreter for a tiny stack-based language in Java, including a test suite covering arithmetic, branches and a recursive factorial program.", "coding"),
    ("Implement a SQL query planner in Python that can select between a nested-loop and a hash join for a two-table query based on estimated cardinalities. Justify the cost model.", "coding"),
    ("Build a Python asyncio web scraper with a bounded concurrency pool, exponential backoff retries, robots.txt respect, and structured logging. Include a dry-run mode and tests.", "coding"),
    ("Implement the Burrows-Wheeler transform and a move-to-front decoder in C, verify round-trip correctness on sample files, and profile memory usage.", "coding"),
    ("Write a memoizing, tail-call-optimized interpreter for a small Lisp dialect in Python, with support for closures, macros and garbage collection of unreachable environments.", "coding"),
    ("Implement a type checker for a typed mini-language in TypeScript covering inference for let-polymorphism. Include test cases demonstrating soundness and one deliberate unsound edge case you reject.", "coding"),
    ("Create a Java library implementing an LRU-k cache with tunable k, background eviction, and JMH benchmarks comparing k=1 versus k=5 under a Zipfian workload. Explain the results.", "coding"),
    ("Write a C++ lock-free MPSC queue, prove or argue its memory-safety in comments, and provide a stress test with sanitizers enabled.", "coding"),
    ("Implement a small event-sourced ledger in Python with snapshotting, replay, and idempotent command handling. Include tests that break the system and show recovery.", "coding"),
]

HIGH_HANDWRITTEN = [
    ("Compare the architectures of transformers and recurrent networks under three simultaneous constraints: streaming input, bounded memory, and interpretable attention. Justify the recommendation for each constraint.", "reasoning"),
    ("A self-driving stack must choose between a monolithic neural policy and a modular pipeline under three constraints: certification auditability, 100 ms end-to-end latency, and recoverability from sensor failure. Evaluate the trade space.", "reasoning"),
    ("Evaluate whether a startup should adopt microservices in year one, considering three constraints: team of four, uncertain product-market fit, and a hard six-month deadline. Reason through each constraint and state your recommendation with its strongest counterargument.", "reasoning"),
    ("Analyze how a central bank should respond to simultaneous supply-side inflation and rising unemployment, respecting three constraints: currency stability, debt sustainability, and political feasibility. Identify the tensions between the constraints.", "reasoning"),
    ("Design an interview process for hiring senior ML engineers that satisfies three constraints: under four hours of candidate time, high signal-to-noise on real skills, and low bias amplification. Defend each design choice and name its weakest point.", "reasoning"),
    ("Reason through whether nuclear, solar or grid-scale batteries should dominate a nation's 2050 energy mix, under three constraints: cost per MWh, grid inertia requirements, and supply-chain concentration. Show where the constraints conflict.", "reasoning"),
    ("A hospital must triage algorithm usage between an early-warning sepsis model and manual review, under three constraints: false-positive tolerance, clinician time, and regulatory approval timelines. Construct a rigorous argument for an operating policy.", "reasoning"),
    ("Evaluate the claim that serverless reduces operational cost for a medium-traffic API, under three constraints: cold-start sensitivity, vendor lock-in, and observability depth. Derive where the claim holds and where it reverses.", "reasoning"),
    ("Determine the optimal checkpointing interval for a long-running distributed training job given three constraints: failure rate, checkpoint cost, and a deadline. Derive the reasoning from an expected-time model.", "reasoning"),
    ("Critically analyze the trade-off between model size and quantization error for on-device inference, under three constraints: 2 GB memory, 50 ms latency, and top-5 accuracy within 2 points of the full model. Reason through the Pareto frontier.", "reasoning"),
    ("Give a rigorous technical explanation of how a compiler performs register allocation, covering live-range analysis, the interference graph, and the spilling decision, and explain how each stage constrains the next.", "explanation"),
    ("Provide a deep explanation of how modern CPUs reorder instructions out of order while preserving memory ordering guarantees, covering the reorder buffer, retirement, and the interaction with cache coherence.", "explanation"),
    ("Explain, at the level of a graduate seminar, how the proof of the PCP theorem establishes hardness of approximation, and analyze where the soundness parameters enter the construction.", "explanation"),
]

# Short HIGH queries — brevity must not imply simplicity.
HIGH_SHORT = [
    ("Prove the spectral theorem for compact operators.", "mathematics"),
    ("Derive the Navier-Stokes energy inequality.", "mathematics"),
    ("Prove Arzela-Ascoli and give a counterexample.", "mathematics"),
    ("Derive the entropy lower bound for sorting.", "mathematics"),
    ("Prove Cook's theorem sketch carefully.", "mathematics"),
    ("Derive the Cramer-Rao bound for unbiased estimators.", "mathematics"),
    ("Analyze CAP theorem edge cases rigorously.", "reasoning"),
    ("Prove undecidability of the halting problem.", "mathematics"),
    ("Derive the Chernoff bound tail estimate.", "mathematics"),
    ("Critically evaluate the free lunch theorem.", "reasoning"),
]

# Long LOW queries — verbosity must not imply complexity.
LOW_LONG = [
    ("This is going to sound like a strange question, but my colleague and I were debating it over lunch and neither of us is sure: what is the capital of Canada?", "factual"),
    ("I have a dinner party coming up this weekend and I want to impress my guests with a little science, so could you tell me, in just a sentence or two, what the speed of sound is in air?", "factual"),
    ("My nephew asked me this yesterday and I realized I honestly do not know the answer, even though it seems like the kind of thing everyone should know: how many bones are in the human body?", "factual"),
    ("I keep seeing this word everywhere lately, in articles and in conversation, and I have been too embarrassed to ask anyone directly, so I will ask you: what does GIF stand for?", "factual"),
    ("Before I plan my trip next month, I just want to double check one basic thing quickly, since I have never traveled south of the equator before: is the weather in Argentina opposite to Europe's seasons?", "factual"),
    ("My grandfather always says this at family dinners and nobody has ever corrected him, so now I am genuinely curious to know if he is right: does lightning never strike the same place twice?", "general"),
    ("I am filling in a crossword puzzle with my daughter and one of the clues is asking about the largest ocean on Earth, and we have narrowed it down to two answers but cannot agree on which one it is.", "factual"),
    ("At work today someone mentioned in passing that honey apparently never goes bad, and I have been thinking about it all afternoon, so could you just confirm whether that is actually true or an urban myth?", "general"),
    ("I was reading a mystery novel last night and the detective kept referring to the time of the local sunset, which made me realize I do not actually know what time the sun sets in my own city on average, or even how to look that up properly.", "general"),
    ("While cooking dinner I noticed the recipe said to let the dough rest, which made me wonder about something I have never thought to ask anyone before: does water really boil faster if you add salt to it, or is that just something chefs say?", "general"),
]

# ---------------------------------------------------------------------------
# Assembly
# ---------------------------------------------------------------------------

def _too_close(query: str, excluded: list[str], threshold: float = 0.9) -> bool:
    """True if *query* is a near-duplicate of any excluded demo query."""
    norm = " ".join(query.lower().split())
    for ex in excluded:
        ex_norm = " ".join(ex.lower().split())
        if norm == ex_norm:
            return True
        if difflib.SequenceMatcher(None, norm, ex_norm).ratio() >= threshold:
            return True
    return False


def _frame_rows(tier: str) -> list[tuple[str, str, str]]:
    """Build ALL frame-expanded rows for a tier (handwritten go in separately)."""
    rows: list[tuple[str, str, str]] = []
    if tier == "LOW":
        for frame, ttype in LOW_FACTUAL_FRAMES:
            for topic in TECH[:20]:
                rows.append((frame.format(T=topic), "LOW", ttype))
        for frame, ttype in LOW_FACTUAL_FRAMES[:3]:
            for topic in GENERAL[:8]:
                rows.append((frame.format(T=topic), "LOW", ttype))
    elif tier == "MEDIUM":
        for frame, ttype in MEDIUM_FRAMES:
            for topic in TECH[:20]:
                rows.append((frame.format(T=topic), "MEDIUM", ttype))
    elif tier == "HIGH":
        high_topics = TECH[16:] + GENERAL[:8]      # 24 + 8 = 32
        for frame, ttype in HIGH_FRAMES:
            for topic in high_topics:
                rows.append((frame.format(T=topic), "HIGH", ttype))
    return rows


def _handwritten_rows(tier: str) -> list[tuple[str, str, str]]:
    """The curated, non-templated rows — always kept in full."""
    if tier == "LOW":
        items = LOW_NUMERIC + LOW_HANDWRITTEN + LOW_LONG          # 20+22+10 = 52
    elif tier == "MEDIUM":
        items = MEDIUM_CODING + MEDIUM_HANDWRITTEN                # 40+18  = 58
    else:
        items = HIGH_MATH + HIGH_CODING + HIGH_HANDWRITTEN + HIGH_SHORT  # 20+15+10+10 = 55
    return [(q, tier, t) for q, t in items]


def build_rows() -> list[tuple[str, str, str]]:
    """
    Assemble exactly 200 rows per tier.

    Handwritten rows (numeric, coding, derivations, short-HIGH, long-LOW,
    multi-constraint reasoning) are included in full; frame-expanded rows
    fill the remainder, so the trim never drops curated content.
    """
    return [r[:3] for r in build_rows_with_groups()]


def build_rows_with_groups() -> list[tuple[str, str, str, str]]:
    """
    Like ``build_rows`` but each row carries a 4th element: a group id.

    Group ids exist so downstream training code can keep queries derived
    from the same sentence frame inside a single train/val/test split,
    countering the dataset's template concentration.

    * Frame-expanded rows share ``frame:<template>`` per sentence frame.
    * Handwritten rows each get a unique ``hw:<...>`` group (they are
      individually distinct tasks, not near-duplicates).
    """
    result: list[tuple[str, str, str, str]] = []

    for tier in ("LOW", "MEDIUM", "HIGH"):
        # ---- handwritten (unique group each) ----
        raw_items: list[tuple[str, str, str]] = []
        if tier == "LOW":
            raw_items = LOW_NUMERIC + LOW_HANDWRITTEN + LOW_LONG
        elif tier == "MEDIUM":
            raw_items = MEDIUM_CODING + MEDIUM_HANDWRITTEN
        else:
            raw_items = HIGH_MATH + HIGH_CODING + HIGH_HANDWRITTEN + HIGH_SHORT

        handwritten = [r for r in raw_items if not _too_close(r[0], EXCLUDED_QUERIES)]
        seen: set[str] = set()
        keep: list[tuple[str, str, str]] = []
        for row in handwritten:
            key = " ".join(row[0].lower().split())
            if key not in seen:
                seen.add(key)
                keep.append(row)
        handwritten = keep

        grouped_handwritten = [
            (q, tier, t, f"hw:{tier}:{i}")
            for i, (q, t) in enumerate(handwritten)
        ]

        target = 200
        need = target - len(grouped_handwritten)
        if need < 0:
            raise SystemExit(f"Too many handwritten {tier} rows: {len(grouped_handwritten)}")

        # ---- frame rows with frame group ids ----
        frame_candidates: list[tuple[str, str, str, str]] = []
        if tier == "LOW":
            for frame, ttype in LOW_FACTUAL_FRAMES:
                for topic in TECH[:20]:
                    frame_candidates.append((frame.format(T=topic), "LOW", ttype, f"frame:{frame}"))
            for frame, ttype in LOW_FACTUAL_FRAMES[:3]:
                for topic in GENERAL[:8]:
                    frame_candidates.append((frame.format(T=topic), "LOW", ttype, f"frame:{frame}"))
        elif tier == "MEDIUM":
            for frame, ttype in MEDIUM_FRAMES:
                for topic in TECH[:20]:
                    frame_candidates.append((frame.format(T=topic), "MEDIUM", ttype, f"frame:{frame}"))
        else:
            high_topics = TECH[16:] + GENERAL[:8]
            for frame, ttype in HIGH_FRAMES:
                for topic in high_topics:
                    frame_candidates.append((frame.format(T=topic), "HIGH", ttype, f"frame:{frame}"))

        frames = [
            r for r in frame_candidates
            if not _too_close(r[0], EXCLUDED_QUERIES)
            and " ".join(r[0].lower().split()) not in seen
        ]
        if len(frames) < need:
            raise SystemExit(
                f"Not enough frame rows for {tier}: need {need}, have {len(frames)}"
            )

        result.extend(grouped_handwritten)
        result.extend(frames[:need])

    return result


def query_group_map() -> dict[str, str]:
    """Map normalized query → group id for every generated row."""
    mapping: dict[str, str] = {}
    for query, _tier, _task, group in build_rows_with_groups():
        mapping[" ".join(query.lower().split())] = group
    return mapping


def main() -> None:
    rows = build_rows()

    # Final safety: drop any remaining exact duplicates across classes.
    seen: set[str] = set()
    unique: list[tuple[str, str, str]] = []
    for row in rows:
        key = " ".join(row[0].lower().split())
        if key not in seen:
            seen.add(key)
            unique.append(row)
    rows = unique

    by_class = {"LOW": [], "MEDIUM": [], "HIGH": []}
    for row in rows:
        by_class[row[1]].append(row)
    counts = {k: len(v) for k, v in by_class.items()}
    print(f"Final counts: {counts}")

    total = sum(counts.values())
    if total != 600 or any(v != 200 for v in counts.values()):
        raise SystemExit(
            f"Composition error: expected 200 per class, got {counts}. "
            "Adjust the pools or frames."
        )

    # Round-robin interleave.
    interleaved: list[tuple[str, str, str]] = []
    idx = 0
    while any(idx < len(by_class[t]) for t in ("LOW", "MEDIUM", "HIGH")):
        for tier in ("LOW", "MEDIUM", "HIGH"):
            if idx < len(by_class[tier]):
                interleaved.append(by_class[tier][idx])
        idx += 1

    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    with open(OUTPUT_PATH, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["query", "complexity", "task_type"])
        writer.writerows(interleaved)

    print(f"Wrote {len(interleaved)} rows to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
