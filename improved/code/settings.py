"""Every open choice of the build, one switch each, with its place in the paper.

Paper: Yang, Zyskowski, Yonack and Ma (2026), "How AI agents reshape knowledge work: Autonomy, efficiency, and scope",
arXiv 2606.07489 version 2. Pages are those of that PDF.
"""

# Window of initial queries (Section 6.1, p.15: "between February 27 and May 27, 2026"). Time zone not stated: UTC, both days included.
WINDOW_START = "2026-02-27"
WINDOW_END = "2026-05-27"

# Users sampled among dual-product users (Section 4 p.12; Section 6.1 p.15: "we sample 100,000 users").
N_USERS = 100_000
SEED_USERS = 0

# Up to this many most recent Search initial queries per user (Section 4 p.12; Section 6.1 p.16).
MAX_SEARCH_QUERIES = 100

# "do" tools (Section 4 p.12; Section 6.1 p.15: browser actions, code execution, file writes/creation, drive uploads,
# external connector or API calls). The paper names categories, not tool names: these names are ours.
DO_TOOLS = ("browser_action", "code_execution", "file_write", "drive_upload", "connector_call", "api_call")

# Where the "do" tool must occur. Section 6.1 p.15: "initial queries that invoked at least one execution ('do') tool"
# -> "initial_turn". Section 4 p.12: "we require the Computer session to invoke at least one execution tool" -> "session".
DO_TOOL_SCOPE = "initial_turn"

# Similarity threshold, strictly greater (Section 4 p.12 and footnote 2; Section 6.1 p.16: "cosine similarity > 0.99").
SIM_THRESHOLD = 0.99

# Greedy one-to-one matching (Section 4 p.12). "global_desc": all pairs of a user by similarity, highest first.
# "computer_first": each Computer query in time order takes its best unused Search query.
MATCH_ORDER = "global_desc"

# Pairs sampled from the pool (Section 4 p.12: a random sample of 10,000 pairs, several pairs per user possible).
N_PAIRS = 10_000
SEED_PAIRS = 0

# Computer session time cap, seconds (Section 6.2 p.16: "capped at three hours per session"; footnote 5).
COMPUTER_CAP_SECONDS = 3 * 3600
# Search time is not capped in the paper (Section 6.2 p.16; Figure 4 caption p.17).
SEARCH_CAP_SECONDS = None

# A turn with no response row. Not stated. "zero": the turn adds 0 seconds. "drop_session": the pair is dropped.
MISSING_RESPONSE = "zero"

# Search turn start is server receipt (Section 6.2 p.16: "from query receipt to last token"). Not stated what to do when it is blank:
# True falls back to the user's submission time.
SEARCH_START_FALLBACK = True

# Domain of a pair (Section 6.1 p.16: "labeled by the primary domain of the initial query"): which side's label.
DOMAIN_SIDE = "computer"

# Per-query gap (Section 6.2 p.16, "a per-query runtime gap of 25x"): "ratio_of_means" = (mean time / mean turns) per product.
PER_QUERY_RULE = "ratio_of_means"
