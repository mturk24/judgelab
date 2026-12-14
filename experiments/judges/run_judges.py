"""Re-judge MT-Bench's human-labeled pairs with current LLM judges, in both
display orders, using the MT-Bench paper's pairwise prompts (Zheng et al. 2023).

Raw outputs are appended to data/judges/raw/<judge>.jsonl (gitignored), one
line per (item, order); reruns skip finished calls, so the script is resumable.

uv run --group experiments python experiments/judges/run_judges.py --sample 200 --judges gpt-6-luna
uv run --group experiments python experiments/judges/run_judges.py --judges all          # full set
uv run --group experiments python experiments/judges/run_judges.py --estimate            # cost only
"""

from __future__ import annotations

import argparse
import asyncio
import glob
import json
import os
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

KEY = ["question_id", "model_a", "model_b", "turn"]
RAW = Path("data/judges/raw")
EFFORT = "medium"  # same nominal reasoning effort for every judge

# USD per 1M tokens (input, output), standard tier, checked 2026-12-13.
JUDGES = {
    "gpt-6.3-astra": ("openai", 8.00, 40.00),
    "gpt-6.2-sol": ("openai", 2.00, 10.00),
    "gpt-6.1-terra": ("openai", 1.00, 5.00),
    "gpt-6-luna": ("openai", 0.10, 0.50),
    "claude-opus-5-5": ("anthropic", 4.00, 20.00),
    "claude-sonnet-5-5": ("anthropic", 2.00, 10.00),
    "claude-haiku-5-5": ("anthropic", 0.10, 0.50),
}

_COMMON = (
    "Your evaluation should consider factors such as the helpfulness, relevance, accuracy, depth, "
    "creativity, and level of detail of their responses. {focus}Begin your evaluation by comparing the "
    "{what} and provide a short explanation. Avoid any position biases and ensure that the order in "
    "which the responses were presented does not influence your decision. Do not allow the length of "
    "the responses to influence your evaluation. Do not favor certain names of the assistants. Be as "
    "objective as possible. After providing your explanation, output your final verdict by strictly "
    'following this format: "[[A]]" if assistant A is better, "[[B]]" if assistant B is better, and '
    '"[[C]]" for a tie.'
)
SYSTEM_T1 = (
    "Please act as an impartial judge and evaluate the quality of the responses provided by two AI "
    "assistants to the user question displayed below. You should choose the assistant that follows the "
    "user's instructions and answers the user's question better. "
    + _COMMON.format(focus="", what="two responses")
)
SYSTEM_T2 = (
    "Please act as an impartial judge and evaluate the quality of the responses provided by two AI "
    "assistants to the user questions. You should choose the assistant that follows the user's "
    "instructions and answers the user's questions better. "
    + _COMMON.format(
        focus="You should focus on who provides a better answer to the second user question. ",
        what="responses of the two assistants",
    )
)


def load_items() -> pd.DataFrame:
    path = glob.glob("data/mt_bench/data/human-*.parquet")
    if not path:
        from huggingface_hub import snapshot_download

        snapshot_download("lmsys/mt_bench_human_judgments", repo_type="dataset", local_dir="data/mt_bench")
        path = glob.glob("data/mt_bench/data/human-*.parquet")
    h = pd.read_parquet(path[0])
    items = h.groupby(KEY, as_index=False).agg(
        conversation_a=("conversation_a", "first"),
        conversation_b=("conversation_b", "first"),
        n_human=("judge", "size"),
    )
    items["item_id"] = items[KEY].astype(str).agg("|".join, axis=1)
    return items


def render(conv_a, conv_b, turn: int) -> tuple[str, str]:
    """Prompt with conv_a shown as Assistant A and conv_b as Assistant B."""
    if turn == 1:
        user = (
            f"[User Question]\n{conv_a[0]['content']}\n\n"
            f"[The Start of Assistant A's Answer]\n{conv_a[1]['content']}\n[The End of Assistant A's Answer]\n\n"
            f"[The Start of Assistant B's Answer]\n{conv_b[1]['content']}\n[The End of Assistant B's Answer]"
        )
        return SYSTEM_T1, user

    def block(conv, name):
        return (
            f"<|The Start of Assistant {name}'s Conversation with User|>\n\n"
            f"### User:\n{conv[0]['content']}\n\n### Assistant {name}:\n{conv[1]['content']}\n\n"
            f"### User:\n{conv[2]['content']}\n\n### Assistant {name}:\n{conv[3]['content']}\n\n"
            f"<|The End of Assistant {name}'s Conversation with User|>"
        )

    return SYSTEM_T2, block(conv_a, "A") + "\n\n\n" + block(conv_b, "B")


def parse_verdict(text: str) -> str | None:
    found = re.findall(r"\[\[([ABC])\]\]", text or "")
    return found[-1] if found else None


def to_canonical(verdict: str | None, order: str) -> str | None:
    """Map the shown-slot verdict back to MT-Bench's model_a/model_b/tie."""
    if verdict is None:
        return None
    if verdict == "C":
        return "tie"
    first_is_a = order == "ab"
    return "model_a" if (verdict == "A") == first_is_a else "model_b"


async def call_openai(client, model, system, user):
    r = await client.responses.create(
        model=model, instructions=system, input=user, reasoning={"effort": EFFORT}, max_output_tokens=16000
    )
    det = getattr(r.usage, "output_tokens_details", None)
    return {
        "text": r.output_text,
        "input_tokens": r.usage.input_tokens,
        "output_tokens": r.usage.output_tokens,
        "reasoning_tokens": getattr(det, "reasoning_tokens", None),
        "stop": r.status,
    }


async def call_anthropic(client, model, system, user):
    # No refusal fallbacks: a judge benchmark must record which model answered.
    r = await client.messages.create(
        model=model,
        max_tokens=16000,
        system=system,
        output_config={"effort": EFFORT},
        messages=[{"role": "user", "content": user}],
    )
    text = "".join(b.text for b in r.content if b.type == "text")
    return {
        "text": text,
        "input_tokens": r.usage.input_tokens,
        "output_tokens": r.usage.output_tokens,
        "reasoning_tokens": None,
        "stop": r.stop_reason,
    }


async def run_judge(judge: str, items: pd.DataFrame, concurrency: int) -> None:
    provider = JUDGES[judge][0]
    if provider == "openai":
        from openai import AsyncOpenAI

        client = AsyncOpenAI(base_url=os.environ.get("OPENAI_BASE_URL", "https://us.api.openai.com/v1"), max_retries=6)
        call = call_openai
    else:
        import anthropic

        client = anthropic.AsyncAnthropic(max_retries=6)
        call = call_anthropic

    RAW.mkdir(parents=True, exist_ok=True)
    out = RAW / f"{judge}.jsonl"
    done = set()
    if out.exists():
        for line in out.read_text().splitlines():
            rec = json.loads(line)
            if rec.get("error") is None:
                done.add((rec["item_id"], rec["order"]))

    todo = [(r, o) for r in items.itertuples() for o in ("ab", "ba") if (r.item_id, o) not in done]
    print(f"{judge}: {len(done)} done, {len(todo)} to run", flush=True)
    sem = asyncio.Semaphore(concurrency)
    lock = asyncio.Lock()
    t0, n_ok, n_err = time.time(), 0, 0

    async def one(row, order):
        nonlocal n_ok, n_err
        ca, cb = (row.conversation_a, row.conversation_b) if order == "ab" else (row.conversation_b, row.conversation_a)
        system, user = render(ca, cb, row.turn)
        rec = {"judge": judge, "item_id": row.item_id, "order": order, "effort": EFFORT}
        async with sem:
            try:
                res = await call(client, judge, system, user)
                verdict = parse_verdict(res["text"])
                rec.update(res, verdict=verdict, label=to_canonical(verdict, order), error=None)
                n_ok += 1
            except Exception as e:  # recorded and retried on the next run
                rec.update(error=f"{type(e).__name__}: {str(e)[:300]}")
                n_err += 1
        async with lock:
            with out.open("a") as f:
                f.write(json.dumps(rec) + "\n")
            if (n_ok + n_err) % 200 == 0:
                print(f"  {judge}: {n_ok + n_err}/{len(todo)} ({n_err} errors, {time.time() - t0:.0f}s)", flush=True)

    await asyncio.gather(*(one(r, o) for r, o in todo))
    print(f"{judge}: finished {n_ok} ok, {n_err} errors in {time.time() - t0:.0f}s", flush=True)


def cost_table(items_full: int) -> pd.DataFrame:
    """Measured cost so far, and projected cost for the full run (2 orders/item)."""
    rows = []
    for judge, (_, pin, pout) in JUDGES.items():
        f = RAW / f"{judge}.jsonl"
        if not f.exists():
            continue
        d = pd.DataFrame([json.loads(x) for x in f.read_text().splitlines()])
        d = d[d["error"].isna()].drop_duplicates(["item_id", "order"], keep="last")
        if d.empty:
            continue
        per_call = (d["input_tokens"].mean() * pin + d["output_tokens"].mean() * pout) / 1e6
        rows.append({
            "judge": judge,
            "calls": len(d),
            "mean_in_tok": round(d["input_tokens"].mean()),
            "mean_out_tok": round(d["output_tokens"].mean()),
            "spent_usd": round(per_call * len(d), 2),
            "full_run_usd": round(per_call * 2 * items_full, 2),
            "unparsed": int(d["verdict"].isna().sum()),
        })
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--judges", default="all", help="comma-separated, or 'all', 'openai', 'anthropic'")
    ap.add_argument("--sample", type=int, default=0, help="random sample of items with >=2 human labels (0 = all)")
    ap.add_argument("--concurrency", type=int, default=24)
    ap.add_argument("--estimate", action="store_true", help="print cost table and exit")
    args = ap.parse_args()

    items = load_items()
    if args.estimate:
        print(cost_table(len(items)).to_string(index=False))
        return
    if args.sample:
        multi = items[items["n_human"] >= 2]
        items = multi.sample(n=args.sample, random_state=np.random.default_rng(0).integers(1 << 31))
    if args.judges in ("all", "openai", "anthropic"):
        judges = [j for j, v in JUDGES.items() if args.judges == "all" or v[0] == args.judges]
    else:
        judges = args.judges.split(",")

    async def go():
        await asyncio.gather(*(run_judge(j, items, args.concurrency) for j in judges))

    asyncio.run(go())
    print(cost_table(len(load_items())).to_string(index=False))


if __name__ == "__main__":
    main()
