import argparse
import json
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

from src.data import load_catalog
from src.llm import GPT, LLM_DIR, MAX_CALLS, calls_used
from src.utils import load_json

N_REVIEWS = 5

PROMPTS = {
    "v3": """You are helping build a product search engine. For every product in the user message, write five customer reviews that five different buyers could plausibly post on a shopping site after buying and using the product.

How to write the reviews:
- Write like ordinary shoppers: first person, casual, sometimes imperfect grammar.
- 25 to 60 words each; vary the length.
- Vary ratings and viewpoints: most buyers are satisfied, some are mixed, a few are negative.
- Describe the experience of using it: what it was used for, what worked or did not, size, fit, quality, durability, ease of use, value, or how it compared with expectations, whichever fits the product.
- Each review mentions at least one concrete detail of this specific product the way a buyer would put it, but does not copy marketing text or repeat the full product title.
- The five reviews must differ from each other in content and wording.
- Give every product the same care, from the first to the last.

Output a JSON object that maps every product id to {"reviews": [five review strings]}.""",
    "v4": """You are helping build a product search engine. For every product in the user message, write five customer reviews that five different buyers could plausibly post on a shopping site after buying and using the product.

How to write the reviews:
- Write like ordinary shoppers: first person, casual, sometimes imperfect grammar or small typos.
- Mix lengths like real reviews: for each product, one short review of 10 to 25 words, three reviews of 35 to 60 words, and one longer review of 70 to 110 words.
- Vary ratings and viewpoints: most buyers are satisfied, some are mixed, a few are negative.
- Describe the experience: why they bought it, how they use it, what worked or did not, size, fit, quality, durability, ease of use, value, or how it compared with expectations, whichever fits the product. Real reviews also contain side remarks (delivery, a gift, the old one it replaced, family members using it); include some.
- Most reviews mention a concrete detail of the product in the buyer's own words; some stay vague. Do not copy marketing text and do not repeat the product title.
- The five reviews must differ from each other in content and wording.
- Give every product the same care, from the first to the last.

Output a JSON object that maps every product id to {"reviews": [five review strings]}.""",
    "v5": """You are helping build a product search engine. For every product in the user message, write five customer reviews that five different buyers could plausibly post on a shopping site after buying and using the product.

How to write the reviews:
- Write like ordinary shoppers: first person, casual, sometimes imperfect grammar or small typos.
- Mix lengths like real reviews: for each product, one short review of one or two sentences, three reviews of three to five sentences, and one long review of six to nine sentences.
- Vary ratings and viewpoints: most buyers are satisfied, some are mixed, a few are negative.
- Describe the experience: why they bought it, how they use it, what worked or did not, size, fit, quality, durability, ease of use, value, or how it compared with expectations, whichever fits the product. Real reviews also contain side remarks (delivery, a gift, the old one it replaced, family members using it); include some.
- Most reviews mention a concrete detail of the product in the buyer's own words; some stay vague. Do not copy marketing text and do not repeat the product title.
- The five reviews must differ from each other in content and wording.
- Give every product the same care, from the first to the last.

Output a JSON object that maps every product id to {"reviews": [five review strings]}.""",
}


def clip(text, n):
    text = " ".join(text.split())
    return text if len(text) <= n else text[:n].rsplit(" ", 1)[0] + " ..."


def product_block(it):
    lines = [f"id: {it['item_id']}", f"title: {clip(it['title'], 300)}"]
    for field, n in (("store", 100), ("features", 800), ("description", 500)):
        if it[field]:
            lines.append(f"{field}: {clip(it[field], n)}")
    return "\n".join(lines)


def schema(ids):
    product = {"type": "object", "properties": {"reviews": {"type": "array", "items": {"type": "string"}}},
               "required": ["reviews"], "additionalProperties": False}
    return {"type": "json_schema", "json_schema": {"name": "product_reviews", "strict": True, "schema": {
        "type": "object", "properties": {i: product for i in ids}, "required": ids, "additionalProperties": False}}}


def parse(content, ids):
    try:
        data = json.loads(content)
    except json.JSONDecodeError:
        data, dec = {}, json.JSONDecoder()
        for i in ids:
            k = content.find(f'"{i}":')
            try:
                data[i] = dec.raw_decode(content, content.index("{", k))[0] if k >= 0 else None
            except ValueError:
                pass
    out = {}
    for pos, i in enumerate(ids):
        reviews = data.get(i, {}).get("reviews") if isinstance(data.get(i), dict) else None
        if isinstance(reviews, list) and len(reviews) == N_REVIEWS and all(isinstance(r, str) and r.strip() for r in reviews):
            out[i] = {"reviews": [r.strip() for r in reviews], "pos": pos}
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["val", "unseen", "all"], required=True)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--per-call", type=int, default=36)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-calls", type=int, required=True)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--prompt", choices=["v3", "v4", "v5"], default="v4")
    parser.add_argument("--out", default="synth_v4.jsonl")
    args = parser.parse_args()

    catalog = {it["item_id"]: it for it in load_catalog()}
    targets = load_json(LLM_DIR / "targets.json")
    order = targets["val"] + targets["unseen"] if args.split == "all" else targets[args.split]
    out_path = LLM_DIR / args.out
    done = set()
    if out_path.exists():
        done = {json.loads(l)["item_id"] for l in open(out_path, encoding="utf-8")}
    todo = [i for i in order if i not in done]
    if args.limit:
        todo = todo[: args.limit]
    batches = [todo[s : s + args.per_call] for s in range(0, len(todo), args.per_call)]
    room = min(args.max_calls, MAX_CALLS - calls_used())
    print(f"done {len(done)}, todo {len(todo)}, batches {len(batches)}, calls used {calls_used()}, room {room}", flush=True)
    batches = batches[:room]

    gpt = GPT(max_calls=args.max_calls)
    write_lock = threading.Lock()

    def run(ids):
        user = f"Products ({len(ids)}):\n\n" + "\n\n".join(product_block(catalog[i]) for i in ids)
        call, content, finish = gpt.chat(PROMPTS[args.prompt], user, tag=f"synth:{args.split}:{args.prompt}", temperature=args.temperature,
                                         seed=42, max_completion_tokens=16000, response_format=schema(ids))
        got = parse(content or "", ids)
        with write_lock, open(out_path, "a", encoding="utf-8") as f:
            for i, v in got.items():
                f.write(json.dumps({"item_id": i, "call": call, "prompt": args.prompt, **v}, ensure_ascii=False) + "\n")
        return call, len(got), len(ids), finish

    ok = 0
    with ThreadPoolExecutor(args.workers) as pool:
        futures = [pool.submit(run, b) for b in batches]
        for fut in as_completed(futures):
            try:
                call, n, m, finish = fut.result()
                ok += n
                print(f"call {call}: {n}/{m} items, finish={finish}", flush=True)
            except Exception as e:
                print(f"failed: {type(e).__name__}: {str(e)[:300]}", flush=True)
    print(f"items written {ok}, calls used {calls_used()}/{MAX_CALLS}", flush=True)
