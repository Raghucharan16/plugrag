"""Compare the query transformations on single-topic, vague and multi-part questions.

    python examples/query_transforms_demo.py --model llama3.1 --base-url http://localhost:11434/v1

Needs ``pip install plugrag[st]`` and any OpenAI-compatible LLM. The offline
stand-in LLM cannot rewrite questions, so it would show no difference.
"""

import argparse

from plugrag import Case, Document, OpenAICompatibleLLM, SentenceTransformerEmbedder, compare, format_table

TEXTS = {
    "cancel": "Tickets can be cancelled up to 6 hours before departure. The fee is 10% of the fare more than "
              "24 hours ahead and 25% after that.",
    "refund": "Refunds for cancelled tickets reach the original payment method within 5 to 7 working days.",
    "delay": "If a bus leaves more than 2 hours late, passengers may claim half of the fare as compensation.",
    "reschedule": "A booking can be moved to another date once, free of charge, up to 12 hours before departure.",
    "luggage": "Each passenger may carry one bag up to 15 kg in the hold and one small bag on board.",
    "extra_bag": "Additional bags cost 100 rupees each and are accepted only if there is space in the hold.",
    "pets": "Animals are not allowed on board, except certified assistance animals.",
    "food": "Water is free on every trip. Meals are not served, but overnight buses stop once for dinner.",
    "wifi": "All buses have free wifi and a USB charging port at every seat.",
    "range": "The electric buses travel roughly 350 km on a full charge.",
    "charging": "A full charge takes about 2 hours at the fast chargers installed in each depot.",
    "child": "Children under 5 travel free on a parent's lap. Children aged 5 to 12 pay half of the fare.",
    "id": "A government photo ID must be shown when boarding. A photo of the ID on a phone is accepted.",
    "track": "A live tracking link is sent by SMS 30 minutes before departure.",
}

CASES = [
    Case("How long until I get my money back?", ["refund"]),
    Case("Can I bring my dog?", ["pets"]),
    Case("Is there internet on the bus?", ["wifi"]),
    Case("What do I need with me to board?", ["id"]),
    Case("What does it cost to cancel, and when does the money arrive?", ["cancel", "refund"]),
    Case("How far can the bus go and how long does it take to recharge?", ["range", "charging"]),
    Case("I have two suitcases and a 4 year old. What will that cost me?", ["luggage", "extra_bag", "child"]),
    Case("Will I get dinner, and how do I know where my bus is?", ["food", "track"]),
    Case("My bus is 3 hours late. Can I claim money or move my trip to tomorrow?", ["delay", "reschedule"]),
]

CONFIGS = {
    "baseline": {},
    "rewrite": {"query": "rewrite"},
    "rewrite+original": {"query": {"name": "rewrite", "keep_original": True}},
    "step_back": {"query": "step_back"},
    "decompose (max)": {"query": "decompose"},
    "decompose (rrf)": {"query": "decompose", "merge": "rrf"},
    "decompose (interleave)": {"query": "decompose", "merge": "interleave"},
}


class CachedLLM:
    """Same prompt, same reply: configs that share a transform share its output."""

    def __init__(self, llm):
        self.llm = llm
        self.replies = {}

    def complete(self, prompt):
        if prompt not in self.replies:
            self.replies[prompt] = self.llm.complete(prompt)
        return self.replies[prompt]


def run(llm, embedder, k=3):
    docs = [Document(text, id, {"title": id}) for id, text in TEXTS.items()]
    configs = {name: {"k": k, **cfg} for name, cfg in CONFIGS.items()}
    return compare(configs, CASES, setup=lambda p: p.build(docs), llm=CachedLLM(llm), embedder=embedder)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--base-url", default="https://api.openai.com/v1")
    args = ap.parse_args()
    print(format_table(run(OpenAICompatibleLLM(args.model, base_url=args.base_url), SentenceTransformerEmbedder())))
