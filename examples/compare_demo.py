"""Compare retrieval techniques on a tiny corpus.

    python examples/compare_demo.py            # offline hashing embedder
    python examples/compare_demo.py --st       # sentence-transformers (pip install plugrag[st])
"""

import sys

from plugrag import Case, Document, Pipeline, compare, format_table

DOCS = [
    Document("Tickets can be cancelled up to 6 hours before departure. Cancellation fees are 10% of the fare "
             "if cancelled more than 24 hours ahead, and 25% otherwise.", "cancellation",
             {"title": "Cancellation policy"}),
    Document("Refunds for cancelled tickets reach the original payment method within 5 to 7 working days.",
             "refunds", {"title": "Refund timeline"}),
    Document("Each passenger may carry one bag up to 15 kg in the luggage hold and one small bag on board.",
             "luggage", {"title": "Luggage rules"}),
    Document("All buses are electric. A full charge takes about 2 hours at depot fast chargers and gives "
             "a range of roughly 350 km.", "fleet", {"title": "Electric fleet"}),
    Document("Error code E1234 on the dashboard means the battery temperature sensor is disconnected. "
             "Stop the bus and call depot maintenance.", "e1234", {"title": "Driver manual: dashboard errors"}),
    Document("Pets are not allowed on board, except certified assistance animals.", "pets", {"title": "Pet policy"}),
]

CASES = [
    Case("How long until I get my money back?", relevant=["refunds"]),
    Case("What does E1234 mean?", relevant=["e1234"]),
    Case("How much do I pay if I cancel the day before?", relevant=["cancellation"]),
    Case("How far can the buses go on one charge?", relevant=["fleet"]),
    Case("Can I bring my dog?", relevant=["pets"]),
    Case("What is the baggage allowance?", relevant=["luggage"]),
]

CONFIGS = {
    "dense": {"retriever": "dense", "k": 3},
    "bm25": {"retriever": "bm25", "k": 3},
    "fusion": {"retriever": "fusion", "k": 3},
    "fusion+headers": {"retriever": "fusion", "chunker": "contextual_headers", "k": 3},
}

if __name__ == "__main__":
    kwargs = {}
    if "--st" in sys.argv:
        from plugrag import SentenceTransformerEmbedder

        kwargs["embedder"] = SentenceTransformerEmbedder()
    results = compare(CONFIGS, CASES, setup=lambda p: p.build(DOCS), **kwargs)
    print(format_table(results))
    rag = Pipeline.from_config({"retriever": "fusion", "verifier": "reliable"}, **kwargs).build(DOCS)
    ans = rag.ask("What does error code E1234 mean?")
    print("\nQ: What does error code E1234 mean?\nA:", ans.text, "| supported:", ans.supported)
