"""Does a context window beat other ways of giving the LLM the same amount of text?

    python examples/context_window_demo.py --st    # pip install plugrag[st]

The handbook's answers often sit a sentence or two after the words the question
matches. ``chars`` is the average text handed to the LLM: compare recall between
configs with a similar value.
"""

import sys

from plugrag import Case, Document, Pipeline, evaluate

HANDBOOK = """
Lost property is collected by the driver at the end of each trip. It is taken to the depot office and logged the same \
evening. Items are kept there for 45 days. After that they are given to charity.

A flat tyre must be reported to the control room before anything else. The driver then moves passengers away from the \
road. A repair van normally arrives within 40 minutes. If it takes longer than two hours, a spare bus is sent.

Drivers on night routes work in pairs. They swap over at the halfway stop. Nobody may drive for more than four and a \
half hours at a stretch. The resting driver uses the bunk behind the rear seats.

Charging starts as soon as a bus is parked in its bay. The bay light turns blue while power is flowing. When it turns \
green the battery has reached 90 percent. Staff should then unplug the cable, because the last part is slow.

Unaccompanied minors are accepted from the age of twelve. A parent has to fill in a form at the counter. The form \
costs nothing. It must be handed over at least one hour before departure.

Heavy rain can close the ghat road. The control room checks the forecast at noon. When the road is closed, buses go \
through Kurnool. This adds about 70 minutes to the trip.

Wheelchair users should call the day before they travel. A ramp is stored under the front steps. Only the driver may \
unfold it. The two seats behind the door are kept free until boarding ends.

Every seat has a call button. It lights a lamp above the driver. The co-driver answers it at the next safe moment. In \
an emergency, passengers should use the red handle near the rear door instead.

Cleaning happens twice a day. The morning round covers floors and windows. The evening round also changes the \
blankets. A bus that fails inspection is held back until the supervisor signs form C7.

Group bookings start at fifteen people. They are handled by a separate desk. The desk replies within one working day. \
Groups pay a quarter of the price up front, and the rest a week before the trip.
""".strip()

CASES = [
    Case("How long is lost property stored?", ["45 days"]),
    Case("How soon does help come after a flat tyre?", ["40 minutes"]),
    Case("When is a replacement bus sent after a flat tyre?", ["spare bus is sent"]),
    Case("On night routes, where does the driver who is off duty sleep?", ["bunk"]),
    Case("What does it mean when the light at the charging bay changes from blue?", ["90 percent"]),
    Case("What is the deadline for the unaccompanied minor paperwork?", ["one hour before"]),
    Case("How much longer is the journey when heavy rain closes the ghat road?", ["70 minutes"]),
    Case("Who is allowed to set up the wheelchair ramp?", ["Only the driver"]),
    Case("There is an emergency. Should I press the call button?", ["red handle"]),
    Case("What has to happen before a bus that was not clean enough can leave?", ["form C7"]),
    Case("What deposit do group bookings pay?", ["quarter of the price"]),
    Case("Which detour is used when the ghat road is shut by rain?", ["Kurnool"]),
]


def chunker(size):
    return {"name": "fixed", "size": size, "overlap": size // 5}


CONFIGS = {
    "small chunks, k=2": {"chunker": chunker(120), "k": 2},
    "small chunks + window 1, k=2": {"chunker": chunker(120), "k": 2, "context": "window"},
    "small chunks, k=5": {"chunker": chunker(120), "k": 5},
    "large chunks, k=2": {"chunker": chunker(300), "k": 2},
    "small chunks + window 1, k=1": {"chunker": chunker(120), "k": 1, "context": "window"},
    "small chunks, k=3": {"chunker": chunker(120), "k": 3},
    "large chunks, k=1": {"chunker": chunker(300), "k": 1},
}

if __name__ == "__main__":
    kwargs = {}
    if "--st" in sys.argv:
        from plugrag import SentenceTransformerEmbedder

        kwargs["embedder"] = SentenceTransformerEmbedder()
    print("| config | recall | chars |\n|---|---|---|")
    for name, cfg in CONFIGS.items():
        rag = Pipeline.from_config(cfg, **kwargs).build([Document(HANDBOOK, "handbook", {"title": "Staff handbook"})])
        chars = [sum(len(h.chunk.text) for h in rag.retrieve(c.question)) for c in CASES]
        print(f"| {name} | {evaluate(rag, CASES)['recall']:.3f} | {sum(chars) / len(chars):.0f} |")
