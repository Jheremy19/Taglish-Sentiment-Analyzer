"""Synthetic sample dataset so the app opens with something to explore."""
from __future__ import annotations

import random
from datetime import datetime, timedelta, timezone

PEOPLE = {
    "A": (150, (.58, .26, .16), ["economy", "education", "jobs", "infrastructure", "healthcare"]),
    "B": (110, (.25, .27, .48), ["corruption", "controversy", "budget", "inflation", "resignation"]),
    "C": (90, (.22, .61, .17), ["campaign", "debate", "policy", "senate", "governance"]),
    "D": (70, (.54, .30, .16), ["transportation", "housing", "employment", "transparency"]),
    "E": (60, (.62, .24, .14), ["healthcare", "disaster response", "youth"]),
    "F": (50, (.25, .55, .20), ["foreign policy", "trade", "education"]),
}
TPL = {
    "pos": ["Solid ang plano ni {c} sa {t}, sana ma-implement agad", "Maayos ang trabaho ni {c} pagdating sa {t}, salamat po",
            "Great job {c} on {t}, finally may nagawa", "Proud ako kay {c}, malinaw ang plano sa {t}",
            "{c} deserves our support, magaling sa {t}", "Ang galing ng sagot ni {c} tungkol sa {t} 👏",
            "Finally, may totoong plano si {c} para sa {t}"],
    "neg": ["Same promises lang si {c}, wala namang concrete plan sa {t}", "Ang daming isyu ni {c} sa {t}, kailan ba sasagot?",
            "Palpak ang {t} under {c}, nakakahiya", "Puro salita lang si {c}, hirap pa rin ang {t} 😡",
            "{c} is a failure on {t}, bulok ang sistema", "Hindi ramdam ang pagbabago ni {c} sa {t}",
            "Worst ang handling ni {c} sa {t}"],
    "neu": ["Mag-uusap daw si {c} tungkol sa {t} bukas", "{c} will join the debate on {t} tonight",
            "Ano ba ang stand ni {c} sa {t}?", "Balita: {c} naglabas ng statement ukol sa {t}",
            "Schedule ng {c} sa hearing about {t}", "Nasaan na ang update ni {c} sa {t}?",
            "Panoorin natin ang sagot ni {c} sa {t}"],
}
GENERIC = ["Grabe ang traffic ngayon sa EDSA", "Election season na naman, mga kabayan", "Please vote wisely this year",
           "May pasok ba bukas?", "Ang init ng panahon, ingat po lahat", "Registration for voters ends soon",
           "Kumusta na ang lahat? Balik-trabaho na naman", "Reminder: bring valid ID on election day"]
JUNK = ["https://t.co/Xa91kP", "[image]", "😂😂😂", "<Media omitted>", "👍", "12345", "[video]",
        "https://t.co/zz82Lm 🔥", "[sticker]", "🙏🙏"]

DEFAULT_CANDIDATES = "\n".join(
    f"Candidate {k} | @candidate{k}, #Team{k} | Full name / party affiliation" for k in "ABCDEF"
)


def sample_rows(seed: int = 2026) -> list[dict]:
    r = random.Random(seed)
    t0 = datetime(2026, 7, 1, tzinfo=timezone.utc)
    span = int((datetime(2026, 8, 31, 23, 59, tzinfo=timezone.utc) - t0).total_seconds())
    when = lambda: t0 + timedelta(seconds=r.randrange(span))  # noqa: E731
    out = []
    for key, (volume, (p_pos, p_neu, _), topics) in PEOPLE.items():
        for _ in range(volume):
            u = r.random()
            s = "pos" if u < p_pos else "neu" if u < p_pos + p_neu else "neg"
            who = (f"@candidate{key}" if r.random() < .5 else f"#Team{key}") if r.random() < .2 else f"Candidate {key}"
            text = r.choice(TPL[s]).replace("{c}", who).replace("{t}", r.choice(topics))
            if r.random() < .12:
                text += f" https://t.co/{r.randrange(10**6):x}"
            out.append({"text": text, "date": when(), "p1": None, "p2": None})
    for _ in range(20):
        a, b = r.sample("ABCDEF", 2)
        out.append({"text": f"Mas gusto ko si Candidate {a} kaysa kay Candidate {b} sa {r.choice(PEOPLE[a][2])}",
                    "date": when(), "p1": None, "p2": None})
    out += [{"text": r.choice(GENERIC), "date": when(), "p1": None, "p2": None} for _ in range(40)]
    out += [{"text": r.choice(JUNK), "date": when(), "p1": None, "p2": None} for _ in range(30)]
    return out
