"""
Benchmark suite for StupidSimpleRAG.

Each test case is a (query, expected_animal) pair derived directly from facts
in the corpus markdown files.  A retrieval is considered a hit if at least one
of the top-k chunks contains a keyword that uniquely identifies the expected
animal (the "anchor" strings defined per animal below).

Metrics reported
----------------
- Hit@1   – correct animal appeared in the top-1 result
- Hit@3   – correct animal appeared in any of the top-3 results
- Hit@5   – correct animal appeared in any of the top-5 results
- MRR     – Mean Reciprocal Rank (position of first correct hit across queries)
- Per-animal breakdown of Hit@3
"""

import os
import sys
import textwrap
from dataclasses import dataclass, field
from typing import Optional

# Allow running directly from the src/ directory or from the project root
sys.path.insert(0, os.path.join(os.path.dirname(__file__)))

from stupid_simple_rag import StupidSimpleRAG

# ---------------------------------------------------------------------------
# Anchor strings
# A retrieved chunk is considered correct for animal X if it contains at least
# one of these substrings (case-insensitive).  Chosen to be unique to each
# animal in this corpus.
# ---------------------------------------------------------------------------

ANCHORS: dict[str, list[str]] = {
    "axolotl":       ["axolotl", "ambystoma mexicanum", "xochimilco", "neoteny", "paedomorphosis"],
    "electric_eel":  ["electric eel", "electrophorus", "gymnotiformes", "electrocyte", "sachs' organ", "hunter's organ"],
    "mantis_shrimp": ["mantis shrimp", "stomatopoda", "odontodactylus", "dactyl club", "hydroxyapatite"],
    "narwhal":       ["narwhal", "monodon monoceros", "tusk", "sassats", "muktuk", "davis strait"],
    "okapi":         ["okapi", "okapia johnstoni", "ituri", "giraffidae", "ossicones"],
    "pangolin":      ["pangolin", "pholidota", "manis", "phataginus", "smutsia"],
    "platypus":      ["platypus", "ornithorhynchus", "monotreme", "puggle", "electroreceptor"],
    "snow_leopard":  ["snow leopard", "panthera uncia", "bharal", "chuff", "gslep"],
    "tardigrade":    ["tardigrade", "tardigrada", "cryptobiosis", "tun", "trehalose", "tdp"],
    "wolverine":     ["wolverine", "gulo gulo", "mustelidae", "carcajou", "skunk bear"],
}


@dataclass
class TestCase:
    query: str
    animal: str          # key into ANCHORS
    difficulty: str      # "easy" | "medium" | "hard"
    note: str = ""       # short description of what the query tests


# ---------------------------------------------------------------------------
# Test cases  (60 total: 6 per animal)
# Difficulty guide:
#   easy   – query contains a near-verbatim key term from the document
#   medium – query paraphrases a concept or uses a synonym
#   hard   – query describes a fact without using any obvious keyword
# ---------------------------------------------------------------------------

TEST_CASES: list[TestCase] = [
    # ── Axolotl ─────────────────────────────────────────────────────────────
    TestCase("What is neoteny in amphibians?",
             "axolotl", "easy", "core defining trait"),
    TestCase("Which amphibian can regenerate its heart and limbs?",
             "axolotl", "easy", "regeneration headline fact"),
    TestCase("What animal is endemic to Xochimilco?",
             "axolotl", "easy", "geographic anchor"),
    TestCase("How can metamorphosis be artificially triggered in a permanently larval salamander?",
             "axolotl", "medium", "thyroxine induction paraphrase"),
    TestCase("Which critically endangered amphibian is paradoxically abundant in captivity?",
             "axolotl", "medium", "conservation paradox"),
    TestCase("What animal went from 6000 individuals per square kilometre to fewer than 36 in 16 years?",
             "axolotl", "hard", "population density numbers, no name"),

    # ── Electric Eel ────────────────────────────────────────────────────────
    TestCase("What animal produces the highest bioelectrical voltage of any known creature?",
             "electric_eel", "easy", "record-holder fact"),
    TestCase("How do electric eels hunt using cavitation and remote muscle activation?",
             "electric_eel", "easy", "hunting mechanics"),
    TestCase("What is Electrophorus voltai?",
             "electric_eel", "easy", "species name query"),
    TestCase("Which freshwater fish must surface for air or it will drown?",
             "electric_eel", "medium", "obligate air-breather paraphrase"),
    TestCase("What South American animal has 80 percent of its body occupied by specialised organs?",
             "electric_eel", "medium", "body composition fact"),
    TestCase("Which animal described by Alexander von Humboldt sparked early comparisons with lightning?",
             "electric_eel", "hard", "historical/cultural fact, no species name"),

    # ── Mantis Shrimp ───────────────────────────────────────────────────────
    TestCase("How many types of photoreceptors do mantis shrimps have?",
             "mantis_shrimp", "easy", "visual system numbers"),
    TestCase("What crustacean can strike at 23 metres per second?",
             "mantis_shrimp", "easy", "strike speed fact"),
    TestCase("What is the difference between smasher and spearer mantis shrimp?",
             "mantis_shrimp", "easy", "taxonomy of strike types"),
    TestCase("Which animal inspired new composite materials and impact-resistant armour design?",
             "mantis_shrimp", "medium", "materials science application"),
    TestCase("What marine crustacean can detect circular polarised light?",
             "mantis_shrimp", "medium", "unique visual capability"),
    TestCase("What small coastal animal can shatter aquarium glass with its appendages?",
             "mantis_shrimp", "hard", "strike consequence, no animal name"),

    # ── Narwhal ─────────────────────────────────────────────────────────────
    TestCase("What is the narwhal tusk made of and what does it sense?",
             "narwhal", "easy", "tusk structure and function"),
    TestCase("Which whale lacks a dorsal fin and dives deeper than 1500 metres?",
             "narwhal", "easy", "morphology + dive depth"),
    TestCase("What is muktuk?",
             "narwhal", "easy", "Inuit cultural term"),
    TestCase("Which Arctic whale spirals its tooth in a left-handed helix?",
             "narwhal", "medium", "tusk helix direction"),
    TestCase("What phenomenon is called a sassat?",
             "narwhal", "medium", "unique terminology"),
    TestCase("What animal was once sold in medieval Europe for more than its weight in gold as a unicorn horn?",
             "narwhal", "hard", "historical trade fact, no name"),

    # ── Okapi ───────────────────────────────────────────────────────────────
    TestCase("What is the closest living relative of the giraffe?",
             "okapi", "easy", "taxonomic relationship"),
    TestCase("Which forest animal uses infrasound to communicate?",
             "okapi", "easy", "communication method"),
    TestCase("What are ossicones?",
             "okapi", "easy", "anatomical term"),
    TestCase("Which large mammal was unknown to Western science until 1901?",
             "okapi", "medium", "historical discovery"),
    TestCase("What endangered animal lives in the Ituri Forest and can clean its own eyes with its tongue?",
             "okapi", "medium", "grooming behaviour + habitat"),
    TestCase("What animal has a 14 to 15 month gestation but whose calf can stand within 30 minutes of birth?",
             "okapi", "hard", "gestation + precocial fact, no name"),

    # ── Pangolin ────────────────────────────────────────────────────────────
    TestCase("Which mammal is covered in keratin scales?",
             "pangolin", "easy", "defining physical trait"),
    TestCase("What is the most trafficked mammal on Earth?",
             "pangolin", "easy", "trafficking headline"),
    TestCase("How does a pangolin eat without any teeth?",
             "pangolin", "easy", "feeding mechanism"),
    TestCase("What mammal has a tongue that originates in its chest cavity and coils near its pelvis?",
             "pangolin", "medium", "tongue anatomy detail"),
    TestCase("Which animal can consume 70 million insects per year?",
             "pangolin", "medium", "consumption rate"),
    TestCase("What animal defends itself by curling into a ball that can cut the snout of a lion?",
             "pangolin", "hard", "defense mechanism consequence, no name"),

    # ── Platypus ────────────────────────────────────────────────────────────
    TestCase("What is a monotreme?",
             "platypus", "easy", "taxonomic definition"),
    TestCase("How does a platypus find prey underwater with its eyes closed?",
             "platypus", "easy", "electroreception foraging"),
    TestCase("What are platypus young called?",
             "platypus", "easy", "offspring terminology"),
    TestCase("Which mammal uses a venomous ankle spur primarily in male competition rather than defence?",
             "platypus", "medium", "venom function paraphrase"),
    TestCase("What Australian mammal nurses through skin patches because it has no nipples?",
             "platypus", "medium", "nursing method"),
    TestCase("What egg-laying mammal was assumed to be a taxidermy hoax when first described in 1799?",
             "platypus", "hard", "historical reception, no name"),

    # ── Snow Leopard ────────────────────────────────────────────────────────
    TestCase("Why is the snow leopard called the ghost of the mountains?",
             "snow_leopard", "easy", "nickname origin"),
    TestCase("Can snow leopards roar?",
             "snow_leopard", "easy", "vocalisation fact"),
    TestCase("What is the Global Snow Leopard and Ecosystem Protection Program?",
             "snow_leopard", "easy", "conservation programme name"),
    TestCase("Which big cat can leap 15 metres horizontally but is unable to roar?",
             "snow_leopard", "medium", "combined physical capability facts"),
    TestCase("What predator uses livestock compensation schemes to reduce retaliatory killings?",
             "snow_leopard", "medium", "conservation method paraphrase"),
    TestCase("Which vulnerable felid has fewer than 10000 mature individuals and wraps its tail around itself to stay warm?",
             "snow_leopard", "hard", "population number + thermoregulation behaviour"),

    # ── Tardigrade ──────────────────────────────────────────────────────────
    TestCase("What is cryptobiosis?",
             "tardigrade", "easy", "core survival mechanism"),
    TestCase("What microscopic animal survived exposure to outer space?",
             "tardigrade", "easy", "space survival headline"),
    TestCase("What is a tun in the context of tardigrades?",
             "tardigrade", "easy", "desiccated form terminology"),
    TestCase("What sugar do tardigrades use to protect their cells when drying out?",
             "tardigrade", "medium", "trehalose mechanism"),
    TestCase("Which animal can survive radiation doses of 570000 rads?",
             "tardigrade", "medium", "radiation tolerance numbers"),
    TestCase("What microscopic animal was accidentally carried to the Moon on a crashed Israeli spacecraft in 2019?",
             "tardigrade", "hard", "Beresheet mission fact, no phylum name"),

    # ── Wolverine ───────────────────────────────────────────────────────────
    TestCase("What is the largest member of the weasel family?",
             "wolverine", "easy", "taxonomic size fact"),
    TestCase("What is delayed implantation in wolverines?",
             "wolverine", "easy", "reproductive strategy term"),
    TestCase("Why is the wolverine also called skunk bear?",
             "wolverine", "easy", "nickname origin"),
    TestCase("Which carnivore has one of the largest home ranges relative to its body size?",
             "wolverine", "medium", "home range relative size"),
    TestCase("What animal requires persistent spring snowpack for denning and is threatened by climate change?",
             "wolverine", "medium", "climate threat + denning dependency"),
    TestCase("Which 25 kg animal has been documented killing moose and is listed as a candidate under the US Endangered Species Act?",
             "wolverine", "hard", "weight + prey + legal status, no common name"),
]


# ---------------------------------------------------------------------------
# Evaluation helpers
# ---------------------------------------------------------------------------

def _is_hit(chunk_text: str, animal: str) -> bool:
    """Return True if chunk_text contains any anchor for the given animal."""
    text_lower = chunk_text.lower()
    return any(anchor in text_lower for anchor in ANCHORS[animal])


def reciprocal_rank(chunks: list[str], animal: str) -> float:
    for rank, chunk in enumerate(chunks, start=1):
        if _is_hit(chunk, animal):
            return 1.0 / rank
    return 0.0


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

def run_benchmark(corpus_folder: str = "corpus", k: int = 5) -> None:
    print("=" * 70)
    print("  StupidSimpleRAG — Comprehensive Benchmark")
    print("=" * 70)

    # ── Setup ──
    rag = StupidSimpleRAG()
    if len(rag.documents) == 0:
        print(f"\nIndexing corpus from '{corpus_folder}' ...")
        rag.index_folder(corpus_folder)
        rag.save_chunks()
    else:
        print(f"\nUsing existing index ({len(rag.documents)} chunks).")

    n_chunks = len(rag.documents)
    if n_chunks == 0:
        print("ERROR: No documents indexed. Aborting.")
        sys.exit(1)

    print(f"Index size : {n_chunks} chunks")
    print(f"Retrieval k: {k}")
    print(f"Test cases : {len(TEST_CASES)}")
    print()

    # ── Per-case results ──
    results: list[dict] = []

    for tc in TEST_CASES:
        try:
            chunks, scores = rag.retrieve(tc.query, k=k)
        except Exception as exc:
            results.append({
                "query": tc.query, "animal": tc.animal,
                "difficulty": tc.difficulty, "note": tc.note,
                "hit1": False, "hit3": False, "hit5": False,
                "rr": 0.0, "error": str(exc),
            })
            continue

        hit_positions = [i for i, c in enumerate(chunks) if _is_hit(c, tc.animal)]
        hit1 = any(p == 0 for p in hit_positions)
        hit3 = any(p < 3  for p in hit_positions)
        hit5 = any(p < 5  for p in hit_positions)
        rr   = reciprocal_rank(chunks, tc.animal)

        results.append({
            "query": tc.query, "animal": tc.animal,
            "difficulty": tc.difficulty, "note": tc.note,
            "hit1": hit1, "hit3": hit3, "hit5": hit5,
            "rr": rr, "error": None,
        })

    # ── Per-query table ──
    difficulty_marker = {"easy": " ", "medium": "~", "hard": "!"}
    print(f"{'#':<4} {'D':<2} {'Animal':<16} {'H@1':<5} {'H@3':<5} {'RR':<6}  Query")
    print("-" * 70)
    for i, r in enumerate(results, 1):
        d   = difficulty_marker[r["difficulty"]]
        h1  = "✓" if r["hit1"] else "✗"
        h3  = "✓" if r["hit3"] else "✗"
        rr  = f"{r['rr']:.2f}"
        q   = textwrap.shorten(r["query"], width=42, placeholder="…")
        err = f"  [ERR: {r['error']}]" if r["error"] else ""
        print(f"{i:<4} {d:<2} {r['animal']:<16} {h1:<5} {h3:<5} {rr:<6}  {q}{err}")

    # ── Aggregate metrics ──
    total = len(results)
    errors = sum(1 for r in results if r["error"])

    def pct(n): return 100.0 * n / total

    hit1_n = sum(r["hit1"] for r in results)
    hit3_n = sum(r["hit3"] for r in results)
    hit5_n = sum(r["hit5"] for r in results)
    mrr    = sum(r["rr"]   for r in results) / total

    print()
    print("=" * 70)
    print("  Overall metrics")
    print("=" * 70)
    print(f"  Hit@1  : {hit1_n:>3} / {total}  ({pct(hit1_n):5.1f}%)")
    print(f"  Hit@3  : {hit3_n:>3} / {total}  ({pct(hit3_n):5.1f}%)")
    print(f"  Hit@5  : {hit5_n:>3} / {total}  ({pct(hit5_n):5.1f}%)")
    print(f"  MRR    : {mrr:.4f}")
    if errors:
        print(f"  Errors : {errors}")

    # ── By difficulty ──
    print()
    print("  By difficulty  (D marker: ' '=easy  '~'=medium  '!'=hard)")
    print("-" * 40)
    for diff in ("easy", "medium", "hard"):
        subset = [r for r in results if r["difficulty"] == diff]
        n  = len(subset)
        h3 = sum(r["hit3"] for r in subset)
        mr = sum(r["rr"]   for r in subset) / n if n else 0
        print(f"  {difficulty_marker[diff]} {diff:<8}: Hit@3 {h3:>2}/{n}  ({100*h3/n if n else 0:5.1f}%)   MRR {mr:.3f}")

    # ── By animal ──
    print()
    print("  By animal  (Hit@3)")
    print("-" * 40)
    for animal in ANCHORS:
        subset = [r for r in results if r["animal"] == animal]
        n  = len(subset)
        h3 = sum(r["hit3"] for r in subset)
        mr = sum(r["rr"]   for r in subset) / n if n else 0
        bar = "█" * h3 + "░" * (n - h3)
        print(f"  {animal:<16}: {bar}  {h3}/{n}  MRR {mr:.3f}")

    print()
    print("  Difficulty key:  ' ' easy   '~' medium   '!' hard")
    print("=" * 70)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Benchmark StupidSimpleRAG")
    parser.add_argument("--corpus", default="corpus",
                        help="Path to the corpus folder (default: corpus)")
    parser.add_argument("--k", type=int, default=5,
                        help="Number of chunks to retrieve per query (default: 5)")
    args = parser.parse_args()

    run_benchmark(corpus_folder=args.corpus, k=args.k)
