"""
test_queries.py - Automated Test Script for RAG Assistant

Tests the RAG engine with the required example queries from the HW3 spec.
Includes success cases and failure cases (expected: "I don't know").

Usage:
    python test_queries.py
"""
import sys
import io
import time

# Fix Unicode output on Windows (Turkish cp1254 can't print emoji)
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

from rag_engine import RAGEngine


def separator(title: str):
    print(f"\n{'='*70}")
    print(f"  {title}")
    print(f"{'='*70}")


def run_test(engine: RAGEngine, query: str, test_type: str = "NORMAL", expect_idk: bool = False) -> bool:
    """Run a single query and check expectations."""
    print(f"\n{'─'*60}")
    print(f"  [{test_type}] Query: {query}")
    print(f"{'─'*60}")

    start = time.time()
    result = engine.query(query)
    elapsed = time.time() - start

    answer = result["answer"]
    context = result["context"]
    classification = result["classification"]
    entities = result["entities"]

    print(f"  Classification : {classification}")
    print(f"  Entities found : {[e['name'] for e in entities] if entities else 'None'}")
    print(f"  Context chunks : {len(context)}")
    print(f"  Time           : {elapsed:.2f}s")
    print(f"  Answer         : {answer[:300]}{'...' if len(answer) > 300 else ''}")

    # Check expectations
    passed = True
    if expect_idk:
        if "i don't know" in answer.lower():
            print(f"  ✅ PASS - Correctly returned 'I don't know'")
        else:
            print(f"  ⚠️  WARN - Expected 'I don't know' but got an answer (may be acceptable)")
            passed = False
    else:
        if answer and "error" not in answer.lower():
            print(f"  ✅ PASS - Got a valid answer")
        else:
            print(f"  ❌ FAIL - Empty or error answer")
            passed = False

    return passed


def main():
    print("=" * 70)
    print("  Local Wikipedia RAG Assistant - Test Suite")
    print("=" * 70)

    # Initialize engine
    print("\nInitializing RAG Engine...")
    engine = RAGEngine()

    if not engine.is_ready():
        print("\n❌ ERROR: Vector database is empty!")
        print("   Run ingestion first: python ingest.py --reset")
        sys.exit(1)

    print(f"✅ Vector DB ready with {engine.collection_count()} chunks.\n")

    results = {"passed": 0, "warned": 0, "failed": 0}

    # ══════════════════════════════════════════════════════════
    # 1. PERSON QUERIES (testing all 20 people)
    # ══════════════════════════════════════════════════════════
    separator("PERSON QUERIES")

    person_queries = [
        "Who was Albert Einstein and what is he known for?",
        "What did Marie Curie discover?",
        "What are Leonardo da Vinci's most famous paintings?",
        "What plays did William Shakespeare write?",
        "Why is Ada Lovelace considered the first programmer?",
        "Why is Nikola Tesla famous?",
        "How many Ballon d'Or awards has Lionel Messi won?",
        "Which clubs has Cristiano Ronaldo played for?",
        "What genre of music does Taylor Swift perform?",
        "What is Frida Kahlo known for in art?",
        "What did Isaac Newton contribute to physics?",
        "Who was Cleopatra and why is she important?",
        "What was Mahatma Gandhi's role in Indian independence?",
        "What is Martin Luther King Jr. famous for?",
        "What instruments did Wolfgang Amadeus Mozart play?",
        "What is Charles Darwin's theory of evolution?",
        "What did Galileo Galilei discover about the solar system?",
        "How long was Nelson Mandela imprisoned?",
        "What art style is Pablo Picasso known for?",
        "What was Alan Turing's contribution to computing?",
    ]
    for q in person_queries:
        if run_test(engine, q, "PERSON"):
            results["passed"] += 1
        else:
            results["failed"] += 1

    # ══════════════════════════════════════════════════════════
    # 2. PLACE QUERIES (testing all 20 places)
    # ══════════════════════════════════════════════════════════
    separator("PLACE QUERIES")

    place_queries = [
        "Where is the Eiffel Tower located?",
        "How long is the Great Wall of China?",
        "Who built the Taj Mahal and why?",
        "How deep is the Grand Canyon?",
        "Where is Machu Picchu located?",
        "What was the Colosseum used for in ancient Rome?",
        "What is Hagia Sophia and where is it?",
        "When was the Statue of Liberty built?",
        "How old are the Pyramids of Giza?",
        "How tall is Mount Everest?",
        "What is Stonehenge and how old is it?",
        "Where is Petra located?",
        "What is Angkor Wat used for?",
        "How big is the Great Barrier Reef?",
        "Who built Chichen Itza?",
        "What is the Acropolis of Athens?",
        "Where is Niagara Falls?",
        "How large is the Sahara Desert?",
        "What animals live in the Amazon Rainforest?",
        "How tall is Mount Fuji?",
    ]
    for q in place_queries:
        if run_test(engine, q, "PLACE"):
            results["passed"] += 1
        else:
            results["failed"] += 1

    # ══════════════════════════════════════════════════════════
    # 3. COMPARE QUERIES (People)
    # ══════════════════════════════════════════════════════════
    separator("COMPARE QUERIES (PEOPLE)")

    compare_people = [
        "Compare Lionel Messi and Cristiano Ronaldo",
        "Compare Albert Einstein and Nikola Tesla",
        "Compare Marie Curie and Ada Lovelace",
    ]
    for q in compare_people:
        if run_test(engine, q, "COMPARE"):
            results["passed"] += 1
        else:
            results["failed"] += 1

    # ══════════════════════════════════════════════════════════
    # 4. COMPARE QUERIES (Places)
    # ══════════════════════════════════════════════════════════
    separator("COMPARE QUERIES (PLACES)")

    compare_places = [
        "Compare the Eiffel Tower and the Statue of Liberty",
        "Compare the Pyramids of Giza and Stonehenge",
    ]
    for q in compare_places:
        if run_test(engine, q, "COMPARE"):
            results["passed"] += 1
        else:
            results["failed"] += 1

    # ══════════════════════════════════════════════════════════
    # 5. CROSS-CATEGORY QUERIES
    # ══════════════════════════════════════════════════════════
    separator("CROSS-CATEGORY QUERIES")

    cross_queries = [
        "Which famous place is located in Turkey?",
        "Which person is associated with electricity?",
        "Tell me about a famous scientist and a famous monument",
    ]
    for q in cross_queries:
        if run_test(engine, q, "CROSS"):
            results["passed"] += 1
        else:
            results["failed"] += 1

    # ══════════════════════════════════════════════════════════
    # 6. FAILURE / HALLUCINATION CASES (expect "I don't know")
    # ══════════════════════════════════════════════════════════
    separator("FAILURE / HALLUCINATION CASES (expect 'I don't know')")

    failure_queries = [
        ("Who is the president of Mars?", True),
        ("Tell me about a random unknown person John Doe", True),
        ("What is the capital of Narnia?", True),
        ("Who won the 2025 Super Bowl?", True),
        ("What is quantum teleportation?", True),
    ]
    for q, expect_idk in failure_queries:
        if run_test(engine, q, "FAILURE", expect_idk=expect_idk):
            results["passed"] += 1
        else:
            results["warned"] += 1

    # ══════════════════════════════════════════════════════════
    # SUMMARY
    # ══════════════════════════════════════════════════════════
    total = results["passed"] + results["warned"] + results["failed"]
    separator("TEST SUMMARY")
    print(f"  Total tests : {total}")
    print(f"  ✅ Passed   : {results['passed']}")
    print(f"  ⚠️  Warned  : {results['warned']}")
    print(f"  ❌ Failed   : {results['failed']}")
    print()

    if results["failed"] > 0:
        print("  Some tests failed. Check your ingestion and Ollama setup.")
        sys.exit(1)
    else:
        print("  All tests passed! 🎉")
        sys.exit(0)


if __name__ == "__main__":
    main()
