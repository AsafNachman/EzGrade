"""Offline question generation, used when no LLM backend (Gemini or Ollama) is
available, or to top up an exam when the LLM returned too few questions.

Questions come from two sources, collected per topic:

1. ``QUESTION_BANK``: curated computer-science questions, matched to a topic
   when one of their keywords starts a word in the topic's title or subtopics.
2. Syllabus-structure questions built from the topics themselves ("which
   topic covers X?"), written in the syllabus language, so a syllabus on any
   subject still gets questions.

Candidates closest to the requested difficulty come first, and topics are
visited round-robin so the exam is spread evenly across them.
"""

from __future__ import annotations

import random
import re
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache

from src.models import DIFFICULTIES, NUM_OPTIONS, Difficulty, Question, SyllabusTopic


@lru_cache(maxsize=None)
def keyword_pattern(keyword: str) -> re.Pattern[str]:
    """Whole-word match, so "graph" does not match "graphics".

    Allows English suffixes (s/es/ing), Hebrew plural suffixes (ים/ות) and
    Hebrew one-letter prefixes (ו, ה, ב, ...); the matched term is group "term".
    """
    return re.compile(
        rf"(?<!\w)(?:[ובהלמשכ]{{1,2}})?(?P<term>{re.escape(keyword)}(?:s|es|ing|ים|ות)?)(?!\w)",
        re.IGNORECASE,
    )


@dataclass(frozen=True)
class BankQuestion:
    keywords: tuple[str, ...]
    difficulty: Difficulty
    question_text: str
    options: tuple[str, str, str, str]  # options[0] is the correct answer
    explanation: str

    def matches(self, topic_text: str) -> bool:
        return any(keyword_pattern(keyword).search(topic_text) for keyword in self.keywords)


# Hebrew names of each concept, added to every bank question that uses the English keyword.
HEBREW_KEYWORDS: dict[str, tuple[str, ...]] = {
    "array": ("מערך", "מערכים"),
    "linked list": ("רשימה מקושרת", "רשימות מקושרות"),
    "stack": ("מחסנית", "מחסניות"),
    "queue": ("תור",),
    "hash": ("גיבוב", "טבלת גיבוב", "טבלאות גיבוב"),
    "sort": ("מיון", "מיונים"),
    "binary search": ("חיפוש בינארי",),
    "recursion": ("רקורסיה", "רקורסיבי", "רקורסיבית"),
    "complexity": ("סיבוכיות", "ניתוח אסימפטוטי"),
    "amortized": ("ניתוח לשיעורין", "לשיעורין"),
    "tree": ("עץ", "עצים", "עצי"),
    "graph": ("גרף", "גרפים"),
    "dijkstra": ("דייקסטרה",),
    "heap": ("ערימה", "ערימות", "ערמה"),
    "dynamic programming": ("תכנון דינמי",),
    "oop": ("מונחה עצמים",),
}


def _q(keywords: str, difficulty: Difficulty, text: str, options: tuple[str, str, str, str], explanation: str) -> BankQuestion:
    english = keywords.split("|")
    hebrew = [word for keyword in english for word in HEBREW_KEYWORDS.get(keyword, ())]
    return BankQuestion(tuple(english + hebrew), difficulty, text, options, explanation)


QUESTION_BANK: tuple[BankQuestion, ...] = (
    # ---------------------------------------------------------------- arrays
    _q("array", "easy",
       "What is the time complexity of reading the element at index i of an array?",
       ("O(1)", "O(log n)", "O(n)", "O(n log n)"),
       "Array elements are stored contiguously, so the address of element i is computed directly "
       "as base + i * element_size. No traversal is needed, unlike a linked list (O(n))."),
    _q("array|dynamic array", "medium",
       "A dynamic array holding n elements is full. What is the cost of the next append?",
       ("O(n), because every element is copied into a larger buffer",
        "O(1), because appending never moves existing elements",
        "O(log n), because the capacity doubles",
        "O(n^2), because every element is shifted twice"),
       "When the buffer is full, a new larger buffer is allocated and all n elements are copied: O(n). "
       "This is rare, so the amortized cost of append is still O(1)."),
    _q("array", "hard",
       "Iterating over an array and over a linked list are both O(n). Why is the array usually much faster in practice?",
       ("Its elements are contiguous, so CPU caches and prefetching work efficiently",
        "Arrays need no loop counter, so each step executes fewer instructions",
        "Linked list traversal is really O(n log n) because of pointer lookups",
        "Arrays are kept in CPU registers instead of main memory"),
       "Big-O hides constant factors. Contiguous memory means each cache line brings in several "
       "neighbouring elements, while linked-list nodes are scattered and cause cache misses."),
    # ---------------------------------------------------------------- linked lists
    _q("linked list|linked-list", "easy",
       "What does each node of a singly linked list store?",
       ("A value and a reference to the next node",
        "A value and its index in the list",
        "A value and references to every other node",
        "Only a value; order is given by memory addresses"),
       "A singly linked list chains nodes through 'next' references; there are no indexes, which is "
       "why reaching the k-th node takes O(k)."),
    _q("linked list|linked-list", "medium",
       "You only have a pointer to the head of a singly linked list with n nodes (no tail pointer). "
       "What does inserting a new element at the end cost?",
       ("O(n)", "O(1)", "O(log n)", "O(n^2)"),
       "Without a tail pointer you must walk all n nodes to find the last one. Keeping a tail "
       "pointer would make it O(1)."),
    _q("linked list|linked-list", "hard",
       "Which technique detects a cycle in a singly linked list using only O(1) extra memory?",
       ("Move a slow pointer one step and a fast pointer two steps until they meet or reach null",
        "Store every visited node in a hash set and stop at the first repeat",
        "Reverse the list and compare it with the original order",
        "Sort the nodes by memory address and look for duplicates"),
       "Floyd's tortoise-and-hare algorithm uses two pointers, so O(1) space. The hash-set approach is "
       "also correct but uses O(n) memory, and the other two need extra memory or fail outright."),
    # ---------------------------------------------------------------- stacks
    _q("stack", "easy",
       "In what order does a stack return its elements?",
       ("LIFO: last in, first out", "FIFO: first in, first out", "By priority, smallest first", "In any order, by index"),
       "push and pop both work on the top of the stack, so the most recently pushed element is removed first."),
    _q("stack", "medium",
       "Starting from an empty stack: push(1), push(2), pop(), push(3), push(4), pop(), pop(). Which element is on top now?",
       ("1", "2", "3", "4"),
       "Trace: [1] -> [1,2] -> [1] -> [1,3] -> [1,3,4] -> [1,3] -> [1]. Only 1 remains."),
    _q("stack", "medium",
       "Which task is most naturally solved with a stack?",
       ("Checking whether the brackets in \"{[()]}\" are balanced",
        "Serving print jobs in the order they arrive",
        "Finding the shortest path in an unweighted graph",
        "Repeatedly removing the smallest of a set of numbers"),
       "Each closing bracket must match the most recent unmatched opening bracket, which is exactly LIFO. "
       "Print jobs and BFS need a queue, and repeatedly taking the minimum needs a heap."),
    _q("stack|postfix", "hard",
       "Using a stack, evaluate the postfix expression: 5 1 2 + 4 * + 3 -",
       ("14", "20", "8", "17"),
       "Push 5, 1, 2; '+' gives 3; push 4; '*' gives 12; '+' gives 5+12 = 17; push 3; '-' gives 17-3 = 14."),
    # ---------------------------------------------------------------- queues
    _q("queue", "easy",
       "In what order does a queue return its elements?",
       ("FIFO: first in, first out", "LIFO: last in, first out", "Sorted order", "Random order"),
       "Elements are enqueued at the back and dequeued from the front, so the oldest element leaves first."),
    _q("queue", "medium",
       "Starting from an empty queue: enqueue(A), enqueue(B), dequeue(), enqueue(C), enqueue(D), dequeue(). "
       "Which element is at the front now?",
       ("C", "A", "B", "D"),
       "Trace: [A] -> [A,B] -> [B] -> [B,C] -> [B,C,D] -> [C,D]. The front is C."),
    _q("queue", "hard",
       "A queue is built from two stacks: enqueue pushes onto IN; dequeue pops from OUT, first moving "
       "everything from IN to OUT only when OUT is empty. What is the cost per operation?",
       ("O(1) amortized, since each element moves from IN to OUT at most once",
        "O(n) amortized, since a dequeue may move every element",
        "O(log n) amortized, since the stacks halve in size",
        "O(1) in the worst case for every single operation"),
       "Each element is pushed and popped at most twice in total, so n operations cost O(n): O(1) "
       "amortized. A single dequeue can still cost O(n), so it is not O(1) worst case."),
    # ---------------------------------------------------------------- hash tables
    _q("hash table|hash", "easy",
       "What is the average-case time of a lookup in a well-implemented hash table?",
       ("O(1)", "O(log n)", "O(n)", "O(n log n)"),
       "The hash function maps a key straight to a bucket; with a good hash and a bounded load factor, "
       "each bucket holds O(1) keys on average."),
    _q("hash table|hash", "medium",
       "Which collision-resolution method keeps all keys that hash to the same bucket in a list stored at that bucket?",
       ("Separate chaining", "Linear probing", "Double hashing", "Rehashing"),
       "Chaining stores colliding keys in a per-bucket list. Linear probing and double hashing are open "
       "addressing (they search other slots), and rehashing means resizing the table."),
    _q("hash table|hash", "hard",
       "Under what condition does a hash-table lookup degrade to O(n)?",
       ("Many keys land in the same bucket, e.g. a poor hash function or adversarial keys",
        "The table keeps its keys in sorted order",
        "The key must be compared with the index of every bucket",
        "The table is resized before every lookup"),
       "If n keys collide into one bucket, a lookup scans all of them. This is why hash functions should "
       "spread keys uniformly, and why some languages randomize string hashing."),
    # ---------------------------------------------------------------- sorting
    _q("sort|merge sort|mergesort", "easy",
       "What is the worst-case time complexity of merge sort?",
       ("O(n log n)", "O(n)", "O(n^2)", "O(log n)"),
       "Merge sort halves the input (log n levels) and merges each level in O(n), regardless of input order."),
    _q("sort|insertion sort", "medium",
       "Which algorithm runs in O(n) time when the input array is already sorted?",
       ("Insertion sort", "Merge sort", "Heap sort", "Selection sort"),
       "On sorted input, insertion sort compares each element once with its predecessor and never shifts. "
       "Merge sort and heap sort stay O(n log n); selection sort is always O(n^2)."),
    _q("sort|quicksort|quick sort", "hard",
       "Quicksort that always picks the first element as the pivot is given an already-sorted array. What is its running time?",
       ("O(n^2)", "O(n log n)", "O(n)", "O(log n)"),
       "Every partition is maximally unbalanced (0 and n-1 elements), giving n + (n-1) + ... + 1 = O(n^2). "
       "Random or median-of-three pivots avoid this."),
    _q("sort", "hard",
       "Which of these sorting algorithms is stable in its standard form?",
       ("Merge sort", "Quicksort", "Heap sort", "Selection sort"),
       "Merge sort keeps equal keys in their original order when it takes from the left half first. "
       "Standard quicksort, heap sort and selection sort swap across distances and can reorder equal keys."),
    _q("sort|lower bound", "hard",
       "What is the lower bound on the worst-case number of comparisons for any comparison-based sort?",
       ("Omega(n log n)", "Omega(n)", "Omega(n^2)", "Omega(log n)"),
       "A decision tree must have n! leaves, so its height is at least log2(n!) = Omega(n log n). "
       "Non-comparison sorts like counting sort can beat this."),
    # ---------------------------------------------------------------- binary search
    _q("binary search", "easy",
       "What must be true of an array before binary search can be used on it?",
       ("It must be sorted", "It must have no duplicates", "Its length must be a power of two", "It must be stored as a linked list"),
       "Binary search discards half of the range after each comparison, which is only valid if the "
       "elements are in sorted order."),
    _q("binary search", "medium",
       "At most how many comparisons does binary search need on a sorted array of 1,000 elements?",
       ("About 10", "About 100", "About 500", "1,000"),
       "Each comparison halves the range: 2^10 = 1024 > 1000, so about log2(1000) ~ 10 comparisons suffice."),
    _q("binary search", "hard",
       "In languages with fixed-size integers, mid = (low + high) / 2 can overflow. Which formula avoids this?",
       ("mid = low + (high - low) / 2", "mid = (low + high) * 0.5", "mid = high / 2 + low", "mid = (high - low) / 2"),
       "high - low never exceeds the array size, so low + (high - low) / 2 stays in range. high / 2 + low "
       "is wrong (it can point past high), and (high - low) / 2 forgets to add low."),
    # ---------------------------------------------------------------- recursion
    _q("recursion|recursive", "easy",
       "What is the base case of a recursive function?",
       ("The condition under which it returns without calling itself again",
        "The first recursive call it makes",
        "The largest input it can handle",
        "The variable that stores its final result"),
       "The base case stops the recursion; without it the calls never end and the call stack overflows."),
    _q("recursion|recursive", "medium",
       "Given `def f(n): return 0 if n == 0 else n + f(n - 1)`, what does f(4) return?",
       ("10", "4", "24", "6"),
       "f(4) = 4 + f(3) = 4 + 3 + f(2) = 4 + 3 + 2 + 1 + f(0) = 10. (24 would be 4!, a product, not a sum.)"),
    _q("recursion|recursive|fibonacci", "hard",
       "What is the running time of the naive recursive fib(n) = fib(n-1) + fib(n-2)?",
       ("Exponential, roughly O(1.618^n)", "Linear, O(n)", "Quadratic, O(n^2)", "O(n log n)"),
       "The call tree branches twice per call and recomputes the same subproblems; its size grows like "
       "the Fibonacci numbers themselves (phi^n). Memoization brings it down to O(n)."),
    # ---------------------------------------------------------------- big-O
    _q("big-o|big o|asymptotic|complexity", "easy",
       "Which of these grows the slowest as n grows?",
       ("O(log n)", "O(n)", "O(n log n)", "O(n^2)"),
       "For large n: log n < n < n log n < n^2."),
    _q("big-o|big o|asymptotic|complexity", "medium",
       "What is the time complexity of a loop `for i in range(n)` containing an inner loop "
       "`for j in range(i, n)` that does O(1) work?",
       ("O(n^2)", "O(n)", "O(n log n)", "O(n^3)"),
       "The inner loop runs n + (n-1) + ... + 1 = n(n+1)/2 times, which is O(n^2)."),
    _q("big-o|big o|asymptotic|complexity", "medium",
       "Starting from `i = 1`, the loop `while i < n: i = i * 2` runs how many iterations?",
       ("O(log n)", "O(n)", "O(sqrt n)", "O(n log n)"),
       "i doubles each time, so after k iterations i = 2^k; it reaches n after k = log2(n) iterations."),
    _q("big-o|big o|asymptotic|complexity", "hard",
       "Which statement is true?",
       ("3n^2 + 100n is O(n^3)", "n log n is O(n)", "2^n is O(n^100)", "n^2 is O(n log n)"),
       "Big-O is an upper bound, so anything O(n^2) is also O(n^3). The others are false: n log n, 2^n "
       "and n^2 each grow faster than the bound claimed."),
    # ---------------------------------------------------------------- amortized analysis
    _q("amortized|amortised", "easy",
       "What does amortized analysis measure?",
       ("The average cost per operation over a worst-case sequence of operations",
        "The average running time over random inputs",
        "The cost of the single most expensive operation",
        "The memory used by the algorithm"),
       "Amortized cost spreads rare expensive operations over many cheap ones, with no probability "
       "involved. Averaging over random inputs is average-case analysis, a different thing."),
    _q("amortized|amortised|dynamic array", "medium",
       "A dynamic array doubles its capacity when full. What is the amortized cost of append?",
       ("O(1)", "O(log n)", "O(n)", "O(n^2)"),
       "Copies happen at sizes 1, 2, 4, ..., n, costing less than 2n in total over n appends, so each append is O(1) amortized."),
    _q("amortized|amortised|dynamic array", "hard",
       "A dynamic array grows by a constant 10 slots whenever it is full, instead of doubling. "
       "What is the amortized cost of append?",
       ("O(n), because n appends trigger about n/10 copies of growing size: O(n^2) in total",
        "O(1), because each copy only adds 10 slots",
        "O(log n), because copies get rarer as the array grows",
        "O(1), because the constant 10 cancels out in Big-O"),
       "Copies cost 10 + 20 + ... + n ~ n^2/20 over n appends, which is O(n) per append. Geometric "
       "growth (e.g. doubling) is what makes append O(1) amortized."),
    # ---------------------------------------------------------------- trees
    _q("tree|bst", "easy",
       "In a binary search tree, where are keys smaller than a node's key stored?",
       ("In its left subtree", "In its right subtree", "In its parent", "In a separate array"),
       "The BST property: left subtree < node < right subtree. This is what makes search follow a single path."),
    _q("tree|bst", "medium",
       "Which traversal of a binary search tree visits the keys in sorted order?",
       ("In-order", "Pre-order", "Post-order", "Level-order"),
       "In-order visits left subtree, node, right subtree; by the BST property that is ascending order."),
    _q("tree|bst", "hard",
       "The keys 1, 2, 3, ..., n are inserted in this order into an empty, unbalanced BST. "
       "What is the worst-case search time afterwards?",
       ("O(n)", "O(log n)", "O(1)", "O(n log n)"),
       "Each key becomes the right child of the previous one, so the tree is a chain of height n. "
       "Self-balancing trees (AVL, red-black) keep the height O(log n)."),
    # ---------------------------------------------------------------- graphs
    _q("graph|bfs|breadth", "easy",
       "Which data structure does breadth-first search (BFS) use to choose the next vertex?",
       ("A queue", "A stack", "A min-heap", "A hash table"),
       "BFS explores vertices in order of distance; a FIFO queue guarantees closer vertices are processed first. "
       "DFS uses a stack (or recursion)."),
    _q("graph|bfs|dfs|shortest path", "medium",
       "Which algorithm finds a path with the fewest edges between two vertices of an unweighted graph?",
       ("Breadth-first search", "Depth-first search", "Topological sort", "Prim's algorithm"),
       "BFS reaches vertices in increasing order of edge count. DFS may find a long path first, topological "
       "sort orders a DAG, and Prim builds a minimum spanning tree."),
    _q("graph|bfs|dfs|breadth", "hard",
       "What is the running time of BFS on a graph with V vertices and E edges stored as adjacency lists?",
       ("O(V + E)", "O(V * E)", "O(V^2)", "O(E log V)"),
       "Each vertex is enqueued once and each adjacency list is scanned once. O(V^2) is the bound with an "
       "adjacency matrix; O(E log V) is typical of Dijkstra with a heap."),
    _q("graph|dijkstra|shortest path", "hard",
       "In which situation can Dijkstra's algorithm return wrong shortest-path distances?",
       ("The graph has negative edge weights", "The graph is directed", "The graph contains cycles", "The graph is disconnected"),
       "Dijkstra finalizes a vertex once it is popped, assuming no later path can be shorter; a negative edge "
       "breaks that assumption. Bellman-Ford handles negative weights."),
    # ---------------------------------------------------------------- heaps
    _q("heap|priority queue", "easy",
       "In a min-heap, where is the smallest element?",
       ("At the root", "At the last leaf", "At the leftmost leaf", "Anywhere in the bottom level"),
       "The heap property says every parent is <= its children, so the minimum must be at the root."),
    _q("heap|priority queue", "medium",
       "What does inserting into a binary heap with n elements cost?",
       ("O(log n)", "O(1)", "O(n)", "O(n log n)"),
       "The new element is placed at the end and 'sifted up' at most the height of the tree, which is O(log n)."),
    _q("heap|priority queue|heapify", "hard",
       "How long does it take to build a binary heap from n unsorted elements using bottom-up heapify?",
       ("O(n)", "O(n log n)", "O(log n)", "O(n^2)"),
       "Most nodes are near the bottom and sift down only a little; summing the heights gives O(n). "
       "Inserting the elements one by one would be O(n log n)."),
    # ---------------------------------------------------------------- dynamic programming
    _q("dynamic programming|memoization|memoisation", "easy",
       "What does memoization do?",
       ("Stores results of function calls so repeated subproblems are not recomputed",
        "Splits the problem into independent halves",
        "Sorts the input before processing it",
        "Picks the locally best choice at each step"),
       "Memoization caches answers to subproblems. Splitting into halves is divide and conquer, and picking "
       "the locally best choice is the greedy approach."),
    _q("dynamic programming|memoization|memoisation", "medium",
       "Which two properties make a problem a good fit for dynamic programming?",
       ("Overlapping subproblems and optimal substructure",
        "Sorted input and unique keys",
        "The greedy-choice property and independent subproblems",
        "Constant input size and no recursion"),
       "Optimal substructure lets you build the answer from sub-answers; overlapping subproblems is what "
       "makes caching them worthwhile."),
    _q("dynamic programming|memoization|memoisation|fibonacci", "hard",
       "What is the time complexity of computing fib(n) recursively with memoization?",
       ("O(n)", "O(2^n)", "O(log n)", "O(n^2)"),
       "Each of the n distinct subproblems fib(0..n) is computed once in O(1) time; every later call is a cache hit."),
    # ---------------------------------------------------------------- object-oriented programming
    _q("object-oriented|oop|encapsulation", "easy",
       "What does encapsulation mean in object-oriented programming?",
       ("Hiding an object's internal state and exposing it only through methods",
        "A class inheriting from several parent classes",
        "Calling the same method on objects of different types",
        "Converting objects to text for storage"),
       "Encapsulation protects invariants by controlling access to state. The other options describe "
       "multiple inheritance, polymorphism and serialization."),
    _q("object-oriented|oop|polymorphism", "medium",
       "Dog and Cat both override Animal.speak(). Looping over a list of animals and calling a.speak() runs "
       "each subclass's own version. Which principle is this?",
       ("Polymorphism (dynamic dispatch)", "Encapsulation", "Composition", "Serialization"),
       "The method that runs is chosen at runtime from the object's actual class, which is polymorphism."),
)


@dataclass(frozen=True)
class _Draft:
    difficulty: Difficulty
    question_text: str
    options: tuple[str, ...]  # options[0] is the correct answer
    explanation: str
    from_bank: bool


def _distinct(values: Sequence[str]) -> bool:
    return len({value.casefold() for value in values}) == len(values)


def _dedupe(values: list[tuple[str, str]], exclude: set[str]) -> list[tuple[str, str]]:
    seen = set(exclude)
    result = []
    for value, owner in values:
        key = value.casefold()
        if key not in seen:
            seen.add(key)
            result.append((value, owner))
    return result


_HEBREW_LETTER_RE = re.compile(r"[\u0590-\u05ff]")
_LATIN_LETTER_RE = re.compile(r"[A-Za-z]")

# Templates of the syllabus-structure questions, per syllabus language.
STRUCTURE_TEMPLATES: dict[str, dict[str, str]] = {
    "en": {
        "covered_q": "According to the syllabus, which of the following is covered under '{topic}'?",
        "covered_e": "'{correct}' is listed under '{topic}'.",
        "belongs_e": "'{item}' belongs to '{owner}'.",
        "which_topic_q": "In this course, which topic covers '{subtopic}'?",
        "which_topic_e": "The syllabus lists '{subtopic}' as part of '{topic}'.",
        "next_q": "Which of these topics is taught soonest after '{topic}' in this course?",
        "next_e": "In the syllabus, '{following}' comes right after '{topic}'.",
        "not_part_q": "Which of the following is NOT part of '{topic}' in this course?",
        "not_part_e": "'{item}' belongs to '{owner}', while {members} are all subtopics of '{topic}'.",
    },
    "he": {
        "covered_q": "לפי הסילבוס, איזה מהבאים נלמד במסגרת הנושא '{topic}'?",
        "covered_e": "'{correct}' מופיע בסילבוס תחת '{topic}'.",
        "belongs_e": "'{item}' שייך לנושא '{owner}'.",
        "which_topic_q": "באיזה נושא בקורס נלמד '{subtopic}'?",
        "which_topic_e": "בסילבוס, '{subtopic}' מופיע כחלק מהנושא '{topic}'.",
        "next_q": "איזה מהנושאים הבאים נלמד מיד אחרי '{topic}' בקורס?",
        "next_e": "בסילבוס, '{following}' מופיע מיד אחרי '{topic}'.",
        "not_part_q": "איזה מהבאים אינו חלק מהנושא '{topic}' בקורס?",
        "not_part_e": "'{item}' שייך לנושא '{owner}', ואילו {members} הם תתי-נושאים של '{topic}'.",
    },
}


def detect_language(topics: Sequence[SyllabusTopic]) -> str:
    """'he' when Hebrew letters outnumber Latin ones in the topic names, else 'en'."""
    text = " ".join(part for topic in topics for part in (topic.title, *topic.subtopics))
    return "he" if len(_HEBREW_LETTER_RE.findall(text)) > len(_LATIN_LETTER_RE.findall(text)) else "en"


def _structure_drafts(
    topic: SyllabusTopic, topics: Sequence[SyllabusTopic], rng: random.Random, language: str = "en"
) -> list[_Draft]:
    """Questions about which subtopics belong to which topic, built from the syllabus itself."""
    t = STRUCTURE_TEMPLATES.get(language, STRUCTURE_TEMPLATES["en"])
    others = [other for other in topics if other.id != topic.id]
    own = {subtopic.casefold() for subtopic in topic.subtopics} | {topic.title.casefold()}
    foreign = _dedupe([(sub, other.title) for other in others for sub in other.subtopics], own)
    other_titles = [title for title, _ in _dedupe([(other.title, "") for other in others], {topic.title.casefold()})]
    drafts: list[_Draft] = []

    if topic.subtopics and len(foreign) >= NUM_OPTIONS - 1:
        correct = rng.choice(topic.subtopics)
        wrong = rng.sample(foreign, NUM_OPTIONS - 1)
        drafts.append(_Draft(
            "easy",
            t["covered_q"].format(topic=topic.title),
            (correct, *(sub for sub, _ in wrong)),
            " ".join([
                t["covered_e"].format(correct=correct, topic=topic.title),
                *(t["belongs_e"].format(item=sub, owner=owner) for sub, owner in wrong),
            ]),
            from_bank=False,
        ))

    if len(other_titles) >= NUM_OPTIONS - 1:
        for subtopic in topic.subtopics:
            drafts.append(_Draft(
                "medium",
                t["which_topic_q"].format(subtopic=subtopic),
                (topic.title, *rng.sample(other_titles, NUM_OPTIONS - 1)),
                t["which_topic_e"].format(subtopic=subtopic, topic=topic.title),
                from_bank=False,
            ))

    # Course order. Wrong options come before the topic or after the correct one, so the
    # answer stays unique even if the student deselected topics in between.
    index = next(i for i, other in enumerate(topics) if other.id == topic.id)
    if index + 1 < len(topics):
        following = topics[index + 1]
        wrong_titles = [other.title for other in topics[:index] + topics[index + 2 :]]
        if len(wrong_titles) >= NUM_OPTIONS - 1:
            drafts.append(_Draft(
                "easy",
                t["next_q"].format(topic=topic.title),
                (following.title, *rng.sample(wrong_titles, NUM_OPTIONS - 1)),
                t["next_e"].format(following=following.title, topic=topic.title),
                from_bank=False,
            ))

    if len(topic.subtopics) >= NUM_OPTIONS - 1 and foreign:
        intruder, owner = rng.choice(foreign)
        members = rng.sample(topic.subtopics, NUM_OPTIONS - 1)
        drafts.append(_Draft(
            "hard",
            t["not_part_q"].format(topic=topic.title),
            (intruder, *members),
            t["not_part_e"].format(
                item=intruder, owner=owner, members=", ".join(f"'{m}'" for m in members), topic=topic.title
            ),
            from_bank=False,
        ))

    return [draft for draft in drafts if _distinct(draft.options)]


def _topic_candidates(
    topic: SyllabusTopic, topics: Sequence[SyllabusTopic], difficulty: Difficulty, rng: random.Random, language: str
) -> list[_Draft]:
    topic_text = " ".join([topic.title, *topic.subtopics]).casefold()
    drafts = [
        _Draft(q.difficulty, q.question_text, q.options, q.explanation, from_bank=True)
        for q in QUESTION_BANK
        if q.matches(topic_text)
    ]
    drafts += _structure_drafts(topic, topics, rng, language)
    rng.shuffle(drafts)  # random tie-break, so repeated exams differ
    wanted = DIFFICULTIES.index(difficulty)
    # Stable sort: nearest difficulty first, then curated bank questions before structural ones.
    drafts.sort(key=lambda d: (abs(DIFFICULTIES.index(d.difficulty) - wanted), not d.from_bank))
    return drafts


def build_offline_questions(
    topics: Sequence[SyllabusTopic],
    num_questions: int,
    difficulty: Difficulty,
    rng: random.Random | None = None,
) -> list[Question]:
    """Build up to ``num_questions`` real questions without an LLM.

    May return fewer than requested (or none) when the topics offer too little
    material. The correct answer is always option 0; callers shuffle options.
    """
    rng = rng if rng is not None else random.Random()
    language = detect_language(topics)
    queues = [deque(_topic_candidates(topic, topics, difficulty, rng, language)) for topic in topics]
    used: set[str] = set()
    questions: list[Question] = []

    while len(questions) < num_questions and any(queues):
        for topic, queue in zip(topics, queues):
            while queue:
                draft = queue.popleft()
                key = draft.question_text.casefold()
                if key in used:
                    continue
                used.add(key)
                questions.append(Question(
                    id=f"q{len(questions) + 1}",
                    topic_id=topic.id,
                    question_text=draft.question_text,
                    options=list(draft.options),
                    correct_index=0,
                    explanation=draft.explanation,
                    difficulty=difficulty,
                ))
                break
            if len(questions) == num_questions:
                break
    return questions
