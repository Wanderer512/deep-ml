import math
from collections import Counter


def calculate_entropy(labels: list) -> float:
    """Calculate the entropy of a list of labels."""
    n = len(labels)
    if n == 0:
        return 0.0
    probs = [count / n for count in Counter(labels).values()]
    return sum([-math.log2(p) * p for p in probs])


def calculate_information_gain(examples: list[dict], attr: str, target_attr: str) -> float:
    """Calculate the information gain of splitting on attr."""
    if not examples:
        return 0.0
    n = len(examples)
    parent_entropy = calculate_entropy([ex[target_attr] for ex in examples])

    groups = {}
    for ex in examples:
        groups.setdefault(ex[attr], []).append(ex[target_attr])

    weighted = sum((len(g) / n) * calculate_entropy(g) for g in groups.values())
    return parent_entropy - weighted


def majority_class(examples: list[dict], target_attr: str) -> str:
    """Return the majority class. Break ties alphabetically."""
    counts = Counter(ex[target_attr] for ex in examples)
    top = max(counts.values())
    return min(label for label, c in counts.items() if c == top)


def learn_decision_tree(examples: list[dict], attributes: list[str], target_attr: str) -> dict:
    """Build a decision tree using the ID3 algorithm.

    Internal nodes are {attribute: {value: subtree}}. Leaves are class labels.
    """
    if not examples:
        return None

    labels = [ex[target_attr] for ex in examples]

    # All examples agree: make a leaf.
    if len(set(labels)) == 1:
        return labels[0]

    # No attributes left to split on: predict the majority class.
    if not attributes:
        return majority_class(examples, target_attr)

    # Split on the attribute with the highest information gain.
    best = max(attributes, key=lambda a: calculate_information_gain(examples, a, target_attr))
    remaining = [a for a in attributes if a != best]

    tree = {best: {}}
    for value in sorted({ex[best] for ex in examples}):
        subset = [ex for ex in examples if ex[best] == value]
        tree[best][value] = learn_decision_tree(subset, remaining, target_attr)
    return tree