"""Unaudited baseline algorithms used as audit counterexamples, never production imports."""


def rank_cosine_distance(distance_pairs):
    """Rank the candidate tuples returned by a cosine-distance store."""
    return sorted(distance_pairs, key=lambda item: item[1], reverse=True)


def reciprocal_rank(retrieved, relevant, k):
    """Return reciprocal rank for one query."""
    return next((1 / i for i, item in enumerate(retrieved, 1) if item in relevant), 0.0)


def known_relevant(chunks, target_position):
    """Use a representative answer's position in the initial chunk list."""
    return chunks[target_position]


if __name__ == "__main__":
    print("Cosine-distance candidates:", rank_cosine_distance([("near", .08), ("far", .91)]))
    print("MRR@3 for a result at rank 4:", reciprocal_rank(["a", "b", "c", "answer"], {"answer"}, 3))
    print("Same array position after rechunking:", known_relevant(["intro", "setup", "answer"], 1))
