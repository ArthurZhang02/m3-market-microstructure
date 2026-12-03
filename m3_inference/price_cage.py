"""Integer rounding used by the retained historical ChiNext matching rule."""

PRICE_TICK = 10_000


def rounded_cage_boundary(reference: int, ratio: int) -> int:
    denominator = 100 * PRICE_TICK
    return ((reference * ratio + denominator // 2) // denominator) * PRICE_TICK
