"""Number of cross-chip CX gates."""


def remote_cx(n_chips, block_size):
    """Return (direct, block_swap): cross-chip CX gates for teleporting every CP, and for Block SWAP.

    direct     : block_size**2 remote CP per chip pair, 2 CX each
    block_swap : block_size remote (CP + SWAP) per chip pair, 2 + 3 CX each
    """
    pairs = n_chips * (n_chips - 1) // 2
    return pairs * 2 * block_size ** 2, pairs * 5 * block_size
