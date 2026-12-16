"""Observation layout the committed checkpoints in models/ were trained on (86 dims).

HEAD's embedding has since changed (lead-suit slot, 1-based briscola suit). Use
``legacy_embedding_86`` as ``ModelAgent(embed=...)`` to evaluate those checkpoints.
Layout: hand40 | trick3 | trick_len | briscola_idx | briscola_suit(0-based) | unseen40.
"""

import numpy as np

from lib.briscola.briscola import BriscolaCard
from lib.briscola.game import BriscolaGame
from lib.briscola_env.embedding import card_embedding, full_cards_embedding


def legacy_embedding_86(game: BriscolaGame, player: int) -> np.ndarray:
    obs = np.zeros(86, dtype=np.uint8)
    obs[0:40] = full_cards_embedding(game.players[player].hand)
    for i, card in enumerate(game.trick):
        obs[40 + i] = card_embedding(card)
    obs[43] = len(game.trick)
    obs[44] = card_embedding(game.briscola)
    obs[45] = BriscolaCard.SUITS.index(game.briscola.suit)
    unseen = list(game.deck.cards)
    for p in game.players:
        unseen += list(p.hand)
    obs[46:86] = full_cards_embedding(unseen)
    return obs
