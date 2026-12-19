import numpy as np
from typing import List
from lib.briscola.game import BriscolaGame, BriscolaCard

MAX_PLAYERS = 4
NUM_CARDS = 40
NUM_SUITS = 4
TOTAL_POINTS = 120
MAX_TRICK_POINTS = 30

# Named blocks of the observation vector, in order. Everything is float32 in [0, 1].
_BLOCKS = [
    ("hand", NUM_CARDS),  # my cards (multi-hot)
    ("trick", NUM_CARDS),  # cards on the table (multi-hot)
    ("lead_suit", NUM_SUITS),  # one-hot; all zero when I lead
    ("trick_len", MAX_PLAYERS),  # one-hot: cards already on the table (0..3)
    ("trick_points", 1),  # points on the table / 30, clipped
    ("briscola", NUM_CARDS),  # the face-up trump card (one-hot)
    ("trump_suit", NUM_SUITS),  # one-hot
    ("played", NUM_CARDS),  # cards already won in tricks (public history)
    ("unseen", NUM_CARDS),  # cards that may be in an opponent's hand or the deck
    ("deck", 1),  # undealt cards (incl. the face-up briscola) / 40
    ("scores", MAX_PLAYERS),  # points / 120: me, then the others in turn order
    ("present", MAX_PLAYERS),  # 1 for each seat in this game (me first)
]
OBS_LAYOUT: dict[str, slice] = {}
_offset = 0
for _name, _size in _BLOCKS:
    OBS_LAYOUT[_name] = slice(_offset, _offset + _size)
    _offset += _size
EMBEDDING_SHAPE = (_offset,)


def game_embedding(game: BriscolaGame, player: int) -> np.ndarray:
    """What `player` can see, as a float32 vector in [0, 1] (layout in OBS_LAYOUT).

    Public information only: own hand, table, face-up briscola, cards already won, every
    player's points and the deck size. `unseen` is the set of cards that could still be in an
    opponent's hand or in the deck (everything not in my hand, on the table or already played;
    the face-up briscola is excluded while it is still at the bottom of the deck). It is the same
    set whoever holds the cards, so it reveals nothing about opponents' hands.
    Seat order is relative: slot 0 is `player`, then the others in turn order, so one policy can
    play every seat.
    """
    obs = np.zeros(EMBEDDING_SHAPE, dtype=np.float32)
    n = len(game.players)

    def put(name: str, cards: List[BriscolaCard]) -> None:
        block = obs[OBS_LAYOUT[name]]
        for c in cards:
            block[card_embedding(c)] = 1.0

    hand = game.players[player].hand
    played = [c for p in game.players for c in p.pile]
    put("hand", hand)
    put("trick", game.trick)
    put("played", played)

    if game.trick:
        obs[OBS_LAYOUT["lead_suit"]][BriscolaCard.SUITS.index(game.trick[0].suit)] = 1.0
    obs[OBS_LAYOUT["trick_len"]][len(game.trick)] = 1.0
    trick_points = sum(c.score() for c in game.trick)
    obs[OBS_LAYOUT["trick_points"]] = min(trick_points / MAX_TRICK_POINTS, 1.0)

    obs[OBS_LAYOUT["briscola"]][card_embedding(game.briscola)] = 1.0
    obs[OBS_LAYOUT["trump_suit"]][BriscolaCard.SUITS.index(game.briscola.suit)] = 1.0

    known = set(card_embedding(c) for c in hand + game.trick + played)
    briscola_in_deck = len(game.deck.cards) > 0
    if briscola_in_deck:
        known.add(card_embedding(game.briscola))
    unseen = obs[OBS_LAYOUT["unseen"]]
    for i in range(NUM_CARDS):
        if i not in known:
            unseen[i] = 1.0

    undealt = len(game.deck.cards) + 1 if briscola_in_deck else 0
    obs[OBS_LAYOUT["deck"]] = undealt / NUM_CARDS

    scores = obs[OBS_LAYOUT["scores"]]
    present = obs[OBS_LAYOUT["present"]]
    for rel in range(n):
        seat = (player + rel) % n
        scores[rel] = game.players[seat].score() / TOTAL_POINTS
        present[rel] = 1.0
    return obs


def cards_embedding(cards: List[BriscolaCard], length: int):
    if len(cards) > length:
        raise Exception("cards exceeded expected length")
    result = np.zeros(shape=(length,), dtype=int)
    for i in range(len(cards)):
        result[i] = card_embedding(cards[i])
    return result


def card_embedding(card: BriscolaCard) -> int:
    offset = BriscolaCard.SUITS.index(card.suit) * 10
    result = (card.rank - 1) + offset
    return result


def card_reverse_embedding(i: int) -> BriscolaCard:
    suit_index = i // 10
    i -= suit_index * 10
    rank = i + 1
    return BriscolaCard(BriscolaCard.SUITS[suit_index], rank)


def full_cards_embedding(cards: list[BriscolaCard]):
    result = np.zeros(shape=(40,), dtype=int)
    have_cards = set(card_embedding(c) for c in cards)
    for i in range(40):
        if i in have_cards:
            result[i] = 1
    return result
