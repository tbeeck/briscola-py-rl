from typing import List, Tuple, Optional

import numpy as np

from lib.briscola.briscola import BriscolaDeck, BriscolaCard, BriscolaPlayer

HAND_SIZE = 3


class BriscolaGame:
    def __init__(self, players=4, goes_first=0, seed=None):
        if players not in [2, 4]:
            raise ValueError(f"Invalid number of players: {players}")
        if goes_first < 0 or goes_first >= players:
            raise ValueError(f"Invalid first player index: {goes_first}")

        # One generator per game: no global numpy state, reproducible from `seed`.
        self.rng = np.random.default_rng(seed)
        deck = BriscolaDeck()
        deck.shuffle(self.rng)
        briscola = deck.take(1)[0]

        self.deck = deck
        self.players = [BriscolaPlayer() for _ in range(players)]
        self.briscola = briscola
        self.trick = []
        self.action_on = goes_first
        self.deal_cards(HAND_SIZE)

    def play(self, card: BriscolaCard) -> None:
        if len(self.trick) == len(self.players):
            raise Exception("trick over")

        if isinstance(card, int):
            card = self.players[self.action_on].hand[card]

        if not self.playable(card):
            raise Exception(f"card not playable: {card}")

        self.players[self.action_on].remove_from_hand(card)
        self.trick.append(card)
        self.action_on = (self.action_on + 1) % len(self.players)

    def playable(self, card: Optional[BriscolaCard]) -> bool:
        if self.should_score_trick():
            return False
        if self.needs_redeal():
            return False
        if card is None or card not in self.players[self.action_on].hand:
            return False
        return True

    def score_trick(self) -> int:
        if len(self.trick) != len(self.players):
            raise Exception("trick not over")

        winning_player, _ = self.trick_winner()
        self.players[winning_player].take_trick(self.trick)
        self.trick = []
        self.action_on = winning_player

        return winning_player

    def trick_winner(self) -> Tuple[int, BriscolaCard]:
        trump = self.trump_suit()
        lead = self.lead_suit()

        winning_card = None
        for card in self.trick:
            if not winning_card:
                winning_card = card
            elif card.suit == trump and winning_card.suit != trump:
                winning_card = card
            elif card.suit == lead and winning_card.suit not in [trump, lead]:
                winning_card = card
            elif (
                card.suit == trump
                and winning_card.suit == trump
                and BriscolaCard.strength(card) > BriscolaCard.strength(winning_card)
            ):
                winning_card = card
            elif (
                card.suit == lead
                and winning_card.suit == lead
                and BriscolaCard.strength(card) > BriscolaCard.strength(winning_card)
            ):
                winning_card = card
        if not winning_card:
            raise Exception("no winning card")
        # Action_on is the starting player, i.e. who played the first card in the trick
        who_played = self.trick_order()
        winning_player_index = who_played[self.trick.index(winning_card)]
        return winning_player_index, winning_card

    def trick_order(self):
        return [(self.action_on + i) % len(self.players) for i in range(len(self.players))]

    def redeal(self):
        if all(len(p.hand) < 3 for p in self.players):
            self.deal_cards(1)
        else:
            raise Exception("players have cards")

    def deal_cards(self, n):
        """
        Deal n cards to each player, one at a time in turn order starting from
        `action_on` (the trick winner after a trick; the leader at the start).
        When the deck runs short the face-up briscola is the final card, so it
        goes to the last player in draw order.
        """
        num = len(self.players)
        cards = self.deck.take(n * num)
        if len(cards) < n * num:
            cards.append(self.briscola)
        draw_order = self.trick_order()
        for i, seat in enumerate(draw_order):
            self.players[seat].hand.extend(cards[i::num])

    def needs_redeal(self) -> bool:
        return (
            len(self.trick) == 0
            and len(self.deck.cards) > 0
            and all(len(p.hand) < HAND_SIZE for p in self.players)
        )

    def trump_suit(self) -> str:
        return self.briscola.suit

    def lead_suit(self) -> Optional[str]:
        return self.trick[0].suit if self.trick else None

    def should_score_trick(self) -> bool:
        return len(self.trick) == len(self.players)

    def game_over(self) -> bool:
        return len(self.deck.cards) == 0 and all(len(p.hand) == 0 for p in self.players)

    def winners(self) -> List[int]:
        """
        Seats with the highest score. More than one means the game is a draw
        (e.g. 60-60 in 2 players); no seat is favoured by index.
        """
        scores = [p.score() for p in self.players]
        top = max(scores)
        return [i for i, s in enumerate(scores) if s == top]

    def leaders(self) -> List[tuple[int, int]]:
        scores = [(p.score(), i) for i, p in enumerate(self.players)]
        return sorted(scores, reverse=True)

    def __repr__(self):
        result = []
        for i in range(len(self.players)):
            result.append(f"Player {i}: {self.players[i]}")
        result.append(f"Briscola: {self.briscola}")
        result.append(f"Action on: {self.action_on}")
        result.append(f"Deck: {len(self.deck.cards)}, Trick: {self.trick}")
        result.append("Scores: " + " ".join(str(p.score()) for p in self.players))
        return "\n".join(result)
