from lib.briscola.game import BriscolaCard, BriscolaDeck, BriscolaGame

def test_shuffle_seeding():
	for seed in range(1_000):
		a = BriscolaDeck()
		b = BriscolaDeck()
		a.shuffle(seed)
		b.shuffle(seed)
		for (l, r) in zip(a.cards, b.cards):
			assert l == r

def test_trick_scoring():
	game = BriscolaGame()
	game.trick = [BriscolaCard("batons", 7),BriscolaCard("batons", 1)]
	_, winning_card = game.trick_winner()
	assert BriscolaCard("batons", 1) == winning_card


def _play_random(game, rng):
    """Play a full game with random legal moves (scoring the final trick, as the env does)."""
    while not (game.game_over() and not game.trick):
        if game.should_score_trick():
            game.score_trick()
            if game.needs_redeal():
                game.redeal()
            continue
        hand = game.players[game.action_on].hand
        game.play(hand[int(rng.integers(len(hand)))])


def test_winner_draws_first_and_last_drawer_gets_briscola():
    import numpy as np

    for players in (2, 4):
        for seed in range(200):
            game = BriscolaGame(players=players, seed=seed)
            rng = np.random.default_rng(seed)
            while not (game.game_over() and not game.trick):
                if game.should_score_trick():
                    winner = game.score_trick()
                    assert game.action_on == winner
                    if game.needs_redeal():
                        deck_before = list(game.deck.cards)
                        briscola = game.briscola
                        order = game.trick_order()
                        game.redeal()
                        got = {
                            s: game.players[s].hand[-1] for s in range(players)
                        }
                        if len(deck_before) < players:
                            # short deck: briscola is the last card, last in draw order
                            assert got[order[-1]] == briscola
                            for i, seat in enumerate(order[:-1]):
                                assert got[seat] == deck_before[i]
                        else:
                            for i, seat in enumerate(order):
                                assert got[seat] == deck_before[i]
                    continue
                hand = game.players[game.action_on].hand
                game.play(hand[int(rng.integers(len(hand)))])


def test_no_seat_always_gets_the_briscola():
    import numpy as np

    last = {2: set(), 4: set()}
    for players in (2, 4):
        for seed in range(300):
            game = BriscolaGame(players=players, seed=seed)
            rng = np.random.default_rng(seed)
            _play_random(game, rng)
            # the briscola ends up in someone's pile; seat of owner varies
            for i, p in enumerate(game.players):
                if game.briscola in p.pile:
                    last[players].add(i)
    assert last[2] == {0, 1}
    assert last[4] == {0, 1, 2, 3}


def test_all_cards_accounted_for():
    import numpy as np

    for seed in range(100):
        game = BriscolaGame(players=4, seed=seed)
        _play_random(game, np.random.default_rng(seed))
        piles = [c for p in game.players for c in p.pile]
        assert len(piles) == 40
        assert sum(p.score() for p in game.players) == 120


def test_winners_handles_ties_without_seat_bias():
    game = BriscolaGame(players=2)
    game.players[0].pile = [BriscolaCard("coins", 1), BriscolaCard("cups", 3)]  # 21
    game.players[1].pile = [BriscolaCard("swords", 1), BriscolaCard("batons", 3)]  # 21
    assert game.winners() == [0, 1]
    game.players[1].pile.append(BriscolaCard("coins", 10))
    assert game.winners() == [1]


def test_game_seed_is_reproducible_and_independent_of_global_rng():
    import numpy as np

    np.random.seed(1)
    a = BriscolaGame(players=4, seed=7)
    np.random.seed(2)
    b = BriscolaGame(players=4, seed=7)
    assert a.briscola == b.briscola
    assert all(x.hand == y.hand for x, y in zip(a.players, b.players))


def test_env_reset_reproducible():
    from lib.briscola_env.briscola_env import BriscolaEnv

    def run(seed):
        env = BriscolaEnv(num_players=4)
        env.reset(seed=seed)
        first = [env.game.briscola, env.agent_selection]
        env.reset()  # unseeded follow-up draws from the same stream
        return first + [env.game.briscola, env.agent_selection]

    assert run(3) == run(3)


def _reference_trick_winner(trick, first_seat, trump, n):
    """Independent formulation: trump beats lead suit beats everything else, then card strength."""
    lead = trick[0].suit

    def key(card):
        tier = 2 if card.suit == trump else 1 if card.suit == lead else 0
        return (tier, card.strength() if tier else 0)

    best = max(range(len(trick)), key=lambda i: (key(trick[i]), -i))
    return (first_seat + best) % n, trick[best]


def test_trick_winner_matches_reference_over_random_games():
    import numpy as np

    tricks = 0
    for players in (2, 4):
        for seed in range(300):
            game = BriscolaGame(players=players, goes_first=seed % players, seed=seed)
            rng = np.random.default_rng(seed)
            while not (game.game_over() and not game.trick):
                if game.should_score_trick():
                    expected = _reference_trick_winner(
                        game.trick, game.trick_order()[0], game.trump_suit(), players
                    )
                    assert game.trick_winner() == expected
                    game.score_trick()
                    tricks += 1
                    if game.needs_redeal():
                        game.redeal()
                    continue
                hand = game.players[game.action_on].hand
                game.play(hand[int(rng.integers(len(hand)))])
    assert tricks == 300 * (20 + 10)


def test_strength_order():
    ranks_high_to_low = [1, 3, 10, 9, 8, 7, 6, 5, 4, 2]
    strengths = [BriscolaCard("cups", r).strength() for r in ranks_high_to_low]
    assert strengths == sorted(strengths, reverse=True)
    assert sum(BriscolaCard("cups", r).score() for r in range(1, 11)) == 30
