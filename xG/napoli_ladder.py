"""How likely was Napoli's 0-0 at Sassuolo (Serie A 2026/27, matchday 13), using only what Tuttonapoli published?

For each piece of published information (the "rungs" of the ladder), the search finds the list of 21 shots that honours
everything published so far with the largest chance of scoring zero (worst case) and with the smallest (best case).
Best cases come with two choices of walls for a single shot: the smallest and largest real shot, or the 1st and 99th
percentile, both from Understat's Premier League 2025/26 non-penalty shots. Shots are independent; xG at face value.

The search code is copied unchanged from the analysis notebook (tuttonapoli_xg.ipynb), where it was checked.

    from napoli_ladder import build_ladder
    ladder = build_ladder("../data/raw/understat_eng_2025_26_shots.csv")
"""
from itertools import combinations, groupby, product

import numpy as np
import pandas as pd
from scipy.stats import poisson_binom

# what the two articles published
n_shots = 21
total_xg = 1.51
published_open_play, published_set_pieces = 0.66, 0.86
player_xg = {"McTominay": 0.42, "Rrahmani": 0.36, "Hojlund": 0.16, "Neres": 0.02}
chance_floor = 0.35          # Rrahmani's chance, "circa 0,4", read as rounded to one decimal: at least 0.35, at most his 0.36

# 0.66 + 0.86 adds to 1.52, not 1.51: with the total held at 1.51, the only pair of group totals that honours all three
# published figures sits at the bottom edge of both rounding ranges
group_xg = {"open play": round(published_open_play - 0.005, 3), "set pieces": round(published_set_pieces - 0.005, 3)}
open_xg = group_xg["open play"]
player_xg["everyone else"] = round(total_xg - sum(player_xg.values()), 3)
players, player_total = list(player_xg), np.array(list(player_xg.values()))
rrahmani = players.index("Rrahmani")
rest = [i for i in range(len(players)) if i != rrahmani]
rest_total = player_total[rest]
tiny = 1e-12
assert abs(sum(group_xg.values()) - total_xg) < 1e-9 and abs(player_total.sum() - total_xg) < 1e-9


# ---- copied unchanged from the analysis notebook ----

def goal_distribution(shot_xg):
    """
    Probability of scoring exactly 0, 1, ..., n goals, given the xG of each shot.
    Shots are treated as independent. Returns fractions between 0 and 1.
    (Same as goal_probabilities in the hook notebook, without the printing.)
    """
    shot_xg = np.asarray(shot_xg, dtype=float)
    if np.isnan(shot_xg).any():
        raise ValueError("shot_xg contains missing values")
    if ((shot_xg < 0) | (shot_xg > 1)).any():
        raise ValueError("every shot xG must be between 0 and 1")
    goals = np.arange(len(shot_xg) + 1)
    if len(shot_xg) == 0:
        return pd.Series([1.0], index=pd.Index(goals, name="goals"), name="probability")
    probabilities = poisson_binom.pmf(goals, p=shot_xg)
    return pd.Series(probabilities, index=pd.Index(goals, name="goals"), name="probability")


def goal_bands(shot_xg):
    """Chance of scoring 0, 1, 2 and 3 or more goals, in percent."""
    distribution = goal_distribution(shot_xg)
    return {"p_zero_pct": 100 * distribution.loc[0], "p_one_pct": 100 * distribution.loc[1],
            "p_two_pct": 100 * distribution.loc[2], "p_three_plus_pct": 100 * distribution.loc[3:].sum()}


def lumpiest_split(total, count, floor, cap):
    """Most uneven way to split `total` into `count` shots that each sit between `floor` and `cap`."""
    assert count * floor <= total <= count * cap, "no split fits between the floor and the cap"
    shots = np.full(count, floor)
    spare = total - count * floor
    shots_at_cap = int(round(spare / (cap - floor), 9) // 1)
    shots[:shots_at_cap] = cap
    if shots_at_cap < count:
        shots[shots_at_cap] += spare - shots_at_cap * (cap - floor)
    return shots


def describe_shots(shots):
    parts = []
    for value, group in groupby(np.sort(shots)[::-1]):
        count = len(list(group))
        parts.append(f"{value:.3g}" if count == 1 else f"{count} x {value:.3g}")
    return " + ".join(parts)


def share_out(shot_count, parts):
    """Every way to share `shot_count` shots between `parts` players, each with at least one shot."""
    cuts = np.array(list(combinations(range(1, shot_count), parts - 1)), dtype=int).reshape(-1, parts - 1)
    edges = np.hstack([np.zeros((len(cuts), 1), dtype=int), cuts, np.full((len(cuts), 1), shot_count)])
    return np.diff(edges, axis=1)


def check_totals(shots):
    """The list must honour every published total; returns its xG."""
    player, group, xg = shots
    assert len(xg) == n_shots and np.allclose([xg[player == i].sum() for i in range(len(players))], player_total)
    assert np.isclose(xg[group == 0].sum(), open_xg) and np.isclose(xg[group == 1].sum(), total_xg - open_xg)
    return xg


def lumpy_end(class_total, shot_count, open_total, floor, cap):
    """The list with the smallest chance of zero when every class and the open play group add up to their totals and no shot tops `cap`.

    Same corner search as for the players, now with a cap that can bind. Inside a group a class packs its spare xG into as
    many shots at the cap as it can, plus one shot with the remainder. What is left to choose is how much of each class's
    spare xG goes to open play: all but one class sit at a breakpoint (nothing, everything, or a whole number of capped shots).
    Returns one (class, group, xG) triple per shot; group 0 is open play."""
    class_total, capacity = np.asarray(class_total, dtype=float), cap - floor
    classes = len(class_total)
    counts = share_out(shot_count, classes)
    spare = class_total - counts * floor
    keep = (spare >= -tiny).all(axis=1)
    counts, spare = counts[keep], np.maximum(spare[keep], 0)
    if len(counts) == 0:
        return None                                                  # the classes cannot all fit their floors in this many shots
    open_counts = np.arange(shot_count + 1)
    open_spare = open_total - open_counts * floor                    # open play xG left once its shots are at the floor

    def pack(extra):
        """Spare xG held in one group as unevenly as possible: shots at the cap, then one shot with the rest."""
        capped = np.floor(extra / capacity + 1e-9)
        left = extra - capped * capacity
        left = np.where(left > tiny, left, 0.0)
        gain = lambda xg: np.log1p(-(floor + xg)) - np.log1p(-floor)   # what a shot above the floor adds to log P(0)
        return capped * gain(capacity) + gain(left), capped + (left > 0)

    most_capped = [int((spare[:, i] / capacity).max() + 1e-9) for i in range(classes)]
    breakpoints = [np.stack([np.zeros(len(spare)), spare[:, i]]
                            + [side for j in range(1, most_capped[i] + 1)
                               for side in (np.full(len(spare), j * capacity), spare[:, i] - j * capacity)], axis=1)
                   for i in range(classes)]
    best = {"log_zero": np.inf}
    for cut in range(classes):                                       # the class that may sit between breakpoints
        others = [i for i in range(classes) if i != cut]
        for picks in product(*[range(breakpoints[i].shape[1]) for i in others]):
            to_open = np.stack([breakpoints[i][:, pick] for i, pick in zip(others, picks)], axis=1)
            to_set = spare[:, others] - to_open
            valid = ((to_open >= -tiny) & (to_set >= -tiny)).all(axis=1)
            log_open, bigs_open = pack(np.maximum(to_open, 0))
            log_set, bigs_set = pack(np.maximum(to_set, 0))
            valid &= (bigs_open + bigs_set <= counts[:, others]).all(axis=1)
            cut_open = open_spare[None, :] - to_open.sum(axis=1)[:, None]
            cut_set = spare[:, [cut]] - cut_open
            log_cut_open, bigs_cut_open = pack(np.maximum(cut_open, 0))
            log_cut_set, bigs_cut_set = pack(np.maximum(cut_set, 0))
            fits = (valid[:, None] & (cut_open >= -tiny) & (cut_set >= -tiny) & (bigs_cut_open + bigs_cut_set <= counts[:, [cut]])
                    & (bigs_open.sum(axis=1)[:, None] + bigs_cut_open <= open_counts)
                    & (bigs_set.sum(axis=1)[:, None] + bigs_cut_set <= shot_count - open_counts))
            log_zero = (shot_count * np.log1p(-floor) + (log_open + log_set).sum(axis=1)[:, None] + log_cut_open + log_cut_set)
            log_zero = np.where(fits, log_zero, np.inf)
            row, open_count = np.unravel_index(np.argmin(log_zero), log_zero.shape)
            if log_zero[row, open_count] < best["log_zero"] - 1e-15:
                to_open_row = dict(zip(others, to_open[row])) | {cut: cut_open[row, open_count]}
                best = {"log_zero": float(log_zero[row, open_count]), "row": row, "open_count": open_count, "to_open": to_open_row}
    if not np.isfinite(best["log_zero"]):
        return None
    row, shots = best["row"], []
    for i in range(classes):                                         # lay the winning list out shot by shot
        for group, extra in ((0, best["to_open"][i]), (1, spare[row, i] - best["to_open"][i])):
            capped = int(np.floor(extra / capacity + 1e-9))
            shots += [(i, group, cap)] * capped
            if extra - capped * capacity > tiny:
                shots.append((i, group, floor + extra - capped * capacity))
    floors_in_open = best["open_count"] - sum(group == 0 for _, group, _ in shots)
    for i in range(classes):
        for _ in range(counts[row, i] - sum(c == i for c, _, _ in shots)):
            group = 0 if floors_in_open > 0 else 1
            floors_in_open -= group == 0
            shots.append((i, group, floor))
    assert len(shots) == shot_count and floors_in_open == 0
    return tuple(np.array(column) for column in zip(*shots))


def flat_bound(class_total, shot_count, floor, cap):
    """The best chance of zero (as a log) any list can reach with equal shots inside each class, ignoring the open play total."""
    class_total = np.asarray(class_total, dtype=float)
    counts = share_out(shot_count, len(class_total))
    level = class_total / counts
    keep = ((level >= floor) & (level <= cap)).all(axis=1)
    return (counts[keep] * np.log1p(-level[keep])).sum(axis=1).max() if keep.any() else -np.inf


def flat_end(class_total, shot_count, open_total, floor, cap):
    """The list with the largest chance of zero: equal shots inside each class, nudged just enough to meet the open play total.

    The nudge is a first-order step, so the caller compares the result with flat_bound. Returns None if nothing fits."""
    class_total = np.asarray(class_total, dtype=float)
    counts = share_out(shot_count, len(class_total))
    level = class_total / counts
    keep = ((level >= floor) & (level <= cap)).all(axis=1)
    counts, level = counts[keep], level[keep]
    if len(counts) == 0:
        return None
    bound = (counts * np.log1p(-level)).sum(axis=1)
    best = {"log_zero": -np.inf}
    for row in np.argsort(-bound):
        if bound[row] <= best["log_zero"]:
            break
        n, p = counts[row], level[row]
        opened = np.array(list(product(*[range(c + 1) for c in n])))                 # open play shots per class: every possibility
        room = opened * (n - opened) * (1 - p) ** 2 / n                              # how freely a class can swap open play xG for set piece xG
        gap = open_total - opened @ p                                                # open play xG still missing at equal shots
        move = np.divide(gap, room.sum(axis=1), out=np.zeros_like(gap), where=room.sum(axis=1) > 0)
        open_value = np.where(opened > 0, p + move[:, None] * (n - opened) * (1 - p) ** 2 / n, p)
        set_value = np.where(opened < n, p - move[:, None] * opened * (1 - p) ** 2 / n, p)
        fits = ((room.sum(axis=1) > 0) | (np.abs(gap) < 1e-9)) & (np.minimum(open_value, set_value) >= floor).all(axis=1) \
            & (np.maximum(open_value, set_value) <= cap).all(axis=1)
        log_zero = (opened * np.log1p(-open_value) + (n - opened) * np.log1p(-set_value)).sum(axis=1)
        if fits.any():
            pick = int(np.argmax(np.where(fits, log_zero, -np.inf)))
            if log_zero[pick] > best["log_zero"]:
                best = {"log_zero": float(log_zero[pick]), "n": n, "opened": opened[pick],
                        "open_value": open_value[pick], "set_value": set_value[pick]}
    if not np.isfinite(best["log_zero"]):
        return None
    n, opened = best["n"], best["opened"]
    shots = [(i, group, value) for i in range(len(class_total))
             for group, value, count in ((0, best["open_value"][i], opened[i]), (1, best["set_value"][i], n[i] - opened[i]))
             for _ in range(count)]
    return tuple(np.array(column) for column in zip(*shots))


def with_rrahmani(others, rrahmani_shots):
    """Put Rrahmani's shots, as (group, xG) pairs, back next to the other players' list."""
    player = np.array([rest[i] for i in others[0]] + [rrahmani] * len(rrahmani_shots))
    group = np.concatenate([others[1], [g for g, _ in rrahmani_shots]])
    xg = np.concatenate([others[2], [value for _, value in rrahmani_shots]])
    return player, group, xg


def best_with_chance(kind, floor, wall_cap, chance_floor, rest_cap=np.inf):
    """Best list when Rrahmani's biggest shot is a set piece worth at least `chance_floor` and no shot is bigger.

    He takes one shot or a few: the more he takes, the less his biggest can be. For each number of shots, and each number of
    the small ones in open play, search the other four players and keep the most extreme list. For the flat end the winner
    is checked against the best any list could do without the open play total. Every other shot can also be capped at
    `rest_cap` (no cap unless given)."""
    total, winner, ceilings = player_total[rrahmani], None, []
    for shots in range(1, 2 + int((total - chance_floor) / floor + 1e-9)):
        if kind == "lumpy":
            biggest, small = total - (shots - 1) * floor, floor
        else:
            biggest = total if shots == 1 else chance_floor
            small = (total - biggest) / max(shots - 1, 1)
        if not chance_floor - tiny <= biggest <= wall_cap + tiny or (shots > 1 and not floor - tiny <= small <= biggest + tiny):
            continue
        if kind == "flat":
            ceilings.append(np.log1p(-biggest) + (shots - 1) * np.log1p(-small) + flat_bound(rest_total, n_shots - shots, floor, min(wall_cap, rest_cap)))
        for small_in_open in range(shots):
            search = lumpy_end if kind == "lumpy" else flat_end
            others = search(rest_total, n_shots - shots, open_xg - small_in_open * small, floor, min(wall_cap, biggest, rest_cap))
            if others is None:
                continue
            candidate = with_rrahmani(others, [(1, biggest)] + [(0, small)] * small_in_open + [(1, small)] * (shots - 1 - small_in_open))
            log_zero = np.log1p(-candidate[2]).sum()
            if winner is None or (log_zero < winner[0] if kind == "lumpy" else log_zero > winner[0]):
                winner = (log_zero, candidate)
    assert winner is not None, f"no list of {n_shots} shots fits under a cap of {rest_cap}"
    if kind == "flat":
        assert winner[0] > max(ceilings) - 1e-4, "the nudged list should sit within a hair of the bound"
    return winner[1]


def check_biggest_chance(shots):
    """The list must honour every published total, and Rrahmani's biggest shot must be a set piece, big enough and the biggest."""
    xg = check_totals(shots)
    player, group, _ = shots
    top = xg[player == rrahmani].max()
    assert top >= chance_floor - 1e-9 and xg.max() <= top + 1e-9, "Rrahmani's chance must be the biggest shot"
    assert group[(player == rrahmani) & (xg == top)][0] == 1, "his chance must be a set piece"
    return xg


def check_rest_low(shots, cap_on_rest):
    """On top of check_biggest_chance: every shot except Rrahmani's chance must sit at or below the cap."""
    xg = check_biggest_chance(shots)
    player, _, _ = shots
    chance = np.flatnonzero(player == rrahmani)[xg[player == rrahmani].argmax()]
    assert np.delete(xg, chance).max() <= cap_on_rest + 1e-9, "a shot other than Rrahmani's chance is above the cap"
    return xg


# ---- the ladder ----

def real_shot_facts(shots_path):
    """Walls for a single shot and the average shot, from Understat's shots (penalties and own goals left out)."""
    shots = pd.read_csv(shots_path, usecols=["xG", "situation"])
    shots = shots[shots["xG"] != 0]                    # own goals carry an xG of zero and are not shots
    known = {"OpenPlay", "FromCorner", "SetPiece", "DirectFreekick", "Penalty"}
    assert shots["situation"].isin(known).all(), "a situation value is not one of Understat's five"
    non_penalty_xg = shots.loc[shots["situation"] != "Penalty", "xG"]
    walls = {"smallest and largest real shot": (non_penalty_xg.min(), non_penalty_xg.max()),
             "1st and 99th percentile": (non_penalty_xg.quantile(0.01), non_penalty_xg.quantile(0.99))}
    return walls, non_penalty_xg.mean()


def by_player(shots, flat=False, keep_rrahmani=False):
    """One entry per player, e.g. 'McTominay 0.42; Hojlund 0.0824 + 14 x 0.00554'.

    For the flat lists the nudges are far below the rounding, so equal shots are shown (Rrahmani's as they are, if asked)."""
    player, _, xg = shots
    if flat:
        xg = np.array([x if keep_rrahmani and i == rrahmani else player_total[i] / (player == i).sum() for i, x in zip(player, xg)])
    return "; ".join(f"{name} {describe_shots(xg[player == i])}" for i, name in enumerate(players))


def rung_table(rung, cases, describe, check):
    """One row per case: the shots in words and the chance of 0, 1, 2, 3+ goals (%)."""
    rows = {name: {"shots": describe(name, shots), "shot_count": n_shots, "total_xg": check(shots).sum(), **goal_bands(check(shots))}
            for name, shots in cases.items()}
    table = pd.DataFrame.from_dict(rows, orient="index").sort_values("p_zero_pct", ascending=False)
    return table.assign(rung=rung).rename_axis("case").reset_index().set_index(["rung", "case"])


def build_ladder(shots_path, walls=None):
    """The whole ladder: for each rung, the worst case and the best case for each choice of walls.

    `shots_path` is Understat's shot file; `walls` replaces the walls taken from it (for tests only)."""
    data_walls, average_shot = real_shot_facts(shots_path)
    walls = walls or data_walls
    wall_floor, wall_cap = walls["smallest and largest real shot"]
    plain = lambda shots: np.asarray(shots, dtype=float)
    tables = []

    # totals only: 21 shots adding up to 1.51
    cases = {f"worst case: {n_shots} equal shots (flat)": np.full(n_shots, total_xg / n_shots)}
    for wall_name, (floor, cap) in walls.items():
        cases[f"best case: lumpy, walls at {wall_name}"] = lumpiest_split(total_xg, n_shots, floor, cap)
    tables.append(rung_table("totals only", cases, lambda name, shots: describe_shots(shots), plain))

    # plus the split: open play and set pieces, with any number of the 21 shots in each
    def inside_groups(open_count, floor=None, cap=None):
        counts = {"open play": open_count, "set pieces": n_shots - open_count}
        if floor is None:                                              # flat: equal shots inside each group
            return {name: np.full(counts[name], group_xg[name] / counts[name]) for name in group_xg}
        parts = {}
        for name, count in counts.items():
            group_cap = min(cap, group_xg[name])
            if not count * floor <= group_xg[name] <= count * group_cap:
                return None
            parts[name] = lumpiest_split(group_xg[name], count, floor, group_cap)
        return parts

    zero = lambda parts: np.prod(1 - np.concatenate(list(parts.values())))
    open_counts = range(1, n_shots)
    split_cases = {"worst case: flat inside each group": inside_groups(max(open_counts, key=lambda count: zero(inside_groups(count))))}
    for wall_name, (floor, cap) in walls.items():
        options = {count: inside_groups(count, floor, cap) for count in open_counts}
        options = {count: parts for count, parts in options.items() if parts is not None}
        split_cases[f"best case: lumpy, walls at {wall_name}"] = options[min(options, key=lambda count: zero(options[count]))]
    tables.append(rung_table("plus the split", split_cases,
                             lambda name, parts: "; ".join(f"{group} {describe_shots(xg)}" for group, xg in parts.items()),
                             lambda parts: np.concatenate(list(parts.values()))))

    # plus the players: the four published players, everyone else gets the rest, and the split still holds
    cases = {"worst case: equal shots inside each player": flat_end(player_total, n_shots, open_xg, wall_floor, wall_cap)}
    for wall_name, (floor, cap) in walls.items():
        cases[f"best case: lumpy, walls at {wall_name}"] = lumpy_end(player_total, n_shots, open_xg, floor, cap)
    assert flat_bound(player_total, n_shots, wall_floor, wall_cap) - np.log1p(-check_totals(cases[next(iter(cases))])).sum() < 1e-4
    tables.append(rung_table("plus the players", cases, lambda name, shots: by_player(shots, flat=name.startswith("worst")), check_totals))

    # plus the biggest chance: Rrahmani's set piece, worth at least 0.35, is the biggest shot of the match
    cases = {"worst case: equal shots inside each player": best_with_chance("flat", wall_floor, wall_cap, chance_floor)}
    for wall_name, (floor, cap) in walls.items():
        cases[f"best case: lumpy, walls at {wall_name}"] = best_with_chance("lumpy", floor, cap, chance_floor)
    tables.append(rung_table("plus the biggest chance", cases, lambda name, shots: by_player(shots, name.startswith("worst"), True),
                             check_biggest_chance))

    # plus the rest is low: every other shot at or below the average real shot
    cases = {"worst case: equal shots inside each player": best_with_chance("flat", wall_floor, wall_cap, chance_floor, average_shot)}
    for wall_name, (floor, cap) in walls.items():
        cases[f"best case: lumpy, walls at {wall_name}"] = best_with_chance("lumpy", floor, cap, chance_floor, average_shot)
    tables.append(rung_table("plus the rest is low", cases, lambda name, shots: by_player(shots, name.startswith("worst"), True),
                             lambda shots: check_rest_low(shots, average_shot)))

    return pd.concat(tables)
