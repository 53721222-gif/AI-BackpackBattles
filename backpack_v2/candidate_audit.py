"""Opt-in observation of complete solver proposals; never scores or chooses a board."""
from copy import deepcopy
import time


class CandidateAudit:
    def __init__(self):
        self.rows = []
        self._objects = {}
        self.events = []
        self.started = None
        self.budget = None
        self.overhead_s = 0.0

    def start(self, started, budget):
        self.started, self.budget = started, budget

    def observe(self, board, origin, phase, iteration=0):
        if board is None:
            return None
        before = time.monotonic()
        if id(board) in self._objects:
            return self._objects[id(board)][1]
        row = dict(id=len(self.rows), board=deepcopy(board), origin=origin, phase=phase,
                   iteration=iteration, generated_s=before-self.started,
                   within_budget=before-self.started <= self.budget,
                   status="generated_unprocessed", selected=False, eval_count=0,
                   evaluation_history=[])
        self.rows.append(row)
        # Retain the object to prevent Python id reuse, without changing it.
        self._objects[id(board)] = (board, row)
        self.overhead_s += time.monotonic()-before
        return row

    def mark(self, board, status):
        self._objects[id(board)][1]["status"] = status

    def screen(self, boards, raw_scores, scores, selected):
        selected = set(selected)
        for i, (board, raw, score) in enumerate(zip(boards, raw_scores, scores, strict=True)):
            row = self._objects[id(board)][1]
            row.update(raw_surrogate=float(raw), selection_score=float(score), selected=i in selected,
                       status="selected_unassessed" if i in selected else "static_screen_rejected")

    def batch(self, cands, target, reason=None):
        self.events.append(dict(at_s=time.monotonic()-self.started, target=target,
                                candidate_ids=[self._objects[id(c.board)][1]["id"] for c in cands],
                                reason=reason or "completed"))
        if reason:
            return
        for c in cands:
            row = self._objects[id(c.board)][1]
            if c.eval_count:
                row.update(status="race_not_returned", eval_count=c.eval_count,
                           outcomes=list(c.outcomes), margins=list(c.margins),
                           win_rate=c.win_rate, mean_margin=c.mean_margin)
                row["evaluation_history"].append(dict(at_s=time.monotonic()-self.started,
                                                      count=c.eval_count, wins=c.wins_sum))

    def finish(self, winner):
        row = self._objects[id(winner.board)][1]
        row["status"] = "returned"
        self.winner_id = row["id"]

    def export(self):
        return dict(schema=1, budget_s=self.budget, winner_id=self.winner_id,
                    observer_copy_overhead_s=self.overhead_s, candidates=self.rows, events=self.events,
                    scope="Complete proposals before static filtering, including duplicate proposals. "
                          "Partial placements and failed operator attempts returning None are excluded.")
