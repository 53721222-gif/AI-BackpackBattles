"""MAP-Elites with complete-game quality and explicit evaluation epochs."""
from copy import deepcopy
from dataclasses import dataclass
import math

from backpack_v2.purchase_policy import Genome


@dataclass
class Elite:
    genome: Genome
    quality: float
    niche: tuple
    epoch: str
    evaluation: dict

    def to_record(self):
        return dict(genome=self.genome.to_record(),quality=self.quality,niche=list(self.niche),
                    epoch=self.epoch,evaluation=deepcopy(self.evaluation))


class MapElites:
    def __init__(self,epoch):self.epoch=epoch;self.cells={};self.visits={};self.insertions=0

    def insert(self,genome,evaluation):
        if evaluation['epoch']!=self.epoch:raise ValueError('Cannot compare fitness from different opponent epochs')
        quality=float(evaluation['quality'])
        if not math.isfinite(quality):raise ValueError('Invalid complete-game quality')
        if evaluation.get('errors'):raise ValueError('Failed episodes cannot enter the quality archive')
        if not evaluation.get('all_terminal'):raise ValueError('Truncated episodes cannot enter the quality archive')
        niche=tuple(evaluation['niche'])
        self.visits[niche]=self.visits.get(niche,0)+1
        old=self.cells.get(niche)
        # No money, hearts, novelty bonus, or static item value is a quality term.
        better=old is None or quality>old.quality or (quality==old.quality and genome.identifier<old.genome.identifier)
        if better:
            self.cells[niche]=Elite(genome,quality,niche,self.epoch,deepcopy(evaluation));self.insertions+=1
        return better

    def parent(self,rng):
        if not self.cells:raise ValueError('Empty parent archive')
        # One vote per niche; a populous/successful strategy cannot get more
        # parent probability merely by producing many near-identical children.
        return rng.choice([self.cells[k] for k in sorted(self.cells)]).genome

    def champion(self):
        if not self.cells:raise ValueError('No completed policies')
        return min(self.cells.values(),key=lambda e:(-e.quality,e.genome.identifier))

    def records(self):return [self.cells[k].to_record() for k in sorted(self.cells)]
