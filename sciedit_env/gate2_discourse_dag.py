"""Forward content-type overlap and penalties for discourse and rhythm defects."""
import math
import re

from .features_fast import mattr
from .lexicon import LINK, META_MODIFIER_SET, TRANSITION_FRAMING_CUES

TAIL = re.compile(r"^\s*(?:overall|taken together|collectively|in summary|to summarize)\b|"
                  r",\s*(?:thereby\s+)?(?:highlighting|underscoring|demonstrating|emphasizing|"
                  r"paving the way|shedding light|offering valuable insights)\b", re.I)
BOUNDARY = re.compile(r"^(?:" + "|".join(sorted(TRANSITION_FRAMING_CUES)) + r")\s*,", re.I)
META_WORD = re.compile(r"[a-z]+(?:-[a-z]+)*", re.I)


def edge(a, b):
    shared = len(a & b)
    return (.4*shared/math.sqrt(max(1,len(a)*len(b)))
            + .4*shared/max(1,len(a)+len(b)-shared))


def forward_dag(entities, sentences):
    return [[edge(a,b) + .2*bool(j == i+1 and LINK.match(sentences[j])) if j > i else 0.
             for j,b in enumerate(entities)] for i,a in enumerate(entities)]


def discourse(passage, nominal_ceiling):
    sentences, lengths = passage.sentences, passage.lengths
    n = len(lengths)
    graph = forward_dag(passage.entities, sentences)
    root = sum(graph[0])/(n-1)
    # Compute the very same terminal column before adding its adjacent marker.
    sink = max(0., (sum(row[-1] for row in graph)-.2*bool(LINK.match(sentences[-1])))/(n-1))
    diverse = mattr(passage.words)
    diversity_factor = min(1., max(0., (diverse-.30)/.45))
    first, last = passage.entities[0], passage.entities[-1]
    root_types = first.intersection(set.union(*passage.entities[1:]))
    sink_types = last.intersection(set.union(*passage.entities[:-1]))
    connectivity = diversity_factor * (
        .22*math.tanh(root/.10)*min(1.,len(root_types)/2)
        + .24*math.tanh(sink/.10)*min(1.,len(sink_types)/2))
    boundary = (sentences[0], sentences[-1])
    mod_count = sum(w in META_MODIFIER_SET for s in boundary for w in META_WORD.findall(s.lower()))
    openers = sum(bool(BOUNDARY.match(s)) for s in boundary)
    hollow = bool(TAIL.search(sentences[-1]))
    disconnected = not any(passage.entities[-1] & previous for previous in passage.entities[:-1])
    monotone = sum(all(20 <= k <= 32 for k in lengths[i:i+3]) for i in range(n-2))
    staccato = sum(k < 8 for k in lengths)/n
    penalties = dict(hollow=.61*hollow, disconnected=.22*disconnected,
                     boundary=.12*min(4,mod_count+openers),
                     stacking=.18*sum(c > 3 for c in passage.chains)/n,
                     nominal=.025*max(0.,passage.nominal_rate-nominal_ceiling),
                     monotone=.20*monotone/max(1,n-2),
                     staccato=1.1*max(0.,staccato-.20),
                     buzz=.10*min(4,passage.buzz_count), diversity=.3*(1-diversity_factor))
    return dict(dag_root_out=root, dag_sink_in=sink, mattr=diverse,
                connectivity=connectivity, penalties=penalties,
                reward=connectivity-sum(penalties.values()))
