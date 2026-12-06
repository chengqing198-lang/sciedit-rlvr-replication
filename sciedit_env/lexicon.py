"""Deterministic passage tokenization and structural vocabularies."""
import re

BUZZ = tuple("""delve delves delving delved underscore underscores underscoring
underscored showcase showcases showcasing showcased pivotal multifaceted intricate
meticulous meticulously commendable realm tapestry foster fostering fosters harness
harnessing leverage leveraging nuanced paramount testament interplay crucial
comprehensive groundbreaking notably""".split())
WORD_PATTERN = r"(?:[^\W\d_]|\d+(?:[.,]\d+)*)+"
WORD = re.compile(WORD_PATTERN)
TOKEN = re.compile(WORD_PATTERN + r"|[^\s]")
PROTECTED = re.compile(
    r"(?i:\b(?:et\s+al|figs?|eqs?|sec|vs|cf|ca|approx|spp?|var|al|dr|prof|no)\."
    r"|\b(?:i\.e\.|e\.g\.))|\b[A-Z]\.|(?<=\d)\.(?=\d)"
)
END = re.compile(r"""[.!?]+(?:["'”’\)\]]+)?(?=\s|$)""")
PARTICIPLE = re.compile(r"(?:^|[,;:—–])\s*[\"'“‘(]*\b[a-z]+ing\b", re.I)
NOMINAL = re.compile(r"(?:tion|sion|ment|ness|ity|ance|ence)$")
NUMBER = re.compile(r"(?<!\d)[+−-]?\d+(?:[.,]\d+)*(?:[eE][+−-]?\d+)?(?:\s*[%‰])?")
CLOSED = frozenset("""
a an the this that these those some any each every either neither all both enough few fewer
fewest many more most much several such another other others little less least same own no
none one ones two three first second last next following i me my mine myself we us our ours
ourselves you your yours yourself yourselves he him his himself she her hers herself it its
itself they them their theirs themselves oneself who whom whose which what whoever whomever
whatever whichever somebody someone something anybody anyone anything everybody everyone
everything nobody nothing somewhere elsewhere anywhere everywhere here there where wherever
when whenever why how however hence thus then than so too very almost already also always
ever never often sometimes usually rarely still even only just quite rather nearly merely
not nor and or but yet for if whether because since although though unless until while whilst
whereas once as lest provided providing despite albeit moreover furthermore additionally
nevertheless nonetheless conversely therefore otherwise indeed instead accordingly perhaps
about above across after against along alongside amid amidst among amongst around at before
behind below beneath beside besides between beyond by concerning considering depending
down during except excepting excluding from in including inside into like minus near of off
on onto opposite out outside over past per plus regarding round save through throughout
till to toward towards under underneath unlike up upon via versus vs with within without
according apart away back forth together namely respectively e g ie eg et al am is are was were
be been being have has had having do does did doing done can could may might must shall
should will would ought need dare cannot s t re ve d ll m
""".split())
VERBS = frozenset("""
show shows shown saw see sees seen find finds found indicate indicates suggest suggests
demonstrate demonstrates reveal reveals report reports present presents predict predicts
increase increases decrease decreases vary varies use uses remain remains provide provides
explain explains imply implies yield yields affect affects support supports include includes
require requires compare compares estimate estimates examine examines evaluate evaluates
measure measures test tests observe observes analyze analyse assess lead leads led make
makes made take takes took taken give gives gave given become becomes became differ differs
rise rises rose fall falls fell hold holds held run runs ran get gets got contain contains
allow allows follow follows account accounts occur occurs link links reflect reflects
""".split())
ES_NOUNS = frozenset("species series indices matrices variables values changes rates sites samples sources processes differences responses analyses classes tissues boundaries particles surfaces temperatures approaches".split())
SUBORDINATE = frozenset("which that although though whereas because while whilst since unless whether if".split())

HEADING_META_MODIFIERS = {
    "comprehensive", "unified", "universal", "holistic", "integrated", "systematic",
    "synergistic", "multifaceted", "multiscale", "multi-scale", "multimodal", "multi-modal",
    "multistage", "multi-stage", "end-to-end", "overarching", "novel", "robust",
    "framework", "paradigm", "landscape", "architecture", "roadmap", "blueprint",
    "unraveling", "unpacking", "elucidating", "deciphering", "leveraging", "harnessing",
}

META_MODIFIER_SET = {
    "comprehensive", "unified", "universal", "holistic", "integrated", "systematic",
    "synergistic", "multifaceted", "multiscale", "multi-scale", "multimodal", "multi-modal",
    "multistage", "multi-stage", "multidimensional", "multi-dimensional", "end-to-end",
    "overarching", "novel", "robust", "scalable", "generalizable", "actionable",
    "transformative", "foundational", "interdisciplinary", "transdisciplinary",
    "framework", "paradigm", "landscape", "architecture", "roadmap", "blueprint",
    "nexus", "interplay", "unraveling", "unpacking", "elucidating", "deciphering",
    "bridging", "navigating", "rethinking", "revisiting", "leveraging", "harnessing",
}
TRANSITION_FRAMING_CUES = {
    "overall", "collectively", "taken together", "in summary", "to summarize",
    "building on", "having established", "turning to", "specifically", "importantly",
    "notably", "crucially", "furthermore", "moreover", "additionally", "consequently",
}

STOP = set("""a an the this that these those some any each every either neither all both few many more most much
several such another other others little less least same own no none one two first second last next i me my we us our
ours you your he him his she her hers it its itself they them their theirs who whom whose which what here there where
when why how however hence thus then than so too very almost already also always ever never often sometimes usually
still even only just quite rather not nor and or but yet for if whether because since although though unless until
while whilst whereas once as despite moreover furthermore additionally nevertheless nonetheless conversely therefore
otherwise indeed instead accordingly about above across after against along among around at before behind below
beneath beside besides between beyond by down during except from in including inside into like near of off on onto out
outside over past per plus regarding through throughout to toward towards under up upon via versus vs with within
without together respectively e g ie eg et al am is are was were be been being have has had having do does did doing
done can could may might must shall should will would ought cannot s t overall""".split())
LINK = re.compile(r"^(?:however|similarly|therefore|thus|moreover|furthermore|conversely|in contrast|in addition|together|overall)\b", re.I)
