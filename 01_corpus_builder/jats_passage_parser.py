"""Extract single narrative paragraphs with their scientific anchors."""
import re
from collections import defaultdict
from lxml import etree as ET

ROLES = ("Abstract", "Introduction", "Results", "Discussion")
DROP = set("disp-formula table-wrap table-wrap-group fig fig-group caption supplementary-material ack ref-list fn-group permissions boxed-text disp-quote table graphic inline-graphic ext-link-placeholder media label".split())
WORDS = re.compile(r"\b[\w]+(?:[’'-][\w]+)*\b", re.UNICODE)
NUM = r"(?:[−+\-]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+)(?:[eE][+−-]?\d+|\s*[×·]\s*10\s*(?:\^\s*[+−-]?\d+|[⁺⁻]?[⁰¹²³⁴⁵⁶⁷⁸⁹]+))?)"
NUMBER = re.compile(NUM + r"(?:\s*[%‰])?")
UNIT = re.compile(r"(" + NUM + r")\s*(" +
                  r"(?:[fpnμµumcdkMG]?(?:mol|Pa|Hz|Gy|Sv|V|A|W|J|g|m|L|l|M|s|N)|mmHg|ppm|ppb|bp|kbp|Mb|kDa|Da|eV|K|°\s*[CF]|°|%|‰|years?|months?|weeks?|days?|hours?|minutes?|seconds?|min|ms|hr|h)"
                  r"(?:[⁻⁺]?[⁰¹²³⁴⁵⁶⁷⁸⁹]+|\^?[−-]\d+)?(?:\s*[/·]\s*[a-zA-Zμµ]+(?:[⁻⁺]?[⁰¹²³⁴⁵⁶⁷⁸⁹]+|[−-]\d+)?|\s+[a-zA-Zμµ]{1,4}(?:[⁻][⁰¹²³⁴⁵⁶⁷⁸⁹]+|[−-]\d+))*)(?!\w)")
PV = re.compile(r"(?<!\w)[pP]\s*(?:[-‐ ]?value\s*)?(<=|>=|[<>=≤≥≦≧])\s*(" + NUM + r")", re.I)
CI = re.compile(r"(?:\d+(?:\.\d+)?\s*%\s*(?:C\.?I\.?s?\b|confidence\s+intervals?)|(?:CIs?\b|confidence intervals?)\s*(?:of\s*)?\(?\d+(?:\.\d+)?\s*%\)?)"
                r"(?:\s*[:,=]?\s*[\[(]?\s*" + NUM + r"\s*(?:[,;–—−-]|\bto\b|\band\b)\s*" + NUM + r"[\])]?)?", re.I)
NC = r"\d+[a-z]?(?:\s*[,;–—−-]\s*\d+[a-z]?)*"
BR = re.compile(r"\[\s*" + NC + r"\s*\]")
YEAR = r"(?:18|19|20)\d{2}[a-z]?"
AY = re.compile(r"\((?=[^()\n]{1,550}\))(?=[^()\n]*(?<!\d)"+YEAR+r"(?!\d))(?=[^()\n]*[A-ZÀ-Þ][a-zà-ÿ]{1,})[^()\n]+\)")
NARRATIVE_CITE = re.compile(r"\b[A-ZÀ-Þ][\w’'-]+(?:\s+(?:et al\.|and [A-ZÀ-Þ][\w’'-]+))?\s*\("+YEAR+r"(?:,\s*"+YEAR+r")*\)")
PAREN_REFS = re.compile(r"\(\s*"+NC+r"\s*\)")
ABBR = re.compile(r"\b(?:et\s+al|[Ff]igs?|[Ee]qs?|[Rr]efs?|[Ss]upp|Dr|Prof|Mr|Mrs|Ms|vs|cf|ca|approx|i\.e|e\.g|a\.m|p\.m|U\.S(?:\.A)?|[A-Z])\.")
CITE = re.compile(r"\x01("+NC+r")\x02")
GROUP = re.compile(CITE.pattern + r"(?:\s*(?:[,;–—−-]\s*)?\x01"+NC+r"\x02)*")
BAD_PROSE = re.compile(r"\\(?:documentclass|begin|usepackage)|\ufffd|[\x01\x02]|\b(?:open in a new tab|download (?:slide|figure)|click here to view)\b",re.I)
TABLE_START = re.compile(r"^(?:table|fig(?:ure)?\.?|scheme|algorithm)\s*[A-Z]?\d+[a-z]?\s*[:.]\s",re.I)
STOPWORDS = re.compile(r"\b(?:the|that|which|these|were|was|have|with|from|and|are|this|for)\b",re.I)

def wc(text):
    return len(WORDS.findall(text))

def sentences(text):
    protected = ABBR.sub(lambda m: m[0].replace(".", "\u2024"), text)
    protected = re.sub(r"(?<=\d)\.(?=\d)", "\u2024", protected)
    return [s.replace("\u2024", ".") for s in re.split(r'(?<=[.!?])\s+(?=[“"(\[]?[A-Z0-9Α-Ω])', protected) if s.strip()]

def norm(value):
    return re.sub(r"\s+", "", value).replace("−","-")

def ci_text(value):
    value=re.sub(r"\s+"," ",value).strip()
    for opening,closing in (("(",")"),("[","]")):
        if value.endswith(closing) and value.count(closing)>value.count(opening):
            value=value[:-1]
    return value

def invariants(text):
    return {
        "numbers": [norm(x[0]) for x in NUMBER.finditer(text)],
        "units": [[norm(m[1]),norm(m[2])] for m in UNIT.finditer(text)],
        "p_values": ["p"+m[1]+norm(m[2]) for m in PV.finditer(text)],
        "ci_spans": [ci_text(m[0]) for m in CI.finditer(text)],
        "citations_bracket": [m[0] for m in BR.finditer(text)],
        "citations_author_year": [m[0] for m in sorted([*AY.finditer(text),*NARRATIVE_CITE.finditer(text)],key=lambda m:m.start())],
        "parenthetical_numbers": [m[0] for m in PAREN_REFS.finditer(text)],
    }

def local(n):
    return n.tag.rsplit("}",1)[-1] if isinstance(n.tag,str) else ""

def plain(n):
    return "".join(n.itertext()).strip()

def formula(n):
    t=local(n)
    if t=="tex-math":
        s=plain(n).strip()
        s=re.split(r"\\begin\{document\}",s)[-1].split(r"\end{document}")[0]
        s=re.sub(r"\\(?:begin|end)\{(?:equation\*?|aligned|align\*?|math)\}|\\(?:displaystyle|textstyle)", "",s)
        s=s.strip("$ ").replace(r"\lt","<").replace(r"\gt",">").replace(r"\leq","≤").replace(r"\geq","≥")
        return s or "\ufffd"
    if t=="alternatives":
        for typ in ("textual-form","math","tex-math","alt-text"):
            for ch in n:
                if local(ch)==typ:
                    value=formula(ch)
                    if value.strip() and "\ufffd" not in value:
                        return value
        return n.get("alttext") or "\ufffd"
    if t in ("graphic","inline-graphic"):
        return n.get("alttext") or "\ufffd"
    if t=="semantics" and len(n):
        return formula(n[0])
    if t in ("annotation","annotation-xml"):
        return ""
    parts=[formula(ch) for ch in n if local(ch)]
    if t in ("msup","msub","mfrac") and len(parts)==2:
        return parts[0]+{"msup":"^","msub":"_","mfrac":"/"}[t]+parts[1]
    if t=="msqrt":
        return "√("+"".join(parts)+")"
    if t=="mfenced":
        return n.get("open","(")+n.get("separators",",").join(parts)+n.get("close",")")
    return (n.text or "")+"".join(v+(ch.tail or "") for ch,v in zip([c for c in n if local(c)],parts))

def inline(n,refs=None):
    tag=local(n)
    if not tag or tag in DROP:
        return ""
    if tag in ("inline-formula","alternatives","tex-math","math"):
        return formula(n)
    if tag in ("sup","sub") and not len(n) and re.fullmatch(r"[0-9+−-]+",n.text or ""):
        glyphs="⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁻" if tag=="sup" else "₀₁₂₃₄₅₆₇₈₉₊₋₋"
        return n.text.translate(str.maketrans("0123456789+−-",glyphs))
    if tag=="xref":
        typ=n.get("ref-type")
        if typ in ("fn","aff","corresp","author-notes"):
            return ""
        s=plain(n)
        if typ=="bibr" and not s:
            labels=[(refs or {}).get(k,"") for k in n.get("rid","").split()]
            if not labels or not all(labels):
                return "\ufffd"
            s=", ".join(labels)
            if not re.fullmatch(NC,s):
                return " "+s
        if typ=="bibr" and re.fullmatch(NC,s):
            return "\x01"+s+"\x02"
    return (n.text or "")+"".join(inline(ch,refs)+(ch.tail or "") for ch in n)

def render(n,refs=None):
    s=inline(n,refs)
    def replace(m):
        before,after=s[:m.start()],s[m.end():]
        enclosed=any(before.rfind(op)>before.rfind(cl) and cl in after for op,cl in (("[","]"),("(",")")))
        if enclosed:
            separated=re.sub(r"\x02\s*\x01", ", ", m[0])
            return separated.replace("\x01","").replace("\x02","")
        # Keep the separator (including a range dash) between neighbouring references.
        group=re.sub(r"\x02\s*\x01", ", ", m[0])
        group=re.sub(r"\s*[,;]\s*", ", ", group.replace("\x01","").replace("\x02",""))
        return " ["+group+"]"
    s=GROUP.sub(replace,s)
    s=re.sub(r"(?<=\w)(?=\[\s*\d)", " ", s)
    return re.sub(r"\s+([,.;:!?])",r"\1",re.sub(r"\s+"," ",s)).strip()

def balanced(text):
    stack=[]
    for ch in text:
        if ch in "([":
            stack.append(ch)
        elif ch in ")]" and (not stack or stack.pop()!=("[" if ch=="]" else "(")):
            return False
    return not stack

def get_role(sec):
    typ=(sec.get("sec-type") or "").lower()
    title=re.sub(r"^\s*[\d.]+\s*", "", " ".join(sec.xpath("./title//text()"))).lower().strip()
    for s in (typ,title):
        if re.search(r"\b(?:methods?|methodology|materials|experimental procedures|statistical analysis|acknowledg\w*|supplementary|appendix|data availability|author contributions|references|ethics)\b",s):
            return "Exclude"
        if re.match(r"(?:intro(?:duction)?|background|context|motivation|overview)\b",s):
            return "Introduction"
        if re.search(r"\b(?:results?|findings)\b",s):
            return "Results"
        if re.search(r"\b(?:discussion|conclusions?|limitations?|implications|summary|outlook)\b",s):
            return "Discussion"
    return None

def passages(article):
    out=[]
    seen=set()
    refs={r.get("id"):plain(r.find("label")).strip(" .[]()") for r in article.xpath("./back//ref[@id][label]")}
    meta=article.find("./front/article-meta")
    ancestors_blocked=DROP|{"sub-article","response","list","statement","abstract-trans","trans-abstract","app","def-list"}
    def add(p,role):
        if any(local(a) in ancestors_blocked or local(a)=="p" for a in p.iterancestors()):
            return
        s=render(p,refs)
        if not s or not (s[0].isupper() or s[0].isdigit()) or s[-1] not in ".!?" or not balanced(s):
            return
        words=wc(s)
        if not 120<=words<=450 or BAD_PROSE.search(s) or TABLE_START.search(s) or len(STOPWORDS.findall(s))<6 or s in seen:
            return
        count=len(sentences(s))
        if count<5:
            return
        inv=invariants(s)
        has_cite=bool(inv["citations_bracket"] or inv["citations_author_year"] or p.xpath('.//xref[@ref-type="bibr"]'))
        # Citation IDs do not count as quantitative anchors for preferential sampling.
        numerical=bool(NUMBER.search(AY.sub("",BR.sub("",s))))
        if role!="Abstract" and not (numerical or has_cite):
            return
        seen.add(s)
        out.append(dict(text=s,section_role=role,word_count=words,sentence_count=count,
                        has_number=numerical,has_citation=has_cite,invariants=inv))
    if meta is not None:
        for absnode in meta.findall("abstract"):
            if absnode.get("abstract-type","").lower() in ("graphical","toc","teaser","summary-of-keypoints") or absnode.get("{http://www.w3.org/XML/1998/namespace}lang","en") not in ("en","eng"):
                continue
            for p in absnode.iter("p"):
                add(p,"Abstract")
    roles={}
    body=article.find("body")
    if body is not None:
        for sec in body.iter("sec"):
            parent=next(sec.iterancestors("sec"),None)
            roles[sec]="Exclude" if roles.get(parent)=="Exclude" else get_role(sec) or roles.get(parent)
        for p in body.iter("p"):
            parent=next(p.iterancestors("sec"),None)
            role=roles.get(parent)
            if role in ROLES:
                add(p,role)
    return out

def stratified(items,cap):
    groups=defaultdict(list)
    for obj in items:
        groups[obj["section_role"]].append(obj)
    for role in groups:
        groups[role].sort(key=lambda p: -(int(p["has_number"])+int(p["has_citation"])))
    ordered=[]
    for i in range(max(map(len,groups.values()),default=0)):
        ordered.extend(groups[r][i] for r in ROLES if i<len(groups[r]))
    return ordered[:cap]

