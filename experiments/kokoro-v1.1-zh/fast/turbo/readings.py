"""Apply explicit, post-sandhi pronunciations to one Mandarin frontend only."""
import json
import re

from misaki.zh_frontend import ZH_MAP
from pypinyin.contrib.tone_convert import to_finals_tone3, to_initials


def syllable(pinyin):
    if not isinstance(pinyin,str) or not re.fullmatch("[a-züāáǎàēéěèīíǐìōóǒòūúǔùǖǘǚǜńňǹḿ]+",pinyin):
        raise ValueError(f"Expected tone-marked pinyin: {pinyin!r}")
    onset=to_initials(pinyin,strict=True)
    rime=to_finals_tone3(pinyin,strict=True,neutral_tone_with_five=True)
    if not rime or rime[-1] not in "12345":
        raise ValueError(f"Missing syllable: {pinyin!r}")
    final,tone=rime[:-1],rime[-1]
    # Mirror Misaki v1.1: apical vowels don't use the ordinary i symbol.
    if final=="i" and onset in ("z","c","s","zh","ch","sh","r"):
        final="ii" if onset in ("z","c","s") else "iii"
    try:
        return (ZH_MAP[onset] if onset else "")+ZH_MAP[final]+ZH_MAP[tone]
    except KeyError as e:
        raise ValueError(f"Unsupported syllable: {pinyin!r}") from e


class PhraseReadings:
    """Longest match at each position. Null means keep the model's reading."""

    def __init__(self,frontend,path):
        self.original=frontend
        raw=json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(raw,dict) or not raw:
            raise ValueError("Expected a nonempty phrase dictionary")
        self.words={}
        for word,items in raw.items():
            if (not re.fullmatch("[一-鿿]+",word) or not isinstance(items,list)
                    or len(items)!=len(word) or not any(items)):
                raise ValueError(f"Supply one reading or null per character: {word!r}")
            self.words[word]=[syllable(s) if s is not None else None for s in items]
        self.pattern=re.compile("|".join(sorted(self.words,key=len,reverse=True)))

    def __call__(self,text):
        phones,tokens=self.original(text)
        edits={}
        for m in self.pattern.finditer(text):
            for pos,value in enumerate(self.words[m[0]],start=m.start()):
                if value:
                    edits[pos]=value
        if not edits:
            return phones,tokens
        # Use real token offsets; merged erhua may break 1:1 alignment.
        start=0
        for token in tokens:
            start=text.index(token.text,start)
            end=start+len(token.text)
            if any(i in edits for i in range(start,end)):
                original=token.phonemes or ""
                units=re.findall(r"[^1-5]+[1-5]",original)
                if len(units)!=len(token.text) or "".join(units)!=original:
                    raise ValueError(f"Ambiguous syllable alignment: {token.text}")
                token.phonemes="".join(edits.pop(i,unit) for i,unit in enumerate(units,start=start))
            start=end
        if edits:
            raise ValueError(f"Unmatched readings at character offsets {list(edits)}")
        return "".join((t.phonemes if t.phonemes is not None else self.original.unk)+t.whitespace for t in tokens),tokens
