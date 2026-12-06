"""Mark legal cuts after each Kokoro phoneme symbol; offsets are not UTF-8 byte offsets."""
import unicodedata
import numpy as np
SENTENCE=".?!…"
CLAUSE=",;:—"
CLOSING='"”)'
PREFIX="ˈˌ“("
SUFFIX="ːʰʲᵝᵊ"
# Two vocab symbols can still stand for one sound. In an unspaced phrase a
# last-resort cut may go before or after these pairs, not between them.
SOUND_PAIRS={"aɪ","eɪ","aʊ","oʊ","ɔɪ","əʊ","ɪə","eə","ʊə","tʃ","dʒ"}
def cut_marks(s):
    result=[]
    for i,c in enumerate(s):
        after=s[i+1:i+2]
        if after and (after.isspace() or after in CLOSING or after in SENTENCE+CLAUSE
                      or after in SUFFIX or unicodedata.combining(after) or c in PREFIX
                      or c+after in SOUND_PAIRS):
            result.append(0);continue
        j=i
        while j>0 and (s[j].isspace() or s[j] in CLOSING): j-=1
        result.append(4 if s[j] in SENTENCE else 3 if s[j] in CLAUSE else 2 if c.isspace() else 1)
    return np.asarray(result,np.uint8)
