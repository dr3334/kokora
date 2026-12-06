"""Collect disjoint held-out waveform, timing and no-prompt ASR evidence."""
import json,re
from data import CASES,HERE


def words(s):return re.findall('[a-z]+',s.lower())


def edits(a,b):
    row=list(range(len(b)+1))
    for x in a:
        new=[row[0]+1]
        for j,y in enumerate(b):
            new.append(min(new[-1]+1,row[j+1]+1,row[j]+(x!=y)))
        row=new
    return row[-1]


def main():
    out={}
    for mode in ['fp32','official_q8','wide','wide_safe','gen_linear']:
        d=HERE/'results'/mode;rows=[]
        ms=json.loads((d/'metrics.json').read_text())
        for key in CASES:
            if not key.startswith('test_'):continue
            actual=(d/(key+'.asr.txt')).read_text(encoding='utf8').strip()
            expected=CASES[key][0]
            rows.append({'key':key,'expected':expected,'asr':actual,
                         'word_edits':edits(words(expected),words(actual)),'words':len(words(expected)),**ms[key]})
        e=sum(x['word_edits'] for x in rows);w=sum(x['words'] for x in rows)
        out[mode]={'edits':e,'reference_words':w,'wer':e/w,'rows':rows}
    (HERE/'summary.json').write_text(json.dumps(out,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    print({k:(v['edits'],v['reference_words']) for k,v in out.items()})


if __name__=='__main__':main()
