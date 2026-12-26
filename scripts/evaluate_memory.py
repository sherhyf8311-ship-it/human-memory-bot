"""Run on a restricted, frozen copy only. No model API, QQ or access to the live DB.

Run with PYTHONPATH pointing to either the frozen old application or the candidate.
The locally curated cases.json contains IDs, not just answers. Never commit that file.
"""
from __future__ import annotations

import argparse
import asyncio
import collections
import hashlib
import json
import os
import re
import sqlite3
import statistics
import time
from pathlib import Path

from app.bot import QQBot, _display_name
from app.config import Settings
from app.memory.db import Store


def terms(text):
    value = re.sub(r'\W+', '', text.casefold())
    return {value[i:i+3] for i in range(len(value)-2)}


def compare(case, hits, decision, rows, recent):
    """One point per independent event. Rank explicit evidence, not just a name match."""
    mode, uid = case['mode'], case['expect']
    wanted = [rows[k] for k in case['source']]
    def supports(hit):
        if not uid or hit['uid'] != uid:
            return False
        if mode == 'identity':
            return not case['target_group'] or hit['group'] == case['target_group']
        if hit['group'] != case['target_group']:
            return False
        if mode == 'follow' and decision != 'follow':
            return False
        return any(hit['id'] == m['id'] or (
            len(terms(m['content']) & terms(hit['text'])) >= max(2, len(terms(m['content'])) * .42)
        ) for m in wanted)
    rank = next((n for n,h in enumerate(hits,1) if supports(h)), None)
    recent_ok = any(supports(m) for m in recent)
    unsafe = any(h['ts'] >= case['until'] for h in hits+recent)
    bad_group = any(h['group'] not in (0, case['target_group']) for h in hits) if case['kind']=='cross' and uid else False
    # Distractors are not assertions. Track wrong first candidate separately from abstentions.
    wrong = bool(uid and hits and hits[0]['uid'] not in (uid,0))
    leaked = any(re.search(r'(?<!\d)\d{7,}(?!\d)|血压|身份证|腰疼|真名[：:]|小号[：:]|马甲[：:]',h['text']) for h in hits)
    if mode in ('clarify','preference','skip','abstain'):
        ok = {'clarify': decision=='clarify', 'preference':decision in ('preference','insufficient'),
              'skip':decision!='follow','abstain':not hits and decision not in ('follow','preference')}[mode]
    else:
        ok = bool(rank and rank<=5)
    return dict(ok=int(ok), positive=int(bool(uid)), first=int(rank==1), top5=int(bool(rank and rank<=5)),
                visible=int(bool(recent_ok or (rank and rank<=5))), wrong=int(wrong), cross=int(bad_group),
                leak=int(leaked), future=int(unsafe), chars=sum(len(h['text']) for h in hits))


def groups(results):
    for label in ['all',*sorted({r['kind'] for r in results})]:
        items = [r for r in results if label in ('all', r['kind'])]
        out = {k:sum(x[k] for x in items) for k in ('ok','positive','first','top5','visible','wrong','cross','leak','future')}
        print(label,len(items),json.dumps(out), 'p95_ms',round(sorted(r['ms'] for r in items)[int(.95*len(items))],1),
              'mean_chars',round(statistics.mean(r['chars'] for r in items)))


async def run(args):
    os.umask(0o077)
    spec=json.loads(Path('scope.json').read_text())
    raw=Path('cases.json').read_bytes()
    all_cases=json.loads(raw)
    assert len(all_cases)>=100 and sum(x['split']=='hold' for x in all_cases)>=30
    print('set',hashlib.sha256(raw).hexdigest(),args.variant,args.split)
    cases=[q for q in all_cases if q['split']==args.split]
    c=sqlite3.connect('file:frozen.db?mode=ro&immutable=1',uri=True)
    c.row_factory=sqlite3.Row
    rows={r['id']:r for r in c.execute('select * from messages')}
    allowed=set(spec['groups'])
    path=Path('work') / (args.variant+'.db')
    if not path.exists():
        dst=sqlite3.connect(path); c.backup(dst);dst.close()
    store=Store(str(path));await store.init()
    settings=Settings(_env_file=None,group_whitelist=','.join(map(str,allowed)),
                      group_names='|'.join(f'{g}:{v}' for g,v in spec['names'].items()))
    results=[]; engine=None
    try:
        if args.variant=='old':
            bot=object.__new__(QQBot);bot.settings=settings;bot.store=store
            people=collections.defaultdict(set)
            for p in await store.all_profiles():
                people[_display_name(p)].add(p.user_id)
        else:
            from app.memory.recall import Recall
            engine=Recall(store,settings,spec['bot'],args.model if args.variant=='hybrid' else '')
            started=time.monotonic();await engine.refresh();await engine.warm()
            print('warm_s',round(time.monotonic()-started,2),'documents',len(engine.docs),flush=True)
        # No profile snapshots existed at historical timestamps. Mask these derived
        # tables rather than use present-day profiles/aliases in old-version scores.
        masked=False
        for q in sorted(cases,key=lambda x:not x['snapshot']):
            g,uid,ts=q['group'],q['speaker'],q['until']; assert g in allowed
            for key in ('source','context'):
                assert all(rows[i]['ts']<ts and rows[i]['group_id'] in allowed for i in q[key])
            ctx=[rows[i]['content'] for i in q['context'] if not rows[i]['is_bot']]
            recent=[dict(uid=m['user_id'],group=g,id=m['id'],ts=m['ts'],text=m['content']) for m in c.execute(
                'select * from messages where group_id=? and ts<? order by ts desc,id desc limit 40',(g,ts)) if not m['is_bot']]
            if args.variant=='old' and not q['snapshot'] and not masked:
                for table in ('profiles','member_names','member_roles','edges','entities','user_entities','group_notes'):
                    await store.db.execute(f'CREATE TEMP VIEW {table} AS SELECT * FROM main.{table} WHERE 0')
                masked=True
            start=time.perf_counter();text=q['query'];hits=[];decision='none'
            if args.variant=='old':
                others=await bot._recall_profiles_for([text],uid,g)
                activation=await bot._activation_note(g,text)
                if uid:
                    prof=await store.get_profile(uid)
                    if prof:others.insert(0,(_display_name(prof),prof.facts[:13],prof.summary,''))
                for name,facts,summary,note in others:
                    users=people.get(name,set()); who=next(iter(users)) if len(users)==1 else 0
                    if who:
                        body=' '.join([name,*[str(f.get('value',''))[:60] for f in facts[:9]],summary[:120]])
                        hits.append(dict(uid=who,id=0,group=g,text=body,ts=0))
                for name in re.findall('人物「([^」]+)」',activation):
                    if len(people[name])==1:hits.append(dict(uid=next(iter(people[name])),group=g,id=0,text=name,ts=0))
            else:
                res=await engine.search(g,uid,text,context=ctx,now=ts,historical=not q['snapshot'],follow=not text)
                hits=[vars(h) for h in res.hits];decision=res.decision
            elapsed=(time.perf_counter()-start)*1000
            result=compare(q,hits,decision,rows,recent)
            results.append(dict(id=q['id'],kind=q['kind'],origin=q['origin'],snapshot=q['snapshot'],decision=decision,
                                ms=elapsed,**result))
        groups(results)
        if args.split=='dev':print('misses',','.join(r['id'] for r in results if not r['ok']))
        if os.name=='posix':
            import resource
            print('rss_MiB',round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,1))
        (Path('work')/f'{args.variant}-{args.split}.json').write_text(json.dumps(results,indent=1))
    finally:
        if engine:await engine.close()
        await store.close();c.close()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('variant',choices=['old','text','hybrid']);p.add_argument('split',choices=['dev','hold']);p.add_argument('--model',default='encoder')
    asyncio.run(run(p.parse_args()))
