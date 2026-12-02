import csv,hashlib,html,io,json,math,os,re,statistics,sys,zipfile
from datetime import date
from pathlib import Path
from urllib.request import Request,urlopen

D='https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/'
A='https://alfred.stlouisfed.org/graph/alfredgraph.csv?cosd=2023-01-01&coed=2024-12-01&id=PAYEMS&vintage_date='
S='https://data.sec.gov/api/xbrl/companyfacts/CIK0000320193.json'
CONFIG={
'A01':('Performance and factor attribution',['Industry','Months','CAGR (%)','Annualized volatility (%)','Max drawdown (%)','Market beta','SMB beta','HML beta','R²','Annual risk-free (pp)','Annual market (pp)','Annual size (pp)','Annual value (pp)','Annual intercept (pp)','Annual residual (pp)','Annual arithmetic return (%)'],[D+'F-F_Research_Data_Factors_CSV.zip',D+'5_Industry_Portfolios_CSV.zip'],['factors.zip','portfolios.zip'],'Five published US industry research portfolios, monthly value-weighted returns, January 2010–December 2024. No live portfolios, costs, taxes, investability claim or forecast. Model terms are arithmetic annualized percentage-point contributions, not compounded contributions. The source vintage can revise history.'),
'A07':('US payroll releases and revisions',['Observation month','2025-01-10 vintage (thousands)','2025-03-07 vintage (thousands)','Revision (thousands)'],[A+'2025-01-10',A+'2025-03-07'],['payroll1.csv','payroll2.csv'],'BLS total nonfarm payrolls, seasonally adjusted, via the St. Louis Fed ALFRED real-time archive. Two actual vintage snapshots for the same historical dates; the later is not final truth and changes may encompass more than one publication. Not a look-ahead-safe feature unless its vintage is observed by the decision date.'),
'A09':('SEC fundamentals quality audit',['Fiscal end','Tag','First as-filed USD','First filed','First accession','2025-12-31 known USD','2025-12-31 source filed','2025-12-31 source accession','Distinct eligible filings','Distinct USD values'],[S],['apple.json'],'Apple Inc. public SEC companyfacts, dates 2021–2025, USD, annual Form 10-K or 10-K/A only, one sample issuer. Date cutoff is inclusive at day precision, not an intraday threshold. Earliest is the first eligible observation in this downloaded SEC endpoint; corrections to the feed itself are not historical API vintages. Later comparative filings are audited, not naively grouped using filing fy.'),
}
def ffread(raw,n):
    z=zipfile.ZipFile(io.BytesIO(raw)); names=z.namelist(); assert len(names)==1
    t=z.read(names[0]).decode('latin1').splitlines()
    first=next(i for i,l in enumerate(t) if re.match(r'^\s*\d{6},',l))
    out={}
    for l in t[first:]:
        if not re.match(r'^\s*\d{6},',l):break
        k,*v=[x.strip() for x in l.split(',')]
        if k in out or len(v)!=n:raise ValueError('factor data shape or duplicate')
        out[k]=[float(x) for x in v]
    return out
def attrib(a,p):
    import numpy as np
    f,v=ffread(a,4),ffread(p,5)
    months=[f'{y}{m:02d}' for y in range(2010,2025) for m in range(1,13)]
    assert all(k in f and k in v for k in months)
    X=np.array([f[k] for k in months]); P=np.array([v[k] for k in months])
    assert (P>-100).all() and abs(P.min()+99.99)>0.001 and (abs(X)<100).all()
    xm=np.column_stack([np.ones(len(months)),X[:,:3]])
    assert np.linalg.matrix_rank(xm)==4
    out=[]
    for i,name in enumerate(('Consumer','Manufacturing','High Tech','Health','Other')):
        raw=P[:,i]; y=raw-X[:,3]
        beta=np.linalg.lstsq(xm,y,rcond=None)[0]; resid=y-(xm@beta)
        comp=np.r_[X[:,3].mean(),beta[1:]*X[:,:3].mean(axis=0),beta[0],resid.mean()]*12
        assert abs(comp.sum()-12*raw.mean())<1e-9
        curve=np.r_[1.,np.cumprod(1+raw/100)]
        total=[(curve[-1]**(12/len(raw))-1)*100,raw.std(ddof=1)*math.sqrt(12),100*min(curve/np.maximum.accumulate(curve)-1)]
        r2=1-(resid@resid)/((y-y.mean())@(y-y.mean()))
        out.append([name,len(raw),*map(float,total),*map(float,beta[1:]),float(r2),*map(float,comp),float(12*raw.mean())])
    return [[round(x,8) if isinstance(x,float) else x for x in r] for r in out]
def macro(a,b):
    def read(blob,tag):
        raw=csv.DictReader(io.StringIO(blob.decode('utf-8-sig')))
        assert raw.fieldnames==['observation_date',tag]
        d={}
        for r in raw:
            k=r['observation_date'];date.fromisoformat(k);assert k not in d
            d[k]=int(r[tag])
        return d
    x=read(a,'PAYEMS_20250110');y=read(b,'PAYEMS_20250307')
    assert x.keys()==y.keys() and len(x)==24 and max(x)<='2024-12-01'
    return [(t,x[t],y[t],y[t]-x[t]) for t in sorted(x)]
TAGS=('RevenueFromContractWithCustomerExcludingAssessedTax','NetIncomeLoss','Assets','Liabilities','StockholdersEquity','LiabilitiesAndStockholdersEquity')
def sec(blob):
    source=json.loads(blob);assert source['cik']==320193
    f=source['facts']['us-gaap']
    groups={}
    for tag in TAGS:
        for x in f[tag]['units']['USD']:
            e=x['end']; end=date.fromisoformat(e); filed=x['filed']; d=date.fromisoformat(filed)
            if x['form'] not in ('10-K','10-K/A') or x.get('fp')!='FY' or end.year not in range(2021,2026) or d<end or filed>'2025-12-31':continue
            if tag in TAGS[:2]:
                if 'start' not in x or not 350<=(end-date.fromisoformat(x['start'])).days<=380:continue
            elif 'start' in x:continue
            key=(e,tag); key2=(filed,x['accn'])
            val=x['val']
            if not isinstance(val,int):raise ValueError('noninteger USD observation')
            g=groups.setdefault(key,{})
            if key2 in g and g[key2]!=val:raise ValueError('conflicting amounts in one filing')
            g[key2]=val
    out=[]
    for (e,tag),g in sorted(groups.items()):
        first,latest=min(g),max(g)
        out.append((e,tag,g[first],*first,g[latest],*latest,len(g),len(set(g.values()))))
    if len(out)!=30:raise ValueError(f'Expected 30 annual tag records, got {len(out)}')
    return out
def validate(k,rows):
    if k=='A01':
        assert len(rows)==5 and all(r[1]==180 and r[4]<=0 and 0<=r[8]<=1 and abs(sum(r[9:15])-r[15])<1e-6 for r in rows)
        return {'research_portfolios':len(rows),'months_per_portfolio':180,'model_r_squared_range':[round(min(r[8] for r in rows),3),round(max(r[8] for r in rows),3)],'attribution_identity':'Reconciled for every portfolio'}
    if k=='A07':
        assert len(rows)==24 and all(r[2]-r[1]==r[3] for r in rows)
        m=max(rows,key=lambda r:abs(r[3]))
        return {'aligned_months':len(rows),'revised_months':sum(r[3]!=0 for r in rows),'mean_absolute_revision_thousands':round(statistics.mean(abs(r[3]) for r in rows),2),'largest_absolute_revision_month':m[0],'largest_signed_revision_thousands':m[3]}
    assert len(rows)==30 and len({tuple(r[:2]) for r in rows})==30 and all(r[3]<=r[6]<='2025-12-31' and r[8]>=r[9]>=1 for r in rows)
    for e in sorted({r[0] for r in rows}):
        d={r[1]:r for r in rows if r[0]==e}
        for i in (2,5):
            assert d['Assets'][i]==d['LiabilitiesAndStockholdersEquity'][i]==d['Liabilities'][i]+d['StockholdersEquity'][i]
    return {'annual_tag_rows':len(rows),'fiscal_years':len({r[0] for r in rows}),'accounting_identity_checks_passed':10,'fiscal_tag_values_revised_later':sum(r[2]!=r[5] for r in rows),'filing_comparatives_audited':sum(r[8]>1 for r in rows)}
def render(cfg,rows,out):
    title,fields,_,_,limits=cfg
    e=lambda x:html.escape(str(x))
    def formatted(x):return f'{x:.3f}' if isinstance(x,float) else e(x)
    head=''.join(f'<th scope="col">{e(c)}</th>' for c in fields)
    table=''.join('<tr>'+''.join(f'<td>{formatted(v)}</td>' for v in r)+'</tr>' for r in rows)
    findings=''.join(f'<div><small>{e(k.replace("_"," "))}</small><p>{e(v)}</p></div>' for k,v in out.items())
    return f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>{e(title)}</title><style>*{{box-sizing:border-box}} body{{margin:0;background:#edf2f7;color:#10233c;font:16px/1.5 system-ui}}main{{max-width:76rem;margin:auto;padding:clamp(1rem,5vw,3.5rem)}}h1{{font-size:clamp(2.2rem,6vw,4rem);line-height:1.05}}section{{background:white;border:1px solid #d0ddea;border-radius:1rem;padding:1rem;margin:1rem 0}}a{{color:#195494}}.facts{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,10rem),1fr));gap:.7rem}}.facts div{{background:#e8f0fa;border-radius:.65rem;padding:.7rem}}.facts p{{margin:0;font-weight:bold}}.scroll{{overflow:auto}}table{{border-collapse:collapse;width:100%}}th,td{{text-align:left;padding:.65rem;border-bottom:1px solid #deebf7}}th{{background:#e8f0fa}}input{{font:inherit;padding:.25rem}}tr[hidden]{{display:none}}</style><main><p>QUANT ANALYST / DEVELOPMENT PORTFOLIO</p><h1>{e(title)}</h1><section><h2>Verified findings</h2><div class="facts">{findings}</div><p>{e(limits)}</p></section><section><h2>Explore results</h2><label for="q">Filter results</label> <input id="q" type="search"><p><a href="results.csv" download>Download results CSV</a> • <a href="provenance.json">Method evidence</a></p><div class="scroll"><table><thead><tr>{head}</tr></thead><tbody>{table}</tbody></table></div></section></main><script>const q=document.querySelector('#q');q.addEventListener('input',()=>document.querySelectorAll('tbody tr').forEach(r=>r.hidden=!r.textContent.toLowerCase().includes(q.value.trim().toLowerCase())))</script></html>"""
def main():
    folder=Path(__file__).resolve().parent; k=folder.name[:3]; cfg=CONFIG[k]; cache=folder/'snapshot.json'
    if '--cache' in sys.argv or '--refresh' in sys.argv:
        if '--cache' in sys.argv:
            p=Path(sys.argv[sys.argv.index('--cache')+1]);raw=[(p/f).read_bytes() for f in cfg[3]]
        else:
            if k=='A09' and not os.getenv('SEC_USER_AGENT'):
                raise SystemExit('SEC_USER_AGENT is required (real name/organisation and contact email)')
            def get(u):
                req=Request(u,headers={'User-Agent':os.getenv('SEC_USER_AGENT','Reproducible Quant Portfolio')})
                with urlopen(req,timeout=40) as resp:return resp.read()
            raw=[get(u) for u in cfg[2]]
        rows={'A01':attrib,'A07':macro,'A09':sec}[k](*raw)
        validate(k,rows)
        cache.write_text(json.dumps({'rows':rows,'sources':[{'url':u,'sha256':hashlib.sha256(b).hexdigest()} for u,b in zip(cfg[2],raw)]},indent=2)+'\n')
    obj=json.loads(cache.read_text());rows=obj['rows'];findings=validate(k,rows)
    (folder/'index.html').write_text(render(cfg,rows,findings),encoding='utf-8')
    with (folder/'results.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f);w.writerow(cfg[1]);w.writerows(rows)
    (folder/'provenance.json').write_text(json.dumps({'sources':obj['sources'],'findings':findings,'limitations':cfg[-1]},indent=2)+'\n')
    if '--test' in sys.argv:
        with (folder/'results.csv').open() as f: assert len(list(csv.reader(f)))==len(rows)+1
        assert '<tbody>' in (folder/'index.html').read_text()
    print(k,findings)
if __name__=='__main__': main()
