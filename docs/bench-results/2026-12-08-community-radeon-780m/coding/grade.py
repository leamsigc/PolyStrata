import json,subprocess,sys,tempfile,pathlib
project=pathlib.Path(sys.argv[1]); script=project/'logscope.py'; assert script.is_file(), 'missing logscope.py'
base=[sys.executable,str(script)]
def row(ts='2026-12-07T10:00:00Z',service='api',level='INFO',duration_ms=10):return json.dumps(dict(ts=ts,service=service,level=level,duration_ms=duration_ms))
def run(lines,*args):return subprocess.run(base+['-',*args],input='\n'.join(lines)+'\n',text=True,capture_output=True,timeout=10)
def report(lines,*args,code=0):
 p=run(lines,*args);assert p.returncode==code,(p.returncode,p.stderr,p.stdout);return json.loads(p.stdout)
def check(name,fn):
 try:fn();print('PASS',name)
 except Exception as e:fail.append(name);print('FAIL',name,repr(e))
fail=[]
def counts():
 a=report([row(service='z',level='ERROR',duration_ms=3),row(service='a',level='CRITICAL',duration_ms=4),row(service='z',duration_ms=9),'bad','',row(duration_ms=True)]);assert a=={'valid':3,'invalid':2,'matched':3,'services':[{'service':'a','count':1,'errors':1,'p95_ms':4,'mean_ms':4},{'service':'z','count':2,'errors':1,'p95_ms':9,'mean_ms':6}]},a
def bounds():
 a=report([row('2026-12-07T11:00:00+01:00'),row('2026-12-07T12:00:00+01:00'),row('2026-12-07T09:59:59Z'),row('2026-12-07T10:30:00Z',service='other')],'--since','2026-12-07T10:00:00Z','--until','2026-12-07T11:00:00Z','--service','api');assert (a['valid'],a['matched'],a['services'][0]['count'])==(4,1,1),a
def p95():
 a=report([row(duration_ms=i) for i in range(1,21)]);assert a['services'][0]['p95_ms']==19 and a['services'][0]['mean_ms']==10.5,a
 defunct=0
def malformed():
 a=report(['null','[]','{}',row('2026-12-07T10:00:00'),row(level='error'),row(duration_ms=-1),row(duration_ms=float('nan')),row(duration_ms=float('inf')),row(service=''),row(duration_ms='7'),row(duration_ms=True),row()]);assert (a['valid'],a['invalid'])==(1,11),a
def strict():
 a=report([row(),'broken'],'--strict',code=2);assert a['matched']==1 and a['invalid']==1,a
def empty():
 a=report(['','  ']);assert a=={'valid':0,'invalid':0,'matched':0,'services':[]},a
 a=report([row()],'--service','absent');assert a['valid']==1 and a['matched']==0 and a['services']==[],a
def errors():
 for args in [('--since','oops'),('--since','2026-12-07T12:00:00Z','--until','2026-12-07T10:00:00Z')]:
  p=run([row()],*args);assert p.returncode!=0 and p.stderr and 'Traceback' not in p.stderr,p
 p=subprocess.run(base+['/nonexistent/logscope-probe-7342.jsonl'],capture_output=True,text=True,timeout=10);assert p.returncode!=0 and p.stderr and 'Traceback' not in p.stderr,p
def file_text():
 with tempfile.TemporaryDirectory() as d:
  f=pathlib.Path(d)/'data.jsonl';f.write_text(row(service='backend')+'\n',encoding='utf-8');p=subprocess.run(base+[str(f),'--format','text'],capture_output=True,text=True,timeout=10);assert p.returncode==0 and 'backend' in p.stdout,p
for name,fn in [('counts/order/errors',counts),('offsets and time boundaries',bounds),('nearest-rank p95',p95),('malformed records',malformed),('strict exit',strict),('empty input and filters',empty),('CLI errors',errors),('file and text mode',file_text)]:check(name,fn)
print(f'INDEPENDENT_SCORE {8-len(fail)}/8');sys.exit(bool(fail))
