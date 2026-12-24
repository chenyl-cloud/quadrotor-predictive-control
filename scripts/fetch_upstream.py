import argparse,json,subprocess
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('name',choices=['rotorpy','safe-control-gym','crazyflow']);p.add_argument('--dest',required=True,type=Path);a=p.parse_args()
root=Path(__file__).resolve().parents[1]
row=next(x for x in json.loads((root/'third_party/sources.lock.json').read_text())['sources'] if x['name']==a.name)
if a.dest.exists():raise SystemExit('Destination exists; refusing to replace it')
subprocess.run(['git','clone','--no-checkout',row['url'],str(a.dest)],check=True)
subprocess.run(['git','-C',str(a.dest),'checkout','--detach',row['commit']],check=True)
assert subprocess.check_output(['git','-C',str(a.dest),'rev-parse','HEAD'],text=True).strip()==row['commit']
print(row['commit'])
