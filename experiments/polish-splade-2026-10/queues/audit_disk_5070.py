"""Read-only file inventory; never follows symlinks or deletes source files."""
from collections import defaultdict
import json
import os
from pathlib import Path
import stat
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from queue_5070_p1_train import ROOT,EXP,save_json,now


def scan(root):
    totals=defaultdict(int)
    files=[];links=[];errors=[];seen=set();allocated=0;exclusive=0;count=0
    for directory,subdirs,names in os.walk(root,followlinks=False):
        for name in list(subdirs):
            path=Path(directory)/name
            if path.is_symlink():
                subdirs.remove(name)
                if len(links)<120:links.append({'path':str(path),'target':str(path.resolve())})
        for name in names:
            path=Path(directory)/name
            try:
                info=path.lstat()
                if stat.S_ISLNK(info.st_mode):
                    if len(links)<120:links.append({'path':str(path),'target':str(path.resolve())})
                    continue
                if not stat.S_ISREG(info.st_mode):continue
                key=(info.st_dev,info.st_ino) if info.st_ino else str(path)
                if key in seen:continue
                seen.add(key)
                count+=1;size=info.st_size
                allocated+=getattr(info,'st_blocks',0)*512
                if info.st_nlink<=1:exclusive+=size
                relative=path.relative_to(root)
                for length in range(min(len(relative.parts),6)):
                    totals['/'.join(relative.parts[:length]) or '.']+=size
                if size>=1_000_000:
                    files.append({'path':str(path),'bytes':size,'allocated_bytes':getattr(info,'st_blocks',0)*512,
                                  'mtime':info.st_mtime,'links':info.st_nlink})
            except OSError as error:errors.append({'path':str(path),'error':str(error)})
    return {'root':str(root),'files_count':count,'logical_bytes':totals['.'],'allocated_bytes':allocated,
            'exclusive_logical_bytes':exclusive,'directories':dict(sorted(totals.items(),key=lambda p:-p[1])),
            'large_files':sorted(files,key=lambda f:-f['bytes']),'symlinks_first120':links,'errors':errors[:30]}


def main():
    result={'time':now(),'note':'No deletions; symlinks not followed; hardlinks counted once per scanned root',
            'roots':{}}
    for name,root in [('repository',ROOT),('translation',Path('/mnt/c/work/translate-context-relevance-datasets')),
                      ('wsl_training',Path('/home/jsowa/work/embedder-training-5070'))]:
        print('Scanning '+str(root),flush=True)
        result['roots'][name]=scan(root)
        save_json(EXP/'results/data/disk-inventory-20261113.json',result)
        value=result['roots'][name]
        print(json.dumps({'root':name,'GiB':value['logical_bytes']/2**30,
            'top_directories':list(value['directories'].items())[:16],
            'largest_files':value['large_files'][:8]},indent=2),flush=True)


if __name__=='__main__':main()
