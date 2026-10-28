"""Verify frozen photograph bytes inside split GitHub-release archives."""
from pathlib import Path
import argparse
import hashlib
import io
import json
import tarfile
from scripts.restore_dataset import JoinedParts, ROOT, digest


def main():
 parser=argparse.ArgumentParser(description=__doc__)
 parser.add_argument('archive_dir',type=Path)
 args=parser.parse_args()
 manifest=json.loads((args.archive_dir/'dataset-archive.json').read_text())
 parts=[]
 for r in manifest['parts']:
  p=args.archive_dir/r['name']
  assert p.stat().st_size==r['bytes'] and digest(p)==r['sha256'],p.name
  parts.append(p)
 historical=json.loads((ROOT/'reports/cnn_vs_vit_all_images_20261014/image_audit.json').read_text())
 expected={r['path'].replace('\\','/').split('/downloaded_images/',1)[1]:r['sha256'] for r in historical['files']}
 seen=set();counts={s:0 for s in ['train','validation','test']}
 prefix='data/assets/downloaded_images/'
 with JoinedParts(parts) as joined,io.BufferedReader(joined) as stream,tarfile.open(fileobj=stream,mode='r|gz') as archive:
  for m in archive:
   if not m.isfile() or not m.name.startswith(prefix) or not m.name.endswith('.jpg'):continue
   name=m.name[len(prefix):]
   assert name in expected and name not in seen,name
   with archive.extractfile(m) as f:actual=hashlib.file_digest(f,'sha256').hexdigest()
   assert actual==expected[name],name
   seen.add(name);counts[name.split('/')[0]]+=1
 assert seen==set(expected),(len(seen),len(expected))
 result={'archive_parts':len(parts),'archive_bytes':sum(p.stat().st_size for p in parts),'photographs_verified':len(seen),'split_counts':counts,'comparison':'Every JPG SHA-256 read from the serialized archive matches the October14 fully decoded image audit','fresh_full_decode':False,'all_parts_sha256_verified':True}
 out=ROOT/'reports/interpretability_20261028/archive_verification.json'
 out.write_text(json.dumps(result,indent=2)+'\n')
 print(json.dumps(result,indent=2))


if __name__=='__main__':main()
