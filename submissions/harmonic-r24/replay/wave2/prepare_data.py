from pathlib import Path
import hashlib, tarfile, json, sys
ROOT = Path(__file__).resolve().parents[1]
p = ROOT / 'cifar10/cifar-10-python.tar.gz'
h = hashlib.md5()
with p.open('rb') as f:
    for chunk in iter(lambda: f.read(1 << 20), b''):
        h.update(chunk)
assert h.hexdigest() == 'c58f30108f718f92721af3b95e74349a', h.hexdigest()
with tarfile.open(p) as t:
    try:
        t.extractall(p.parent, filter='data')
    except TypeError:
        t.extractall(p.parent)
import torch, torchvision
for train in [True, False]:
    d = torchvision.datasets.CIFAR10(str(p.parent), train=train, download=False)
    dest = p.parent / ('train.pt' if train else 'test.pt')
    torch.save({'images': torch.tensor(d.data), 'labels': torch.tensor(d.targets), 'classes': d.classes}, dest)
files = {f.name: {'bytes': f.stat().st_size, 'sha256': hashlib.sha256(f.read_bytes()).hexdigest()}
         for f in p.parent.glob('*.pt')}
(ROOT / 'artifacts').mkdir(exist_ok=True)
(ROOT / 'artifacts/data_manifest.json').write_text(json.dumps(files, indent=2) + '\n')
print(json.dumps(files), flush=True)
