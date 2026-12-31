"""Encode each real frame once. Keep features independently of episode composition."""
import hashlib
import sys
from pathlib import Path
import clip
import decord
import torch
import torch.nn.functional as F
import yaml

class Clips(torch.utils.data.Dataset):
    def __init__(self, data, split):
        self.data = data
        self.root = Path(data['DATA_ROOT_DIR'])
        path = Path(data['ANNO_DIR']) / f'{split}_few_shot.txt'
        self.ids = [row.split('//')[1] for row in path.read_text().splitlines()]
        assert len(self.ids) == len(set(self.ids))
        print(split, len(self.ids), hashlib.sha256(path.read_bytes()).hexdigest())

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        name = self.ids[i]
        vr = decord.VideoReader(str(self.root / (name + self.data['VIDEO_EXT'])), num_threads=1)
        assert len(vr) > 0, name
        return name, vr.get_batch(list(range(len(vr)))).asnumpy()

@torch.no_grad()
def main(cfg):
    data, model = cfg['DATA'], cfg['MODEL']
    out = Path(cfg['OUTPUT_DIR'])
    assert cfg['TRAIN']['MODE'] == 'frozen_no_updates' and cfg['TRAIN']['NUM_TRAIN_TASKS'] == 0
    torch.manual_seed(cfg['RANDOM_SEED'])
    torch.backends.cuda.matmul.allow_tf32 = False
    path = Path(model['WEIGHTS']).expanduser()
    assert hashlib.sha256(path.read_bytes()).hexdigest() == model['SHA256']
    net, _ = clip.load(str(path), device='cuda', jit=False)
    net.eval()
    print(torch.__version__, decord.__version__, torch.cuda.get_device_name(), model['SHA256'])
    mean, std = [torch.tensor(data[k], device='cuda')[None,:,None,None] for k in ('MEAN','STD')]
    size, crop = data['TEST_SCALE'], data['TEST_CROP_SIZE']
    offset = (size - crop) // 2
    for split in ('val','test'):
        dataset = Clips(data, split)
        clips = torch.utils.data.DataLoader(dataset, batch_size=None, num_workers=data['WORKERS'], pin_memory=True)
        cache, shard = {}, {}
        for i, (name, frames) in enumerate(clips, 1):
            features = []
            for part in frames.split(data['FRAME_BATCH']):
                x = part.cuda(non_blocking=True).permute(0,3,1,2).float() / 255
                x = F.interpolate(x, (size,size), mode='bilinear', align_corners=False)
                x = x[:,:,offset:offset+crop,offset:offset+crop]
                features.append(net.encode_image((x-mean)/std).cpu())
            z = torch.cat(features)
            assert torch.isfinite(z).all() and z.shape == (len(frames),512), name
            cache[name] = shard[name] = z
            if i % 250 == 0 or i == len(dataset):
                torch.save(shard, out / f'{split}_{i:05d}.pt')
                shard = {}
            if i == 1 or i % 100 == 0 or i == len(dataset):
                print(split, i, '/', len(dataset), 'peak MiB', torch.cuda.max_memory_allocated()//2**20)
        assert len(cache) == len(dataset)
        tmp = out / f'{split}.tmp'
        torch.save(cache, tmp)
        tmp.rename(out / f'{split}.pt')
        print('COMPLETE', split, len(cache), sum(map(len,cache.values())))

if __name__ == '__main__':
    main(yaml.safe_load(Path(sys.argv[1]).read_text()))
