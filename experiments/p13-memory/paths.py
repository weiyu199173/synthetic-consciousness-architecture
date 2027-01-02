from hashlib import sha256

def paths(write=False):
    tag = 'write' if write else 'memory'
    seeds = [int.from_bytes(sha256(f'p13-{tag}-{i}'.encode()).digest(),'big')
             % 2147483646 + 1 for i in range(32 if write else 64)]
    assert len(set(seeds)) == len(seeds)
    return [0] + seeds

if __name__ == '__main__':
    print(','.join(map(str,paths())))
