from hashlib import sha256

def paths():
    seeds = [int.from_bytes(sha256(f'p13-memory-{i}'.encode()).digest(),'big')
             % 2147483646 + 1 for i in range(64)]
    assert len(set(seeds)) == 64
    return [0] + seeds

if __name__ == '__main__':
    print(','.join(map(str,paths())))
